/* Contract linear layer on the CPU, written with the CPU's own vector instructions (AVX2, FMA, AVX-VNNI).
 *
 * What the contract fixes, and how it is kept here:
 *   integer part  exact INT32 sums of INT8 x INT8 over 32 values. An exact sum does not depend on the order of the
 *                 additions, so every instruction that does not saturate gives the same number.
 *   float part    u = fp32(T) * 2^(E - P), then y = fma(u, d, y) for the blocks in ascending order, one rounding each.
 *                 The CPU's fused multiply-add is that operation. With FTZ and DAZ set it also follows rule R:
 *                 a subnormal input is read as a signed zero, and a result whose 24-bit rounding is below 2^-126
 *                 becomes a signed zero. check_cpu_layer.py compares it with post.c bit by bit.
 *
 * geul_layer never writes the partial sums to memory: 16 columns of two rows stay in registers from the first
 * block to the last. geul_finish_vec is for partial sums that already exist (the NPU path).
 */
#include <immintrin.h>
#include <intrin.h>
#include <stdint.h>
#include <string.h>

#define API __declspec(dllexport)
#if defined(_MSC_VER) && !defined(__clang__)
#define INLINE static __forceinline
#else
#define INLINE static inline __attribute__((always_inline))
#endif

/* Round to nearest even; ftz adds flush-to-zero for results and inputs. Returns the previous setting. */
INLINE unsigned set_rounding(int ftz)
{
    const unsigned saved = _mm_getcsr();
    _mm_setcsr((saved & ~0xe040u) | (ftz ? 0x8040u : 0u));
    return saved;
}

/* 2^k as FP32, -126 <= k <= 127. */
INLINE __m256 pow2(int64_t k)
{
    return _mm256_castsi256_ps(_mm256_set1_epi32((int32_t)((uint32_t)(k + 127) << 23)));
}

INLINE __m256i four_bytes(const uint8_t *p)
{
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

INLINE __m256i load(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }

/* Bit 0 AVX2, bit 1 FMA, bit 2 AVX-VNNI. All three (7) are required. */
API int geul_cpu_features(void)
{
    int r[4], flags = 0;
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuidex(r, 1, 0);
    if (r[2] & (1 << 12)) flags |= 2;
    __cpuidex(r, 7, 0);
    if (r[1] & (1 << 5)) flags |= 1;
    if (r[0] >= 1) {
        __cpuidex(r, 7, 1);
        if (r[0] & (1 << 4)) flags |= 4;
    }
    return flags;
}

/* The CPU's fused multiply-add on its own, to compare the rounding rule with geul_fma in post.c. */
API void geul_fma_vec(const float *a, const float *b, const float *c, float *out, int n, int ftz)
{
    const unsigned saved = set_rounding(ftz);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), _mm256_loadu_ps(c + i)));
    for (; i < n; i++)
        _mm_store_ss(out + i, _mm_fmadd_ss(_mm_load_ss(a + i), _mm_load_ss(b + i), _mm_load_ss(c + i)));
    _mm_setcsr(saved);
}

/* Two-digit activation (contract section 1, P = 13): x[m][kb][32] -> digits + 128 as unsigned bytes, exponent per block.
 * Returns 1 if a value is outside the range the contract accepts. */
API int geul_digits2(const float *x, int m, int kb, uint8_t *lo, uint8_t *hi, int64_t *e)
{
    const unsigned saved = set_rounding(0);
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i c128 = _mm256_set1_epi32(128), c255 = _mm256_set1_epi32(255);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    int bad = 0;
    for (int64_t i = 0; i < (int64_t)m * kb; i++, x += 32, lo += 32, hi += 32) {
        __m256 v[4], top = _mm256_setzero_ps();
        __m256i l[4], h[4];
        float t[8], largest = 0;
        uint32_t bits;
        int64_t E;
        for (int j = 0; j < 4; j++) {
            v[j] = _mm256_loadu_ps(x + 8 * j);
            top = _mm256_max_ps(top, _mm256_and_ps(v[j], magnitude));
        }
        _mm256_storeu_ps(t, top);
        for (int j = 0; j < 8; j++) if (t[j] > largest) largest = t[j];
        memcpy(&bits, &largest, 4);
        E = (int64_t)(bits >> 23) - 127;                      /* floor(log2); zero and subnormals fall below the clip */
        if (E > 100) bad = 1;
        E = E < -98 ? -98 : E > 100 ? 100 : E;
        e[i] = E;
        for (int j = 0; j < 4; j++) {
            const __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v[j], pow2(13 - E))), c128);
            l[j] = _mm256_and_si256(n, c255);                                               /* low digit + 128 */
            h[j] = _mm256_add_epi32(_mm256_srai_epi32(_mm256_sub_epi32(n, l[j]), 8), c128);     /* high digit + 128 */
        }
        _mm256_storeu_si256((__m256i *)lo, _mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(_mm256_packus_epi32(l[0], l[1]), _mm256_packus_epi32(l[2], l[3])), order));
        _mm256_storeu_si256((__m256i *)hi, _mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(_mm256_packus_epi32(h[0], h[1]), _mm256_packus_epi32(h[2], h[3])), order));
    }
    _mm_setcsr(saved);
    return bad;
}

/* Pack one weight matrix once: q[n][kb*32], d[n][kb] -> groups of 16 columns.
 * w[group][block][8 steps of 4 values][16 columns][4], sum128 = 128 * (column sum of the block), scale = d. */
API void geul_pack(const int8_t *q, const float *d, int n, int kb, int8_t *w, int32_t *sum128, float *scale)
{
    for (int g = 0; g < (n + 15) / 16; g++)
        for (int b = 0; b < kb; b++, w += 512, sum128 += 16, scale += 16)
            for (int c = 0; c < 16; c++) {
                const int col = g * 16 + c;
                int32_t sum = 0;
                for (int k = 0; k < 32; k++) {
                    const int8_t v = col < n ? q[((int64_t)col * kb + b) * 32 + k] : 0;
                    w[(k / 4 * 16 + c) * 4 + k % 4] = v;
                    sum += v;
                }
                sum128[c] = sum * 128;
                scale[c] = col < n ? d[(int64_t)col * kb + b] : 0;
            }
}

/* Two rows, 16 columns, every block. a = low digit of row 0, row 1, high digit of row 0, row 1 (all + 128).
 * dpbusd multiplies unsigned by signed bytes, so the digits carry +128 and 128 * (column sum) is taken off again. */
INLINE void two_rows(const uint8_t *const a[4], const int64_t *e0, const int64_t *e1, const int8_t *w,
                     const int32_t *sum128, const float *scale, const float *bias, float *out0, float *out1, int kb, int two)
{
    const int precision = two ? 13 : 5;
    const __m256i zero = _mm256_setzero_si256();
    __m256 y[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < kb; b++, w += 512, sum128 += 16, scale += 16) {
        __m256i l0 = zero, l1 = zero, l2 = zero, l3 = zero, h0 = zero, h1 = zero, h2 = zero, h3 = zero;
        const __m256i s0 = load(sum128), s1 = load(sum128 + 8);
        const __m256 d0 = _mm256_loadu_ps(scale), d1 = _mm256_loadu_ps(scale + 8);
        const __m256 p0 = pow2(e0[b] - precision), p1 = pow2(e1[b] - precision);
        for (int j = 0; j < 8; j++) {
            const __m256i w0 = load(w + 64 * j), w1 = load(w + 64 * j + 32);
            const int at = 32 * b + 4 * j;
            __m256i v = four_bytes(a[0] + at);
            l0 = _mm256_dpbusd_avx_epi32(l0, v, w0);
            l1 = _mm256_dpbusd_avx_epi32(l1, v, w1);
            v = four_bytes(a[1] + at);
            l2 = _mm256_dpbusd_avx_epi32(l2, v, w0);
            l3 = _mm256_dpbusd_avx_epi32(l3, v, w1);
            if (two) {
                v = four_bytes(a[2] + at);
                h0 = _mm256_dpbusd_avx_epi32(h0, v, w0);
                h1 = _mm256_dpbusd_avx_epi32(h1, v, w1);
                v = four_bytes(a[3] + at);
                h2 = _mm256_dpbusd_avx_epi32(h2, v, w0);
                h3 = _mm256_dpbusd_avx_epi32(h3, v, w1);
            }
        }
        l0 = _mm256_sub_epi32(l0, s0);
        l1 = _mm256_sub_epi32(l1, s1);
        l2 = _mm256_sub_epi32(l2, s0);
        l3 = _mm256_sub_epi32(l3, s1);
        if (two) {                                            /* T = low + 256 * high, |T| < 2^28 */
            l0 = _mm256_add_epi32(l0, _mm256_slli_epi32(_mm256_sub_epi32(h0, s0), 8));
            l1 = _mm256_add_epi32(l1, _mm256_slli_epi32(_mm256_sub_epi32(h1, s1), 8));
            l2 = _mm256_add_epi32(l2, _mm256_slli_epi32(_mm256_sub_epi32(h2, s0), 8));
            l3 = _mm256_add_epi32(l3, _mm256_slli_epi32(_mm256_sub_epi32(h3, s1), 8));
        }
        y[0] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(l0), p0), d0, y[0]);
        y[1] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(l1), p0), d1, y[1]);
        y[2] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(l2), p1), d0, y[2]);
        y[3] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(l3), p1), d1, y[3]);
    }
    _mm256_storeu_ps(out0, _mm256_add_ps(y[0], _mm256_loadu_ps(bias)));
    _mm256_storeu_ps(out0 + 8, _mm256_add_ps(y[1], _mm256_loadu_ps(bias + 8)));
    _mm256_storeu_ps(out1, _mm256_add_ps(y[2], _mm256_loadu_ps(bias)));
    _mm256_storeu_ps(out1 + 8, _mm256_add_ps(y[3], _mm256_loadu_ps(bias + 8)));
}

/* Column groups [g0, g1) of the whole layer, bias included. lo, hi = digits + 128 as [m][kb][32]; hi is unused with one
 * digit. Rows are taken 64 at a time so that the activation stays in the L2 cache. Different groups touch different
 * columns of out, so callers may run them on different threads. */
API void geul_layer(const uint8_t *lo, const uint8_t *hi, const int64_t *e, const int8_t *w, const int32_t *sum128,
                    const float *scale, const float *bias, float *out, int m, int n, int kb, int g0, int g1, int digits, int ftz)
{
    const unsigned saved = set_rounding(ftz);
    const int64_t row = (int64_t)kb * 32;
    for (int top = 0; top < m; top += 64)
        for (int g = g0; g < g1; g++) {
            const int64_t at = (int64_t)g * kb;
            const int width = n - g * 16 < 16 ? n - g * 16 : 16;
            float shift[16] = {0}, t0[16], t1[16];
            memcpy(shift, bias + g * 16, (size_t)width * 4);
            for (int r = top; r < m && r < top + 64; r += 2) {
                const int s = r + 1 < m ? r + 1 : r;          /* an odd last row is computed twice and stored once */
                const uint8_t *const a[4] = {lo + r * row, lo + s * row, digits == 2 ? hi + r * row : lo, digits == 2 ? hi + s * row : lo};
                if (digits == 2)
                    two_rows(a, e + (int64_t)r * kb, e + (int64_t)s * kb, w + at * 512, sum128 + at * 16, scale + at * 16, shift, t0, t1, kb, 1);
                else
                    two_rows(a, e + (int64_t)r * kb, e + (int64_t)s * kb, w + at * 512, sum128 + at * 16, scale + at * 16, shift, t0, t1, kb, 0);
                memcpy(out + (int64_t)r * n + g * 16, t0, (size_t)width * 4);
                memcpy(out + (int64_t)s * n + g * 16, t1, (size_t)width * 4);
            }
        }
    _mm_setcsr(saved);
}

/* Same result as geul_finish in post.c for partial sums that are already in memory: s[m][kb][stride], e[m][kb],
 * scale[kb][scale_stride] (transposed once by the caller), out[m][out_stride]. */
API void geul_finish_vec(const int32_t *s, const int64_t *e, const float *scale, float *out, int m, int n, int kb,
                         int64_t stride, int64_t scale_stride, int64_t out_stride, int precision, int ftz)
{
    static const int32_t mask_bits[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    const unsigned saved = set_rounding(ftz);
    const int full = n / 8 * 8, tail = n - full;
    const __m256i mask = load(mask_bits + 8 - tail);
    for (int r = 0; r < m; r++, e += kb, out += out_stride) {
        memset(out, 0, (size_t)n * 4);
        for (int b = 0; b < kb; b++, s += stride) {
            const float *d = scale + b * scale_stride;
            const __m256 p = pow2(e[b] - precision);
            int c = 0;
            for (; c < full; c += 8)
                _mm256_storeu_ps(out + c, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(load(s + c)), p),
                                                          _mm256_loadu_ps(d + c), _mm256_loadu_ps(out + c)));
            if (tail)
                _mm256_maskstore_ps(out + c, mask, _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_maskload_epi32(s + c, mask)), p),
                    _mm256_maskload_ps(d + c, mask), _mm256_maskload_ps(out + c, mask)));
        }
    }
    _mm_setcsr(saved);
}
