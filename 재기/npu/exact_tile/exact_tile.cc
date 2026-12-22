// One 32-deep block of the contract's linear layer, from integers to the rounded running sums, on one AIE2P core (XDNA2).
//
//   contract   y = RN24( RN24(T) * d * 2^(E-13) + y ),  T = sum of 32 products activation x weight
//   here       d = md * 2^ed with an 11-bit integer md, p = E + ed - 13, so one step is  y + T * md * 2^p  rounded once
//
// The NPU's fp32 adder is not IEEE 754: when bits fall off, both operands are first rounded to the last place of the larger
// one. An addition that loses no bits is the same under both rules. The additions below either lose none, or cut a number in
// two on purpose and get the other part back exactly with the next subtractions. Only the last one in back() really drops
// bits, and that is the contract's single rounding.
//
//   products   T = T1 * 2^11 + T0                       integers, exact
//   scale      T * md = high * 2^21 + low               integers, exact; |high| < 2^15, |low| < 2^22
//   split      y = (multiple of 2^(p+21)) + rest        high is added to the first part as an integer, inside the bits of
//                                                       the constant 1.5 * 2^(p+44) that holds it
//   join       rest + low * 2^p                         the same way, inside the bits of 1.5 * 2^(p+23)
//   back       both parts together again, one rounding
//
// Lanes this does not cover raise a flag and are redone with integers (exact_lane.h): |T| > 2^24, y too large for the grid,
// or bits of y below 2^p.
//
// 64 lanes at a time: 8 rows x 8 columns, lane = 8 * row + column.
#ifdef ON_PC
#include "aie_on_pc.h"                                                      // the same operations written out lane by lane
#define LOOP
#define LOOP_LATE
#else
#include <stdint.h>
#define LOOP _Pragma("clang loop min_iteration_count(8)")
#define LOOP_LATE LOOP _Pragma("clang loop pipeline(disable)")              // iterations overlapped after register allocation instead
#endif
#include "exact_lane.h"

#ifndef ROWS                                                                // 64 x 24 fills a core's 64 KB, input buffers included
#define ROWS 64
#endif
#ifndef COLS
#define COLS 24
#endif
enum { ROW_GROUPS = ROWS / 8, COL_GROUPS = COLS / 8, GROUPS = ROW_GROUPS * COL_GROUPS };

typedef v64accfloat F;                                                      // 64 x fp32 in one accumulator register
typedef v64acc32 A;                                                         // the same register read as 64 x int32
typedef v64bfloat16 H;
typedef v64int16 S;
typedef v64int8 B;

struct Weights {                                                            // per group of 8 columns
    v32int8 w[8 * COL_GROUPS];                                              // [depth / 4][depth % 4][column]
    v8int16 md[COL_GROUPS];                                                 // the scale's integer, sign included
    v8int16 ed[COL_GROUPS];                                                 // (ed + 127) << 7: the bits of 2^ed as bfloat16
};
struct Inputs {                                                             // per group of 8 rows
    v32int16 a[8 * ROW_GROUPS];                                             // [depth / 4][row][depth % 4], the 14-bit activations
    v8int16 e[ROW_GROUPS];                                                  // (E + 127) << 7
};
struct Work {                                                               // scratch; step and at are filled once by prepare()
    union { S t[2 * GROUPS]; F upper[GROUPS]; };                            // the sums are not needed any more when split() starts
    A low[GROUPS];
    F rest[GROUPS];
    S high[GROUPS];
    B flag[GROUPS];                                                         // nonzero lanes were redone in this block
    S md[COL_GROUPS];
    H col[4 * COL_GROUPS];                                                  // the four constants of a column, without the factor 2^E
    H row[ROW_GROUPS];                                                      // 2^E
    int step[2 * GROUPS], todo[GROUPS];
    int16_t at[2 * GROUPS];                                                 // first row and first column of a group
};
// Running sums: state[2 * group] holds y, state[2 * group + 1] a second number f for the same lanes. y - (first part) can lose the
// last bit of y on the NPU; with f, the larger operand of the addition that produced y, both f - (first part) and y - f are exact.

#define INLINE static inline __attribute__((always_inline))
#define PART extern "C" __attribute__((noinline))
INLINE F real(A a) { return (F)a; }
INLINE A whole(F a) { return (A)a; }
INLINE S narrow(A a, int shift) { return concat(to_v32int16(extract_v32acc32(a, 0), shift), to_v32int16(extract_v32acc32(a, 1), shift)); }
INLINE v32int16 fill(short v) { return broadcast_s16(v); }

// Rounding mode: nearest. step: bytes to the next group's rows and columns. Returns nonzero lanes where |T| > 2^24.
PART B products(const char *__restrict a, const char *__restrict w, S *__restrict t, const int *__restrict step, int groups, S k2048, B any)
{
    LOOP for (int g = 0; g < groups; g++) {
        const v32int16 *__restrict x = (const v32int16 *)a;
        const v32int8 *__restrict y = (const v32int8 *)w;
        a += *step++;
        w += *step++;
        A s = mul_8x4_4x8(x[0], set_v64int8(0, y[0]));
        s = mac_8x4_4x8(x[1], set_v64int8(0, y[1]), s);
        s = mac_8x4_4x8(x[2], set_v64int8(0, y[2]), s);
        s = mac_8x4_4x8(x[3], set_v64int8(0, y[3]), s);
        s = mac_8x4_4x8(x[4], set_v64int8(0, y[4]), s);
        s = mac_8x4_4x8(x[5], set_v64int8(0, y[5]), s);
        s = mac_8x4_4x8(x[6], set_v64int8(0, y[6]), s);
        s = mac_8x4_4x8(x[7], set_v64int8(0, y[7]), s);
        const S t1 = narrow(s, 11);
        *t++ = t1;
        *t++ = narrow(msc_elem_64(t1, k2048, s), 0);
        any = bor(any, to_v64int8(s, 25));
    }
    return any;
}

// Rounding mode: nearest.
PART void scale(const S *__restrict t, const S *__restrict md, A *__restrict low, S *__restrict high, int groups, int last, S k1024, S k2048)
{
    int cm = 0;
    LOOP_LATE for (int g = 0; g < groups; g++) {
        const S m = *md, t1 = *t++, t0 = *t++;
        md = add_2d_ptr(md, -last, last, cm, 1);
        const A r = mul_elem_64(t1, m);
        const S h = narrow(r, 10);
        const S l = narrow(msc_elem_64(h, k1024, r), 0);
        *high++ = h;
        *low++ = mac_elem_64(l, k2048, mul_elem_64(t0, m));
    }
}

// Rounding mode from here on: towards zero, saturation on, so that a shifted difference is zero exactly when the lane is in range.
PART void split(const F *__restrict state, const S *__restrict high, const H *__restrict col, const H *__restrict row,
                F *__restrict upper, F *__restrict rest, B *__restrict flag, int groups, int last, S one)
{
    int cc = 0, cr = 0;
    LOOP_LATE for (int g = 0; g < groups; g++) {
        const F y = *state++, f = *state++;
        const H e = *row, grid = *col;                                      // grid * e = 1.5 * 2^(p+44)
        row = add_2d_ptr(row, 1, last, cr, 0);
        col = add_2d_ptr(col, -4 * last, last, cc, 4);
        const F held = mac_elem_64(grid, e, y);                             // y rounded to a multiple of 2^(p+21), held by the constant
        const F first = msc_elem_64(grid, e, held);
        *flag++ = to_v64int8(sub(whole(held), whole(mul_elem_64(grid, e))), 22);
        *upper++ = real(mac_elem_64(*high++, one, whole(held)));
        *rest++ = add(sub(f, first), sub(y, f));
    }
}

PART void join(F *__restrict rest, const A *__restrict low, const H *__restrict col, const H *__restrict row, B *__restrict flag, int groups, int last)
{
    int cc = 0, cr = 0;
    const F *__restrict in = rest;
    const B *__restrict was = flag;
    LOOP_LATE for (int g = 0; g < groups; g++) {
        const F r = *in++;
        const H e = *row, unit = col[1], unit_half = col[2];                // 1.5 * 2^(p+23), and the same plus 2^(p+20)
        row = add_2d_ptr(row, 1, last, cr, 0);
        col = add_2d_ptr(col, -4 * last, last, cc, 4);
        const F held = mac_elem_64(unit, e, r);
        const A lost = sub(whole(msc_elem_64(unit, e, held)), whole(r));    // compared as bits: a rounded difference could hide a loss
        *rest++ = msc_elem_64(unit_half, e, real(add(whole(held), *low++)));
        *flag++ = bor(*was++, to_v64int8(lost, 0));
    }
}

PART B back(const F *__restrict upper, const F *__restrict rest, const H *__restrict col, const H *__restrict row, F *__restrict state,
            B *__restrict flag, int groups, int last, B any)
{
    int cc = 0, cr = 0;
    const B *__restrict was = flag;
    LOOP_LATE for (int g = 0; g < groups; g++) {
        const F u = *upper++, r = *rest++;
        const H e = *row, grid = col[0], half = col[3];                     // half * e = 2^(p+20), taken off in join() and put back here
        row = add_2d_ptr(row, 1, last, cr, 0);
        col = add_2d_ptr(col, -4 * last, last, cc, 4);
        const F held = add(u, r);
        const F small = sub(r, sub(held, u));
        const A off = sub(whole(held), whole(mul_elem_64(grid, e)));
        const F large = mac_elem_64(half, e, msc_elem_64(grid, e, held));
        *state++ = add(large, small);                                       // the rounding of the contract
        *state++ = large;
        const B x = bor(*was++, to_v64int8(off, 22));
        any = bor(any, x);
        *flag++ = x;
    }
    return any;
}

// Rare: a few lanes in ten thousand. t holds the integer sums again.
PART void repair(const Weights *__restrict wt, const Inputs *__restrict in, Work *__restrict k, const F *__restrict from, F *__restrict to, int large_sum)
{
    if (large_sum)
        for (int g = 0; g < GROUPS; g++) {
            const int16_t *t = (const int16_t *)&k->t[2 * g];
            int8_t *flag = (int8_t *)&k->flag[g];
            for (int j = 0; j < 64; j++) if (t[j] >= 8192 || t[j] <= -8192) flag[j] = 1;
        }
    const B zero = broadcast_zero_to_v64int8();
    int n = 0;
    for (int g = 0; g < GROUPS; g++) { k->todo[n] = g; n += ~eq(k->flag[g], zero) != 0; }
    for (int q = 0; q < n; q++) {
        const int g = k->todo[q];
        const int16_t *t = (const int16_t *)&k->t[2 * g];
        unsigned long long left = ~eq(k->flag[g], zero);
        while (left) {
            const int j = (uint32_t)left ? __builtin_ctz((uint32_t)left) : 32 + __builtin_ctz((uint32_t)(left >> 32));
            left &= left - 1;
            const int r = k->at[2 * g] + (j >> 3), c = k->at[2 * g + 1] + (j & 7);
            const int p = (((const int16_t *)in->e)[r] >> 7) + (((const int16_t *)wt->ed)[c] >> 7) - 2 * 127 - 13;
            const uint32_t y = exact_lane(t[j] * 2048 + t[64 + j], ((const int16_t *)wt->md)[c], p, ((const uint32_t *)&from[2 * g])[j]);
            ((uint32_t *)&to[2 * g])[j] = y;
            ((uint32_t *)&to[2 * g + 1])[j] = y & ~1u;
        }
    }
}

// Copies 8 values per group to 64 lanes: a column's values to every row, a row's value to every column.
INLINE void spread(const Weights *__restrict wt, const Inputs *__restrict in, S *__restrict md, H *__restrict col, H *__restrict row)
{
    const v32int16 grid = fill((31 << 7) + 0x40), unit = fill((10 << 7) + 0x40), unit_half = fill((10 << 7) + 0x50), half = fill(7 << 7);
    for (int g = 0; g < COL_GROUPS; g++) {
        v32int16 m = set_v32int16(0, wt->md[g]), x = set_v32int16(0, wt->ed[g]);
        m = shuffle(m, m, T128_2x4_lo);
        m = shuffle(m, m, T256_2x2_lo);
        x = shuffle(x, x, T128_2x4_lo);
        x = shuffle(x, x, T256_2x2_lo);
        *md++ = concat(m, m);
        const v32bfloat16 c0 = (v32bfloat16)add(x, grid), c1 = (v32bfloat16)add(x, unit), c2 = (v32bfloat16)add(x, unit_half), c3 = (v32bfloat16)add(x, half);
        *col++ = concat(c0, c0);
        *col++ = concat(c1, c1);
        *col++ = concat(c2, c2);
        *col++ = concat(c3, c3);
    }
    for (int g = 0; g < ROW_GROUPS; g++) {
        v32int16 x = set_v32int16(0, in->e[g]);
        x = shuffle(x, x, T16_2x32_lo);
        x = shuffle(x, x, T32_2x16_lo);
        *row++ = concat((v32bfloat16)shuffle(x, x, T64_2x8_lo), (v32bfloat16)shuffle(x, x, T64_2x8_hi));
    }
}

// Once per tile, before its first block. The caller also clears the first state (y = f = 0).
extern "C" void prepare(Work *k)
{
    for (int g = 0; g < GROUPS; g++) {
        const bool end = g % COL_GROUPS == COL_GROUPS - 1;
        k->at[2 * g] = g / COL_GROUPS * 8;
        k->at[2 * g + 1] = g % COL_GROUPS * 8;
        k->step[2 * g] = end ? 512 : 0;
        k->step[2 * g + 1] = end ? -256 * (COL_GROUPS - 1) : 256;
    }
}

// Blocks in ascending order; from and to swap roles from one block to the next. Returns 1 when lanes were redone.
extern "C" int block(const Weights *wt, const Inputs *in, Work *k, const F *from, F *to)
{
    const S one = concat(fill(1), fill(1)), k1024 = concat(fill(1024), fill(1024)), k2048 = concat(fill(2048), fill(2048));
    const B zero = broadcast_zero_to_v64int8();
    spread(wt, in, k->md, k->col, k->row);
    set_satmode(1);
    set_rnd(rnd_conv_even);
    const B large_sum = products((const char *)in->a, (const char *)wt->w, k->t, k->step, GROUPS, k2048, zero);
    scale(k->t, k->md, k->low, k->high, GROUPS, COL_GROUPS - 1, k1024, k2048);
    set_rnd(rnd_sym_floor);
    split(from, k->high, k->col, k->row, k->upper, k->rest, k->flag, GROUPS, COL_GROUPS - 1, one);
    join(k->rest, k->low, k->col, k->row, k->flag, GROUPS, COL_GROUPS - 1);
    const B any = back(k->upper, k->rest, k->col, k->row, to, k->flag, GROUPS, COL_GROUPS - 1, large_sum);
    if (~eq(any, zero) == 0) return 0;
    set_rnd(rnd_conv_even);
    products((const char *)in->a, (const char *)wt->w, k->t, k->step, GROUPS, k2048, zero);
    repair(wt, in, k, from, to, ~eq(large_sum, zero) != 0);
    return 1;
}
