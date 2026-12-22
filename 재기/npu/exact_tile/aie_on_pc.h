// The vector types and operations exact_tile.cc uses, written out lane by lane, so the same source runs on a PC without an NPU.
// The fp32 adder follows the 256 outputs recorded on the laptop (next_stage/results/device-vector-probe.npz, reproduced 256/256 by
// check_tile.py --part adder). Integer operations follow AMD's intrinsic definitions (llvm-aie 4f5df13d). Not a cycle model.
#pragma once
#include <stdint.h>
#include <string.h>
#define OP static inline
#define LANES(n) for (int k = 0; k < n; k++)

struct v8int16 { int16_t v[8]; };
struct v32int16 { int16_t v[32]; };
struct v64int16 { int16_t v[64]; };
struct v32int8 { int8_t v[32]; };
struct v64int8 { int8_t v[64]; };
struct v64bfloat16 { uint16_t v[64]; };
struct v32bfloat16 { uint16_t v[32]; v32bfloat16() = default; explicit v32bfloat16(const v32int16 &x) { memcpy(v, &x, 64); } };
struct v32acc32 { int32_t v[32]; };
struct v64accfloat;
struct v64acc32 { int32_t v[64]; explicit operator v64accfloat() const; };
struct v64accfloat { float v[64]; explicit operator v64acc32() const { v64acc32 r; memcpy(&r, this, 256); return r; } };
inline v64acc32::operator v64accfloat() const { v64accfloat r; memcpy(&r, this, 256); return r; }

enum { rnd_floor = 0, rnd_sym_floor = 2, rnd_conv_even = 12 };
enum { T256_2x2_lo = 10, T128_2x4_lo = 12, T64_2x8_lo = 14, T64_2x8_hi = 15, T32_2x16_lo = 16, T16_2x32_lo = 18 };
static thread_local int rounding_mode, saturation_mode, ieee_adder;         // ieee_adder: the PC's own addition instead of the NPU's
OP void set_rnd(int mode) { rounding_mode = mode; }
OP void set_satmode(int mode) { saturation_mode = mode; }

OP uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
OP float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// both operands to the last place of the larger one (nearest, ties to even), then the sum, rounded again if it carries
OP float npu_add(float a, float b)
{
    uint32_t x = bits(a), y = bits(b);
    int ex = (x >> 23) & 255, ey = (y >> 23) & 255;
    if (ex < ey) { uint32_t t = x; x = y; y = t; int e = ex; ex = ey; ey = e; }
    if (!ex) return 0.0f;                                                   // subnormal operands count as zero
    int32_t mx = (x & 0x7fffff) | 0x800000, my = ey ? (int32_t)((y & 0x7fffff) | 0x800000) : 0;
    const int d = ex - ey;
    if (d > 25) my = 0;
    else if (d > 0) { const int32_t q = my >> d, r = my & ((1 << d) - 1), half = 1 << (d - 1); my = q + (r > half || (r == half && (q & 1))); }
    const int32_t s = (x >> 31 ? -mx : mx) + (y >> 31 ? -my : my);
    if (!s) return 0.0f;
    const uint32_t sign = s < 0 ? 0x80000000u : 0;
    int32_t m = s < 0 ? -s : s;
    if (m >= 1 << 24) { int32_t q = m >> 1; if ((m & 1) && (q & 1)) q++; m = q; ex++; if (m == 1 << 24) { m >>= 1; ex++; } }
    else while (m < 1 << 23) { m <<= 1; ex--; }
    return from_bits(ex <= 0 ? sign : sign | ((uint32_t)ex << 23) | (m & 0x7fffff));
}
OP float plus(float a, float b) { return ieee_adder ? a + b : npu_add(a, b); }
OP float bf(uint16_t h) { return from_bits((uint32_t)h << 16); }

OP v64accfloat add(v64accfloat a, v64accfloat b) { LANES(64) a.v[k] = plus(a.v[k], b.v[k]); return a; }
OP v64accfloat sub(v64accfloat a, v64accfloat b) { LANES(64) a.v[k] = plus(a.v[k], -b.v[k]); return a; }
OP v64accfloat mul_elem_64(v64bfloat16 a, v64bfloat16 b) { v64accfloat r; LANES(64) r.v[k] = bf(a.v[k]) * bf(b.v[k]); return r; }
OP v64accfloat mac_elem_64(v64bfloat16 a, v64bfloat16 b, v64accfloat s) { LANES(64) s.v[k] = plus(s.v[k], bf(a.v[k]) * bf(b.v[k])); return s; }
OP v64accfloat msc_elem_64(v64bfloat16 a, v64bfloat16 b, v64accfloat s) { LANES(64) s.v[k] = plus(s.v[k], -(bf(a.v[k]) * bf(b.v[k]))); return s; }

OP int32_t wrap(int64_t x) { return (int32_t)(uint32_t)(uint64_t)x; }
OP v64acc32 add(v64acc32 a, v64acc32 b) { LANES(64) a.v[k] = wrap((int64_t)a.v[k] + b.v[k]); return a; }
OP v64acc32 sub(v64acc32 a, v64acc32 b) { LANES(64) a.v[k] = wrap((int64_t)a.v[k] - b.v[k]); return a; }
OP v64acc32 mul_elem_64(v64int16 a, v64int16 b) { v64acc32 r; LANES(64) r.v[k] = a.v[k] * b.v[k]; return r; }
OP v64acc32 mac_elem_64(v64int16 a, v64int16 b, v64acc32 s) { LANES(64) s.v[k] = wrap((int64_t)s.v[k] + a.v[k] * b.v[k]); return s; }
OP v64acc32 msc_elem_64(v64int16 a, v64int16 b, v64acc32 s) { LANES(64) s.v[k] = wrap((int64_t)s.v[k] - a.v[k] * b.v[k]); return s; }
OP v64acc32 mac_8x4_4x8(v32int16 a, v64int8 b, v64acc32 s)                  // 8x4 matrix times 4x8 matrix, both row by row
{
    for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) for (int j = 0; j < 4; j++) s.v[8 * r + c] = wrap((int64_t)s.v[8 * r + c] + a.v[4 * r + j] * b.v[8 * j + c]);
    return s;
}
OP v64acc32 mul_8x4_4x8(v32int16 a, v64int8 b) { v64acc32 z; memset(&z, 0, 256); return mac_8x4_4x8(a, b, z); }

OP int32_t shifted(int32_t x, int shift, int low, int high)                 // shift, round, saturate
{
    int64_t q = (int64_t)x >> shift;
    const int64_t rest = (int64_t)x - (q << shift), half = shift ? (int64_t)1 << (shift - 1) : 0;
    if (rounding_mode == rnd_sym_floor) q += x < 0 && rest;
    else if (rounding_mode == rnd_conv_even) q += shift && (rest > half || (rest == half && (q & 1)));
    else if (rounding_mode != rnd_floor) __builtin_trap();
    if (saturation_mode) q = q < low ? low : q > high ? high : q;
    return (int32_t)q;
}
OP v32int16 to_v32int16(v32acc32 a, int shift) { v32int16 r; LANES(32) r.v[k] = (int16_t)shifted(a.v[k], shift, -32768, 32767); return r; }
OP v64int8 to_v64int8(v64acc32 a, int shift) { v64int8 r; LANES(64) r.v[k] = (int8_t)shifted(a.v[k], shift, -128, 127); return r; }

OP v32acc32 extract_v32acc32(v64acc32 a, int half) { v32acc32 r; memcpy(&r, a.v + 32 * half, 128); return r; }
OP v64int16 concat(v32int16 a, v32int16 b) { v64int16 r; memcpy(r.v, &a, 64); memcpy(r.v + 32, &b, 64); return r; }
OP v64bfloat16 concat(v32bfloat16 a, v32bfloat16 b) { v64bfloat16 r; memcpy(r.v, &a, 64); memcpy(r.v + 32, &b, 64); return r; }
// the lanes these two leave undefined on the NPU get a fixed pattern here, so that using them would show up as wrong results
OP v64int8 set_v64int8(int half, v32int8 x) { v64int8 r; memset(&r, 0x55, 64); LANES(32) r.v[32 * half + k] = x.v[k]; return r; }
OP v32int16 set_v32int16(int quarter, v8int16 x) { v32int16 r; memset(&r, 0x55, 64); LANES(8) r.v[8 * quarter + k] = x.v[k]; return r; }
OP v32int16 broadcast_s16(short x) { v32int16 r; LANES(32) r.v[k] = x; return r; }
OP v64int8 broadcast_zero_to_v64int8() { v64int8 r; memset(&r, 0, 64); return r; }
OP v32int16 add(v32int16 a, v32int16 b) { LANES(32) a.v[k] = (int16_t)(a.v[k] + b.v[k]); return a; }
OP v64int8 bor(v64int8 a, v64int8 b) { LANES(64) a.v[k] |= b.v[k]; return a; }
OP unsigned long long eq(v64int8 a, v64int8 b) { unsigned long long r = 0; LANES(64) r |= (unsigned long long)(a.v[k] == b.v[k]) << k; return r; }
OP v32int16 shuffle(v32int16 a, v32int16 b, int mode)                       // interleaves two registers in units of 16 to 256 bits
{
    const int unit = mode == T16_2x32_lo ? 1 : mode == T32_2x16_lo ? 2 : mode == T64_2x8_lo || mode == T64_2x8_hi ? 4 : mode == T128_2x4_lo ? 8 : 16;
    const int from = mode & 1 ? 16 : 0;
    v32int16 r;
    LANES(32) { const int u = k / unit, w = from + u / 2 * unit + k % unit; r.v[k] = u & 1 ? b.v[w] : a.v[w]; }
    return r;
}
template <typename T> OP T *add_2d_ptr(T *p, int wrap_step, int last, int &count, int step)
{
    if (count < last) { count++; return p + step; }
    count = 0;
    return p + wrap_step;
}
