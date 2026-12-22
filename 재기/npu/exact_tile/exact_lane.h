// RN24( RN24(T) * md * 2^p + y ) for one lane with 32- and 64-bit integers only. y and the result are fp32 bits.
// |T| <= 2^26 and |md| < 2^11, so the product stays below 2^37. Results below 2^-126 become zero (the contract's rule R).
#pragma once
#include <stdint.h>

// x / 2^shift with everything that falls off kept as one sticky bit
static inline uint64_t sticky_shift(uint64_t x, int shift)
{
    return shift > 60 ? x != 0 : (x >> shift) | ((x & (((uint64_t)1 << shift) - 1)) != 0);
}

// x / 2^shift to the nearest integer, ties to even; shift >= 1
static inline uint64_t nearest_shift(uint64_t x, int shift)
{
    const uint64_t half = (uint64_t)1 << (shift - 1), rest = x & (2 * half - 1), q = x >> shift;
    return q + (rest > half || (rest == half && (q & 1)));
}

static uint32_t exact_lane(int32_t T, int32_t md, int p, uint32_t y)
{
    uint32_t t = T < 0 ? -(uint32_t)T : T;
    const uint32_t m = md < 0 ? -md : md, product_sign = (uint32_t)(T ^ md) >> 31;
    if (t > 1u << 24) { const int s = 8 - __builtin_clz(t); t = (uint32_t)nearest_shift(t, s) << s; }
    uint64_t a = ((uint64_t)((t >> 11) * m) << 11) + (t & 2047) * m;
    uint64_t b = (y & 0x7f800000) ? (y & 0x7fffff) | 0x800000 : 0;
    if (!a) return b ? y : 0;

    int e = p;                                                              // common exponent of a and b
    if (b) {
        const int ey = (int)((y >> 23) & 255) - 150, d = ey - p;
        if (d > 30) { b <<= 30; a = sticky_shift(a, d - 30); e = ey - 30; }
        else if (d >= 0) b <<= d;
        else if (d >= -26) { a <<= -d; e = ey; }                            // a < 2^37: 26 places fit and leave guard bits even for a = 1
        else { a <<= 26; b = sticky_shift(b, -d - 26); e = p - 26; }
    }
    const int64_t v = (product_sign ? -(int64_t)a : (int64_t)a) + (y >> 31 ? -(int64_t)b : (int64_t)b);
    if (!v) return 0;
    const uint32_t sign = v < 0 ? 0x80000000u : 0;
    const uint64_t u = v < 0 ? -(uint64_t)v : v;
    const uint32_t top = (uint32_t)(u >> 32);
    int s = (top ? 64 - __builtin_clz(top) : 32 - __builtin_clz((uint32_t)u)) - 24;
    uint32_t r = s <= 0 ? (uint32_t)u << -s : (uint32_t)nearest_shift(u, s);
    if (r >> 24) { r >>= 1; s++; }
    const int biased = e + s + 150;
    return biased <= 0 ? sign : sign | (uint32_t)biased << 23 | (r & 0x7fffff);
}
