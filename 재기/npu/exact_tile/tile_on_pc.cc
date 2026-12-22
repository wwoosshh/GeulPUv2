// Library for check_tile.py: runs exact_tile.cc on a PC and compares every step with the contract, computed by the CPU's fused multiply-add.
#define ON_PC 1
#include "exact_tile.cc"
#include <immintrin.h>
#include <math.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

struct Rounding {                                                           // nearest, FTZ and DAZ as in rule R
    unsigned saved = _mm_getcsr();
    Rounding() { _mm_setcsr((saved & ~0xe040u) | 0x8040u); }
    ~Rounding() { _mm_setcsr(saved); }
};
static float power(int e) { return from_bits((uint32_t)(e + 127) << 23); }
static float fused(float a, float b, float c) { return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))); }

// act [rows][blocks * 32], E [rows][blocks]; weights [outputs][blocks * 32], md and ed [outputs][blocks]. Rows and columns past the end are zero.
static void pack_inputs(Inputs *in, const int16_t *act, const int64_t *E, int rows, int blocks, int r0, int b)
{
    memset(in, 0, sizeof *in);
    for (int r = 0; r < ROWS; r++) {
        const bool used = r0 + r < rows;
        const int64_t at = (int64_t)(r0 + r) * blocks + b;
        ((int16_t *)in->e)[r] = (int16_t)(((used ? (int)E[at] : 0) + 127) << 7);
        if (used) for (int j = 0; j < 32; j++) in->a[r / 8 * 8 + j / 4].v[r % 8 * 4 + j % 4] = act[at * 32 + j];
    }
}
static void pack_weights(Weights *w, const int8_t *weights, const int16_t *md, const int32_t *ed, int outputs, int blocks, int c0, int b)
{
    memset(w, 0, sizeof *w);
    for (int c = 0; c < COLS; c++) {
        const bool used = c0 + c < outputs;
        const int64_t at = (int64_t)(c0 + c) * blocks + b;
        ((int16_t *)w->md)[c] = used ? md[at] : 0;
        ((int16_t *)w->ed)[c] = (int16_t)(((used ? ed[at] : -16) + 127) << 7);
        if (used) for (int j = 0; j < 32; j++) w->w[c / 8 * 8 + j / 4].v[j % 4 * 8 + c % 8] = weights[at * 32 + j];
    }
}

// One tile through all its blocks. stats: 0 steps, 1 steps that differ from the contract, 2 lanes redone, 3 groups with a redone lane, 4 blocks with one, 5 blocks
API void run_tile(const int16_t *act, const int8_t *weights, const int16_t *md, const int32_t *ed, const int64_t *E, float *out,
                  int rows, int outputs, int blocks, int r0, int c0, int ieee, int64_t *stats)
{
    Rounding rule;
    ieee_adder = ieee;
    static thread_local F state[2][2 * GROUPS];
    static thread_local Work work;
    static thread_local Weights w;
    static thread_local Inputs in;
    memset(state, 0, sizeof state);
    memset(&work, 0x55, sizeof work);
    prepare(&work);
    for (int b = 0; b < blocks; b++) {
        pack_inputs(&in, act, E, rows, blocks, r0, b);
        pack_weights(&w, weights, md, ed, outputs, blocks, c0, b);
        const F *from = state[b & 1];
        F *to = state[~b & 1];
        stats[4] += block(&w, &in, &work, from, to);
        stats[5]++;
        for (int g = 0; g < GROUPS; g++) {
            bool redone = false;
            for (int j = 0; j < 64; j++) {
                const int r = r0 + work.at[2 * g] + j / 8, c = c0 + work.at[2 * g + 1] + j % 8;
                if (r >= rows || c >= outputs) continue;
                const int64_t ra = (int64_t)r * blocks + b, ca = (int64_t)c * blocks + b;
                int32_t T = 0;
                for (int i = 0; i < 32; i++) T += act[ra * 32 + i] * weights[ca * 32 + i];
                const float want = fused((float)T * power((int)E[ra] - 13), (float)md[ca] * power(ed[ca]), from[2 * g].v[j]), y = to[2 * g].v[j];
                stats[0]++;
                stats[1] += bits(y) != bits(want) && !(y == 0 && want == 0);
                if (work.flag[g].v[j]) { stats[2]++; redone = true; }
                if (b == blocks - 1) out[(int64_t)r * outputs + c] = y;
            }
            stats[3] += redone;
        }
    }
}

API void add_many(const float *a, const float *b, float *out, int n, int ieee)
{
    for (int k = 0; k < n; k++) out[k] = ieee ? a[k] + b[k] : npu_add(a[k], b[k]);
}

// exact_lane.h against the CPU's fused multiply-add on n made-up lanes; returns how many differ
API int64_t lane_cases(uint64_t seed, int64_t n)
{
    Rounding rule;
    uint64_t s = 88172645463325252ull + 977 * seed;
    auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); };
    int64_t different = 0;
    for (int64_t k = 0; k < n; k++) {
        int32_t T = (int32_t)(next() % (1u << (1 + next() % 26)));
        if (!(next() % 50)) T = 1 << next() % 27;
        if (next() & 1) T = -T;
        int32_t md = next() % 8 ? 1 + next() % 2047 : 1 << next() % 11;
        if (next() & 1) md = -md;
        const int p = (int)(next() % 60) - 50, kind = next() % 5;
        const float u = ldexpf((float)T, p);
        uint32_t y = 0;
        if (kind == 0) y = next();                                          // any bits
        if (kind == 1) y = (next() & 0x807fffff) | (uint32_t)(p + 127 + (int)(next() % 70) - 25) << 23;    // near the product
        if (kind == 2) y = bits(-u * md) + (int)(next() % 9) - 4;           // cancels almost everything
        if (kind == 3) y = bits(ldexpf((float)((int)(next() % 4097) - 2048), p + (int)(next() % 40) - 8));  // few bits, ties
        if (((y >> 23) & 255) > 230 || !((y >> 23) & 255)) y = 0;
        const uint32_t want = bits(fused(u, (float)md, from_bits(y))), got = exact_lane(T, md, p, y);
        different += got != want && ((got | want) << 1);
    }
    return different;
}
