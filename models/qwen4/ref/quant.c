// Integer codes with one scale per block: w = s * c, c in -2^(b-1) .. 2^(b-1) - 1. The block's scale minimises the squared error: start values from the
// largest magnitude (both signs, so that the extreme value may use the code -2^(b-1)), then one least-squares step for the chosen codes.
// gcc -O3 -march=native -fopenmp -ffast-math -shared -fPIC
#include <math.h>
#include <string.h>

static float one(const float *w, int B, int lo, int hi, float *c) {
    float m = 0, v = 0;
    for (int i = 0; i < B; i++) { float x = fabsf(w[i]); if (x > m) { m = x; v = w[i]; } }
    if (m == 0) { memset(c, 0, B * sizeof(float)); return 0; }
    float best = INFINITY, bs = 0;
    for (int k = 0; k < 24; k++) {
        float s = (k < 12 ? v / lo * (.60f + .04f * k) : v / hi * (.60f + .04f * (k - 12)));
        float is = 1 / s, e = 0, wc = 0, cc = 0;
        for (int i = 0; i < B; i++) {
            float q = rintf(w[i] * is); q = q < lo ? lo : q > hi ? hi : q;
            wc += w[i] * q; cc += q * q;
        }
        if (cc == 0) continue;
        s = wc / cc;                                            // best scale for these codes
        for (int i = 0; i < B; i++) {
            float q = rintf(w[i] * is); q = q < lo ? lo : q > hi ? hi : q;
            float d = w[i] - s * q; e += d * d;
        }
        if (e < best) { best = e; bs = s; }
    }
    float is = 1 / bs;
    for (int i = 0; i < B; i++) { float q = rintf(w[i] * is); c[i] = q < lo ? lo : q > hi ? hi : q; }
    return bs;
}

// n blocks of B values, rounded in place; codes and scales are not returned (the study needs values only)
void sym(float *w, long n, int B, int bits) {
    int hi = (1 << (bits - 1)) - 1, lo = -hi - 1;
#pragma omp parallel for schedule(static)
    for (long j = 0; j < n; j++) {
        float c[4096], *x = w + j * B, s = one(x, B, lo, hi, c);
        for (int i = 0; i < B; i++) x[i] = s * c[i];
    }
}

// the same for a matrix w [O outputs][I inputs], one scale per tile of `out` outputs x `inp` inputs, in place; rows of tiles in parallel
void sym_tiles(float *w, int O, int I, int out, int inp, int bits) {
    int hi = (1 << (bits - 1)) - 1, lo = -hi - 1, B = out * inp;
#pragma omp parallel for schedule(static)
    for (int g = 0; g < O / out; g++) {
        float x[4096], c[4096];
        for (int t = 0; t < I / inp; t++) {
            float *p = w + (long)g * out * I + t * inp;
            for (int r = 0; r < out; r++) memcpy(x + r * inp, p + (long)r * I, inp * sizeof(float));
            float s = one(x, B, lo, hi, c);
            for (int r = 0; r < out; r++) for (int i = 0; i < inp; i++) p[(long)r * I + i] = s * c[r * inp + i];
        }
    }
}
