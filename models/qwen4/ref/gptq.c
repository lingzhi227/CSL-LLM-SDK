// Error-compensated rounding (GPTQ): the weights are rounded input by input, and what a rounding changes in the output is taken back by the weights of the inputs that follow.
// W [R outputs][N inputs]; U [N][N]: upper Cholesky factor of the inverse of the inputs' second moments (row j: what an error of input j does to the inputs behind it).
// One scale per tile of `ro` outputs x `ci` inputs, chosen when the tile's turn comes, on the weights as corrected so far; d [N] = weight of an input in that choice (its mean square).
// Codes -2^(b-1) .. 2^(b-1) - 1. scale [R / ro][N / ci].   gcc -O3 -march=native -fopenmp -ffast-math -shared -fPIC
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float tile_scale(const float *w, long stride, int ro, int ci, const float *d, int lo, int hi) {
    float m = 0, v = 0;
    for (int r = 0; r < ro; r++) for (int i = 0; i < ci; i++) { float x = w[r * stride + i]; if (fabsf(x) > m) { m = fabsf(x); v = x; } }
    if (m == 0) return 0;
    float best = INFINITY, bs = 0;
    for (int k = 0; k < 20; k++) {
        float s = k < 10 ? v / lo * (.58f + .05f * k) : v / hi * (.58f + .05f * (k - 10)), is = 1 / s, wc = 0, cc = 0, e = 0;
        for (int r = 0; r < ro; r++) for (int i = 0; i < ci; i++) { float x = w[r * stride + i], q = rintf(x * is); q = q < lo ? lo : q > hi ? hi : q; wc += d[i] * x * q; cc += d[i] * q * q; }
        if (cc == 0) continue;
        s = wc / cc;
        for (int r = 0; r < ro; r++) for (int i = 0; i < ci; i++) { float x = w[r * stride + i], q = rintf(x * is); q = q < lo ? lo : q > hi ? hi : q; float y = x - s * q; e += d[i] * y * y; }
        if (e < best) { best = e; bs = s; }
    }
    return bs;
}

// M matrices of the same shape; U, d: one for all (one_h = 1) or one each. Returns codes (i8) and scales; W is left with the rounded weights.
void gptq(int M, float *W, int R, int N, const float *U, const float *d, int one_h, int bits, int ro, int ci, signed char *codes, float *scales) {
    const int hi = (1 << (bits - 1)) - 1, lo = -hi - 1;
#pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m < M; m++) {
        float *w = W + (long)m * R * N;
        const float *u = one_h ? U : U + (long)m * N * N, *dd = one_h ? d : d + (long)m * N;
        signed char *co = codes + (long)m * R * N;
        float *sc = scales + (long)m * (R / ro) * (N / ci);
        float *E = malloc(sizeof(float) * ci * 8);
        float *out = malloc(sizeof(float) * ci);
        for (int t = 0; t < N / ci; t++) {
            int a = t * ci, b = a + ci;
            for (int g = 0; g < R / ro; g++) sc[g * (N / ci) + t] = tile_scale(w + (long)g * ro * N + a, N, ro, ci, dd + a, lo, hi);
            for (int r = 0; r < R; r++) {
                float s = sc[(r / ro) * (N / ci) + t], is = s ? 1 / s : 0, *x = w + (long)r * N;
                for (int j = a; j < b; j++) {
                    float q = rintf(x[j] * is); q = q < lo ? lo : q > hi ? hi : q;
                    float e = (x[j] - s * q) / u[(long)j * N + j];
                    co[(long)r * N + j] = (signed char)q;
                    out[j - a] = s * q; E[j - a] = e;
                    for (int i = j + 1; i < b; i++) x[i] -= e * u[(long)j * N + i];
                }
                for (int j = a; j + 3 < b; j += 4) {                         // the inputs behind the tile, four errors at a time
                    const float e0 = E[j - a], e1 = E[j - a + 1], e2 = E[j - a + 2], e3 = E[j - a + 3];
                    const float *u0 = u + (long)j * N, *u1 = u0 + N, *u2 = u1 + N, *u3 = u2 + N;
                    for (int i = b; i < N; i++) x[i] -= e0 * u0[i] + e1 * u1[i] + e2 * u2[i] + e3 * u3[i];
                }
                memcpy(x + a, out, sizeof(float) * ci);
            }
        }
        free(E); free(out);
    }
}
