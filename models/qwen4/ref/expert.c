// One expert on n tokens, weights read as BF16 where they are (a memory map): y = down (silu(gate x) * (up x)), f32 arithmetic.
// gu [2 C][D]: gate rows, then up rows; dn [D][C]; x [n][D] -> y [n][D].   gcc -O3 -march=native -fopenmp -ffast-math -shared -fPIC
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline void widen(const uint16_t *restrict a, float *restrict f, int n) {
    uint32_t *u = (uint32_t *)f;
    for (int i = 0; i < n; i++) u[i] = (uint32_t)a[i] << 16;
}
static inline float dot(const float *restrict a, const float *restrict b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }

void expert(const uint16_t *gu, const uint16_t *dn, int C, int D, int n, const float *x, float *y) {
    float *h = malloc(sizeof(float) * (long)n * 2 * C), *a = malloc(sizeof(float) * (long)n * C);
#pragma omp parallel
    {
        float w[D > C ? D : C] __attribute__((aligned(64)));
#pragma omp for schedule(static)
        for (int r = 0; r < 2 * C; r++) { widen(gu + (long)r * D, w, D); for (int t = 0; t < n; t++) h[(long)t * 2 * C + r] = dot(w, x + (long)t * D, D); }
#pragma omp for schedule(static)
        for (int t = 0; t < n; t++) for (int c = 0; c < C; c++) { float g = h[(long)t * 2 * C + c]; a[(long)t * C + c] = g / (1 + expf(-g)) * h[(long)t * 2 * C + C + c]; }
#pragma omp for schedule(static)
        for (int r = 0; r < D; r++) { widen(dn + (long)r * C, w, C); for (int t = 0; t < n; t++) y[(long)t * D + r] = dot(w, a + (long)t * C, C); }
    }
    free(h); free(a);
}
