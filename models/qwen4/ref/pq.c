// Product quantisation of the n-gram table: every 4 consecutive values -> the nearest of 256 codebook entries.   gcc -O3 -march=native -fopenmp -ffast-math -shared -fPIC
#include <stdint.h>
#include <string.h>

static inline int nearest(const float *restrict x, const float *restrict c /* [4][256] */, float *restrict best) {
    float d[256] __attribute__((aligned(64)));
    for (int k = 0; k < 256; k++) { float a = x[0] - c[k], b = x[1] - c[256 + k], e = x[2] - c[512 + k], f = x[3] - c[768 + k]; d[k] = a * a + b * b + e * e + f * f; }
    float m = d[0]; for (int k = 1; k < 256; k++) m = d[k] < m ? d[k] : m;
    int i = 0; while (d[i] != m) i++;
    *best = m; return i;
}
static inline void widen(const uint16_t *a, float *f) { uint32_t u; for (int i = 0; i < 4; i++) { u = (uint32_t)a[i] << 16; memcpy(f + i, &u, 4); } }

// n vectors of 4 BF16 values -> indices; returns the squared error and the signal's energy
void assign(const uint16_t *x, long n, const float *c, uint8_t *out, double *err, double *sig) {
    double E = 0, S = 0;
#pragma omp parallel for schedule(static) reduction(+ : E, S)
    for (long i = 0; i < n; i++) { float v[4], b; widen(x + 4 * i, v); out[i] = nearest(v, c, &b); E += b; S += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]; }
    *err = E; *sig = S;
}
// one round of k-means on n vectors of 4 f32: sums [4][256] and counts of the nearest entries; returns the squared error
double lloyd(const float *x, long n, const float *c, double *sum, double *cnt) {
    double E = 0;
    memset(sum, 0, 1024 * sizeof(double)); memset(cnt, 0, 256 * sizeof(double));
#pragma omp parallel for schedule(static) reduction(+ : E, sum[:1024], cnt[:256])
    for (long i = 0; i < n; i++) { float b; int k = nearest(x + 4 * i, c, &b); E += b; cnt[k] += 1; for (int j = 0; j < 4; j++) sum[256 * j + k] += x[4 * i + j]; }
    return E;
}
