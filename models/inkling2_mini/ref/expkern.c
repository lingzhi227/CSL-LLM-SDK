// Products of one expert's matrix, straight from the checkpoint's codes, with n input vectors at once: out[p][r] = sum over the columns of w[r][c] x[p][c], f32. A row is expanded once and used for all inputs;
// the threads share the rows, so a result does not depend on how many there are. bf16 = 1: the weights are first rounded to BF16, as the Hugging Face loader does.
//   gcc -O3 -march=native -fopenmp -shared -fPIC            (ref/checkpoint.py does it on first use)
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
void threads(int n) { omp_set_num_threads(n); }      // for the calls of this thread
#else
void threads(int n) { (void)n; }
#endif

static float E4M3[256];
static const float E2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
static float PAIR[256][2];
void init(void) {
    for (int c = 0; c < 256; c++) {
        int e = (c >> 3) & 15, m = c & 7;
        float v = e == 0 ? m / 8.f * 0.015625f : (1.f + m / 8.f) * ldexpf(1.f, e - 7);
        E4M3[c] = c & 128 ? -v : v;
        PAIR[c][0] = E2M1[c & 15]; PAIR[c][1] = E2M1[c >> 4];
    }
}
static inline float round_bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u;
    memcpy(&v, &u, 4);
    return v;
}
typedef float v16 __attribute__((vector_size(64), aligned(4), may_alias));
#define Q 8                                          // inputs at a time: one sum by itself would wait for its own last addition
static inline void dots(const float *w, const float *x, long cols, long n, long ldx, float *out, long r, long rows) {
    for (long p0 = 0; p0 < n; p0 += Q) {
        const int m = n - p0 < Q ? (int)(n - p0) : Q;
        float s[Q][16] __attribute__((aligned(64)));
        const float *q = x + p0 * ldx;
        v16 a[Q] = {0};
        if (m == Q) { for (long c = 0; c < cols; c += 16) { const v16 y = *(const v16 *)(w + c); for (int p = 0; p < Q; p++) a[p] += y * *(const v16 *)(q + p * ldx + c); } }
        else for (int p = 0; p < m; p++) for (long c = 0; c < cols; c += 16) a[p] += *(const v16 *)(w + c) * *(const v16 *)(q + p * ldx + c);
        memcpy(s, a, sizeof s);
        for (int p = 0; p < m; p++) {
            for (int h = 8; h; h >>= 1) for (int k = 0; k < h; k++) s[p][k] += s[p][k + h];
            out[(p0 + p) * rows + r] = s[p][0];
        }
    }
}
// NVFP4: codes [rows][cols / 2] bytes, even element in the low nibble; scales [rows][cols / 16] E4M3; factor
void nvfp4(long rows, long cols, const uint8_t *codes, const uint8_t *scales, float factor, const float *x, long n, float *out, int bf16) {
#pragma omp parallel for schedule(dynamic, 48)
    for (long r = 0; r < rows; r++) {
        float w[4096] __attribute__((aligned(64)));
        const uint8_t *c = codes + r * (cols / 2), *s = scales + r * (cols / 16);
        for (long b = 0; b < cols / 16; b++) {
            float f = E4M3[s[b]];
#ifdef __AVX512F__
            const __m128i y = _mm_loadl_epi64((const __m128i *)(c + 8 * b)), lo = _mm_and_si128(y, _mm_set1_epi8(15)), hi = _mm_and_si128(_mm_srli_epi16(y, 4), _mm_set1_epi8(15));
            const __m512 v = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), _mm512_loadu_ps(E2M1));
            _mm512_store_ps(w + 16 * b, _mm512_mul_ps(v, _mm512_set1_ps(f * factor)));
#else
            for (int k = 0; k < 8; k++) { w[16 * b + 2 * k] = PAIR[c[8 * b + k]][0] * (f * factor); w[16 * b + 2 * k + 1] = PAIR[c[8 * b + k]][1] * (f * factor); }
#endif
        }
        if (bf16) for (long k = 0; k < cols; k++) w[k] = round_bf16(w[k]);
        dots(w, x, cols, n, cols, out, r, rows);
    }
}
// MXFP8: codes [rows][cols] E4M3; exponents [rows][cols / 32], bias 127. (An E4M3 number times a power of two is a BF16 number.)
void mxfp8(long rows, long cols, const uint8_t *codes, const uint8_t *exps, const float *x, long n, float *out) {
#pragma omp parallel for schedule(dynamic, 48)
    for (long r = 0; r < rows; r++) {
        float w[4096] __attribute__((aligned(64)));
        const uint8_t *c = codes + r * cols, *s = exps + r * (cols / 32);
        for (long b = 0; b < cols / 32; b++) {
            float f = ldexpf(1.f, (int)s[b] - 127);
            for (int k = 0; k < 32; k++) w[32 * b + k] = E4M3[c[32 * b + k]] * f;
        }
        dots(w, x, cols, n, cols, out, r, rows);
    }
}
