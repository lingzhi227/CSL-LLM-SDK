// q4kern.c: products with the 4-bit form of the checkpoint, f32 sums (AVX-512, OpenMP).    gcc -O3 -march=native -fopenmp -shared -fPIC -o q4kern.so q4kern.c
//
// y[t][r] = sum over inputs c of weight[r][c] x[t][c],  weight = round(code * step), one step per 32 inputs. A block's 16 possible weights are a table, so they are
// rounded exactly as wanted: mode 0 to BF16 (the checkpoint's own values), 1 not at all, 2 code * f16(step), 3 f16(code * f16(step)).
// codes [rows][cols / 2], input 2 i in the low half of byte i; step [rows][cols / 32]; x [T][cols]; y [T][rows].
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline __m512 bf16(__m512 v) {
  __m512i u = _mm512_castps_si512(v);
  __m512i odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), odd));
  return _mm512_castsi512_ps(_mm512_and_si512(u, _mm512_set1_epi32(0xFFFF0000)));
}
static inline __m512 f16(__m512 v) { return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); }

static inline __m512 table(float step, int mode) {
  const __m512 k = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1);
  __m512 s = _mm512_set1_ps(step);
  if (mode >= 2) s = f16(s);
  __m512 t = _mm512_mul_ps(k, s);
  return mode == 0 ? bf16(t) : mode == 3 ? f16(t) : t;
}

// even and odd inputs of every block apart: xs[t][b][0..15] = x[t][32 b + 2 i], [16..31] = the odd ones
static float *split(const float *x, long T, long cols) {
  float *xs = aligned_alloc(64, (size_t)T * cols * 4);
  const __m512i e = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), o = _mm512_add_epi32(e, _mm512_set1_epi32(1));
  for (long t = 0; t < T; t++)
    for (long c = 0; c < cols; c += 32) {
      __m512 a = _mm512_loadu_ps(x + t * cols + c), b = _mm512_loadu_ps(x + t * cols + c + 16);
      _mm512_store_ps(xs + t * cols + c, _mm512_permutex2var_ps(a, e, b));
      _mm512_store_ps(xs + t * cols + c + 16, _mm512_permutex2var_ps(a, o, b));
    }
  return xs;
}

void q4_product(long rows, long cols, const uint8_t *codes, const float *step, const float *x, long T, float *y, int mode) {
  float *xs = split(x, T, cols);
  const long B = cols / 32;
  const __m512i low = _mm512_set1_epi32(15);
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; r++) {
    const uint8_t *cr = codes + r * (cols / 2);
    const float *sr = step + r * B;
    for (long t0 = 0; t0 < T; t0 += 8) {
      const long n = T - t0 < 8 ? T - t0 : 8;
      __m512 a[8];
      for (long t = 0; t < n; t++) a[t] = _mm512_setzero_ps();
      for (long b = 0; b < B; b++) {
        const __m512i by = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(cr + 16 * b)));
        const __m512 tab = table(sr[b], mode);
        const __m512 we = _mm512_permutexvar_ps(_mm512_and_si512(by, low), tab), wo = _mm512_permutexvar_ps(_mm512_srli_epi32(by, 4), tab);
        for (long t = 0; t < n; t++) {
          const float *p = xs + (t0 + t) * cols + 32 * b;
          a[t] = _mm512_fmadd_ps(wo, _mm512_load_ps(p + 16), _mm512_fmadd_ps(we, _mm512_load_ps(p), a[t]));
        }
      }
      for (long t = 0; t < n; t++) y[(t0 + t) * rows + r] = _mm512_reduce_add_ps(a[t]);
    }
  }
  free(xs);
}

void q4_weight(long rows, long cols, const uint8_t *codes, const float *step, float *w, int mode) {
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; r++)
    for (long b = 0; b < cols / 32; b++) {
      float t[16];
      _mm512_storeu_ps(t, table(step[r * (cols / 32) + b], mode));
      for (int i = 0; i < 16; i++) {
        const uint8_t v = codes[r * (cols / 2) + 16 * b + i];
        w[r * cols + 32 * b + 2 * i] = t[v & 15];
        w[r * cols + 32 * b + 2 * i + 1] = t[v >> 4];
      }
    }
}
