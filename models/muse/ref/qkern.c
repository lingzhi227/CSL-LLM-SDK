// qkern.c: ggml's Q4_K / Q5_K / Q6_K super-blocks (256 weights) to f32, and products with them (AVX-512, OpenMP); built by gguf.py on first use.
//
// The weights are ggml's, bit for bit (dequantize_row_q4_K, _q5_K, _q6_K of ggml-quants.c): Q4_K, Q5_K (d ls) code - (dmin lm) per 32 weights, Q6_K (d ls)(code - 32) per 16.
// (d ls) code has at most 11 + 6 + 5 bits, so it is exact and the fused subtraction below rounds once, as ggml's does. Sums are f32.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

enum { F32 = 0, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

static inline long bytes(int type) { return type == Q4_K ? 144 : type == Q5_K ? 176 : type == Q6_K ? 210 : 1024; }
static inline float half(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }
static inline __m512 ints(__m128i b) { return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b)); }

// 6-bit scale and min of block j (0..7), from 12 bytes
static inline void scale_min(const uint8_t *q, int j, int *ls, int *lm) {
  if (j < 4) { *ls = q[j] & 63; *lm = q[j + 4] & 63; }
  else { *ls = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); *lm = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static inline void super_block(int type, const uint8_t *s, float *y) {
  const __m256i low = _mm256_set1_epi8(15);
  if (type == F32) { memcpy(y, s, 1024); return; }
  if (type == Q6_K) {
    const uint8_t *ql = s, *qh = s + 128; const int8_t *sc = (const int8_t *)s + 192;
    const float d = half(s + 208);
    const __m512 off = _mm512_set1_ps(32);
    for (int j = 0; j < 2; j++, ql += 64, qh += 32) {
      const __m256i a = _mm256_loadu_si256((const __m256i *)ql), b = _mm256_loadu_si256((const __m256i *)(ql + 32)), h = _mm256_loadu_si256((const __m256i *)qh);
      const __m256i two = _mm256_set1_epi8(0x30);
      __m256i c[4];
      c[0] = _mm256_or_si256(_mm256_and_si256(a, low), _mm256_and_si256(_mm256_slli_epi16(h, 4), two));
      c[1] = _mm256_or_si256(_mm256_and_si256(b, low), _mm256_and_si256(_mm256_slli_epi16(h, 2), two));
      c[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), low), _mm256_and_si256(h, two));
      c[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), low), _mm256_and_si256(_mm256_srli_epi16(h, 2), two));
      for (int k = 0; k < 4; k++)
        for (int i = 0; i < 2; i++) {
          const __m512 m = _mm512_set1_ps(d * sc[8 * j + 2 * k + i]);
          const __m512 v = _mm512_sub_ps(ints(i ? _mm256_extracti128_si256(c[k], 1) : _mm256_castsi256_si128(c[k])), off);
          _mm512_storeu_ps(y + 128 * j + 32 * k + 16 * i, _mm512_mul_ps(m, v));
        }
    }
    return;
  }
  const float d = half(s), dmin = half(s + 2);
  const uint8_t *q = s + (type == Q5_K ? 48 : 16);
  const __m256i qh = type == Q5_K ? _mm256_loadu_si256((const __m256i *)(s + 16)) : _mm256_setzero_si256();
  for (int j = 0; j < 8; j++) {
    __m256i c = _mm256_loadu_si256((const __m256i *)(q + 32 * (j / 2)));
    c = _mm256_and_si256(j & 1 ? _mm256_srli_epi16(c, 4) : c, low);
    if (type == Q5_K) {
      const __mmask32 on = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1 << j)));
      c = _mm256_mask_add_epi8(c, on, c, _mm256_set1_epi8(16));
    }
    int ls, lm;
    scale_min(s + 4, j, &ls, &lm);
    const __m512 m = _mm512_set1_ps(d * ls), b = _mm512_set1_ps(dmin * lm);
    _mm512_storeu_ps(y + 32 * j, _mm512_fmsub_ps(m, ints(_mm256_castsi256_si128(c)), b));
    _mm512_storeu_ps(y + 32 * j + 16, _mm512_fmsub_ps(m, ints(_mm256_extracti128_si256(c, 1)), b));
  }
}

// w [rows][cols], cols a multiple of 256
void qk_dequant(int type, long rows, long cols, const uint8_t *src, float *w) {
  const long B = cols / 256, n = bytes(type);
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; r++)
    for (long b = 0; b < B; b++) super_block(type, src + (r * B + b) * n, w + r * cols + 256 * b);
}

// y[t][r] = sum over c of w[r][c] x[t][c]. A thread takes 64 rows at a time, 1,024 inputs of 4 rows are dequantised into the L1 cache and met with up to 6 vectors at once.
static inline __attribute__((always_inline)) void dots(const float *w, const float *x, long cols, long n, long T, float *y, long rows) {
  __m512 a[4][6], p[6];
#pragma GCC unroll 4
  for (int r = 0; r < 4; r++)
#pragma GCC unroll 6
    for (long t = 0; t < T; t++) a[r][t] = _mm512_setzero_ps();
  for (long i = 0; i < n; i += 16) {
#pragma GCC unroll 6
    for (long t = 0; t < T; t++) p[t] = _mm512_loadu_ps(x + t * cols + i);
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++) {
      const __m512 v = _mm512_load_ps(w + 1024 * r + i);
#pragma GCC unroll 6
      for (long t = 0; t < T; t++) a[r][t] = _mm512_fmadd_ps(v, p[t], a[r][t]);
    }
  }
#pragma GCC unroll 4
  for (int r = 0; r < 4; r++)
#pragma GCC unroll 6
    for (long t = 0; t < T; t++) y[t * rows + r] += _mm512_reduce_add_ps(a[r][t]);
}

void qk_product(int type, long rows, long cols, const uint8_t *src, const float *x, long T, float *y) {
  const long B = cols / 256, n = bytes(type);
#pragma omp parallel for schedule(static)
  for (long r0 = 0; r0 < rows; r0 += 64) {                      // every row count here is a multiple of 64
    float w[4 * 1024] __attribute__((aligned(64)));
    for (long t = 0; t < T; t++) memset(y + t * rows + r0, 0, 64 * 4);
    for (long tt = 0; tt < T; tt += 96) {                       // vectors whose 1,024 inputs stay in the L2 cache
      const long te = tt + 96 < T ? tt + 96 : T;
      for (long b0 = 0; b0 < B; b0 += 4) {
        const long nb = B - b0 < 4 ? B - b0 : 4;
        for (long r = r0; r < r0 + 64; r += 4) {
          for (int k = 0; k < 4; k++)
            for (long b = 0; b < nb; b++) super_block(type, src + ((r + k) * B + b0 + b) * n, w + 1024 * k + 256 * b);
          const float *px = x + 256 * b0;
          long t = tt;
          for (; t + 6 <= te; t += 6) dots(w, px + t * cols, cols, 256 * nb, 6, y + t * rows + r, rows);
          switch (te - t) {
            case 5: dots(w, px + t * cols, cols, 256 * nb, 5, y + t * rows + r, rows); break;
            case 4: dots(w, px + t * cols, cols, 256 * nb, 4, y + t * rows + r, rows); break;
            case 3: dots(w, px + t * cols, cols, 256 * nb, 3, y + t * rows + r, rows); break;
            case 2: dots(w, px + t * cols, cols, 256 * nb, 2, y + t * rows + r, rows); break;
            case 1: dots(w, px + t * cols, cols, 256 * nb, 1, y + t * rows + r, rows); break;
          }
        }
      }
    }
  }
}

// raw integers: code [rows][cols] (Q6_K: 0..63, not yet minus 32); ls, lm [rows][cols / 32], for Q6_K ls [rows][cols / 16] and no lm; d, dmin [rows][cols / 256] (f16 bits)
void qk_codes(int type, long rows, long cols, const uint8_t *src, uint8_t *code, int8_t *ls, int8_t *lm, uint16_t *d, uint16_t *dmin) {
  const long B = cols / 256, n = bytes(type);
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; r++)
    for (long b = 0; b < B; b++) {
      const uint8_t *s = src + (r * B + b) * n;
      uint8_t *c = code + r * cols + 256 * b;
      if (type == Q6_K) {
        for (int j = 0; j < 2; j++)
          for (int k = 0; k < 4; k++)
            for (int l = 0; l < 32; l++) {
              const uint8_t q = s[64 * j + (k & 1) * 32 + l], h = s[128 + 32 * j + l];
              c[128 * j + 32 * k + l] = (k < 2 ? q & 15 : q >> 4) | (((h >> (2 * k)) & 3) << 4);
            }
        memcpy(ls + (r * B + b) * 16, s + 192, 16);
        memcpy(d + r * B + b, s + 208, 2);
        continue;
      }
      const uint8_t *q = s + (type == Q5_K ? 48 : 16);
      for (int j = 0; j < 8; j++) {
        int a, m;
        scale_min(s + 4, j, &a, &m);
        ls[(r * B + b) * 8 + j] = a; lm[(r * B + b) * 8 + j] = m;
        for (int l = 0; l < 32; l++) {
          const uint8_t v = q[32 * (j / 2) + l];
          c[32 * j + l] = (j & 1 ? v >> 4 : v & 15) + (type == Q5_K && (s[16 + l] >> j) & 1 ? 16 : 0);
        }
      }
      memcpy(d + r * B + b, s, 2); memcpy(dmin + r * B + b, s + 2, 2);
    }
}
