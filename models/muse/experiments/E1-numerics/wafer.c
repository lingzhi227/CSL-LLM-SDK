// wafer.c: the rounding points of the wafer's arithmetic (docs/design.md section 4, ref/{region,pool}_engine.py), fast enough for whole texts (AVX-512, OpenMP); built by emulate.py on first use.
//
// The same values are rounded to the same formats as on the device; sums are not taken in the same order (no reduce trees), and an f16 multiply-add is an f32 one rounded again (a double rounding, rare).
#include "../../ref/qkern.c"
#include <math.h>

static inline __m512 h16(__m512 v) { return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); }
static inline float h1(float v) { return _cvtsh_ss(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); }

// y = f16(x); returns how many values left the range of f16
long w_f16(const float *x, float *y, long n) {
  long out = 0;
#pragma omp parallel for schedule(static) reduction(+ : out)
  for (long i = 0; i < n; i += 4096) {
    const long e = i + 4096 < n ? i + 4096 : n;
    for (long k = i; k < e; k++) { y[k] = h1(x[k]); out += isinf(y[k]) != 0; }
  }
  return out;
}

// what a cell multiplies with: s t, s = f16(S 2^(b - 16 + e)), t = (code - 2^(b - 1)) 2^(16 - b); the sums carry 2^e (e = 13 in the layers, 9 in the head: gen/pack.py E, EH). e2 = 2^(e - 13)
static inline void super_block_w(int type, const uint8_t *s, float e2, float *y) {
  uint8_t c[256] __attribute__((aligned(64)));
  if (type == Q6_K) {
    const float d = half(s + 208);
    for (int j = 0; j < 2; j++)
      for (int k = 0; k < 4; k++)
        for (int l = 0; l < 32; l++) c[128 * j + 32 * k + l] = (k < 2 ? s[64 * j + (k & 1) * 32 + l] & 15 : s[64 * j + (k & 1) * 32 + l] >> 4) | (((s[128 + 32 * j + l] >> (2 * k)) & 3) << 4);
    for (int b = 0; b < 16; b++) {
      const __m512 m = _mm512_set1_ps(h1(d * (float)((const int8_t *)s + 192)[b] * 8.0f * e2) * 1024.0f);              // 2^(6 - 16 + 13), 2^(16 - 6)
      _mm512_storeu_ps(y + 16 * b, _mm512_mul_ps(m, _mm512_sub_ps(ints(_mm_load_si128((const __m128i *)(c + 16 * b))), _mm512_set1_ps(32))));
    }
    return;
  }
  const int bits = type == Q5_K ? 5 : 4;
  const float d = half(s), up = (bits == 5 ? 4.0f : 2.0f) * e2, down = bits == 5 ? 2048.0f : 4096.0f;
  const __m512 off = _mm512_set1_ps(bits == 5 ? 16 : 8);
  const uint8_t *q = s + (bits == 5 ? 48 : 16);
  const __m256i low = _mm256_set1_epi8(15), qh = bits == 5 ? _mm256_loadu_si256((const __m256i *)(s + 16)) : _mm256_setzero_si256();
  for (int j = 0; j < 8; j++) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(q + 32 * (j / 2)));
    v = _mm256_and_si256(j & 1 ? _mm256_srli_epi16(v, 4) : v, low);
    if (bits == 5) v = _mm256_mask_add_epi8(v, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1 << j))), v, _mm256_set1_epi8(16));
    int ls, lm;
    scale_min(s + 4, j, &ls, &lm);
    const __m512 m = _mm512_set1_ps(h1(d * ls * up) * down);
    _mm512_storeu_ps(y + 32 * j, _mm512_mul_ps(m, _mm512_sub_ps(ints(_mm256_castsi256_si128(v)), off)));
    _mm512_storeu_ps(y + 32 * j + 16, _mm512_mul_ps(m, _mm512_sub_ps(ints(_mm256_extracti128_si256(v, 1)), off)));
  }
}

// f16(-M' 2^(e + 4)), M' = M - S 2^(b - 1), per 32 inputs (not for Q6_K); exact: not rounded
void w_mins(int type, long rows, long cols, const uint8_t *src, int e, int exact, float *m) {
  const long B = cols / 256, n = bytes(type);
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; r++)
    for (long b = 0; b < B; b++) {
      const uint8_t *s = src + (r * B + b) * n;
      for (int j = 0; j < 8; j++) {
        int ls, lm;
        scale_min(s + 4, j, &ls, &lm);
        const float M = (float)((double)half(s + 2) * lm - (double)(half(s) * ls) * (type == Q5_K ? 16 : 8));
        const float v = ldexpf(-M, e + 4);
        m[(r * B + b) * 8 + j] = exact ? v : h1(v);
      }
    }
}

// steps times codes only (the loop of qk_product with the other decoder)
void w_product(int type, long rows, long cols, const uint8_t *src, const float *x, long T, int e, float *y) {
  const long B = cols / 256, n = bytes(type);
  const float e2 = ldexpf(1, e - 13);
#pragma omp parallel for schedule(static)
  for (long r0 = 0; r0 < rows; r0 += 64) {
    float w[4 * 1024] __attribute__((aligned(64)));
    for (long t = 0; t < T; t++) memset(y + t * rows + r0, 0, 64 * 4);
    for (long tt = 0; tt < T; tt += 96) {
      const long te = tt + 96 < T ? tt + 96 : T;
      for (long b0 = 0; b0 < B; b0 += 4) {
        const long nb = B - b0 < 4 ? B - b0 : 4;
        for (long r = r0; r < r0 + 64; r += 4) {
          for (int k = 0; k < 4; k++)
            for (long b = 0; b < nb; b++) super_block_w(type, src + ((r + k) * B + b0 + b) * n, e2, w + 1024 * k + 256 * b);
          const float *px = x + 256 * b0;
          long t = tt;
          for (; t + 6 <= te; t += 6) dots(w, px + t * cols, cols, 256 * nb, 6, y + t * rows + r, rows);
          for (; t < te; t++) dots(w, px + t * cols, cols, 256 * nb, 1, y + t * rows + r, rows);
        }
      }
    }
  }
}

// codes minus 2^(b - 1), and the step of every 16 inputs times 2^(b - 6 + e) (f16, or exact)
static inline void parts(int type, const uint8_t *s, float e2, int exact, float *c, float *st) {
  const float d = half(type == Q6_K ? s + 208 : s);
  if (type == Q6_K) {
    for (int j = 0; j < 2; j++)
      for (int k = 0; k < 4; k++)
        for (int l = 0; l < 32; l++) c[128 * j + 32 * k + l] = (float)((k < 2 ? s[64 * j + (k & 1) * 32 + l] & 15 : s[64 * j + (k & 1) * 32 + l] >> 4) | (((s[128 + 32 * j + l] >> (2 * k)) & 3) << 4)) - 32.0f;
    for (int b = 0; b < 16; b++) { const float v = d * (float)((const int8_t *)s + 192)[b] * 8192.0f * e2; st[b] = exact ? v : h1(v); }
    return;
  }
  const int bits = type == Q5_K ? 5 : 4;
  const uint8_t *q = s + (bits == 5 ? 48 : 16);
  for (int j = 0; j < 8; j++) {
    int ls, lm;
    scale_min(s + 4, j, &ls, &lm);
    const float v = d * ls * (bits == 5 ? 4096.0f : 2048.0f) * e2;
    st[2 * j] = st[2 * j + 1] = exact ? v : h1(v);
    for (int l = 0; l < 32; l++) {
      const uint8_t u = q[32 * (j / 2) + l];
      c[32 * j + l] = (float)((j & 1 ? u >> 4 : u & 15) + (bits == 5 && (s[16 + l] >> j) & 1 ? 16 : 0)) - (bits == 5 ? 16.0f : 8.0f);
    }
  }
}

// f16 sums inside a tile's blocks (csl/qtile.csl SUM16, gen/qtile.py): a = f16(a + t x'), t = c 2^(6 - b), inputs in order; one sum per `group` inputs (32; Q6_K 16; 8 in the o tiles), widened, times
// s = f16(S 2^(b - 6 + e)). xt [cols][T] = x' (f16) of T <= 64 vectors, T a multiple of 16 (padded); y [T][rows], tv of them valid. Returns the largest |partial sum| (infinity if one left f16);
// *over counts the sums that ended outside.
float w_tile16(int type, long rows, long cols, const uint8_t *src, const float *xt, long T, long tv, int group, int exact, int e, float *y, long *over) {
  const long B = cols / 256, n = bytes(type), V = T / 16;
  const int bits = type == Q6_K ? 6 : type == Q5_K ? 5 : 4, g = type == Q6_K && group > 16 ? 16 : group;
  const float e2 = ldexpf(1, e - 13), t2 = ldexpf(1, 6 - bits);
  float peak = 0;
  long out = 0;
#pragma omp parallel for schedule(static) reduction(max : peak) reduction(+ : out)
  for (long r0 = 0; r0 < rows; r0 += 64) {
    float acc[64][64] __attribute__((aligned(64))) = {{0}};
    __m512 mx = _mm512_setzero_ps();
    const __m512 inf = _mm512_set1_ps(INFINITY);
    for (long b0 = 0; b0 < B; b0 += 4)                                                           // 1,024 inputs of 64 vectors stay in the L2 cache
      for (long r = r0; r < r0 + 64; r++)
        for (long b = b0; b < (b0 + 4 < B ? b0 + 4 : B); b++) {
          float c[256], st[16];
          parts(type, src + (r * B + b) * n, e2, exact, c, st);
          __m512 tot[4];
          for (long v = 0; v < V; v++) tot[v] = _mm512_load_ps(acc[r - r0] + 16 * v);
          for (int i0 = 0; i0 < 256; i0 += g) {
            __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int i = i0; i < i0 + g; i++) {
              const __m512 t = _mm512_set1_ps(c[i] * t2);
              const float *p = xt + (256 * b + i) * T;
              for (long v = 0; v < V; v++) { a[v] = h16(_mm512_fmadd_ps(t, _mm512_loadu_ps(p + 16 * v), a[v])); mx = _mm512_max_ps(mx, _mm512_abs_ps(a[v])); }
            }
            for (long v = 0; v < V; v++) out += __builtin_popcount(_mm512_cmp_ps_mask(_mm512_abs_ps(a[v]), inf, _CMP_NLT_UQ));
            const __m512 s = _mm512_set1_ps(st[i0 / 16]);
            for (long v = 0; v < V; v++) tot[v] = _mm512_fmadd_ps(a[v], s, tot[v]);
          }
          for (long v = 0; v < V; v++) _mm512_store_ps(acc[r - r0] + 16 * v, tot[v]);
        }
    for (long t = 0; t < tv; t++) for (long r = 0; r < 64; r++) y[t * rows + r0 + r] = acc[r][t];
    peak = fmaxf(peak, _mm512_reduce_max_ps(mx));
  }
  *over = out;
  return peak;
}

// ---- attention of one KV group: csl/scan.csl and csl/weights.csl ------------------------------------------------------------------------------------------------------------
enum { SCORE16 = 1, WEIGHT16 = 2, VALUE16 = 4 };
#define R(v, on) ((on) ? h16(v) : (v))

static inline __m512 exp2f32(__m512 g) {                                             // 2^g, |g| <= 1/2, 1e-7
  __m512 x = _mm512_mul_ps(g, _mm512_set1_ps(0.693147180559945f)), r = _mm512_set1_ps(1.0f / 5040);
  const float c[7] = {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
  for (int i = 0; i < 7; i++) r = _mm512_fmadd_ps(r, x, _mm512_set1_ps(c[i]));
  return r;
}

// nq queries; q [nq][128] f16 values, fq [nq] f32, newest [nq] = position of each query; Kt, Vt [128][P] (K normalised), Kr [P][128] raw keys, rk [P]; pages per group; window (0: global)
// a position p lies on page p % pages, slot p / pages. o [nq][128] = weighted mean, f32. Returns the largest |score| seen (log2).
float w_attend(long nq, const float *q, const float *fq, const int *newest, const float *Kt, const float *Vt, const float *Kr, const float *rk, long P, long pages, long window, int flags, float *o) {
  const __m512 C1 = _mm512_set1_ps(h1(0.6931217908859253f)), C2 = _mm512_set1_ps(h1(0.240247443318367f)), C3 = _mm512_set1_ps(h1(0.05591786280274391f)), C4 = _mm512_set1_ps(h1(0.009570102207362652f)),
               one = _mm512_set1_ps(1), hide = _mm512_set1_ps(-1000);
  const int s16 = flags & SCORE16, w16 = flags & WEIGHT16, v16 = flags & VALUE16;
  float worst = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(max : worst)
  for (long i = 0; i < nq; i++) {
    const long hi = newest[i] + 1, lo = window && hi > window ? hi - window : 0, a0 = lo / pages * pages;       // the grid starts at the first slot that has a visible position
    const long N = (pages + 15) / 16 * 16, J = (hi - a0 + pages - 1) / pages;
    float *buf = aligned_alloc(64, (size_t)(3 * J + 1) * N * 4), *n = buf, *g = buf + J * N, *p = buf + 2 * J * N, *km = buf + 3 * J * N;
    const float *qi = q + 128 * i;
    for (long j = 0; j < J; j++)
      for (long b = 0; b < pages; b += 128) {                                        // 8 vectors of positions at once
        const long at = a0 + j * pages + b;
        const int nv = (int)((pages - b < 128 ? pages - b : 128) + 15) / 16;
        __m512 s[8], a[8];
        __mmask16 in[8];
        for (int k = 0; k < nv; k++) {
          s[k] = _mm512_setzero_ps();
          const __m512i pos = _mm512_add_epi32(_mm512_set1_epi32((int)at + 16 * k), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
          in[k] = _mm512_cmpge_epi32_mask(pos, _mm512_set1_epi32((int)lo)) & _mm512_cmplt_epi32_mask(pos, _mm512_set1_epi32((int)hi));
          if (b + 16 * k + 16 > pages) in[k] &= (1u << (pages - b - 16 * k)) - 1;
        }
        int any = 0;
        for (int k = 0; k < nv; k++) any |= in[k];
        if (any)
          for (int c = 0; c < 8; c++) {                                              // slices of 16 dims: {8 c ..} and {64 + 8 c ..}
#pragma GCC unroll 8
            for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_ps();
            for (int d = 0; d < 16; d++) {
              const int dim = 8 * c + (d < 8 ? d : 56 + d);
              const __m512 qv = _mm512_set1_ps(qi[dim]);
              const float *kt = Kt + dim * P + at;
              for (int k = 0; k < nv; k++) a[k] = R(_mm512_fmadd_ps(_mm512_maskz_loadu_ps(in[k], kt + 16 * k), qv, a[k]), s16);
            }
            for (int k = 0; k < nv; k++) s[k] = _mm512_add_ps(s[k], a[k]);
          }
        for (int k = 0; k < nv; k++) _mm512_store_ps(n + j * N + b + 16 * k, _mm512_mask_mul_ps(hide, in[k], s[k], _mm512_set1_ps(fq[i])));
      }
    {                                                                                // the newest key is still raw in its slot
      const long at = hi - 1 - a0;
      float s = 0;
      for (int c = 0; c < 8; c++) {
        float a = 0;
        for (int d = 0; d < 16; d++) { const int dim = 8 * c + (d < 8 ? d : 56 + d); a = fmaf(Kr[(hi - 1) * 128 + dim], qi[dim], a); if (s16) a = h1(a); }
        s += a;
      }
      n[at / pages * N + at % pages] = s * rk[hi - 1] * fq[i];
    }
    const long C = window ? J : J <= 6 ? J : J <= 32 ? (J + 1) / 2 : 16;             // slots per chunk (gen: chunk_len; the fuller pages' count for all)
    __m512 l = _mm512_setzero_ps();
    __m512 acc[128];
    for (int d = 0; d < 128; d++) acc[d] = _mm512_setzero_ps();
    for (long j0 = 0; j0 < J; j0 += C) {
      const long j1 = j0 + C < J ? j0 + C : J;
      for (long b = 0; b < pages; b += 16) {
        __m512 k = hide, w[16], tot = _mm512_setzero_ps();
        for (long j = j0; j < j1; j++) {
          const __m512 y = _mm512_load_ps(n + j * N + b), r = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          const __mmask16 seen = _mm512_cmp_ps_mask(y, hide, _CMP_GT_OQ);
          worst = fmaxf(worst, _mm512_mask_reduce_max_ps(seen, _mm512_abs_ps(y)));
          _mm512_store_ps(g + j * N + b, R(_mm512_sub_ps(y, r), w16));
          _mm512_store_ps(n + j * N + b, r);
          k = _mm512_max_ps(k, r);
        }
        if (!_mm512_cmp_ps_mask(k, hide, _CMP_GT_OQ)) continue;
        for (long j = j0; j < j1; j++) {
          const __m512 gg = _mm512_load_ps(g + j * N + b), e = _mm512_sub_ps(_mm512_load_ps(n + j * N + b), k);
          __m512 v;
          if (w16) {
            v = h16(_mm512_mul_ps(h16(_mm512_fmadd_ps(C4, gg, C3)), gg));
            v = h16(_mm512_mul_ps(h16(_mm512_add_ps(v, C2)), gg));
            v = h16(_mm512_mul_ps(h16(_mm512_add_ps(v, C1)), gg));
            v = h16(_mm512_add_ps(v, one));
            v = h16(_mm512_maskz_scalef_ps(_mm512_cmp_ps_mask(e, _mm512_set1_ps(-15), _CMP_GT_OQ), v, e));
          } else v = _mm512_scalef_ps(exp2f32(gg), e);
          v = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_load_ps(n + j * N + b), hide, _CMP_GT_OQ), v);
          w[j - j0] = v;
          tot = _mm512_add_ps(tot, v);
          _mm512_store_ps(p + j * N + b, v);
        }
        k = _mm512_max_ps(k, _mm512_set1_ps(-200));
        l = _mm512_add_ps(l, _mm512_scalef_ps(tot, k));
        _mm512_store_ps(km + b, k);
      }
      for (long b = 0; b < pages; b += 64) {                                          // values: 4 vectors of pages at once
        const int nv = (int)((pages - b < 64 ? pages - b : 64) + 15) / 16;
        __mmask16 pg[4];
        __m512 kk[4];
        int live = 0;
        for (int k = 0; k < nv; k++) {
          pg[k] = b + 16 * k + 16 > pages ? (1u << (pages - b - 16 * k)) - 1 : 0xFFFF;
          kk[k] = _mm512_load_ps(km + b + 16 * k);
          __mmask16 m = 0;
          for (long j = j0; j < j1; j++) m |= _mm512_cmp_ps_mask(_mm512_load_ps(n + j * N + b + 16 * k), hide, _CMP_GT_OQ);
          pg[k] &= m;
          live |= pg[k];
        }
        if (!live) continue;
        for (int d = 0; d < 128; d++) {
          __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
          for (long j = j0; j < j1; j++)
            for (int k = 0; k < nv; k++) {
              const long at = a0 + j * pages + b + 16 * k;
              const __m512 w = _mm512_load_ps(p + j * N + b + 16 * k);
              const __mmask16 m = pg[k] & _mm512_cmp_ps_mask(w, _mm512_setzero_ps(), _CMP_GT_OQ);          // (a zero weight: position outside the array or the window)
              a[k] = R(_mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, Vt + d * P + at), w, a[k]), v16);
            }
          for (int k = 0; k < nv; k++) acc[d] = _mm512_add_ps(acc[d], _mm512_maskz_scalef_ps(pg[k], a[k], kk[k]));
        }
      }
    }
    const float inv = 1.0f / _mm512_reduce_add_ps(l);
    for (int d = 0; d < 128; d++) o[128 * i + d] = _mm512_reduce_add_ps(acc[d]) * inv;
    free(buf);
  }
  return worst;
}
