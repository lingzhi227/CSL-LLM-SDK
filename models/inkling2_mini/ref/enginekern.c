// The loops of ref/engine.py. All arrays are f32; where the wafer holds f16 their values are f16 numbers.
//
// attend: one chunk of an attention application as the pools compute it (docs/pool.md, protocol steps 5 to 8).
//   T[j] = sum over the dims of q K[j], slice by slice;  y = T fq fk[j] + B[distance];  e = 2^y (degree-3 polynomial);  per page l = sum e, weights w = f16(e fv[j] 2^(PS - exponent of l)), acc = sum w V[j];
//   o = sum of the pages' acc / (sum of l + 2^sink).
// Pages: the ring (distance < EXT): the visible positions with the same t mod P, up to S of them;  the old pool (distance >= EXT): position t is slot (t div P) mod S of chunk (t div P) div S of page t mod P.
// Flags: 1 scores summed in f16 inside a slice, 2 values summed in f16 inside a page's chunk, 4 exact powers of two, 8 weights not rounded.
// The order of the additions is the wafer's inside a slice and a page; slices and pages are added one after the other.
// experts: products of one expert's w13 whose sums over 2, 4, 8 or 16 neighbouring inputs are made in f16 (a variant of csl/products.csl, which adds every product to an f32).
//   gcc -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp -shared -fPIC            (ref/checkpoint.py library)
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

enum { B = 16, HM = 4, DM = 256 };                   // positions of a chunk worked on together, query heads per KV head and dims of a head at most
static inline float r16(float x) { return (float)(_Float16)x; }

static void mac(float *a, const float *k, float q, long n) { for (long i = 0; i < n; i++) a[i] += q * k[i]; }
static void mac16(float *a, const float *k, float q, long n) {             // a = f16(a + q k)
    long i = 0;
#ifdef __AVX512F__
    const __m512 s = _mm512_set1_ps(q);
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(a + i, _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_fmadd_ps(s, _mm512_loadu_ps(k + i), _mm512_loadu_ps(a + i)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
#endif
    for (; i < n; i++) a[i] = r16(a[i] + q * k[i]);
}
static void exp2s(float *y, long n, int exact) {     // y -> 2^y, y cut to [-126, 126]
    if (exact) { for (long i = 0; i < n; i++) y[i] = exp2f(y[i]); return; }
    for (long i = 0; i < n; i++) {
        float v = y[i] < -126.f ? -126.f : y[i] > 126.f ? 126.f : y[i], m = nearbyintf(v), f = v - m;
        float p = ((f * 0.0551716610789299f + 0.2426111251115799f) * f + 0.6932609677314758f) * f + 0.9999280571937561f;
        int32_t b; memcpy(&b, &p, 4); b += (int32_t)m * (1 << 23); memcpy(&y[i], &b, 4);
    }
}

typedef struct { long T, G, H, HD, SL, U, first, t0, EXT, full, S, P, PS, flags; } Shape;

// scores of n slots from slot u0 on: y = (q . K) fq fk;  *most: the largest |sum| of a slice
static void scores(const Shape *s, float *y, float *tmp, const float *q, const float *k, const float *fk, long u0, long n, float fq, float *most) {
    memset(y, 0, n * sizeof *y);
    for (long d = 0; d < s->HD; d += s->SL) {
        memset(tmp, 0, n * sizeof *tmp);
        for (long i = d; i < d + s->SL; i++) (s->flags & 1 ? mac16 : mac)(tmp, k + i * s->U + u0, q[i], n);
        float m = *most;
        for (long j = 0; j < n; j++) { float a = fabsf(tmp[j]); m = a > m ? a : m; y[j] += tmp[j]; }
        *most = m;
    }
    for (long j = 0; j < n; j++) y[j] = y[j] * fq * fk[u0 + j];
}
// pages of the n slots from position lo on (v, fv point to the first): their sums into acc and l
static void pages(const Shape *s, float *y, const float *v, const float *fv, long lo, long n, float *acc, float *l) {
    const int keep = (s->flags & 8) != 0;
    float part[DM];
    exp2s(y, n, (s->flags & 4) != 0);
    for (long r = 0; r < s->P; r++) {
        const long j0 = ((r - lo) % s->P + s->P) % s->P;
        if (j0 >= n) continue;
        float t = 0;
        for (long j = j0; j < n; j += s->P) t += y[j];
        int e; frexpf(t, &e); e = e < -99 ? -100 : e - 1;                // 2^e <= t < 2^(e + 1)
        const float up = ldexpf(1.f, (int)s->PS - e), down = ldexpf(1.f, e - (int)s->PS);
        memset(part, 0, s->HD * sizeof *part);
        for (long j = j0; j < n; j += s->P) {
            const float w = keep ? y[j] * fv[j] * up : r16(y[j] * fv[j] * up);
            if (w != 0) (s->flags & 2 ? mac16 : mac)(part, v + j * s->HD, w, s->HD);
        }
        for (long d = 0; d < s->HD; d++) acc[d] += part[d] * down;
        *l += t;
    }
}

// q [T][G H][HD];  k [G][HD][U], v [G][U][HD] (kold, vold: what the old pool holds, for the slots below U - EXT);  fq [T][G H] with log2(e) / sqrt(HD) in it;  fk, fv [G][U];  bias [T][G H][EXT] and sink [T][G H] times log2(e);
// -> o [T][G H][HD], l2 [T][G H] = log2 of the sum over the positions;  the return value: the largest |sum| inside a slice, before any factor
float attend(const long *shape, const float *q, const float *k, const float *v, const float *kold, const float *vold, long nold, const float *fq, const float *fk, const float *fv, const float *bias, const float *sink,
             float *o, float *l2) {
    Shape s; memcpy(&s, shape, sizeof s);
    const long blk = s.S * s.P, QH = s.G * s.H;
    float most = 0;
    Shape so = s; so.U = nold;                       // the old pool's arrays are shorter
#pragma omp parallel for collapse(2) schedule(dynamic) reduction(max : most)
    for (long g = 0; g < s.G; g++)
        for (long tb = 0; tb < s.T; tb += B) {
            const long te = tb + B < s.T ? tb + B : s.T, room = blk > s.EXT ? blk : s.EXT;
            float *y = malloc(2 * room * sizeof *y), *tmp = y + room, acc[B][HM][DM], l[B][HM];
            memset(acc, 0, sizeof acc); memset(l, 0, sizeof l);
            if (s.full)
                for (long b0 = s.first / blk * blk; b0 <= s.t0 + te - 1 - s.EXT; b0 += blk)
                    for (long t = tb; t < te; t++) {
                        const long lo = b0 > s.first ? b0 : s.first, end = s.t0 + t - s.EXT + 1, hi = b0 + blk < end ? b0 + blk : end, u0 = lo - s.first;
                        if (hi <= lo) continue;
                        for (long h = 0; h < s.H; h++) {
                            scores(&so, y, tmp, q + (t * QH + g * s.H + h) * s.HD, kold + g * s.HD * nold, fk + g * s.U, u0, hi - lo, fq[t * QH + g * s.H + h], &most);
                            pages(&s, y, vold + (g * nold + u0) * s.HD, fv + g * s.U + u0, lo, hi - lo, acc[t - tb][h], &l[t - tb][h]);
                        }
                    }
            for (long t = tb; t < te; t++) {
                const long now = s.t0 + t, w = now - s.EXT + 1, lo = w > s.first ? w : s.first, n = now + 1 - lo, u0 = lo - s.first;
                for (long h = 0; h < s.H; h++) {
                    const long i = t * QH + g * s.H + h;
                    scores(&s, y, tmp, q + i * s.HD, k + g * s.HD * s.U, fk + g * s.U, u0, n, fq[i], &most);
                    for (long j = 0; j < n; j++) y[j] += bias[i * s.EXT + now - lo - j];
                    pages(&s, y, v + (g * s.U + u0) * s.HD, fv + g * s.U + u0, lo, n, acc[t - tb][h], &l[t - tb][h]);
                    float z = sink[i]; exp2s(&z, 1, (s.flags & 4) != 0);
                    const float inv = 1.f / (l[t - tb][h] + z);
                    for (long d = 0; d < s.HD; d++) o[i * s.HD + d] = acc[t - tb][h][d] * inv;
                    l2[i] = log2f(l[t - tb][h]);
                }
            }
            free(y);
        }
    return most;
}

// w [rows][cols] of one expert, the codes' numbers (NVFP4: without the block's scale, MXFP8: times the power of two of their 32 inputs);  scales [rows][cols / 16] multiply the f32 sums of 16 inputs (the cell's part of the line);
// x [n][cols] f16 values times the power of two that the products carry;  group: inputs added up in f16, every addition rounds once.  out [n][rows] f32
void experts(long rows, long cols, const float *w, const float *scales, const float *x, long n, long group, float *out) {
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++)
        for (long p = 0; p < n; p++) {
            const float *a = w + r * cols, *b = x + p * cols, *f = scales + r * (cols / 16);
            float s = 0;
            long c = 0;
#ifdef __AVX512F__
            const __m512i tr = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
#define R8(y) _mm256_cvtph_ps(_mm256_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))
#define R4(y) _mm_cvtph_ps(_mm_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))
            if (group == 2)
                for (; c < cols; c += 16) {
                    const __m512 y = _mm512_permutexvar_ps(ev, _mm512_mul_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c)));
                    __m256 t = R8(_mm512_castps512_ps256(y));
                    t = R8(_mm256_add_ps(t, _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(y), 1))));
                    s += f[c / 16] * _mm512_reduce_add_ps(_mm512_zextps256_ps512(t));
                }
            else if (group == 4)
                for (; c < cols; c += 16) {
                    const __m512 y = _mm512_permutexvar_ps(tr, _mm512_mul_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c)));
                    __m128 t = R4(_mm512_extractf32x4_ps(y, 0));
                    t = R4(_mm_add_ps(t, _mm512_extractf32x4_ps(y, 1))); t = R4(_mm_add_ps(t, _mm512_extractf32x4_ps(y, 2))); t = R4(_mm_add_ps(t, _mm512_extractf32x4_ps(y, 3)));
                    s += f[c / 16] * _mm512_reduce_add_ps(_mm512_zextps128_ps512(t));
                }
#endif
            for (; c < cols; c += 16) {
                float z = 0;
                for (long i = 0; i < 16; i += group) {
                    float t = 0;
                    for (long j = i; j < i + group; j++) t = r16(t + a[c + j] * b[c + j]);
                    z += t;
                }
                s += f[c / 16] * z;
            }
            out[p * rows + r] = s;
        }
}
