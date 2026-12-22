// scan_kernel.cu -- the KV scan of one attention layer for one new token, as three CUDA kernels (one big, two small).
//
//   nvcc -O3 -std=c++17 -arch=sm_80 scan_kernel.cu -o scan_kernel && ./scan_kernel check && ./scan_kernel bench scan.json
//
// What it computes, per group g (one KV head of one conversation) with Q query heads:
//   s[h][t] = scale q_h . k_t      p = softmax over the T cached positions (and one extra logit per head, if the model has a sink)      o_h = sum_t p[h][t] v_t
//
// Layout: positions come in blocks of 64.  A block is ROWS rows of 64 f16 values: row r, column p = value r of position 64 b + p.  Rows 0 .. HDK - 1 are the key,
// rows VOFF .. VOFF + HDV - 1 the value (latent attention: the first 512 rows are both).  One row is 128 bytes, one cache line, so a warp reads it with one load
// of two positions per lane.  Appending a token writes one value into each row.
//
// Kernel 1 (scan): a warp owns BW blocks (64 BW positions).  Scores stay in its registers, are turned into weights relative to the warp's own maximum, and the value sums
// are formed at once, so the scores never go to memory.  Output per warp: [max, sum of weights] and Q x HDV partial sums.
// Kernels 2 and 3 (norm, merge): bring the warps' results to the common maximum, divide and add them up.
// The same idea as the pages of the wafer's KV pool: every part keeps its own power of two, nobody waits for a global maximum.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int P = 64;                                   // positions per block

template <int Q_, int HDK_, int HDV_, int ROWS_, int VOFF_, int BW_, int DK_, int DU_>
struct Shape {
  static constexpr int Q = Q_, HDK = HDK_, HDV = HDV_, ROWS = ROWS_, VOFF = VOFF_;
  static constexpr int BW = BW_;                        // blocks per warp.  Many: fewer partial results.  Few: more warps, needed to fill the card at short contexts
  static constexpr int DK = DK_;                        // key rows loaded together (loads in flight per warp: BW DK)
  static constexpr int DU = DU_;                        // value rows handled together; Q DU accumulators per lane are reduced at once, 32 N of them
  static constexpr int N = (Q * DU + 31) / 32;
};
template <int BW, int DK, int DU> using QwenS = Shape<6, 256, 256, 512, 256, BW, DK, DU>;
template <int BW, int DK, int DU> using OssS = Shape<8, 64, 64, 128, 64, BW, DK, DU>;
template <int BW, int DK, int DU> using MlaS = Shape<16, 576, 512, 576, 0, BW, DK, DU>;

// 32 values per lane -> every lane holds the sum over the warp of one of them (recursive halving: 31 shuffles for 32 sums)
__device__ __forceinline__ float reduce_scatter(float *a) {
  const int lane = threadIdx.x & 31;
  for (int half = 16; half > 0; half >>= 1) {
    const bool up = lane & half;
    for (int i = 0; i < half; i++) {
      const float keep = up ? a[i + half] : a[i], give = up ? a[i] : a[i + half];
      a[i] = keep + __shfl_xor_sync(0xffffffffu, give, half);
    }
  }
  return a[0];
}

// A [g][nb][ROWS][64] f16; q [g][Q][HDK] f32 (scale folded in); ml [g][nc][Q][2]; part [g][nc][HDV / DU][32 N]
template <class S>
__global__ void scan(const half *__restrict__ A, const float *__restrict__ q, float *__restrict__ ml, float *__restrict__ part, int nb, int nc, int T) {
  const int lane = threadIdx.x & 31, w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int g = w / nc, c = w % nc;
  const half2 *base = reinterpret_cast<const half2 *>(A) + (size_t)g * nb * S::ROWS * (P / 2) + (size_t)c * S::BW * S::ROWS * (P / 2) + lane;
  const float *qg = q + (size_t)g * S::Q * S::HDK;
  const int blocks = min(S::BW, nb - c * S::BW);
  float s[S::BW][S::Q][2];
  for (int b = 0; b < S::BW; b++)
    for (int h = 0; h < S::Q; h++) s[b][h][0] = s[b][h][1] = 0.f;
  // ---- scores
  constexpr int DK = S::DK;
  for (int d = 0; d < S::HDK; d += DK) {
    float qq[S::Q][DK];
#pragma unroll
    for (int h = 0; h < S::Q; h++)
#pragma unroll
      for (int i = 0; i < DK; i++) qq[h][i] = qg[h * S::HDK + d + i];
    half2 x[S::BW][DK];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks)
#pragma unroll
        for (int i = 0; i < DK; i++) x[b][i] = base[((size_t)b * S::ROWS + d + i) * (P / 2)];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks)
#pragma unroll
        for (int i = 0; i < DK; i++) {
          const float2 y = __half22float2(x[b][i]);
#pragma unroll
          for (int h = 0; h < S::Q; h++) {
            s[b][h][0] = fmaf(qq[h][i], y.x, s[b][h][0]);
            s[b][h][1] = fmaf(qq[h][i], y.y, s[b][h][1]);
          }
        }
  }
  // ---- weights relative to the warp's maximum; positions that do not exist get weight 0
#pragma unroll
  for (int h = 0; h < S::Q; h++) {
    float m = -INFINITY;
#pragma unroll
    for (int b = 0; b < S::BW; b++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int t = (c * S::BW + b) * P + 2 * lane + k;
        if (t >= T) s[b][h][k] = -INFINITY;
        m = fmaxf(m, s[b][h][k]);
      }
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, j));
    float l = 0.f;
#pragma unroll
    for (int b = 0; b < S::BW; b++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const float e = s[b][h][k] == -INFINITY ? 0.f : expf(s[b][h][k] - m);
        s[b][h][k] = e;
        l += e;
      }
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) l += __shfl_xor_sync(0xffffffffu, l, j);
    if (lane == 0) {
      float *o = ml + ((size_t)w * S::Q + h) * 2;
      o[0] = m;
      o[1] = l;
    }
  }
  // ---- values
  for (int d = 0; d < S::HDV; d += S::DU) {
    float o[S::N * 32];
#pragma unroll
    for (int i = 0; i < S::N * 32; i++) o[i] = 0.f;
    half2 x[S::BW][S::DU];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks)
#pragma unroll
        for (int i = 0; i < S::DU; i++) x[b][i] = base[((size_t)b * S::ROWS + S::VOFF + d + i) * (P / 2)];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks)
#pragma unroll
        for (int i = 0; i < S::DU; i++) {
          const float2 y = __half22float2(x[b][i]);
#pragma unroll
          for (int h = 0; h < S::Q; h++) o[h * S::DU + i] = fmaf(s[b][h][0], y.x, fmaf(s[b][h][1], y.y, o[h * S::DU + i]));
        }
#pragma unroll
    for (int n = 0; n < S::N; n++) {
      const float r = reduce_scatter(o + 32 * n);
      part[((size_t)w * (S::HDV / S::DU) + d / S::DU) * 32 * S::N + 32 * n + lane] = r;
    }
  }
}

// Weight of every warp's partial result: exp(its maximum - the common maximum) / (sum of all weights).  One block per head; wgt [g][nc][Q].
// sink: one extra logit for every head, or a null pointer.
template <class S>
__global__ void norm(const float *__restrict__ ml, const float *__restrict__ sink, float *__restrict__ wgt, int nc) {
  __shared__ float sh[8];
  const int g = blockIdx.x / S::Q, h = blockIdx.x % S::Q, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const float *mg = ml + (size_t)g * nc * S::Q * 2;
  float m = sink ? sink[g * S::Q + h] : -INFINITY;
  for (int c = threadIdx.x; c < nc; c += blockDim.x) m = fmaxf(m, mg[(c * S::Q + h) * 2]);
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, j));
  if (lane == 0) sh[warp] = m;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; j++) m = fmaxf(m, sh[j]);
  float l = sink && threadIdx.x == 0 ? expf(sink[g * S::Q + h] - m) : 0.f;
  for (int c = threadIdx.x; c < nc; c += blockDim.x) l += expf(mg[(c * S::Q + h) * 2] - m) * mg[(c * S::Q + h) * 2 + 1];
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) l += __shfl_xor_sync(0xffffffffu, l, j);
  __syncthreads();
  if (lane == 0) sh[warp] = l;
  __syncthreads();
  l = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) l += sh[j];
  for (int c = threadIdx.x; c < nc; c += blockDim.x) wgt[((size_t)g * nc + c) * S::Q + h] = expf(mg[(c * S::Q + h) * 2] - m) / l;
}

// Sum of the warps' partial results.  One block per (group, slab of DU rows, 32 accumulators): its 8 warps share out the chunks; a lane is one accumulator, so every
// load is a whole cache line, and 16 of them are in flight.  out [g][Q][HDV] f16.
template <class S>
__global__ void merge(const float *__restrict__ part, const float *__restrict__ wgt, half *__restrict__ out, int nc) {
  __shared__ float sh[8][32];
  constexpr int SL = S::HDV / S::DU;
  const int g = blockIdx.x / (SL * S::N), slab = blockIdx.x / S::N % SL, n = blockIdx.x % S::N, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int acc = 32 * n + lane, h = acc / S::DU, i = acc % S::DU;
  const float *pp = part + ((size_t)g * nc * SL + slab) * 32 * S::N + acc, *ww = wgt + (size_t)g * nc * S::Q + (h < S::Q ? h : 0);
  const int lo = (int)((long long)nc * warp / 8), hi = (int)((long long)nc * (warp + 1) / 8);
  float o = 0.f;
  for (int c = lo; c < hi; c += 16) {
    float x[16], w[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const int e = c + k < hi ? c + k : lo;
      x[k] = pp[(size_t)e * SL * 32 * S::N];
      w[k] = c + k < hi ? ww[(size_t)e * S::Q] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < 16; k++) o = fmaf(x[k], w[k], o);
  }
  sh[warp][lane] = o;
  __syncthreads();
  if (warp == 0 && h < S::Q) {
    o = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o += sh[j][lane];
    out[((size_t)g * S::Q + h) * S::HDV + slab * S::DU + i] = __float2half(o);
  }
}

template <class S>
struct Layer {                                          // buffers of one attention layer; work space is shared between layers
  int G, T, nb, nc;
  half *A = nullptr;
  float *q = nullptr, *ml = nullptr, *part = nullptr, *wgt = nullptr, *sink = nullptr;
  half *out = nullptr;
  static size_t bytes(int G, int T) { return (size_t)G * ((T + P - 1) / P) * S::ROWS * P * 2; }
  void launch(cudaStream_t st) const {
    const int warps = G * nc, per = 8;
    scan<S><<<(warps + per - 1) / per, per * 32, 0, st>>>(A, q, ml, part, nb, nc, T);
    norm<S><<<G * S::Q, 256, 0, st>>>(ml, sink, wgt, nc);
    merge<S><<<G * (S::HDV / S::DU) * S::N, 256, 0, st>>>(part, wgt, out, nc);
  }
};
// The last block of `scan` may hold warps beyond G nc: give their reads a valid place by rounding the work space and caches up.
template <class S>
size_t round_groups(int G, int nc) { return (size_t)(G * nc + 7) / 8 * 8; }

template <class S>
bool check(const char *name, int G, int T, bool with_sink) {
  std::mt19937 r(T + G);
  std::normal_distribution<float> nd(0.f, 1.f);
  Layer<S> L;
  L.G = G; L.T = T; L.nb = (T + P - 1) / P; L.nc = (L.nb + S::BW - 1) / S::BW;
  const int spare = 8;
  const size_t nA = (size_t)(G + spare) * L.nb * S::ROWS * P;
  std::vector<half> A(nA, __float2half(0.f));
  std::vector<float> q((size_t)(G + spare) * S::Q * S::HDK, 0.f), sink(G * S::Q);
  for (size_t i = 0; i < (size_t)G * L.nb * S::ROWS * P; i++) A[i] = __float2half(nd(r));
  for (size_t i = 0; i < (size_t)G * S::Q * S::HDK; i++) q[i] = nd(r) * 2.f / sqrtf((float)S::HDK);
  for (auto &x : sink) x = nd(r) + 2.f;
  const size_t W = round_groups<S>(G, L.nc);
  CK(cudaMalloc(&L.A, nA * 2)); CK(cudaMalloc(&L.q, q.size() * 4)); CK(cudaMalloc(&L.ml, W * S::Q * 8)); CK(cudaMalloc(&L.part, W * (S::HDV / S::DU) * 32 * S::N * 4));
  CK(cudaMalloc(&L.out, ((size_t)G * S::Q * S::HDV + 256) * 2)); CK(cudaMalloc(&L.wgt, W * S::Q * 4));
  if (with_sink) { CK(cudaMalloc(&L.sink, ((size_t)G + 1) * S::Q * 4 + 4096)); CK(cudaMemcpy(L.sink, sink.data(), sink.size() * 4, cudaMemcpyHostToDevice)); }
  CK(cudaMemcpy(L.A, A.data(), nA * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(L.q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
  L.launch(0);
  CK(cudaDeviceSynchronize());
  std::vector<half> out((size_t)G * S::Q * S::HDV);
  CK(cudaMemcpy(out.data(), L.out, out.size() * 2, cudaMemcpyDeviceToHost));
  auto at = [&](int g, int t, int row) { return (double)__half2float(A[(((size_t)g * L.nb + t / P) * S::ROWS + row) * P + t % P]); };
  double worst = 0, big = 0;
  for (int g = 0; g < G; g++)
    for (int h = 0; h < S::Q; h++) {
      std::vector<double> s(T);
      double m = with_sink ? sink[g * S::Q + h] : -1e300, l = 0;
      for (int t = 0; t < T; t++) {
        double x = 0;
        for (int d = 0; d < S::HDK; d++) x += (double)q[((size_t)g * S::Q + h) * S::HDK + d] * at(g, t, d);
        s[t] = x;
        m = std::max(m, x);
      }
      if (with_sink) l = exp(sink[g * S::Q + h] - m);
      for (double &x : s) { x = exp(x - m); l += x; }
      for (int d = 0; d < S::HDV; d++) {
        double o = 0;
        for (int t = 0; t < T; t++) o += s[t] / l * at(g, t, S::VOFF + d);
        const double got = __half2float(out[((size_t)g * S::Q + h) * S::HDV + d]);
        worst = std::max(worst, fabs(got - o));
        big = std::max(big, fabs(o));
      }
    }
  for (void *p : {(void *)L.A, (void *)L.q, (void *)L.ml, (void *)L.part, (void *)L.out, (void *)L.sink, (void *)L.wgt}) if (p) CK(cudaFree(p));
  const bool ok = worst <= 1.5e-3 * big;                // f16 output: half a unit in the last place is 5e-4 of a value
  printf("check %-18s G %2d T %6d  largest error %.1e of %.3f  %s\n", name, G, T, worst, big, ok ? "ok" : "WRONG");
  return ok;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class S>
void bench(FILE *f, const char *name, int layers, int kvh, bool with_sink, const std::vector<int> &Ts, const std::vector<int> &Bs, size_t limit, bool &first) {
  for (int B : Bs)
    for (int T : Ts) {
      const int G = B * kvh, nb = (T + P - 1) / P, nc = (nb + S::BW - 1) / S::BW, spare = 8;
      const size_t each = (size_t)(G + spare) * nb * S::ROWS * P * 2;
      if (each * layers > limit) continue;
      std::vector<Layer<S>> L(layers);
      const size_t W = round_groups<S>(G, nc);
      float *q, *ml, *part, *wgt, *sink = nullptr;
      half *out;
      CK(cudaMalloc(&q, (size_t)(G + spare) * S::Q * S::HDK * 4)); CK(cudaMemset(q, 0, (size_t)(G + spare) * S::Q * S::HDK * 4));
      CK(cudaMalloc(&ml, W * S::Q * 8)); CK(cudaMalloc(&part, W * (S::HDV / S::DU) * 32 * S::N * 4));
      CK(cudaMalloc(&out, ((size_t)G * S::Q * S::HDV + 256) * 2)); CK(cudaMalloc(&wgt, W * S::Q * 4));
      if (with_sink) { CK(cudaMalloc(&sink, (size_t)(G + 1) * S::Q * 4 + 4096)); CK(cudaMemset(sink, 0, (size_t)(G + 1) * S::Q * 4 + 4096)); }
      for (auto &l : L) {
        l.G = G; l.T = T; l.nb = nb; l.nc = nc; l.q = q; l.ml = ml; l.part = part; l.wgt = wgt; l.sink = sink; l.out = out;
        CK(cudaMalloc(&l.A, each)); CK(cudaMemset(l.A, 0x3a, each));                                           // f16 0x3a3a = 0.78
      }
      cudaStream_t st;
      CK(cudaStreamCreate(&st));
      cudaEvent_t a, b;
      CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      std::vector<double> pipe, hand;
      for (int i = 0; i < 60; i++) {
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(a, st));
        for (auto &l : L) l.launch(st);
        CK(cudaEventRecord(b, st));
        CK(cudaStreamSynchronize(st));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (i >= 10) pipe.push_back(ms * 1e3 / layers);
      }
      for (int i = 0; i < 60; i++) {
        const double t0 = now();
        for (auto &l : L) { l.launch(st); CK(cudaStreamSynchronize(st)); }
        if (i >= 10) hand.push_back((now() - t0) * 1e6 / layers);
      }
      std::sort(pipe.begin(), pipe.end()); std::sort(hand.begin(), hand.end());
      const double kv = (double)G * T * S::ROWS * 2, rd = (double)G * nb * P * (S::HDK + S::HDV) * 2, p50 = pipe[pipe.size() / 2], h50 = hand[hand.size() / 2];
      fprintf(f, "%s\n  {\"model\": \"%s\", \"batch\": %d, \"context\": %d, \"variant\": \"cuda\", \"mode\": \"fused\", \"blocks_per_warp\": %d, \"dtype\": \"float16\", \"kv_bytes\": %.0f, \"bytes_read\": %.0f, \"pipelined_us\": %.2f, "
                 "\"handshake_us\": %.2f, \"pipelined_min_us\": %.2f, \"handshake_min_us\": %.2f, \"read_GB_per_s\": %.1f}", first ? "" : ",", name, B, T, S::BW, kv, rd, p50, h50, pipe[0], hand[0], rd / p50 / 1e3);
      first = false;
      printf("%-18s BW %d B %2d T %6d  pipelined %8.2f us  handshake %8.2f us  %6.0f GB/s of KV, %6.0f GB/s read\n", name, S::BW, B, T, p50, h50, kv / p50 / 1e3, rd / p50 / 1e3);
      fflush(stdout);
      for (auto &l : L) CK(cudaFree(l.A));
      for (void *x : {(void *)q, (void *)ml, (void *)part, (void *)out, (void *)sink, (void *)wgt}) if (x) CK(cudaFree(x));
      CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaStreamDestroy(st));
    }
}

#ifndef SCAN_NO_MAIN                                    // split_run.cu includes this file for the kernels
int main(int argc, char **argv) {
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  const std::string mode = argc > 1 ? argv[1] : "check";
  if (mode == "check") {
    bool ok = true;
    for (int T : {1, 64, 65, 513, 3000}) {
      ok &= check<QwenS<1, 16, 16>>("qwen38_27b bw 1", 4, T, false) & check<QwenS<2, 16, 16>>("qwen38_27b bw 2", 4, T, false) & check<QwenS<4, 8, 16>>("qwen38_27b bw 4", 4, T, false)
            & check<QwenS<8, 4, 4>>("qwen38_27b bw 8", 4, T, false);
      ok &= check<OssS<1, 16, 16>>("gptoss20b bw 1", 8, T, true) & check<OssS<2, 16, 8>>("gptoss20b bw 2", 8, T, true) & check<OssS<4, 8, 8>>("gptoss20b bw 4", 8, T, true)
            & check<OssS<8, 4, 4>>("gptoss20b bw 8", 8, T, true);
      ok &= check<MlaS<1, 8, 8>>("deepseek bw 1", 1, T, false) & check<MlaS<2, 8, 4>>("deepseek bw 2", 1, T, false) & check<MlaS<4, 4, 2>>("deepseek bw 4", 1, T, false);
    }
    ok &= check<QwenS<2, 16, 16>>("qwen38_27b bw 2", 12, 700, false) & check<OssS<2, 16, 8>>("gptoss20b bw 2", 24, 700, true) & check<MlaS<2, 8, 4>>("deepseek bw 2", 3, 700, false);
    printf(ok ? "all checks passed\n" : "CHECKS FAILED\n");
    return !ok;
  }
  size_t fr, total;
  CK(cudaMemGetInfo(&fr, &total));
  cudaDeviceProp pr;
  CK(cudaGetDeviceProperties(&pr, 0));
  FILE *f = fopen(argc > 2 ? argv[2] : "scan-cuda.json", "w");
  fprintf(f, "{\"what\": \"KV scan of one full-attention layer, hand-written CUDA (gpu/scan_kernel.cu), microseconds per layer\", \"device\": \"%s\", \"memory_bytes\": %zu, \"job\": \"%s\", \"rows\": [",
          pr.name, total, getenv("SLURM_JOB_ID") ? getenv("SLURM_JOB_ID") : "");
  const std::vector<int> Ts = {128, 1024, 2048, 4096, 8192, 16384, 32768, 44352, 65536, 131072}, Bs = {1, 4, 16};
  bool first = true;
  const size_t limit = (size_t)(0.85 * fr);
  const char *m = "qwen38_27b";
  bench<QwenS<1, 16, 16>>(f, m, 16, 4, false, Ts, Bs, limit, first);
  bench<QwenS<2, 16, 16>>(f, m, 16, 4, false, Ts, Bs, limit, first);
  bench<QwenS<4, 8, 16>>(f, m, 16, 4, false, Ts, Bs, limit, first);
  bench<QwenS<8, 4, 4>>(f, m, 16, 4, false, Ts, Bs, limit, first);
  m = "gptoss20b";
  bench<OssS<1, 16, 16>>(f, m, 12, 8, true, Ts, Bs, limit, first);
  bench<OssS<2, 16, 8>>(f, m, 12, 8, true, Ts, Bs, limit, first);
  bench<OssS<4, 8, 8>>(f, m, 12, 8, true, Ts, Bs, limit, first);
  bench<OssS<8, 4, 4>>(f, m, 12, 8, true, Ts, Bs, limit, first);
  m = "deepseek_v2_lite";
  bench<MlaS<1, 8, 8>>(f, m, 27, 1, false, Ts, Bs, limit, first);
  bench<MlaS<2, 8, 4>>(f, m, 27, 1, false, Ts, Bs, limit, first);
  bench<MlaS<4, 4, 2>>(f, m, 27, 1, false, Ts, Bs, limit, first);
  fprintf(f, "\n]}\n");
  fclose(f);
  return 0;
}
#endif
