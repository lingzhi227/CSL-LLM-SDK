// scan_fp8.cu -- the KV scan of scan_kernel.cu for Qwen3.8-27B with the cache in the wafer's format: 8-bit codes (E4M3) and one power of two per position, KV head and 32 values, 2,112 B per position
// instead of 4,096.  An A100 has no 8-bit arithmetic: the codes are turned into f32 in registers (two shifts, an or, one multiplication that also applies the power of two).
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c scan_fp8.cu && CC scan_fp8.o -o scan_fp8 -L$CUDA_HOME/lib64 -lcudart      ./scan_fp8 check      ./scan_fp8 sweep out.json
//
// Layout of a block of 64 positions, lines of 128 B, a lane reads 4 B of each: [value a of position 2 lane, value b of it, a of position 2 lane + 1, b of it], (a, b) = two neighbouring values.
//   lines 0 .. 127 the 256 key values, 128 .. 255 the 256 value values, 256 .. 259 the exponents of the 8 key slices (two slices per line, same interleaving), 260 .. 263 those of the value slices.
// `sweep` is the KV server of split_run.cu: query in host memory -> answer in host memory.
#define SPLIT_NO_MAIN
#include "split_run.cu"

constexpr size_t BLK = 264 * 128;                                                                    // bytes of 64 positions of one KV head: 528 B per position
__device__ __forceinline__ float code(unsigned c) { return __uint_as_float(((c & 0x80u) << 24) | ((c & 0x7fu) << 20)); }      // the number times 2^-120, also for the smallest codes
__device__ __forceinline__ float factor(unsigned e) { return __uint_as_float((e + 120u) << 23); }                             // 2^(e - 127) times 2^120;  e <= 134

template <int BW_, int DKP_, int DU_>                                                                // blocks per warp; pairs of key values and number of values loaded together
struct Shape8 { static constexpr int BW = BW_, DKP = DKP_, DU = DU_, N = (QH * DU_ + 31) / 32; };

template <class S>
__global__ void scan8(const unsigned char *__restrict__ A, const float *__restrict__ q, float *__restrict__ ml, float *__restrict__ part, int nb, int nc, int T) {
  const int lane = threadIdx.x & 31, w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int g = w / nc, c = w % nc;
  const unsigned *base = reinterpret_cast<const unsigned *>(A + ((size_t)g * nb + (size_t)c * S::BW) * BLK) + lane;
  const float *qg = q + (size_t)g * QH * HD;
  const int blocks = min(S::BW, nb - c * S::BW);
  constexpr size_t L = 32;                                                                           // words per line
  float s[S::BW][QH][2];
  for (int b = 0; b < S::BW; b++)
    for (int h = 0; h < QH; h++) s[b][h][0] = s[b][h][1] = 0.f;
  unsigned sc[S::BW];
  // ---- scores
  for (int d = 0; d < HD; d += 2 * S::DKP) {
    if (d % 64 == 0)
#pragma unroll
      for (int b = 0; b < S::BW; b++) sc[b] = b < blocks ? base[(b * 264 + 256 + d / 64) * L] : 0;
    const int up = d / 32 % 2 * 8;                                                                   // first or second slice of the pair
    float qq[QH][2 * S::DKP];
#pragma unroll
    for (int h = 0; h < QH; h++)
#pragma unroll
      for (int i = 0; i < 2 * S::DKP; i++) qq[h][i] = qg[h * HD + d + i];
    unsigned x[S::BW][S::DKP];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks)
#pragma unroll
        for (int i = 0; i < S::DKP; i++) x[b][i] = base[(b * 264 + d / 2 + i) * L];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks) {
        const float f0 = factor((sc[b] >> up) & 255u), f1 = factor((sc[b] >> (16 + up)) & 255u);
#pragma unroll
        for (int i = 0; i < S::DKP; i++) {
          const unsigned y = x[b][i];
          const float a0 = code(y & 255u) * f0, b0 = code((y >> 8) & 255u) * f0, a1 = code((y >> 16) & 255u) * f1, b1 = code(y >> 24) * f1;
#pragma unroll
          for (int h = 0; h < QH; h++) {
            s[b][h][0] = fmaf(qq[h][2 * i], a0, fmaf(qq[h][2 * i + 1], b0, s[b][h][0]));
            s[b][h][1] = fmaf(qq[h][2 * i], a1, fmaf(qq[h][2 * i + 1], b1, s[b][h][1]));
          }
        }
      }
  }
  // ---- weights relative to the warp's maximum, as in scan_kernel.cu
#pragma unroll
  for (int h = 0; h < QH; h++) {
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
    if (lane == 0) { float *o = ml + ((size_t)w * QH + h) * 2; o[0] = m; o[1] = l; }
  }
  // ---- values
  for (int d = 0; d < HD; d += S::DU) {
    if (d % 64 == 0)
#pragma unroll
      for (int b = 0; b < S::BW; b++) sc[b] = b < blocks ? base[(b * 264 + 260 + d / 64) * L] : 0;
    const int up = d / 32 % 2 * 8;
    float o[S::N * 32];
#pragma unroll
    for (int i = 0; i < S::N * 32; i++) o[i] = 0.f;
    unsigned x[S::BW][S::DU / 2];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks)
#pragma unroll
        for (int i = 0; i < S::DU / 2; i++) x[b][i] = base[(b * 264 + 128 + d / 2 + i) * L];
#pragma unroll
    for (int b = 0; b < S::BW; b++)
      if (b < blocks) {
        const float f0 = factor((sc[b] >> up) & 255u), f1 = factor((sc[b] >> (16 + up)) & 255u);
#pragma unroll
        for (int i = 0; i < S::DU / 2; i++) {
          const unsigned y = x[b][i];
          const float a0 = code(y & 255u) * f0, b0 = code((y >> 8) & 255u) * f0, a1 = code((y >> 16) & 255u) * f1, b1 = code(y >> 24) * f1;
#pragma unroll
          for (int h = 0; h < QH; h++) {
            o[h * S::DU + 2 * i] = fmaf(s[b][h][0], a0, fmaf(s[b][h][1], a1, o[h * S::DU + 2 * i]));
            o[h * S::DU + 2 * i + 1] = fmaf(s[b][h][0], b0, fmaf(s[b][h][1], b1, o[h * S::DU + 2 * i + 1]));
          }
        }
      }
#pragma unroll
    for (int n = 0; n < S::N; n++) {
      const float r = reduce_scatter(o + 32 * n);
      part[((size_t)w * (HD / S::DU) + d / S::DU) * 32 * S::N + 32 * n + lane] = r;
    }
  }
}

template <class S>
void scan8_as(const unsigned char *A, int T, const Work &w, const float *q, half *out, float *lse, cudaStream_t st) {
  using M = QwenS<S::BW, 4, S::DU>;                                                                  // norm and merge only look at the number of heads and the shape of the partial sums
  const int nb = (T + P - 1) / P, nc = (nb + S::BW - 1) / S::BW, warps = G * nc, per = 8;
  scan8<S><<<(warps + per - 1) / per, per * 32, 0, st>>>(A, q, w.ml, w.part, nb, nc, T);
  norm_lse<M><<<G * QH, 256, 0, st>>>(w.ml, w.wgt, lse, nc);
  merge<M><<<G * (HD / S::DU) * S::N, 256, 0, st>>>(w.part, w.wgt, out, nc);
}
constexpr int N8 = 13;
const char *V8[N8] = {"1,8,16", "1,16,16", "2,8,16", "2,16,16", "3,8,16", "4,8,16", "5,4,8", "6,4,8", "7,4,8", "8,4,8", "10,4,4", "12,2,4", "14,2,4"};
void launch8(int v, const unsigned char *A, int T, const Work &w, const float *q, half *out, float *lse, cudaStream_t st) {
  switch (v) {
    case 0: scan8_as<Shape8<1, 8, 16>>(A, T, w, q, out, lse, st); break;
    case 1: scan8_as<Shape8<1, 16, 16>>(A, T, w, q, out, lse, st); break;
    case 2: scan8_as<Shape8<2, 8, 16>>(A, T, w, q, out, lse, st); break;
    case 3: scan8_as<Shape8<2, 16, 16>>(A, T, w, q, out, lse, st); break;
    case 4: scan8_as<Shape8<3, 8, 16>>(A, T, w, q, out, lse, st); break;
    case 5: scan8_as<Shape8<4, 8, 16>>(A, T, w, q, out, lse, st); break;
    case 6: scan8_as<Shape8<5, 4, 8>>(A, T, w, q, out, lse, st); break;
    case 7: scan8_as<Shape8<6, 4, 8>>(A, T, w, q, out, lse, st); break;
    case 8: scan8_as<Shape8<7, 4, 8>>(A, T, w, q, out, lse, st); break;
    case 9: scan8_as<Shape8<8, 4, 8>>(A, T, w, q, out, lse, st); break;
    case 10: scan8_as<Shape8<10, 4, 4>>(A, T, w, q, out, lse, st); break;
    case 11: scan8_as<Shape8<12, 2, 4>>(A, T, w, q, out, lse, st); break;
    case 12: scan8_as<Shape8<14, 2, 4>>(A, T, w, q, out, lse, st); break;
  }
}
double value_of(unsigned char c) { const int e = (c >> 3) & 15, m = c & 7; const double v = e ? ldexp(1. + m / 8., e - 7) : ldexp(m / 8., -6); return c & 128 ? -v : v; }

bool check8(int T) {                                                                                 // against double precision
  std::mt19937 r(T);
  const int nb = (T + P - 1) / P;
  const size_t bytes = (size_t)(G * nb + 128) * BLK;
  std::vector<unsigned char> A(bytes, 0);
  for (size_t b = 0; b < (size_t)G * nb; b++)
    for (size_t i = 0; i < BLK; i++) A[b * BLK + i] = i < 256 * 128 ? (unsigned char)(r() % 255 == 127 ? 0 : (r() & 0x80) | (r() % 127)) : (unsigned char)(117 + r() % 4);      // codes up to 2^8, scales 2^-10 .. 2^-7
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> q((size_t)NQ + 64 * HD * QH, 0.f);
  for (int i = 0; i < NQ; i++) q[i] = nd(r) * 0.2f;
  auto at = [&](int g, int t, int row, bool val) {                                                   // row: 0 .. 255
    const unsigned char *blk = A.data() + ((size_t)g * nb + t / P) * BLK;
    const int p = t % P, in = (p / 2) * 4 + (p % 2) * 2;
    const unsigned char c = blk[(size_t)((val ? 128 : 0) + row / 2) * 128 + in + row % 2], e = blk[(size_t)((val ? 260 : 256) + row / 64) * 128 + in + row / 32 % 2];
    return value_of(c) * ldexp(1., e - 127);
  };
  std::vector<double> want((size_t)NQ), lse(G * QH);
  double big = 0;
  for (int g = 0; g < G; g++)
    for (int h = 0; h < QH; h++) {
      std::vector<double> s(T);
      double m = -1e300, l = 0;
      for (int t = 0; t < T; t++) { double x = 0; for (int d = 0; d < HD; d++) x += q[(g * QH + h) * HD + d] * at(g, t, d, false); s[t] = x; m = std::max(m, x); }
      for (double &x : s) { x = exp(x - m); l += x; }
      lse[g * QH + h] = m + log(l);
      for (int d = 0; d < HD; d++) { double o = 0; for (int t = 0; t < T; t++) o += s[t] / l * at(g, t, d, true); want[(g * QH + h) * HD + d] = o; big = std::max(big, fabs(o)); }
    }
  unsigned char *dA; float *dq, *dl; half *dout;
  CK(cudaMalloc(&dA, bytes)); CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dl, G * QH * 4)); CK(cudaMalloc(&dout, (NQ + 4096) * 2));
  CK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
  Work w = make_work(T + 1024);
  bool ok = true;
  for (int v = 0; v < N8; v++) {
    launch8(v, dA, T, w, dq, dout, dl, 0);
    CK(cudaDeviceSynchronize());
    std::vector<half> out(NQ); std::vector<float> ls(G * QH);
    CK(cudaMemcpy(out.data(), dout, NQ * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ls.data(), dl, G * QH * 4, cudaMemcpyDeviceToHost));
    double worst = 0, wl = 0;
    for (int i = 0; i < NQ; i++) worst = std::max(worst, fabs(__half2float(out[i]) - want[i]));
    for (int i = 0; i < G * QH; i++) wl = std::max(wl, fabs(ls[i] - lse[i]));
    const bool good = worst <= 1.5e-3 * big && wl < 1e-4 * (1 + fabs(lse[0]));
    printf("check fp8 %-8s T %6d  largest error %.1e of %.3f, log sum %.1e  %s\n", V8[v], T, worst, big, wl, good ? "ok" : "WRONG");
    ok &= good;
  }
  for (void *x : {(void *)dA, (void *)dq, (void *)dl, (void *)dout, (void *)w.ml, (void *)w.part, (void *)w.wgt}) CK(cudaFree(x));
  return ok;
}

void sweep8(FILE *f, bool &first) {
  Server S;
  std::vector<int> Ts = {64, 1024, 2048, 3072};
  for (int T = 4096; T <= 262144; T += T < 16384 ? 2048 : T < 131072 ? 4096 : 16384) Ts.push_back(T);
  for (int T : Ts) {
    const int nb = (T + P - 1) / P, layers = (int)std::min<long long>(LAYERS, std::max<long long>(3, (256ll << 20) / (T * 2112ll)));
    std::vector<unsigned char *> s;
    for (int l = 0; l < layers; l++) {
      unsigned char *a;
      CK(cudaMalloc(&a, (size_t)(G * nb + 128) * BLK)); CK(cudaMemset(a, 0x75, (size_t)(G * nb + 128) * BLK));         // codes 13 * 2^4.., exponents 2^-10: every value the same, the time does not depend on it
      s.push_back(a);
    }
    for (int v = 0; v < N8; v++) {
      if (T < 56000 ? v > 8 : v < 4) continue;
      std::vector<double> t;
      for (int i = 0; i < 300; i++) {
        const double t0 = now();
        unpack<<<G * QH, HD, 0, S.st>>>(S.in, S.q);
        launch8(v, s[i % layers], T, S.w, S.q, S.out, S.outl, S.st);
        CK(cudaStreamSynchronize(S.st));
        t.push_back((now() - t0) * 1e6);
      }
      put(f, first, fmt("\"part\": \"server, KV in FP8: query in host memory to answer in host memory\", \"positions\": %d, \"variant\": \"%s\"", T, V8[v]), stat(t, 50));
    }
    for (auto *a : s) CK(cudaFree(a));
  }
}

int main(int argc, char **argv) {
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  bool ok = true;
  for (int T : {1, 65, 3000, 9000}) ok &= check8(T);
  if (!ok) { printf("CHECKS FAILED\n"); return 1; }
  printf("all checks passed\n");
  if (argc < 3 || strcmp(argv[1], "sweep")) return 0;
  cudaDeviceProp pr;
  CK(cudaGetDeviceProperties(&pr, 0));
  FILE *f = fopen(argv[2], "w");
  fprintf(f, "{\"what\": \"KV server on one GPU, Qwen3.8-27B's cache in FP8 (gpu/scan_fp8.cu)\", \"device\": \"%s\", \"job\": \"%s\", \"rows\": [", pr.name, getenv("SLURM_JOB_ID") ? getenv("SLURM_JOB_ID") : "");
  bool first = true;
  sweep8(f, first);
  fprintf(f, "\n]}\n");
  fclose(f);
  return 0;
}
