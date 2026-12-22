// split_run.cu -- one decode step whose KV cache is kept in two places, really coupled: two processes, two machines' worth of state, real messages, real scans.
//
//   rank 0, the FRONT, has everything except the KV that does not fit: it makes the query of a layer, scans its own positions, merges the two partial answers.
//   rank 1, the KV SERVER, has the other positions on its own GPU: it waits for a query, scans, answers.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c split_run.cu && CC split_run.o -o split_run -L$CUDA_HOME/lib64 -lcudart
//   srun -n 2 ... ./split_run echo  out.json            G3:  what a round trip costs, hop by hop
//   srun -n 2 ... ./split_run parts out.json            G4a: the parts alone; analysis/g4a_predict.py makes the predictions from this file only
//   srun -n 2 ... ./split_run run   out.json [wafer]    G4a: the coupled step in every placement, with an added delay per crossing;  `wafer`: the front is a clock that replays measured CS-3 times (G4b)
//
// Shapes of Qwen3.8-27B's full attention: 24 query heads, 4 KV heads, 256 dimensions, f16, 4,096 B per position and layer; 16 layers, each with its own cache.  Caches and weights are pseudo random:
// this tests time and arithmetic, not a language model.  The query of a layer depends on the merged answer of the layer before, so nothing can overlap that could not in a real model.
// "Everything else" of the front is a matrix-vector product over 160 MB, about 0.11 ms on an A100, which is what the wafer needs per full-attention layer for everything but the scan.
#define SCAN_NO_MAIN
#include "scan_kernel.cu"

#include <cstdarg>

#include <mpi.h>
#include <unistd.h>

constexpr int G = 4, QH = 6, HD = 256, NQ = G * QH * HD, LAYERS = 16;      // NQ = 6,144 values of a query or an answer
constexpr int COLS = 13056;                                              // of the stand-in weight matrix, NQ x COLS f16 = 160 MB
constexpr int MSG_Q = NQ * 2, MSG_A = NQ * 2 + G * QH * 4;               // 12,288 B out, 12,384 B back (f16 answer and one f32 per head, the log of the sum of weights)
constexpr int WARPS_SPARE = 8;

// ---- pseudo random numbers that depend only on what they are for, so that two GPUs can hold two halves of one cache
__host__ __device__ inline unsigned mix(unsigned long long x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return (unsigned)((x ^ (x >> 31)) >> 16);
}
__device__ float normal(unsigned long long key) {
  const float u = (mix(key * 2 + 0x9e3779b97f4a7c15ull) + 1.f) * 2.3283064e-10f, v = mix(key * 2 + 1 + 0x9e3779b97f4a7c15ull) * 2.3283064e-10f;
  return sqrtf(-2.f * logf(fminf(u, 1.f))) * cosf(6.2831853f * v);
}
__global__ void fill_cache(half *A, int layer, int g, int first, int nb) {                           // one block per cache block of one group
  const int b = blockIdx.x;
  for (int i = threadIdx.x; i < 512 * P; i += blockDim.x) {
    const int row = i / P, p = i % P;
    A[((size_t)g * nb + b) * 512 * P + i] = __float2half(normal((((unsigned long long)layer * G + g) * 512 + row) * 1048576ull + first + b * P + p));
  }
}
__global__ void fill_weights(half *W, int layer) {
  for (int c = threadIdx.x; c < COLS; c += blockDim.x) W[(size_t)blockIdx.x * COLS + c] = __float2half(normal((1ull << 50) + ((unsigned long long)layer * NQ + blockIdx.x) * COLS + c));
}

// ---- kernels around the scan
template <class S>                                                                                   // `norm` of scan_kernel.cu without a sink, and with log(sum of weights) per head
__global__ void norm_lse(const float *__restrict__ ml, float *__restrict__ wgt, float *__restrict__ lse, int nc) {
  __shared__ float sh[8];
  const int g = blockIdx.x / S::Q, h = blockIdx.x % S::Q, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const float *mg = ml + (size_t)g * nc * S::Q * 2;
  float m = -INFINITY;
  for (int c = threadIdx.x; c < nc; c += blockDim.x) m = fmaxf(m, mg[(c * S::Q + h) * 2]);
  for (int j = 16; j > 0; j >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, j));
  if (lane == 0) sh[warp] = m;
  __syncthreads();
  for (int j = 0; j < 8; j++) m = fmaxf(m, sh[j]);
  float l = 0.f;
  for (int c = threadIdx.x; c < nc; c += blockDim.x) l += expf(mg[(c * S::Q + h) * 2] - m) * mg[(c * S::Q + h) * 2 + 1];
  for (int j = 16; j > 0; j >>= 1) l += __shfl_xor_sync(0xffffffffu, l, j);
  __syncthreads();
  if (lane == 0) sh[warp] = l;
  __syncthreads();
  l = 0.f;
  for (int j = 0; j < 8; j++) l += sh[j];
  for (int c = threadIdx.x; c < nc; c += blockDim.x) wgt[((size_t)g * nc + c) * S::Q + h] = expf(mg[(c * S::Q + h) * 2] - m) / l;
  if (threadIdx.x == 0) lse[g * S::Q + h] = m + logf(l);
}
__global__ void unpack(const half *__restrict__ q16, float *__restrict__ q) {                        // message (pinned host memory) -> device, f32
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  q[i] = __half2float(q16[i]);
}
__global__ void pack(const float *__restrict__ q, half *__restrict__ q16) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  q16[i] = __float2half(q[i]);
}
// the two partial answers -> the attended value.  a null pointer is an absent part
__global__ void combine(const half *__restrict__ o0, const float *__restrict__ l0, const half *__restrict__ o1, const float *__restrict__ l1, float *__restrict__ x) {
  const int h = blockIdx.x, i = h * HD + threadIdx.x;
  float w1 = o0 ? 0.f : 1.f;
  if (o0 && o1) w1 = 1.f / (1.f + expf(l0[h] - l1[h]));
  x[i] = (o0 ? (1.f - w1) * __half2float(o0[i]) : 0.f) + (o1 ? w1 * __half2float(o1[i]) : 0.f);
}
// the stand-in for the rest of the layer: q = W x', scaled so that the scores have a standard deviation of about 2.4
__global__ void rest(const half *__restrict__ W, const float *__restrict__ x, float *__restrict__ q) {
  const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const half2 *w = reinterpret_cast<const half2 *>(W + (size_t)r * COLS) + lane;
  float y = 0.f;
  for (int c = 0; c < COLS; c += 64 * 4) {
    half2 v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = w[(c + 64 * k) / 2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f = __half22float2(v[k]);
      const int j = c + 64 * k + 2 * lane;
      y = fmaf(f.x, 4.f * x[j % NQ] + ((j * 37) % 64 < 32 ? 1.f : -1.f), fmaf(f.y, 4.f * x[(j + 1) % NQ] + ((j * 37 + 37) % 64 < 32 ? 1.f : -1.f), y));
    }
  }
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) y += __shfl_xor_sync(0xffffffffu, y, j);
  if (lane == 0) q[r] = y * (0.125f / 114.263f);                                                     // 1 / sqrt(COLS), 2 / sqrt(HD)
}
__global__ void nothing() {}
// a kernel that stays on the GPU and answers messages by itself: waits for *flag == turn, reads the message from host memory, writes an answer of the same kind, sets *done
__global__ void standing(volatile unsigned *flag, volatile unsigned *done, const unsigned *in, unsigned *out, int words_in, int words_out, int turns) {
  for (int t = 1; t <= turns; t++) {
    if (threadIdx.x == 0) while (*flag != (unsigned)t) {}
    __syncthreads();
    unsigned s = 0;
    for (int i = threadIdx.x; i < words_in; i += blockDim.x) s += ((volatile const unsigned *)in)[i];
    for (int i = threadIdx.x; i < words_out; i += blockDim.x) out[i] = s + i + t;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { *done = t; __threadfence_system(); }
  }
}

// ---- one side's share of one layer's cache
struct Slice { int T = 0, nb = 0; half *A = nullptr; };
struct Work { float *ml, *part, *wgt; };
Slice make_slice(int layer, int first, int T) {
  Slice s;
  s.T = T; s.nb = (T + P - 1) / P;
  if (!T) return s;
  CK(cudaMalloc(&s.A, (size_t)(G * s.nb + WARPS_SPARE * 8) * 512 * P * 2));
  for (int g = 0; g < G; g++) fill_cache<<<s.nb, 256>>>(s.A, layer, g, first, s.nb);
  CK(cudaDeviceSynchronize());
  return s;
}
void drop(std::vector<Slice> &v) { for (auto &s : v) if (s.A) CK(cudaFree(s.A)); v.clear(); }
template <class S>
void scan_as(const Slice &s, const Work &w, const float *q, half *out, float *lse, cudaStream_t st) {
  const int nc = (s.nb + S::BW - 1) / S::BW, warps = G * nc, per = 8;
  scan<S><<<(warps + per - 1) / per, per * 32, 0, st>>>(s.A, q, w.ml, w.part, s.nb, nc, s.T);
  norm_lse<S><<<G * S::Q, 256, 0, st>>>(w.ml, w.wgt, lse, nc);
  merge<S><<<G * (S::HDV / S::DU) * S::N, 256, 0, st>>>(w.part, w.wgt, out, nc);
}
// A warp of BW blocks scans 64 BW positions; one block of 8 warps fits a multiprocessor, so 108 x 8 x 64 BW / 4 positions run at once and one more costs a whole second round.
// Many numbers of blocks per warp keep the curve smooth.  DK, DU: rows loaded together, as many as the 255 registers allow
constexpr int NVAR = 12;
const char *VAR[NVAR] = {"1,16,16", "2,16,16", "3,8,16", "4,8,16", "5,8,8", "6,8,8", "7,8,8", "8,8,8", "8,4,4", "10,4,4", "12,4,4", "14,2,4"};
const int VAR_BW[NVAR] = {1, 2, 3, 4, 5, 6, 7, 8, 8, 10, 12, 14};
void scan_variant(int v, const Slice &s, const Work &w, const float *q, half *out, float *lse, cudaStream_t st) {
  switch (v) {
    case 0: scan_as<QwenS<1, 16, 16>>(s, w, q, out, lse, st); break;
    case 1: scan_as<QwenS<2, 16, 16>>(s, w, q, out, lse, st); break;
    case 2: scan_as<QwenS<3, 8, 16>>(s, w, q, out, lse, st); break;
    case 3: scan_as<QwenS<4, 8, 16>>(s, w, q, out, lse, st); break;
    case 4: scan_as<QwenS<5, 8, 8>>(s, w, q, out, lse, st); break;
    case 5: scan_as<QwenS<6, 8, 8>>(s, w, q, out, lse, st); break;
    case 6: scan_as<QwenS<7, 8, 8>>(s, w, q, out, lse, st); break;
    case 7: scan_as<QwenS<8, 8, 8>>(s, w, q, out, lse, st); break;
    case 8: scan_as<QwenS<8, 4, 4>>(s, w, q, out, lse, st); break;
    case 9: scan_as<QwenS<10, 4, 4>>(s, w, q, out, lse, st); break;
    case 10: scan_as<QwenS<12, 4, 4>>(s, w, q, out, lse, st); break;
    case 11: scan_as<QwenS<14, 2, 4>>(s, w, q, out, lse, st); break;
  }
}
bool check_variants() {
  bool ok = true;
  for (int T : {65, 3000, 9000})
    ok &= check<QwenS<3, 8, 16>>("bw 3", 4, T, false) & check<QwenS<5, 8, 8>>("bw 5", 4, T, false) & check<QwenS<6, 8, 8>>("bw 6", 4, T, false) & check<QwenS<7, 8, 8>>("bw 7", 4, T, false)
          & check<QwenS<8, 8, 8>>("bw 8", 4, T, false) & check<QwenS<10, 4, 4>>("bw 10", 4, T, false) & check<QwenS<12, 4, 4>>("bw 12", 4, T, false) & check<QwenS<14, 2, 4>>("bw 14", 4, T, false);
  return ok;
}
// the fastest variant at this size (g2-sweep-40-002).  The coupled runs of 4 December (g4a-001, g4b-001) used an older choice of three variants, see git at 6d3de8c
void launch_scan(const Slice &s, const Work &w, const float *q, half *out, float *lse, cudaStream_t st) {
  const int T = s.T;
  scan_variant(T < 13500 ? 0 : T < 27500 ? 1 : T < 41400 ? 2 : T < 55200 ? 3 : T < 69000 ? 4 : T < 82900 ? 5 : T < 110500 ? 8 : 9, s, w, q, out, lse, st);
}
Work make_work(int T) {
  Work w;
  const size_t warps = (size_t)G * ((T + P - 1) / P) + 64;
  CK(cudaMalloc(&w.ml, warps * QH * 8)); CK(cudaMalloc(&w.part, warps * (HD / 4 + 1) * 32 * 4 * 4)); CK(cudaMalloc(&w.wgt, warps * QH * 4));
  return w;
}
template <class T> T *pinned(size_t bytes) { void *p; CK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped)); memset(p, 0, bytes); return (T *)p; }
void wait_us(double us) { if (us <= 0) return; const double e = now() + us * 1e-6; while (now() < e) {} }
void wait_until(double t) { while (now() < t) {} }
struct Stat { double med, p10, p90, p99, mean; };
Stat stat(std::vector<double> v, int skip = 0) {                                                     // microseconds
  v.erase(v.begin(), v.begin() + skip);
  double m = 0;
  for (double x : v) m += x;
  m /= v.size();
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * v.size()))]; };
  return {at(.5), at(.1), at(.9), at(.99), m};
}
void put(FILE *f, bool &first, const std::string &head, const Stat &s) {
  fprintf(f, "%s\n  {%s, \"median_us\": %.2f, \"p10_us\": %.2f, \"p90_us\": %.2f, \"p99_us\": %.2f, \"mean_us\": %.2f}", first ? "" : ",", head.c_str(), s.med, s.p10, s.p90, s.p99, s.mean);
  fflush(f);
  first = false;
  printf("%-110s median %9.2f  p10 %9.2f  p90 %9.2f  p99 %9.2f\n", head.c_str(), s.med, s.p10, s.p90, s.p99);
  fflush(stdout);
}
std::string fmt(const char *f, ...) { char b[512]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b; }

// ---- the two sides of a coupled run
struct Config { int N, n, k, c; double delay; int tokens; };                                          // layers, context, whole layers on the front, positions of the others on the front
struct Front {
  std::vector<half *> W;
  float *q, *x, *l0;
  half *o0, *q16, *ans;                                                                               // o0 device; q16 and ans pinned
  float *ansl;
  Work w;
  cudaStream_t st;
  cudaEvent_t ev;
  Front() {
    for (int l = 0; l < LAYERS; l++) {
      half *m;
      CK(cudaMalloc(&m, (size_t)NQ * COLS * 2));
      fill_weights<<<NQ, 256>>>(m, l);
      W.push_back(m);
    }
    CK(cudaMalloc(&q, (NQ + 64 * HD * QH) * 4)); CK(cudaMemset(q, 0, (NQ + 64 * HD * QH) * 4));
    CK(cudaMalloc(&x, NQ * 4)); CK(cudaMemset(x, 0, NQ * 4));
    CK(cudaMalloc(&l0, G * QH * 4)); CK(cudaMalloc(&o0, (NQ + 4096) * 2));
    q16 = pinned<half>(MSG_Q); ans = pinned<half>(MSG_A); ansl = (float *)(ans + NQ);
    w = make_work(131072);
    CK(cudaStreamCreate(&st)); CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  }
  void merge_part(int own, int other) { combine<<<G * QH, HD, 0, st>>>(own ? o0 : nullptr, l0, other ? ans : nullptr, ansl, x); }
  void make_query(int l) { rest<<<NQ / 8, 256, 0, st>>>(W[l], x, q); }
  void send_ready() { pack<<<G * QH, HD, 0, st>>>(q, q16); CK(cudaEventRecord(ev, st)); }
  void wait_event() { while (cudaEventQuery(ev) == cudaErrorNotReady) {} }
};
struct Server {
  half *in, *out;
  float *outl, *q;
  Work w;
  cudaStream_t st;
  Server() {
    in = pinned<half>(MSG_Q); out = pinned<half>(MSG_A + 8192); outl = (float *)(out + NQ);
    CK(cudaMalloc(&q, (NQ + 64 * HD * QH) * 4)); CK(cudaMemset(q, 0, (NQ + 64 * HD * QH) * 4));
    w = make_work(131072);
    CK(cudaStreamCreate(&st));
  }
  void answer(const Slice &s) {                                                                       // message in `in` -> answer in `out`
    unpack<<<G * QH, HD, 0, st>>>(in, q);
    launch_scan(s, w, q, out, outl, st);
    CK(cudaStreamSynchronize(st));
  }
};
// what the wafer needs for a scan of c positions [us]: the measured points of data/derived/breakeven_measured.csv, linear between them
double wafer_scan(int c, int n) {
  static const double X[] = {0, 1535, 8703, 16895, 33279, 44191}, Y[] = {17.3, 17.3, 34.1, 52.2, 87.6, 111.3};
  if (c <= 0) return 0;
  const bool bigger = c > 44352;                                                                      // a whole layer in a pool with more pages: today's deepest scan and 13.4 us more (ASSUMED, see analysis/placement.py)
  const double d = std::min(c, 44191);
  for (int i = 1; i < 6; i++) if (d <= X[i]) return Y[i - 1] + (Y[i] - Y[i - 1]) * (d - X[i - 1]) / (X[i] - X[i - 1]) + (bigger ? 13.4 : 0);
  return Y[5] + (bigger ? 13.4 : 0);
}
constexpr double WAFER_REST = 1761.5 / LAYERS;                                                        // everything else of a token, per full-attention layer [us]

std::vector<double> front_run(Front &F, const Config &C, const std::vector<Slice> &own, bool wafer, std::vector<double> *path, std::vector<float> *final_x) {
  std::vector<double> t;
  MPI_Status s;
  const int cross = C.N - C.k;
  for (int tok = 0; tok < C.tokens; tok++) {
    const double t0 = now();
    double p = 0;
    for (int l = 0; l < C.N; l++) {
      const bool whole = l < C.k;                                                                     // the first k layers stay whole
      if (wafer) {
        wait_us(WAFER_REST);
        const double end = now() + wafer_scan(whole ? C.n : C.c, C.n) * 1e-6;
        if (!whole) {
          const double a = now();
          wait_us(C.delay / 2);
          MPI_Send(F.q16, MSG_Q, MPI_BYTE, 1, l, MPI_COMM_WORLD);
          MPI_Recv(F.ans, MSG_A, MPI_BYTE, 1, l, MPI_COMM_WORLD, &s);
          wait_us(C.delay / 2);
          p += now() - a;
        }
        wait_until(end);
        continue;
      }
      if (l || tok) F.merge_part(l ? (l - 1 < C.k || C.c > 0) : (C.k == C.N || C.c > 0), l ? l - 1 >= C.k : C.k < C.N);
      F.make_query(l);
      if (!whole) F.send_ready();
      if (own[l].T) launch_scan(own[l], F.w, F.q, F.o0, F.l0, F.st);
      if (!whole) {
        F.wait_event();
        const double a = now();
        wait_us(C.delay / 2);
        MPI_Send(F.q16, MSG_Q, MPI_BYTE, 1, l, MPI_COMM_WORLD);
        MPI_Recv(F.ans, MSG_A, MPI_BYTE, 1, l, MPI_COMM_WORLD, &s);
        wait_us(C.delay / 2);
        p += now() - a;
      }
    }
    if (!wafer) CK(cudaStreamSynchronize(F.st));
    t.push_back((now() - t0) * 1e6);
    if (path && cross) path->push_back(p * 1e6 / cross);
  }
  if (!wafer && final_x) {                                                                            // the attended value of the last layer: depends on every answer before it
    F.merge_part(C.k == C.N || C.c > 0, C.k < C.N);
    CK(cudaStreamSynchronize(F.st));
    final_x->resize(NQ);
    CK(cudaMemcpy(final_x->data(), F.x, NQ * 4, cudaMemcpyDeviceToHost));
  }
  return t;
}
void server_run(Server &S, const Config &C, const std::vector<Slice> &mine) {
  MPI_Status s;
  for (int tok = 0; tok < C.tokens; tok++)
    for (int l = C.k; l < C.N; l++) {
      MPI_Recv(S.in, MSG_Q, MPI_BYTE, 0, l, MPI_COMM_WORLD, &s);
      S.answer(mine[l]);
      MPI_Send(S.out, MSG_A, MPI_BYTE, 0, l, MPI_COMM_WORLD);
    }
}

// ---- G3
void echo(int rank, FILE *f, bool &first) {
  const int sizes[][2] = {{8, 8}, {1024, 1024}, {4096, 4096}, {10240, 8192}, {12288, 12384}, {16384, 12384}, {36864, 36864}, {262144, 262144}, {1048576, 1048576}};
  const int reps = 3000, warm = 300;
  char *hs = pinned<char>(1 << 20), *hr = pinned<char>(1 << 20), *gs, *gr;
  CK(cudaMalloc(&gs, 1 << 20)); CK(cudaMalloc(&gr, 1 << 20)); CK(cudaMemset(gs, 1, 1 << 20));
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  MPI_Status s;
  const bool aware = getenv("MPICH_GPU_SUPPORT_ENABLED") && atoi(getenv("MPICH_GPU_SUPPORT_ENABLED"));
  volatile unsigned *flag = pinned<unsigned>(64), *done = pinned<unsigned>(64);
  // who holds the message: host memory on both sides; GPU memory on both sides; and what the server does with it
  const char *kinds[] = {"host to host, the server's CPU answers", "GPU memory to GPU memory, the server's CPU answers", "host to host, the server starts one empty kernel per message",
                         "host to host, the server's GPU reads the message and writes the answer (2 kernels)", "host to host, a kernel that stays on the server's GPU answers",
                         "GPU memory to GPU memory, the server's GPU writes the answer (1 kernel)"};
  for (int kind = 0; kind < 6; kind++) {
    if ((kind == 1 || kind == 5) && !aware) continue;
    for (auto &z : sizes) {
      const int up = z[0], down = z[1];
      if (kind >= 2 && (up > 36864 || up < 8)) continue;
      const bool gpu = kind == 1 || kind == 5;
      char *snd = gpu ? gs : hs, *rcv = gpu ? gr : hr;
      std::vector<double> t;
      *flag = *done = 0;
      MPI_Barrier(MPI_COMM_WORLD);
      if (rank == 0) {
        for (int i = 0; i < reps + warm; i++) {
          const double a = now();
          MPI_Send(snd, up, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
          MPI_Recv(rcv, down, MPI_BYTE, 1, 0, MPI_COMM_WORLD, &s);
          t.push_back((now() - a) * 1e6);
        }
        put(f, first, fmt("\"what\": \"%s\", \"bytes_out\": %d, \"bytes_back\": %d", kinds[kind], up, down), stat(t, warm));
      } else {
        if (kind == 4) standing<<<1, 256, 0, st>>>(flag, done, (unsigned *)rcv, (unsigned *)snd, up / 4, down / 4, reps + warm);
        for (int i = 0; i < reps + warm; i++) {
          MPI_Recv(rcv, up, MPI_BYTE, 0, 0, MPI_COMM_WORLD, &s);
          if (kind == 2) { nothing<<<1, 32, 0, st>>>(); CK(cudaStreamSynchronize(st)); }
          if (kind == 3) {
            unpack<<<std::max(1, up / 512), 256, 0, st>>>((half *)rcv, (float *)gs);
            pack<<<std::max(1, down / 512), 256, 0, st>>>((float *)gs, (half *)snd);
            CK(cudaStreamSynchronize(st));
          }
          if (kind == 4) { *flag = i + 1; while (*done != (unsigned)(i + 1)) {} }
          if (kind == 5) { pack<<<std::max(1, down / 512), 256, 0, st>>>((float *)rcv, (half *)snd); CK(cudaStreamSynchronize(st)); }
          MPI_Send(snd, down, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
        }
        CK(cudaStreamSynchronize(st));
      }
    }
  }
}

// ---- G4a
constexpr int CAP = 44352;                                                                            // positions per layer that fit on the wafer when every layer gets the same
int leftover(int n, int k) { const long long left = (long long)LAYERS * CAP - (long long)k * n; return k < LAYERS ? (int)(left / (LAYERS - k) / P * P) : 0; }
const int CONTEXTS[] = {65536, 130048};
struct Placement { const char *name; int k, c; };
std::vector<Placement> placements(int n) {
  const int k = (int)((long long)LAYERS * CAP / n);
  return {{"all on the server", 0, 0}, {"by position", 0, CAP}, {"whole layers", k, 0}, {"mix", k, leftover(n, k)}};
}

void parts(int rank, FILE *f, bool &first) {
  const int tokens = 60, skip = 10;
  std::vector<int> fronts, servers;                                                                   // slice sizes that the placements need
  for (int n : CONTEXTS)
    for (auto &p : placements(n)) {
      if (p.k) fronts.push_back(n);
      if (p.c) fronts.push_back(p.c);
      servers.push_back(n - p.c);
    }
  for (auto v : {&fronts, &servers}) { std::sort(v->begin(), v->end()); v->erase(std::unique(v->begin(), v->end()), v->end()); }
  if (rank == 0) {
    Front F;
    CK(cudaDeviceSynchronize());
    std::vector<double> a, b;
    for (int i = 0; i < tokens * LAYERS; i++) {                                                       // a crossing layer up to "the CPU sees the query"
      const double t0 = now();
      F.merge_part(1, 1); F.make_query(i % LAYERS); F.send_ready(); F.wait_event();
      a.push_back((now() - t0) * 1e6);
    }
    put(f, first, "\"part\": \"front: merge, rest of the layer, query to host memory, seen by the CPU\"", stat(a, skip * LAYERS));
    for (int i = 0; i < tokens; i++) {                                                                // the same for a layer that stays whole: nobody waits
      const double t0 = now();
      for (int l = 0; l < LAYERS; l++) { F.merge_part(1, 0); F.make_query(l); }
      CK(cudaStreamSynchronize(F.st));
      b.push_back((now() - t0) * 1e6 / LAYERS);
    }
    put(f, first, "\"part\": \"front: merge, rest of the layer, pipelined\"", stat(b, skip));
    for (int T : fronts) {
      std::vector<Slice> s;
      for (int l = 0; l < LAYERS; l++) s.push_back(make_slice(l, 0, T));
      std::vector<double> t;
      for (int i = 0; i < tokens; i++) {
        const double t0 = now();
        for (int l = 0; l < LAYERS; l++) launch_scan(s[l], F.w, F.q, F.o0, F.l0, F.st);
        CK(cudaStreamSynchronize(F.st));
        t.push_back((now() - t0) * 1e6 / LAYERS);
      }
      put(f, first, fmt("\"part\": \"front: own scan, pipelined\", \"positions\": %d", T), stat(t, skip));
      drop(s);
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 1) {                                                                                    // this rank alone; its rows go to rank 0 as text
    Server S;
    std::vector<double> sums;
    for (int T : servers) {
      std::vector<Slice> s;
      for (int l = 0; l < LAYERS; l++) s.push_back(make_slice(l, 0, T));
      std::vector<double> t;
      for (int i = 0; i < tokens * LAYERS; i++) { const double t0 = now(); S.answer(s[i % LAYERS]); t.push_back((now() - t0) * 1e6); }
      const Stat r = stat(t, skip * LAYERS);
      double m[6] = {(double)T, r.med, r.p10, r.p90, r.p99, r.mean};
      MPI_Send(m, 6, MPI_DOUBLE, 0, 7, MPI_COMM_WORLD);
      drop(s);
    }
  } else
    for (size_t i = 0; i < servers.size(); i++) {
      double m[6];
      MPI_Status s;
      MPI_Recv(m, 6, MPI_DOUBLE, 1, 7, MPI_COMM_WORLD, &s);
      put(f, first, fmt("\"part\": \"server: query in host memory to answer in host memory\", \"positions\": %d", (int)m[0]), Stat{m[1], m[2], m[3], m[4], m[5]});
    }
  MPI_Barrier(MPI_COMM_WORLD);
  half *a = pinned<half>(MSG_A), *b = pinned<half>(MSG_A);
  std::vector<double> t;
  MPI_Status s;
  for (int i = 0; i < 5000; i++)
    if (rank == 0) {
      const double t0 = now();
      MPI_Send(a, MSG_Q, MPI_BYTE, 1, 1, MPI_COMM_WORLD); MPI_Recv(b, MSG_A, MPI_BYTE, 1, 1, MPI_COMM_WORLD, &s);
      t.push_back((now() - t0) * 1e6);
    } else { MPI_Recv(a, MSG_Q, MPI_BYTE, 0, 1, MPI_COMM_WORLD, &s); MPI_Send(b, MSG_A, MPI_BYTE, 0, 1, MPI_COMM_WORLD); }
  if (rank == 0) put(f, first, "\"part\": \"channel: query out, answer back, no GPU\"", stat(t, 500));
}

void coupled(int rank, FILE *f, bool &first, bool wafer) {
  const double delays[] = {0, 20, 50, 100, 200, 500, 1000};
  Front *F = rank == 0 ? new Front : nullptr;
  Server *S = rank == 1 ? new Server : nullptr;
  for (int n : CONTEXTS) {
    std::vector<float> want, got;
    if (rank == 0 && !wafer) {                                                                        // reference: the whole cache on the front, no server
      std::vector<Slice> own;
      for (int l = 0; l < LAYERS; l++) own.push_back(make_slice(l, 0, n));
      CK(cudaMemset(F->x, 0, NQ * 4));
      const Config C{LAYERS, n, LAYERS, 0, 0, 120};
      put(f, first, fmt("\"context\": %d, \"placement\": \"one GPU, nothing split\", \"whole_layers\": %d, \"front_positions\": 0, \"delay_us\": 0, \"largest_difference\": 0", n, LAYERS),
          stat(front_run(*F, C, own, false, nullptr, &want), 20));
      drop(own);
    }
    for (auto &p : placements(n)) {
      std::vector<Slice> mine;
      for (int l = 0; l < LAYERS; l++)
        if (rank == 0) mine.push_back(wafer ? Slice{} : make_slice(l, 0, l < p.k ? n : p.c));
        else mine.push_back(l < p.k ? Slice{} : make_slice(l, p.c, n - p.c));
      for (double d : delays) {
        const Config C{LAYERS, n, p.k, p.c, d, 120};
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 1) { server_run(*S, C, mine); continue; }
        std::vector<double> path;
        if (!wafer) CK(cudaMemset(F->x, 0, NQ * 4));
        const auto t = front_run(*F, C, mine, wafer, &path, wafer ? nullptr : &got);
        double worst = 0, big = 0;
        if (!wafer) for (int i = 0; i < NQ; i++) { worst = std::max(worst, (double)fabsf(got[i] - want[i])); big = std::max(big, (double)fabsf(want[i])); }
        put(f, first, fmt("\"context\": %d, \"placement\": \"%s\", \"whole_layers\": %d, \"front_positions\": %d, \"delay_us\": %g, \"largest_difference\": %.2e, \"path_us\": %.2f", n, p.name, p.k, p.c, d,
                          big > 0 ? worst / big : 0., stat(path, 20).med), stat(t, 20));
      }
      drop(mine);
    }
  }
}

// ---- the server alone on a fine grid of sizes, every number of blocks per warp: analysis/placement.py needs the curve, not two points and a line
void sweep(FILE *f, bool &first) {
  if (!check_variants()) { fprintf(stderr, "CHECKS FAILED\n"); exit(1); }
  Server S;
  std::vector<int> Ts = {64, 512, 1024, 2048, 3072};
  for (int T = 4096; T <= 131072; T += T < 16384 ? 2048 : 4096) Ts.push_back(T);
  for (int T : Ts) {
    const int layers = (int)std::min<long long>(LAYERS, std::max<long long>(3, (256ll << 20) / (T * 4096ll)));                  // more than the card's 40 MB of L2 at every size from 1,024 on
    std::vector<Slice> s;
    for (int l = 0; l < layers; l++) s.push_back(make_slice(l, 0, T));
    for (int v = 0; v < NVAR; v++) {
      std::vector<double> t;
      if (T < 56000 ? v > 8 : v < 3) continue;                                                        // hopeless at this size
      for (int i = 0; i < 300; i++) {
        const double t0 = now();
        unpack<<<G * QH, HD, 0, S.st>>>(S.in, S.q);
        scan_variant(v, s[i % layers], S.w, S.q, S.out, S.outl, S.st);
        CK(cudaStreamSynchronize(S.st));
        t.push_back((now() - t0) * 1e6);
      }
      put(f, first, fmt("\"part\": \"server: query in host memory to answer in host memory\", \"positions\": %d, \"blocks_per_warp\": %d, \"variant\": \"%s\"", T, VAR_BW[v], VAR[v]), stat(t, 50));
    }
    drop(s);
  }
}

#ifndef SPLIT_NO_MAIN                                   // scan_fp8.cu includes this file
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size, lr, dev;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc < 3 || (size != 2 && std::string(argv[1]) != "sweep")) { if (!rank) fprintf(stderr, "two ranks: split_run echo|parts|run OUT.json [wafer]\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &lr);
  CK(cudaGetDeviceCount(&dev));
  CK(cudaSetDevice(lr % dev));
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  char host[2][128] = {}, me[128];
  gethostname(me, sizeof me);
  MPI_Gather(me, 128, MPI_CHAR, host, 128, MPI_CHAR, 0, MPI_COMM_WORLD);
  const std::string mode = argv[1];
  const bool wafer = argc > 3 && !strcmp(argv[3], "wafer");
  cudaDeviceProp pr;
  CK(cudaGetDeviceProperties(&pr, lr % dev));
  FILE *f = rank == 0 ? fopen(argv[2], "w") : nullptr;
  bool first = true;
  if (f) fprintf(f, "{\"what\": \"split_run %s%s\", \"front\": \"%s\", \"server\": \"%s\", \"device\": \"%s\", \"job\": \"%s\", \"gpu_aware_mpi\": \"%s\", \"rows\": [", mode.c_str(), wafer ? " wafer clock" : "", host[0], host[1], pr.name,
                 getenv("SLURM_JOB_ID") ? getenv("SLURM_JOB_ID") : "", getenv("MPICH_GPU_SUPPORT_ENABLED") ? getenv("MPICH_GPU_SUPPORT_ENABLED") : "0");
  if (mode == "sweep" && rank == 0) sweep(f, first);
  if (mode == "echo") echo(rank, f, first);
  if (mode == "parts") parts(rank, f, first);
  if (mode == "run") coupled(rank, f, first, wafer);
  if (f) { fprintf(f, "\n]}\n"); fclose(f); }
  MPI_Finalize();
  return 0;
}
#endif
