// users_run.cu -- X2: several users at the same time.  A clock that replays the wafer (four regions, several groups of users), real messages, 1 or 4 real A100 that answer.
//
//   rank 0       the FRONT: no GPU.  Every group of users goes through the layers: wait for the region of the layer, let it compute for all users of the group, send their messages, wait for the answers, next layer
//   rank 1 ..    the SERVERS, one A100 each: user i lives on card i % cards.  Requests are started as soon as they arrive, one after the other in one stream, so a second request is queued while the first one runs
//
// What a request is (mode):
//   0 KV     shared cache: a query per user in, the scan of the n - c positions that the wafer does not hold, a partial answer and its log-sum-exp out         (one crossing per layer with a growing cache)
//   1 AFDL   whole attention layers with a growing cache: hidden vector in, projections (cuBLAS, f16), scan of all n positions, projection, hidden vector out   (the same number of crossings)
//   2 AFD    every attention layer, GPT-OSS only: as 1, and between two of them a window layer with 128 positions                                                (one crossing per layer)
//   3 KV, 4 AFDL with k whole layers: as 0 and 1, but k of the layers with a growing cache stay on the wafer completely (no crossing), spread evenly over the layers
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c users_run.cu && CC users_run.o -o users_run -L$CUDA_HOME/lib64 -lcudart -lcublas
//   srun -n 5 ... ./users_run parts x2-runs.txt parts.json        requests alone (one at a time, and one after the other without a gap), messages alone
//   srun -n 5 ... ./users_run run   x2-runs.txt run.json          the coupled runs.  Both read the same list, made by analysis/x2_users.py, which also makes the predictions from parts.json only
//
// How a request uses several cards (split):
//   0  users over cards: user i lives on card i % cards, every card needs all projection weights (X2)
//   1  heads over cards: every card has the same share of the key-value heads of EVERY user, and for AFDL the same share of the columns of the first and of the rows of the second projection (tensor parallel).  Heads are independent, so
//      nothing is exchanged between the cards: each gets its queries (KV) or the whole hidden vector (AFDL) from the front and sends back its heads' answers or its part of a sum that the front adds up (X1)
// Every request is recorded once as a CUDA graph and started with one call, as serving systems do: the attention layers of mode 1 are seven kernels, and starting them one by one takes the CPU longer than the GPU needs for a small request
// (first version, X2: started one by one).  DIRECT=1 in the environment gives the old way.
// Two nodes: the front alone on one, the servers on the other (SLURM_HOSTFILE, steps-x2-*.sh), so that the messages go over the network.
// Caches and weights are pseudo random; only times and the equality of repeated answers are tested here (the arithmetic of the split: split_run.cu, vdd/merge.py).  To save memory the layers of a group share `distinct` caches; every scan
// still reads its bytes from HBM where the real one would: all layers together are larger than the 40 MB of L2 (except for the window layers, which would lie in L2 anyway).
#define SPLIT_NO_MAIN
#include "split_run.cu"

#include <cublas_v2.h>

#include <deque>
#include <map>

#define CB(x) do { cublasStatus_t e = (x); if (e != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s:%d cublas %d\n", __FILE__, __LINE__, (int)e); exit(1); } } while (0)

struct Def { const char *name; int kvh, q, hd, rows, longs, dm, cols; int nq() const { return kvh * q * hd; } int heads() const { return kvh * q; } };
const Def DEF[2] = {{"qwen38_27b", 4, 6, 256, 512, 16, 5120, 14336}, {"gptoss20b", 8, 8, 64, 128, 12, 2880, 5120}};
constexpr int WINDOW = 128, SPARE = 128;

// ---- kernels
__global__ void fill_fast(half *A, unsigned seed) {                                                  // small f16 numbers, about uniform in +-1.7
  const size_t base = (size_t)blockIdx.x * 65536;
  for (int i = threadIdx.x; i < 65536; i += blockDim.x) A[base + i] = __float2half(((int)(mix((base + i) * 0x9e3779b97f4a7c15ull + seed) & 0xffff) - 32768) * (1.7f / 32768));
}
__global__ void scale(half *A, size_t n, float s) { for (size_t i = (size_t)blockIdx.x * 65536 + threadIdx.x, e = i - threadIdx.x + 65536; i < e && i < n; i += blockDim.x) A[i] = __float2half(__half2float(A[i]) * s); }
__global__ void take_q(const half *__restrict__ h, float *__restrict__ q, int nq, int cols) {        // the first nq of every user's `cols` projected values are the query
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  q[i] = 0.125f * __half2float(h[(size_t)(i / nq) * cols + i % nq]);
}

__global__ void carry(const half *__restrict__ a, half *__restrict__ b, int n) {                     // message <-> card by a kernel that reads or writes host memory: the copy engine of cudaMemcpyAsync sometimes lets the compute engine wait for 1 ms
  for (int i = blockIdx.x * 512 + threadIdx.x; i < min(n, (int)(blockIdx.x + 1) * 512); i += blockDim.x) b[i] = a[i];
}

// ---- the scan for a batch: `G` groups (users x key-value heads) of T positions each
typedef void (*ScanFn)(const half *A, int G, int nb, int T, const float *q, const Work &w, half *out, float *lse, cudaStream_t st);
template <class S>
void scan_batch(const half *A, int G, int nb, int T, const float *q, const Work &w, half *out, float *lse, cudaStream_t st) {
  const int nc = (nb + S::BW - 1) / S::BW, warps = G * nc, per = 8;
  scan<S><<<(warps + per - 1) / per, per * 32, 0, st>>>(A, q, w.ml, w.part, nb, nc, T);
  norm_lse<S><<<G * S::Q, 256, 0, st>>>(w.ml, w.wgt, lse, nc);
  merge<S><<<G * (S::HDV / S::DU) * S::N, 256, 0, st>>>(w.part, w.wgt, out, nc);
}
struct Variant { ScanFn f; int bw, part_per_warp, q; };
template <class S> Variant variant() { return {scan_batch<S>, S::BW, (S::HDV / S::DU) * 32 * S::N, S::Q}; }
std::vector<Variant> variants(int model) {
  if (model == 0) return {variant<QwenS<1, 16, 16>>(), variant<QwenS<2, 16, 16>>(), variant<QwenS<3, 8, 16>>(), variant<QwenS<4, 8, 16>>(), variant<QwenS<5, 8, 8>>(), variant<QwenS<6, 8, 8>>(), variant<QwenS<8, 8, 8>>(), variant<QwenS<8, 4, 4>>(),
                          variant<QwenS<10, 4, 4>>()};
  return {variant<OssS<1, 16, 16>>(), variant<OssS<2, 16, 8>>(), variant<OssS<4, 8, 8>>(), variant<OssS<8, 4, 4>>()};
}
constexpr size_t PART = (size_t)1 << 28;                                                             // floats of work space for partial sums, 1 GB
bool check_batches() {
  bool ok = true;
  for (int T : {65, 3000})
    ok &= check<QwenS<3, 8, 16>>("qwen bw 3, 3 users", 12, T, false) & check<QwenS<6, 8, 8>>("qwen bw 6, 3 users", 12, T, false) & check<QwenS<8, 8, 8>>("qwen bw 8, 3 users", 12, T, false)
          & check<QwenS<10, 4, 4>>("qwen bw 10, 3 users", 12, T, false) & check<OssS<1, 16, 16>>("oss bw 1, 3 users", 24, T, false) & check<OssS<4, 8, 8>>("oss bw 4, 3 users", 24, T, false) & check<OssS<8, 4, 4>>("oss bw 8, 3 users", 24, T, false);
  return ok;
}

// ---- one card
struct Cache { half *A = nullptr; int users = 0, T = 0, nb = 0; };
struct Slot { half *in, *out; cudaEvent_t ev; MPI_Request rq[2]; int made = 0; std::vector<cudaGraphExec_t> gx; };
struct Server2 {
  cudaStream_t st;
  cublasHandle_t h;
  Work w;
  float *q, *lse;
  half *x, *hid, *o, *y;
  std::vector<half *> W1[2], W2[2];
  int whs = 1;                                                                                        // what share of the heads the weights are for
  std::map<std::string, int> best;                                                                    // request size -> variant
  Server2() {
    CK(cudaStreamCreate(&st)); CB(cublasCreate(&h)); CB(cublasSetStream(h, st));
    CK(cudaMalloc(&w.ml, (size_t)1 << 28)); CK(cudaMalloc(&w.part, PART * 4)); CK(cudaMalloc(&w.wgt, (size_t)1 << 27));
    CK(cudaMalloc(&q, (80 * 6144 + 65536) * 4)); CK(cudaMemset(q, 0, (80 * 6144 + 65536) * 4));
    CK(cudaMalloc(&lse, 80 * 64 * 4)); CK(cudaMalloc(&x, 80 * 5120 * 2)); CK(cudaMalloc(&hid, (size_t)80 * 14336 * 2)); CK(cudaMalloc(&o, (80 * 6144 + 4096) * 2)); CK(cudaMalloc(&y, 80 * 5120 * 2));
  }
  void weights(int m, int layers, int hs) {
    const Def &d = DEF[m];
    if (hs != whs) { drop_weights(); whs = hs; }
    while ((int)W1[m].size() < layers) {
      half *a, *b;
      const size_t na = (size_t)d.dm * (d.cols / hs), nb = (size_t)(d.nq() / hs) * d.dm;
      CK(cudaMalloc(&a, (na + 65536) * 2)); CK(cudaMalloc(&b, (nb + 65536) * 2));
      fill_fast<<<(na + 65535) / 65536, 256, 0, st>>>(a, W1[m].size()); scale<<<(na + 65535) / 65536, 256, 0, st>>>(a, na, 1.f / sqrtf((float)d.dm));
      fill_fast<<<(nb + 65535) / 65536, 256, 0, st>>>(b, 999 + W2[m].size()); scale<<<(nb + 65535) / 65536, 256, 0, st>>>(b, nb, 1.f / sqrtf((float)d.nq()));
      W1[m].push_back(a); W2[m].push_back(b);
    }
    CK(cudaStreamSynchronize(st));
  }
  void drop_weights() { for (auto *v : {W1, W2}) for (int m = 0; m < 2; m++) { for (half *p : v[m]) CK(cudaFree(p)); v[m].clear(); } }
  Cache cache(int m, int users, int T, unsigned seed, int hs) {
    Cache c;
    c.users = users; c.T = T; c.nb = (T + P - 1) / P;
    const size_t n = ((size_t)users * (DEF[m].kvh / hs) * c.nb + SPARE) * DEF[m].rows * P;
    CK(cudaMalloc(&c.A, (n + 65536) * 2));
    fill_fast<<<(n + 65535) / 65536, 256, 0, st>>>(c.A, seed);
    CK(cudaStreamSynchronize(st));
    return c;
  }
  static std::string key(int m, int mode, int users, int T, int hs) { return fmt("%d %d %d %d %d", m, mode, users, T, hs); }
  static size_t up(int m, int mode, int hs) { return (mode == 0 ? DEF[m].nq() / hs : DEF[m].dm) * 2; }              // bytes per user
  static size_t down(int m, int mode, int hs) { return mode == 0 ? DEF[m].nq() / hs * 2 + DEF[m].heads() / hs * 4 : DEF[m].dm * 2; }
  void work(int m, int mode, int layer, const Cache &c, int v, const half *in, half *out, int hs) {
    const Def &d = DEF[m];
    const int nq = d.nq() / hs, cols = d.cols / hs, kvh = d.kvh / hs;
    static const std::vector<Variant> V[2] = {variants(0), variants(1)};
    const int u = c.users;
    if (mode == 0) {
      unpack<<<u * nq / 256, 256, 0, st>>>(in, q);
      V[m][v].f(c.A, u * kvh, c.nb, c.T, q, w, out, (float *)(out + (size_t)u * nq), st);
    } else {
      const float one = 1.f, zero = 0.f;
      carry<<<(u * d.dm + 511) / 512, 256, 0, st>>>(in, x, u * d.dm);
      CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, cols, u, d.dm, &one, W1[m][layer], CUDA_R_16F, cols, x, CUDA_R_16F, d.dm, &zero, hid, CUDA_R_16F, cols, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
      take_q<<<u * nq / 256, 256, 0, st>>>(hid, q, nq, cols);
      V[m][v].f(c.A, u * kvh, c.nb, c.T, q, w, o, lse, st);
      CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, d.dm, u, nq, &one, W2[m][layer], CUDA_R_16F, d.dm, o, CUDA_R_16F, nq, &zero, y, CUDA_R_16F, d.dm, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
      carry<<<(u * d.dm + 511) / 512, 256, 0, st>>>(y, out, u * d.dm);
    }
  }
  void launch(int m, int mode, int layer, const Cache &c, int v, const half *in, half *out, cudaEvent_t ev, int hs) { work(m, mode, layer, c, v, in, out, hs); CK(cudaEventRecord(ev, st)); }
  cudaGraphExec_t record(int m, int mode, int layer, const Cache &c, int v, const half *in, half *out, int hs) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    work(m, mode, layer, c, v, in, out, hs);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&x, g, 0));
    CK(cudaGraphDestroy(g));
    CK(cudaGraphUpload(x, st));
    return x;
  }
  void start(cudaGraphExec_t x, cudaEvent_t ev) { CK(cudaGraphLaunch(x, st)); CK(cudaEventRecord(ev, st)); }
};
const bool DIRECT = getenv("DIRECT") && atoi(getenv("DIRECT"));
void spin(cudaEvent_t e) { while (cudaEventQuery(e) == cudaErrorNotReady) {} }

// ---- the list of runs
struct Run {
  int id, m, mode, users, groups, cards, n, c, tokens, k;                                             // c: positions of every shared layer on the wafer;  k: whole layers there
  double gap;                                                                                         // us between the starts of two groups: without it they lock into one of several patterns by chance
  double delay, a, w, aw, ww;                                                                         // us of the wafer per user: compute and own scan of a layer that crosses, the same of a whole layer
  int all() const { return mode == 2 ? 2 * DEF[m].longs : DEF[m].longs; }                             // layers the front goes through
  int layers() const { return all() - k; }                                                            // layers that cross
  int kind() const { return mode == 3 ? 0 : mode == 4 ? 1 : mode; }                                   // what a request is
  int split;
  int hs() const { return split ? cards : 1; }                                                        // the heads of a user are divided by this
  bool whole(int l) const { return k && (l + 1) * k / all() > l * k / all(); }
  bool window(int l) const { return mode == 2 && l % 2 == 0; }
};
std::vector<Run> read_runs(const char *file) {
  std::vector<Run> v;
  FILE *f = fopen(file, "r");
  if (!f) { fprintf(stderr, "no %s\n", file); exit(1); }
  char s[512];
  while (fgets(s, sizeof s, f)) {
    Run r;
    r.split = 0;
    if (s[0] != '#' && sscanf(s, "%d %d %d %d %d %d %d %d %d %lf %lf %lf %d %lf %lf %lf %d", &r.id, &r.m, &r.mode, &r.users, &r.groups, &r.cards, &r.n, &r.c, &r.tokens, &r.delay, &r.a, &r.w, &r.k, &r.aw, &r.ww, &r.gap, &r.split) >= 16) v.push_back(r);
  }
  fclose(f);
  return v;
}
int here(const Run &r, int g, int card) {                                                             // users of group g on this card
  if (r.split) return r.users / r.groups;
  int k = 0;
  for (int i = g * (r.users / r.groups); i < (g + 1) * (r.users / r.groups); i++) k += i % r.cards == card;
  return k;
}

constexpr size_t BUF = (size_t)80 * 12800;                                                            // bytes of one group's messages on one card

// ---- parts
void tune_and_measure(Server2 &S, int m, int mode, int users, int T, int layers, int hs, half *in, half *out, double *res, bool full) {
  const auto V = variants(m);
  const size_t each = ((size_t)users * (DEF[m].kvh / hs) * ((T + P - 1) / P) + SPARE) * DEF[m].rows * P * 2;
  const int distinct = (int)std::min<size_t>(T == WINDOW ? 2 : DEF[m].longs, std::max<size_t>(2, ((size_t)20 << 30) / each));      // as many as the model has layers, if they fit: small caches of few layers would lie in L2
  std::vector<Cache> C;
  for (int i = 0; i < distinct; i++) C.push_back(S.cache(m, users, T, 7 * i + 1, hs));
  cudaEvent_t ev[8];
  for (auto &one_ev : ev) CK(cudaEventCreateWithFlags(&one_ev, cudaEventDisableTiming));
  for (size_t i = 0; i < (size_t)users * Server2::up(m, mode, hs) / 2; i++) ((unsigned short *)in)[i] = 0x2e00 + (i * 37) % 200;
  int turn = 0;
  auto hand = [&](int v, int reps) {
    std::vector<double> t;
    for (int i = 0; i < reps; i++, turn++) { const double t0 = now(); S.launch(m, mode, turn % layers, C[turn % distinct], v, in, out, ev[0], hs); spin(ev[0]); t.push_back((now() - t0) * 1e6); }
    return stat(t, reps / 5);
  };
  int bv = -1;
  double bt = 1e30;
  for (size_t v = 0; v < V.size(); v++) {
    const size_t warps = (size_t)users * (DEF[m].kvh / hs) * ((T + P - 1) / P / V[v].bw + 1) + 8;
    if (warps * V[v].part_per_warp > PART || warps * V[v].q * 8 > ((size_t)1 << 28)) continue;
    const double t = std::min(hand(v, 40).med, hand(v, 40).med);
    if (t < bt) { bt = t; bv = v; }
  }
  const int ng = std::max(layers, distinct);
  std::vector<cudaGraphExec_t> gx[8];                                                                 // [slot][request]; the slots have their own message buffers
  half *ins[8], *outs[8];
  for (int k = 0; k < 8; k++) { ins[k] = in + k * (BUF / 2); outs[k] = out + k * (BUF / 2); memcpy(ins[k], in, (size_t)users * Server2::up(m, mode, hs)); }
  if (!DIRECT && full) for (int k = 0; k < 8; k++) for (int i = 0; i < ng; i++) gx[k].push_back(S.record(m, mode, i % layers, C[i % distinct], bv, ins[k], outs[k], hs));
  auto go = [&](int slot) {
    const int i = turn % ng;
    if (DIRECT) S.launch(m, mode, i % layers, C[i % distinct], bv, ins[slot], outs[slot], ev[slot], hs); else S.start(gx[slot][i], ev[slot]);
    turn++;
  };
  std::vector<double> t1, cpu, p;
  for (int i = 0; full && i < 400; i++) { const double a0 = now(); go(0); const double a1 = now(); spin(ev[0]); t1.push_back((now() - a0) * 1e6); cpu.push_back((a1 - a0) * 1e6); }
  const Stat s = full ? stat(t1, 80) : Stat{bt, bt, bt, bt, bt};
  for (int i = 0; full && i < 80; i++) {                                                              // eight at once: how long one more takes when the stream never runs dry
    for (int k = 0; k < 8; k++) go(k);
    spin(ev[0]);
    const double a1 = now();
    spin(ev[7]);
    p.push_back((now() - a1) * 1e6 / 7);
  }
  for (auto &v : gx) for (auto x : v) CK(cudaGraphExecDestroy(x));
  res[0] = bv; res[1] = s.med; res[2] = s.p10; res[3] = s.p90; res[4] = full ? stat(p, 8).med : 0; res[7] = full ? stat(cpu, 80).med : 0; res[5] = V[bv].bw; res[6] = distinct;
  for (auto &c : C) CK(cudaFree(c.A));
  for (auto &one_ev : ev) CK(cudaEventDestroy(one_ev));
}

char *pinned_or_not(int rank, size_t n) { return rank ? pinned<char>(n) : (char *)calloc(n, 1); }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc < 4) MPI_Abort(MPI_COMM_WORLD, 1);
  const bool run = !strcmp(argv[1], "run");
  const std::vector<Run> R = read_runs(argv[2]);
  int most = 0;
  for (auto &r : R) most = std::max(most, r.cards);
  if (size < most + 1) { if (!rank) fprintf(stderr, "needs %d ranks\n", most + 1); MPI_Abort(MPI_COMM_WORLD, 1); }
  MPI_Status s;
  char me[128] = {}, host[16][128] = {};
  gethostname(me, sizeof me);
  MPI_Allgather(me, 128, MPI_CHAR, host, 128, MPI_CHAR, MPI_COMM_WORLD);
  FILE *f = rank == 0 ? fopen(argv[3], "w") : nullptr;
  bool first = true;
  if (f) fprintf(f, "{\"what\": \"users_run %s\", \"front\": \"%s\", \"first_server\": \"%s\", \"job\": \"%s\", \"rows\": [", argv[1], host[0], host[1], getenv("SLURM_JOB_ID") ? getenv("SLURM_JOB_ID") : "");
  Server2 *S = nullptr;
  if (rank) {
    int dev, lr;
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &lr);
    CK(cudaGetDeviceCount(&dev));
    const int d = lr - !strcmp(host[0], me);                                                          // the front, if it is on this node, has no card
    if (d >= dev) { fprintf(stderr, "rank %d: card %d of %d\n", rank, d, dev); MPI_Abort(MPI_COMM_WORLD, 1); }
    CK(cudaSetDevice(d)); CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    S = new Server2;
    if (rank == 1 && !check_batches()) { fprintf(stderr, "CHECKS FAILED\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
  } else {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
  }
  // ---- what each request size needs; also in a `run`, because it finds the fastest kernel for each size
  std::map<std::string, std::vector<int>> want;                                                       // key -> model, mode, users, T, layers
  std::map<std::string, std::vector<int>> msgs;                                                       // key -> cards, bytes up, bytes down
  for (auto &r : R)
    for (int g = 0; g < r.groups; g++)
      for (int c = 0; c < r.cards; c++) {
        const int u = here(r, g, c);
        if (!u) continue;
        want[Server2::key(r.m, r.kind(), u, r.n - r.c, r.hs())] = {r.m, r.kind(), u, r.n - r.c, r.all(), r.hs()};
        if (r.mode == 2) want[Server2::key(r.m, r.kind(), u, WINDOW, r.hs())] = {r.m, r.kind(), u, WINDOW, r.all(), r.hs()};
        int busy = 0;
        for (int k = 0; k < r.cards; k++) busy += here(r, g, k) > 0;
        msgs[fmt("%d %zu %zu", busy, u * Server2::up(r.m, r.kind(), r.hs()), u * Server2::down(r.m, r.kind(), r.hs()))] = {busy, (int)(u * Server2::up(r.m, r.kind(), r.hs())), (int)(u * Server2::down(r.m, r.kind(), r.hs()))};
      }
  {
    const int parts_file = !run;
    if (rank) {
      half *in = pinned<half>(8 * BUF), *out = pinned<half>(8 * BUF);
      for (int m = 0; m < 2; m++) {
        bool any = false;
        for (auto &k : want) if (k.second[0] == m) {
          const auto &x = k.second;
          if (x[1]) { S->weights(m, m == 0 ? DEF[0].longs : 2 * DEF[1].longs, x[5]); any = true; }
          double res[8];
          tune_and_measure(*S, m, x[1], x[2], x[3], x[4], x[5], in, out, res, parts_file);
          S->best[k.first] = (int)res[0];
          if (rank == 1 && parts_file) MPI_Send(res, 8, MPI_DOUBLE, 0, 5, MPI_COMM_WORLD);
        }
        if (any) S->drop_weights();
      }
      CK(cudaFreeHost(in)); CK(cudaFreeHost(out));
    } else if (parts_file) {
      for (int m = 0; m < 2; m++)
        for (auto &k : want) if (k.second[0] == m) {
          double r[8];
          MPI_Recv(r, 8, MPI_DOUBLE, 1, 5, MPI_COMM_WORLD, &s);
          const auto &x = k.second;
          fprintf(f, "%s\n  {\"part\": \"request\", \"model\": %d, \"mode\": %d, \"users\": %d, \"positions\": %d, \"heads_over\": %d, \"alone_us\": %.2f, \"alone_p10_us\": %.2f, \"alone_p90_us\": %.2f, \"behind_another_us\": %.2f, \"cpu_us\": %.2f, \"blocks_per_warp\": %d, \"distinct_caches\": %d}",
                  first ? "" : ",", x[0], x[1], x[2], x[3], x[5], r[1], r[2], r[3], r[4], r[7], (int)r[5], (int)r[6]);
          first = false; fflush(f);
          printf("request model %d mode %d users %2d positions %6d heads/%d: alone %8.1f us, behind another %8.1f us, CPU %5.1f us, blocks per warp %d\n", x[0], x[1], x[2], x[3], x[5], r[1], r[4], r[7], (int)r[5]); fflush(stdout);
        }
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (!run) {                                                                                         // messages alone, to `busy` cards at once
    char *a = pinned_or_not(rank, BUF * 4), *b = pinned_or_not(rank, BUF * 4);
    for (auto &k : msgs) {
      const int busy = k.second[0], up = k.second[1], down = k.second[2], reps = 1500;
      MPI_Barrier(MPI_COMM_WORLD);
      if (rank == 0) {
        std::vector<double> t;
        for (int i = 0; i < reps; i++) {
          std::vector<MPI_Request> q(2 * busy);
          const double t0 = now();
          for (int c = 0; c < busy; c++) MPI_Irecv(b + c * BUF, down, MPI_BYTE, c + 1, 1, MPI_COMM_WORLD, &q[c]);
          for (int c = 0; c < busy; c++) MPI_Isend(a + c * BUF, up, MPI_BYTE, c + 1, 1, MPI_COMM_WORLD, &q[busy + c]);
          int done = 0;
          while (!done) MPI_Testall(2 * busy, q.data(), &done, MPI_STATUSES_IGNORE);
          t.push_back((now() - t0) * 1e6);
        }
        put(f, first, fmt("\"part\": \"channel\", \"cards\": %d, \"bytes_out\": %d, \"bytes_back\": %d", busy, up, down), stat(t, 300));
      } else if (rank <= busy)
        for (int i = 0; i < reps; i++) { MPI_Recv(a, up, MPI_BYTE, 0, 1, MPI_COMM_WORLD, &s); MPI_Send(b, down, MPI_BYTE, 0, 1, MPI_COMM_WORLD); }
    }
  } else {
    int wm = -1;
    for (auto &r : R) {
      const int L = r.layers(), LF = r.all(), total = r.tokens * L;
      MPI_Barrier(MPI_COMM_WORLD);
      if (rank == 0) {
        struct Gr { int l = 0, tok = 0, state = 0; double t = 0, own = 0, ready = 0, begin = 0; std::vector<MPI_Request> rq; std::vector<double> times; };
        std::vector<Gr> g(r.groups);
        std::vector<char> a(BUF * r.cards), b((size_t)BUF * r.cards * r.groups);
        for (size_t i = 0; i < a.size() / 2; i++) ((unsigned short *)a.data())[i] = 0x2e00 + (i * 37) % 200;
        std::vector<std::vector<unsigned long long>> sum(2, std::vector<unsigned long long>(r.groups * LF));
        const int u = r.users / r.groups;
        double region[4];
        MPI_Barrier(MPI_COMM_WORLD);
        const double T0 = now();
        for (double &x : region) x = T0;
        for (int i = 0; i < r.groups; i++) g[i].ready = g[i].begin = T0 + i * r.gap * 1e-6;
        int open = r.groups;
        while (open) {
          double t = now();
          for (int k = 0; k < 4; k++) {                                                               // a free region takes the group that has waited longest
            if (region[k] > t) continue;
            int w = -1;
            for (int i = 0; i < r.groups; i++) if (g[i].state == 0 && g[i].ready <= t && g[i].l * 4 / LF == k && (w < 0 || g[i].ready < g[w].ready)) w = i;
            if (w < 0) continue;
            const double start = std::max(g[w].ready, region[k]);
            g[w].t = region[k] = start + u * (r.whole(g[w].l) ? r.aw : r.a) * 1e-6;
            g[w].state = 1;
          }
          for (int i = 0; i < r.groups; i++) {
            Gr &x = g[i];
            if (x.state == 1 && t >= x.t) {                                                           // computed; the wafer's own scans start, the messages are on their way
              if (r.whole(x.l)) { x.t += u * r.ww * 1e-6; x.state = 4; }                              // no crossing: the next layer starts after the wafer's own scans
              else { x.own = x.t + u * r.w * 1e-6; x.t += r.delay / 2 * 1e-6; x.state = 2; }
            }
            if (x.state == 2 && t >= x.t) {
              x.rq.clear();
              for (int c = 0; c < r.cards; c++) {
                const int k = here(r, i, c);
                if (!k) continue;
                x.rq.emplace_back(); MPI_Irecv(&b[((size_t)i * r.cards + c) * BUF], k * Server2::down(r.m, r.kind(), r.hs()), MPI_BYTE, c + 1, i, MPI_COMM_WORLD, &x.rq.back());
                x.rq.emplace_back(); MPI_Isend(&a[(size_t)c * BUF], k * Server2::up(r.m, r.kind(), r.hs()), MPI_BYTE, c + 1, i, MPI_COMM_WORLD, &x.rq.back());
              }
              x.state = 3;
            }
            if (x.state == 3) {
              int done = 0;
              MPI_Testall(x.rq.size(), x.rq.data(), &done, MPI_STATUSES_IGNORE);
              if (done) { x.t = std::max(now() + r.delay / 2 * 1e-6, x.own); x.state = 4; }
            }
            if (x.state == 4 && t >= x.t) {
              if ((x.tok == 1 || x.tok == r.tokens - 1) && !r.whole(x.l))                             // the answers of two tokens must be the same, because the messages are
                for (int c = 0; c < r.cards; c++) {
                  unsigned long long &h = sum[x.tok != 1][i * LF + x.l];
                  const size_t n = here(r, i, c) * Server2::down(r.m, r.kind(), r.hs()) / 8;
                  const unsigned long long *p = (const unsigned long long *)&b[((size_t)i * r.cards + c) * BUF];
                  for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001b3ull;
                }
              x.ready = x.t; x.state = 0;
              if (++x.l == LF) {
                x.l = 0;
                x.times.push_back((x.t - x.begin) * 1e6); x.begin = x.t;
                if (++x.tok == r.tokens) { x.state = 5; open--; }
              }
            }
          }
        }
        std::vector<double> all;
        for (auto &x : g) for (int i = r.tokens / 4; i < r.tokens - 1; i++) all.push_back(x.times[i]);
        int bad = 0;
        for (int i = 0; i < r.groups * LF; i++) bad += sum[0][i] != sum[1][i];
        put(f, first, fmt("\"run\": %d, \"model\": %d, \"mode\": %d, \"users\": %d, \"groups\": %d, \"cards\": %d, \"context\": %d, \"wafer_positions\": %d, \"whole_layers\": %d, \"split\": %d, \"delay_us\": %g, \"tokens\": %d, \"different_answers\": %d", r.id, r.m, r.mode, r.users, r.groups,
                          r.cards, r.n, r.c, r.k, r.split, r.delay, r.tokens, bad), stat(all));
      } else if (rank <= r.cards) {
        const int card = rank - 1;
        if (r.kind() && wm != r.m) { S->drop_weights(); wm = r.m; }
        if (r.kind()) S->weights(r.m, LF, r.hs());
        size_t fr, tot, need = 0;
        std::vector<int> uc(r.groups);
        for (int g = 0; g < r.groups; g++) { uc[g] = here(r, g, card); if (uc[g]) need += ((size_t)uc[g] * (DEF[r.m].kvh / r.hs()) * ((r.n - r.c + P - 1) / P) + SPARE) * DEF[r.m].rows * P * 2 + 4096; }
        CK(cudaMemGetInfo(&fr, &tot));
        const int distinct = std::min<int>(DEF[r.m].longs, std::max<int>(1, (int)((fr - ((size_t)1 << 30)) / std::max<size_t>(1, need))));
        std::vector<std::vector<Cache>> C(r.groups), Wi(r.groups);
        std::vector<Slot> slot(r.groups);
        std::vector<int> v(r.groups), vw(r.groups);
        int left = 0;
        for (int g = 0; g < r.groups; g++) if (uc[g]) {
          for (int i = 0; i < distinct; i++) C[g].push_back(S->cache(r.m, uc[g], r.n - r.c, 100 * g + i, r.hs()));
          if (r.mode == 2) for (int i = 0; i < DEF[r.m].longs; i++) Wi[g].push_back(S->cache(r.m, uc[g], WINDOW, 5000 + 100 * g + i, r.hs()));
          v[g] = S->best[Server2::key(r.m, r.kind(), uc[g], r.n - r.c, r.hs())];
          if (r.mode == 2) vw[g] = S->best[Server2::key(r.m, r.kind(), uc[g], WINDOW, r.hs())];
          slot[g].in = pinned<half>(BUF); slot[g].out = pinned<half>(BUF);
          CK(cudaEventCreateWithFlags(&slot[g].ev, cudaEventDisableTiming));
          slot[g].rq[1] = MPI_REQUEST_NULL;
          MPI_Irecv(slot[g].in, uc[g] * Server2::up(r.m, r.kind(), r.hs()), MPI_BYTE, 0, g, MPI_COMM_WORLD, &slot[g].rq[0]);
          if (!DIRECT)
            for (int l = 0; l < L; l++) {
              const bool win = r.window(l);
              slot[g].gx.push_back(S->record(r.m, r.kind(), l, win ? Wi[g][l / 2] : C[g][(r.mode == 2 ? l / 2 : l) % distinct], win ? vw[g] : v[g], slot[g].in, slot[g].out, r.hs()));
            }
          left += total;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        std::deque<int> fifo;
        while (left) {
          for (int g = 0; g < r.groups; g++) {
            Slot &x = slot[g];
            if (!uc[g] || x.rq[0] == MPI_REQUEST_NULL) continue;
            int there = 0;
            MPI_Test(&x.rq[0], &there, MPI_STATUS_IGNORE);
            if (!there) continue;
            if (x.rq[1] != MPI_REQUEST_NULL) MPI_Wait(&x.rq[1], MPI_STATUS_IGNORE);
            const int l = x.made % L;
            const bool win = r.window(l);
            if (!DIRECT) S->start(x.gx[l], x.ev);
            else S->launch(r.m, r.kind(), l, win ? Wi[g][l / 2] : C[g][(r.mode == 2 ? l / 2 : l) % distinct], win ? vw[g] : v[g], x.in, x.out, x.ev, r.hs());
            x.made++;
            fifo.push_back(g);
          }
          if (!fifo.empty() && cudaEventQuery(slot[fifo.front()].ev) == cudaSuccess) {
            const int g = fifo.front();
            fifo.pop_front();
            Slot &x = slot[g];
            if (x.made < total) MPI_Irecv(x.in, uc[g] * Server2::up(r.m, r.kind(), r.hs()), MPI_BYTE, 0, g, MPI_COMM_WORLD, &x.rq[0]);
            MPI_Isend(x.out, uc[g] * Server2::down(r.m, r.kind(), r.hs()), MPI_BYTE, 0, g, MPI_COMM_WORLD, &x.rq[1]);
            left--;
          }
        }
        for (int g = 0; g < r.groups; g++) if (uc[g]) {
          MPI_Wait(&slot[g].rq[1], MPI_STATUS_IGNORE);
          for (auto gx : slot[g].gx) CK(cudaGraphExecDestroy(gx));
          for (auto &c : C[g]) CK(cudaFree(c.A));
          for (auto &c : Wi[g]) CK(cudaFree(c.A));
          CK(cudaFreeHost(slot[g].in)); CK(cudaFreeHost(slot[g].out)); CK(cudaEventDestroy(slot[g].ev));
        }
      } else
        MPI_Barrier(MPI_COMM_WORLD);
    }
  }
  if (f) { fprintf(f, "\n]}\n"); fclose(f); }
  MPI_Finalize();
  return 0;
}
