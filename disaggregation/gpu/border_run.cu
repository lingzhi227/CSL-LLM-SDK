// border_run.cu -- X4: where is the border between "share every layer" and "keep k whole layers"?  A coupled step as in split_run.cu, with delays close to the predicted border and several k.
//
//   rank 0  the FRONT: a clock that replays the wafer (no GPU);   rank 1  the KV SERVER on 1 or 4 real A100 (4: positions divided, partial answers over NVLink, as scan_nvlink.cu)
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c border_run.cu && CC border_run.o -o border_run -L$CUDA_HOME/lib64 -lcudart -lpthread
//   srun -n 2 ... ./border_run parts CARDS out.json      the parts alone: server for every size that occurs, messages alone.  analysis/x4_predict.py makes the predictions from this file only
//   srun -n 2 ... ./border_run run   CARDS out.json      the coupled step: 6 contexts, up to 4 values of k, 10 delays
//
// The clock uses the same wafer model as analysis/placement.py (measured: 110.1 us per layer without the scan, a full pool scans in 111.3 us, 6,000 cycles for each further sub-pool of 380 pages; a layer whose pool is smaller but full takes
// the 111.3 us as well, since the positions per page are the same).
#define SPLIT_NO_MAIN
#include "split_run.cu"

#include <atomic>
#include <thread>

constexpr int CARDS = 4;
__global__ void merge_cards(const half *__restrict__ o, const float *__restrict__ l, half *__restrict__ out, float *__restrict__ outl) {      // o [cards][NQ], l [cards][heads]
  const int h = blockIdx.x, i = h * HD + threadIdx.x;
  float m = -INFINITY;
  for (int c = 0; c < CARDS; c++) m = fmaxf(m, l[c * G * QH + h]);
  float s = 0.f, y = 0.f;
  for (int c = 0; c < CARDS; c++) { const float w = expf(l[c * G * QH + h] - m); s += w; y += w * __half2float(o[(size_t)c * NQ + i]); }
  out[i] = __float2half(y / s);
  if (threadIdx.x == 0) outl[h] = m + logf(s);
}

struct Cards {
  struct Card { float *q, *lse; half *out; Work w; cudaStream_t st; cudaEvent_t ready, back; std::vector<Slice> slices; } C[CARDS];
  int n;
  half *in, *ans, *gout;
  float *glse, *ansl;
  std::atomic<int> go{0}, done{0}, flag{0}, layer{0};
  std::vector<std::thread> T;
  int turn = 0;
  explicit Cards(int n_) : n(n_) {
    for (int c = 0; c < n; c++) {
      CK(cudaSetDevice(c)); CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
      for (int p = 0; p < n; p++) if (p != c) CK(cudaDeviceEnablePeerAccess(p, 0));
      CK(cudaMalloc(&C[c].q, (NQ + 64 * HD * QH) * 4)); CK(cudaMemset(C[c].q, 0, (NQ + 64 * HD * QH) * 4));
      CK(cudaMalloc(&C[c].out, (NQ + 4096) * 2)); CK(cudaMalloc(&C[c].lse, G * QH * 4));
      C[c].w = make_work(131072 / n + 8192);
      CK(cudaStreamCreate(&C[c].st)); CK(cudaEventCreateWithFlags(&C[c].ready, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&C[c].back, cudaEventDisableTiming));
    }
    CK(cudaSetDevice(0));
    in = pinned<half>(MSG_Q); ans = pinned<half>(MSG_A + 8192); ansl = (float *)(ans + NQ);
    CK(cudaMalloc(&gout, (size_t)CARDS * NQ * 2 + 8192)); CK(cudaMalloc(&glse, CARDS * G * QH * 4));
    for (int c = 1; c < n; c++)
      T.emplace_back([this, c] {
        CK(cudaSetDevice(c));
        int seen = 0;
        for (;;) {
          const int g = go.load(std::memory_order_acquire);
          if (g == seen) continue;
          if (g < 0) return;
          seen = g;
          Card &k = C[c];
          while (flag.load(std::memory_order_acquire) != g) {}
          CK(cudaStreamWaitEvent(k.st, C[0].ready, 0));
          CK(cudaMemcpyAsync(k.q, C[0].q, NQ * 4, cudaMemcpyDeviceToDevice, k.st));
          launch_scan(k.slices[layer], k.w, k.q, k.out, k.lse, k.st);
          CK(cudaMemcpyAsync(gout + (size_t)c * NQ, k.out, NQ * 2, cudaMemcpyDeviceToDevice, k.st));
          CK(cudaMemcpyAsync(glse + c * G * QH, k.lse, G * QH * 4, cudaMemcpyDeviceToDevice, k.st));
          CK(cudaEventRecord(k.back, k.st));
          done.fetch_add(1, std::memory_order_acq_rel);
        }
      });
  }
  ~Cards() { go = -1; for (auto &x : T) x.join(); }
  int each(int total) const { return n == 1 ? total : (total / n + P - 1) / P * P; }                 // positions per card, whole blocks
  void fill(int l, int first, int total) {                                                            // layer l: `total` positions from `first` on, divided over the cards
    for (int c = 0; c < n; c++) { CK(cudaSetDevice(c)); C[c].slices.push_back(total ? make_slice(l, first + c * each(total), each(total)) : Slice{}); }
    CK(cudaSetDevice(0));
  }
  void clear() { for (int c = 0; c < n; c++) { CK(cudaSetDevice(c)); drop(C[c].slices); } CK(cudaSetDevice(0)); }
  void answer(int l) {                                                                                // message in `in` -> answer in `ans`
    Card &k = C[0];
    unpack<<<G * QH, HD, 0, k.st>>>(in, k.q);
    if (n == 1) { launch_scan(k.slices[l], k.w, k.q, ans, ansl, k.st); CK(cudaStreamSynchronize(k.st)); return; }
    layer = l; done = 0;
    go.store(++turn, std::memory_order_release);
    CK(cudaEventRecord(k.ready, k.st));
    flag.store(turn, std::memory_order_release);
    launch_scan(k.slices[l], k.w, k.q, gout, glse, k.st);
    while (done.load(std::memory_order_acquire) < n - 1) {}
    for (int p = 1; p < n; p++) CK(cudaStreamWaitEvent(k.st, C[p].back, 0));
    merge_cards<<<G * QH, HD, 0, k.st>>>(gout, glse, ans, ansl);
    CK(cudaStreamSynchronize(k.st));
  }
};

// ---- what runs
const int NS[] = {57344, 65536, 81920, 98304, 114688, 130048};
const double DELAYS[] = {0, 10, 20, 30, 40, 50, 60, 80, 100, 130};
std::vector<std::pair<int, int>> kc(int n) {                                                          // (whole layers, positions that stay in each of the others); the SRAM is full in every case
  const int most = (int)((long long)LAYERS * CAP / n);
  std::vector<std::pair<int, int>> v;
  for (int k : {0, 1, most / 2, most}) if (v.empty() || v.back().first != k) v.push_back({k, leftover(n, k)});
  return v;
}
constexpr double DEEPEST = 111.3, SUBPOOL = 6000 / 749.0;                                             // us
double whole_us(int n) { return DEEPEST + SUBPOOL * ceil((n / (double)CAP - 1) * 336 / 380); }
double shared_us(int c) { return c > 0 ? DEEPEST : 0; }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc < 4 || size != 2) { if (!rank) fprintf(stderr, "two ranks: border_run parts|run CARDS OUT.json\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
  const bool run = !strcmp(argv[1], "run");
  const int cards = atoi(argv[2]), tokens = 100, skip = 20;
  char host[2][128] = {}, me[128];
  gethostname(me, sizeof me);
  MPI_Gather(me, 128, MPI_CHAR, host, 128, MPI_CHAR, 0, MPI_COMM_WORLD);
  MPI_Status s;
  if (rank == 0) {
    FILE *f = fopen(argv[3], "w");
    bool first = true;
    fprintf(f, "{\"what\": \"border_run %s\", \"front\": \"%s, clock of the wafer\", \"server\": \"%s\", \"cards\": %d, \"job\": \"%s\", \"rows\": [", argv[1], host[0], host[1], cards, getenv("SLURM_JOB_ID") ? getenv("SLURM_JOB_ID") : "");
    std::vector<char> a(MSG_Q, 1), b(MSG_A);
    for (int i = 0; i < NQ; i++) ((unsigned short *)a.data())[i] = 0x2e00 + (i * 37) % 200;           // small f16 numbers
    if (!run) {
      double m[7];
      int rows;
      MPI_Recv(&rows, 1, MPI_INT, 1, 6, MPI_COMM_WORLD, &s);
      for (int i = 0; i < rows; i++) { MPI_Recv(m, 7, MPI_DOUBLE, 1, 7, MPI_COMM_WORLD, &s); put(f, first, fmt("\"part\": \"server\", \"positions\": %d, \"per_card\": %d", (int)m[0], (int)m[6]), Stat{m[1], m[2], m[3], m[4], m[5]}); }
      std::vector<double> t;
      for (int i = 0; i < 5000; i++) {
        const double t0 = now();
        MPI_Send(a.data(), MSG_Q, MPI_BYTE, 1, 1, MPI_COMM_WORLD); MPI_Recv(b.data(), MSG_A, MPI_BYTE, 1, 1, MPI_COMM_WORLD, &s);
        t.push_back((now() - t0) * 1e6);
      }
      put(f, first, "\"part\": \"channel\"", stat(t, 500));
    } else
      for (int n : NS)
        for (auto &x : kc(n))
          for (double d : DELAYS) {
            const int k = x.first, c = x.second;
            MPI_Barrier(MPI_COMM_WORLD);
            std::vector<double> t, path;
            for (int tok = 0; tok < tokens; tok++) {
              const double t0 = now();
              double p = 0;
              for (int l = 0; l < LAYERS; l++) {
                wait_us(WAFER_REST);
                const double u = now(), end = u + (l < k ? whole_us(n) : shared_us(c)) * 1e-6;
                if (l >= k) {
                  wait_us(d / 2);
                  MPI_Send(a.data(), MSG_Q, MPI_BYTE, 1, l, MPI_COMM_WORLD);
                  MPI_Recv(b.data(), MSG_A, MPI_BYTE, 1, l, MPI_COMM_WORLD, &s);
                  wait_us(d / 2);
                  p += now() - u;
                }
                wait_until(end);
              }
              t.push_back((now() - t0) * 1e6);
              path.push_back(k < LAYERS ? p * 1e6 / (LAYERS - k) : 0);
            }
            put(f, first, fmt("\"context\": %d, \"whole_layers\": %d, \"front_positions\": %d, \"delay_us\": %g, \"path_us\": %.2f", n, k, c, d, stat(path, skip).med), stat(t, skip));
          }
    fprintf(f, "\n]}\n");
    fclose(f);
  } else {
    int dev;
    CK(cudaGetDeviceCount(&dev));
    if (dev < cards) { fprintf(stderr, "%d cards wanted, %d there\n", cards, dev); MPI_Abort(MPI_COMM_WORLD, 1); }
    Cards S(cards);
    if (!run) {
      std::vector<int> sizes;
      for (int n : NS) for (auto &x : kc(n)) sizes.push_back(n - x.second);
      std::sort(sizes.begin(), sizes.end()); sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
      const int rows = sizes.size();
      MPI_Send(&rows, 1, MPI_INT, 0, 6, MPI_COMM_WORLD);
      for (int i = 0; i < NQ; i++) ((unsigned short *)S.in)[i] = 0x2e00 + (i * 37) % 200;
      for (int T : sizes) {
        for (int l = 0; l < LAYERS; l++) S.fill(l, 0, T);
        std::vector<double> t;
        for (int i = 0; i < tokens * LAYERS; i++) { const double t0 = now(); S.answer(i % LAYERS); t.push_back((now() - t0) * 1e6); }
        const Stat r = stat(t, skip * LAYERS);
        double m[7] = {(double)T, r.med, r.p10, r.p90, r.p99, r.mean, (double)S.each(T)};
        MPI_Send(m, 7, MPI_DOUBLE, 0, 7, MPI_COMM_WORLD);
        S.clear();
      }
      for (int i = 0; i < 5000; i++) { MPI_Recv(S.in, MSG_Q, MPI_BYTE, 0, 1, MPI_COMM_WORLD, &s); MPI_Send(S.ans, MSG_A, MPI_BYTE, 0, 1, MPI_COMM_WORLD); }
    } else
      for (int n : NS)
        for (auto &x : kc(n)) {
          const int k = x.first, c = x.second;
          for (int l = 0; l < LAYERS; l++) S.fill(l, c, l < k ? 0 : n - c);
          for (size_t i = 0; i < sizeof DELAYS / sizeof *DELAYS; i++) {
            MPI_Barrier(MPI_COMM_WORLD);
            for (int tok = 0; tok < tokens; tok++)
              for (int l = k; l < LAYERS; l++) {
                MPI_Recv(S.in, MSG_Q, MPI_BYTE, 0, l, MPI_COMM_WORLD, &s);
                S.answer(l);
                MPI_Send(S.ans, MSG_A, MPI_BYTE, 0, l, MPI_COMM_WORLD);
              }
          }
          S.clear();
        }
  }
  MPI_Finalize();
  return 0;
}
