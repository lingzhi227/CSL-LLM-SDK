// scan_nvlink.cu -- the KV server of split_run.cu on four A100 of one node: every card holds a quarter of the positions of every layer, all scan at the same time, the four partial answers become one.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -I$MPICH_DIR/include -c scan_nvlink.cu && CC scan_nvlink.o -o scan_nvlink -L$CUDA_HOME/lib64 -lcudart -lpthread        ./scan_nvlink out.json
//
// Time: query in host memory -> one merged answer in host memory, seen by the CPU; one CPU thread per card.  Two ways:
//   nvlink  card 0 takes the query, copies it to the others over NVLink, collects their partial answers over NVLink and merges them
//   host    every card reads the query from host memory and writes its partial answer there; the CPU merges the four (24 heads x 256 values)
// Before this, "four cards" in analysis/placement.py was the time of one card at a quarter of the context, with no exchange.
#define SPLIT_NO_MAIN
#include "split_run.cu"

#include <atomic>
#include <thread>

constexpr int CARDS = 4;
__global__ void merge_cards(const half *__restrict__ o, const float *__restrict__ l, half *__restrict__ out, float *__restrict__ outl) {      // o [cards][NQ + pad], l [cards][heads]
  const int h = blockIdx.x, i = h * HD + threadIdx.x;
  float m = -INFINITY;
  for (int c = 0; c < CARDS; c++) m = fmaxf(m, l[c * G * QH + h]);
  float s = 0.f, y = 0.f;
  for (int c = 0; c < CARDS; c++) { const float w = expf(l[c * G * QH + h] - m); s += w; y += w * __half2float(o[(size_t)c * NQ + i]); }
  out[i] = __float2half(y / s);
  if (threadIdx.x == 0) outl[h] = m + logf(s);
}
struct Card { float *q, *lse; half *out; Work w; cudaStream_t st; cudaEvent_t ready, back; std::vector<Slice> slices; };

int main(int argc, char **argv) {
  int dev;
  CK(cudaGetDeviceCount(&dev));
  if (dev < CARDS || argc < 2) { fprintf(stderr, "needs %d cards and a file name\n", CARDS); return 1; }
  Card C[CARDS];
  for (int c = 0; c < CARDS; c++) {
    CK(cudaSetDevice(c)); CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    for (int p = 0; p < CARDS; p++) if (p != c) CK(cudaDeviceEnablePeerAccess(p, 0));
    CK(cudaMalloc(&C[c].q, (NQ + 64 * HD * QH) * 4)); CK(cudaMemset(C[c].q, 0, (NQ + 64 * HD * QH) * 4));
    CK(cudaMalloc(&C[c].out, (NQ + 4096) * 2)); CK(cudaMalloc(&C[c].lse, G * QH * 4));
    C[c].w = make_work(262144 / CARDS + 4096);
    CK(cudaStreamCreate(&C[c].st)); CK(cudaEventCreateWithFlags(&C[c].ready, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&C[c].back, cudaEventDisableTiming));
  }
  CK(cudaSetDevice(0));
  half *in = pinned<half>(MSG_Q), *ans = pinned<half>(MSG_A + 8192), *part[CARDS], *gout;
  float *glse, *ansl = (float *)(ans + NQ);
  for (auto &x : part) x = pinned<half>(MSG_A + 8192);
  CK(cudaMalloc(&gout, (size_t)CARDS * NQ * 2 + 8192)); CK(cudaMalloc(&glse, CARDS * G * QH * 4));
  std::mt19937 r(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int i = 0; i < NQ; i++) in[i] = __float2half(0.125f * nd(r));
  cudaDeviceProp pr;
  CK(cudaGetDeviceProperties(&pr, 0));
  FILE *f = fopen(argv[1], "w");
  fprintf(f, "{\"what\": \"KV server of Qwen3.8's shape on one and on four cards of a node\", \"device\": \"%s\", \"job\": \"%s\", \"rows\": [", pr.name, getenv("SLURM_JOB_ID") ? getenv("SLURM_JOB_ID") : "");
  bool first = true;
  const int layers = 4;
  std::atomic<int> go{0}, done{0}, flag{0}, mode{0};
  std::atomic<bool> stop{false};
  std::atomic<int> cards{CARDS};
  auto work = [&](int c, int turn) {                                                                  // one request on card c
    Card &k = C[c];
    const Slice &s = k.slices[turn % layers];
    if (mode == 0) {                                                                                 // over the host
      unpack<<<G * QH, HD, 0, k.st>>>(in, k.q);
      launch_scan(s, k.w, k.q, part[c], (float *)(part[c] + NQ), k.st);
      CK(cudaStreamSynchronize(k.st));
      return;
    }
    if (c == 0) {
      unpack<<<G * QH, HD, 0, k.st>>>(in, k.q);
      CK(cudaEventRecord(k.ready, k.st));
      flag.store(turn, std::memory_order_release);
      launch_scan(s, k.w, k.q, gout, glse, k.st);
      while (done.load(std::memory_order_acquire) < CARDS - 1) {}                                    // the others have queued their copies
      for (int p = 1; p < CARDS; p++) CK(cudaStreamWaitEvent(k.st, C[p].back, 0));
      merge_cards<<<G * QH, HD, 0, k.st>>>(gout, glse, ans, ansl);
      CK(cudaStreamSynchronize(k.st));
    } else {
      while (flag.load(std::memory_order_acquire) != turn) {}
      CK(cudaStreamWaitEvent(k.st, C[0].ready, 0));
      CK(cudaMemcpyAsync(k.q, C[0].q, NQ * 4, cudaMemcpyDeviceToDevice, k.st));
      launch_scan(s, k.w, k.q, k.out, k.lse, k.st);
      CK(cudaMemcpyAsync(gout + (size_t)c * NQ, k.out, NQ * 2, cudaMemcpyDeviceToDevice, k.st));
      CK(cudaMemcpyAsync(glse + c * G * QH, k.lse, G * QH * 4, cudaMemcpyDeviceToDevice, k.st));
      CK(cudaEventRecord(k.back, k.st));
    }
  };
  std::vector<std::thread> T;
  for (int c = 1; c < CARDS; c++)
    T.emplace_back([&, c] {
      CK(cudaSetDevice(c));
      int seen = 0;
      while (!stop) {
        if (go.load(std::memory_order_acquire) == seen) continue;
        seen = go.load();
        if (seen < 0 || stop) break;
        if (c < cards) work(c, seen);
        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  int turn = 0;
  for (int n : {16384, 32768, 44352, 65536, 98304, 131072, 262144}) {
    std::vector<half> want(NQ);
    for (int ncards : {1, CARDS}) {
      if (ncards == 1 && n > 131072) continue;
      for (int c = 0; c < CARDS; c++) {
        CK(cudaSetDevice(c));
        drop(C[c].slices);
        const int each = n / ncards;
        if (c < ncards) for (int l = 0; l < layers; l++) C[c].slices.push_back(make_slice(l, c * each, each));
      }
      CK(cudaSetDevice(0));
      for (int m = 0; m < (ncards == 1 ? 1 : 2); m++) {
        mode = m; cards = ncards;
        std::vector<double> t;
        double worst = 0, big = 0;
        for (int i = 0; i < 600; i++) {
          done = 0;
          const double t0 = now();
          go.store(++turn, std::memory_order_release);
          work(0, turn);
          while (done.load(std::memory_order_acquire) < CARDS - 1) {}
          const half *res = ans;
          if (m == 0 && ncards > 1) {                                                                 // the CPU merges
            for (int h = 0; h < G * QH; h++) {
              float mx = -INFINITY, s = 0, w[CARDS];
              for (int c = 0; c < CARDS; c++) mx = std::max(mx, ((float *)(part[c] + NQ))[h]);
              for (int c = 0; c < CARDS; c++) s += w[c] = expf(((float *)(part[c] + NQ))[h] - mx);
              for (int d = h * HD; d < (h + 1) * HD; d++) { float y = 0; for (int c = 0; c < CARDS; c++) y += w[c] * __half2float(part[c][d]); ans[d] = __float2half(y / s); }
            }
          } else if (ncards == 1) res = part[0];
          t.push_back((now() - t0) * 1e6);
          if (turn % layers == 0) {                                                                   // layer 0: the answer of one card is the reference
            if (ncards == 1) memcpy(want.data(), res, NQ * 2);
            else if (n <= 131072) for (int d = 0; d < NQ; d++) { worst = std::max(worst, (double)fabsf(__half2float(res[d]) - __half2float(want[d]))); big = std::max(big, (double)fabsf(__half2float(want[d]))); }
          }
        }
        put(f, first, fmt("\"positions\": %d, \"cards\": %d, \"exchange\": \"%s\", \"largest_difference\": %.1e", n, ncards, ncards == 1 ? "none" : m ? "nvlink" : "host", big > 0 ? worst / big : 0.), stat(t, 100));
      }
    }
  }
  fprintf(f, "\n]}\n");
  fclose(f);
  stop = true; go = -1;
  for (auto &x : T) x.join();
  return 0;
}
