// 0061: GPTQ の較正用に、厳密の fp32 prefill（pf_layer）の各 GEMM の入力 X から H = Σ xᵀx を GPU に貯めてファイルへ書く（--dump-hessian）。
// 層ごとの入力（スロット）:
//   hc_attn_down / hc_ffn_down: k_pf_hc_norm の xn [n][HCD]     → hc_*_down（と inject）
//   hc_attn_up / hc_ffn_up    : k_pf_hc_act の lo [n][LR]        → hc_*_up
//   attn_in                   : attn の HC の mixed [n][E]       → wqkv / wgate（GDN）、wq / wk / wv（full attention）
//   out_in                    : go [n][VD] / ao [n][NH·HD]       → ssm_out / wo
//   moe_in                    : ffn の HC の mixed [n][E]        → 共有エキスパートの gate / up、routed の gate / up（層で 1 個の H）
//   sh_down_in                : hsh [n][FF]                      → 共有エキスパートの down
//   eh_in（MTP だけ）         : xin [n·HC][2E]                   → nextn.eh_proj
//   exp_down（エキスパートごと）: hb の (t, k) の行をエキスパート e ごとに [NEXP][FF][FF]
// 書き出し: DIR/L{il}.{slot}.f32（K × K の fp32。cuBLAS の SYRK で列優先の上三角 = 行優先で読むと下三角が有効）、
// DIR/L{il}.exp_down.f32（[NEXP][FF][FF]、全要素が有効）、DIR/L{il}.exp_down.cnt（int64 [NEXP]、そのエキスパートを通った行数）、
// DIR/L{il}.meta（run ID、slot K n、file 名前 バイト数 の行。最後に置く）。値は和のまま（平均は読む側で n で割る）。il は本体 0..n_layer−1、MTP は n_layer
#pragma once
#include <cublas_v2.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace senkou {

enum HessSlot { HS_HC_ATTN_DOWN = 0, HS_HC_ATTN_UP, HS_ATTN_IN, HS_OUT_IN, HS_HC_FFN_DOWN, HS_HC_FFN_UP, HS_MOE_IN, HS_SH_DOWN_IN, HS_EH_IN, HS_COUNT };
inline const char* hess_slot_name(int s) {
  static const char* n[HS_COUNT] = {"hc_attn_down", "hc_attn_up", "attn_in", "out_in", "hc_ffn_down", "hc_ffn_up", "moe_in", "sh_down_in", "eh_in"};
  return n[s];
}

// エキスパートごとの H: ブロック = (64 × 64 のタイル, エキスパート e)。e を通った行（elist の slot = t·TOPK + k）を 32 行ずつ共有メモリへ
constexpr int HX_T = 64, HX_NT = FF / HX_T;
static_assert(FF % HX_T == 0, "FF must be a multiple of 64");
__global__ void __launch_bounds__(256) k_hess_exp(float* __restrict__ H, const float* __restrict__ hb, const int* __restrict__ elist,
                                                  const int* __restrict__ eoff, const int* __restrict__ ecnt) {
  __shared__ float A[32][HX_T + 4], B[32][HX_T + 4];
  const int e = blockIdx.y, ti = blockIdx.x / HX_NT, tj = blockIdx.x % HX_NT;
  const int c = ecnt[e], off = eoff[e];
  if (c == 0) return;
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  float acc[4][4] = {};
  for (int r0 = 0; r0 < c; r0 += 32) {
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * HX_T; i += 256) {
      const int r = i / HX_T, k = i % HX_T;
      float a = 0.f, b = 0.f;
      if (r0 + r < c) {
        const size_t s = (size_t)elist[off + r0 + r] * FF;
        a = hb[s + ti * HX_T + k]; b = hb[s + tj * HX_T + k];
      }
      A[r][k] = a; B[r][k] = b;
    }
    __syncthreads();
    const int nr = min(32, c - r0);
    for (int r = 0; r < nr; r++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++) { a[i] = A[r][ty * 4 + i]; b[i] = B[r][tx * 4 + i]; }
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
  }
  float* He = H + (size_t)e * FF * FF;
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) He[(size_t)(ti * HX_T + ty * 4 + i) * FF + tj * HX_T + tx * 4 + j] += acc[i][j];
}
__global__ void k_hess_cnt(const int* __restrict__ ecnt, long long* __restrict__ cnt) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < NEXP) cnt[e] += ecnt[e];
}

struct Hess {
  std::string dir;
  int l0 = 0, l1 = 1 << 30;  // 集める層 [l0, l1]（MTP は n_layer）
  int n_layer = 48;
  cublasHandle_t h = nullptr;
  cudaStream_t st = nullptr;
  struct Acc { int K = 0; float* H = nullptr; long long n = 0; };
  std::map<std::pair<int, int>, Acc> acc;  // (il, slot)
  std::map<int, std::pair<float*, long long*>> exp;  // il → (H [NEXP][FF][FF], cnt [NEXP])
  size_t bytes = 0;
  bool want(int il) const { return il >= l0 && il <= l1; }
  int map_il(int il) const { return il < 0 ? n_layer : il; }
  void init(cudaStream_t s) {
    st = s;
    SENKOU_CB(cublasCreate(&h));
    SENKOU_CB(cublasSetStream(h, st));
    SENKOU_CB(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));  // fp32 のまま（TF32 を使わない）
  }
  // X: 行優先 [n][K]（行の間隔 ldx）。H += XᵀX（列優先の上三角）
  void add(int il, int slot, const float* X, int ldx, int K, int n) {
    il = map_il(il);
    if (!want(il) || n <= 0) return;
    Acc& a = acc[{il, slot}];
    if (!a.H) {
      a.K = K;
      SENKOU_CK(cudaMalloc(&a.H, (size_t)K * K * 4));
      SENKOU_CK(cudaMemsetAsync(a.H, 0, (size_t)K * K * 4, st));
      bytes += (size_t)K * K * 4;
    }
    if (a.K != K) { fprintf(stderr, "senkou: hess L%d %s: K %d != %d\n", il, hess_slot_name(slot), K, a.K); exit(1); }
    const float one = 1.f;
    SENKOU_CB(cublasSsyrk(h, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, K, n, &one, X, ldx, &one, a.H, K));
    a.n += n;
  }
  void add_exp(int il, const float* hb, const int* elist, const int* eoff, const int* ecnt) {
    il = map_il(il);
    if (!want(il)) return;
    auto it = exp.find(il);
    if (it == exp.end()) {
      float* H; long long* c;
      SENKOU_CK(cudaMalloc(&H, (size_t)NEXP * FF * FF * 4));
      SENKOU_CK(cudaMemsetAsync(H, 0, (size_t)NEXP * FF * FF * 4, st));
      SENKOU_CK(cudaMalloc(&c, NEXP * sizeof(long long)));
      SENKOU_CK(cudaMemsetAsync(c, 0, NEXP * sizeof(long long), st));
      bytes += (size_t)NEXP * FF * FF * 4;
      it = exp.emplace(il, std::make_pair(H, c)).first;
    }
    k_hess_exp<<<dim3(HX_NT * HX_NT, NEXP), 256, 0, st>>>(it->second.first, hb, elist, eoff, ecnt);
    k_hess_cnt<<<(NEXP + 255) / 256, 256, 0, st>>>(ecnt, it->second.second);
  }
  static void wfile(const std::string& path, const void* p, size_t n) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "senkou: hess: cannot write %s\n", path.c_str()); exit(1); }
    if (fwrite(p, 1, n, f) != n || fclose(f) != 0) { fprintf(stderr, "senkou: hess: write failed %s\n", path.c_str()); exit(1); }
  }
  static void mv(const std::string& a, const std::string& b) {
    if (rename(a.c_str(), b.c_str()) != 0) { fprintf(stderr, "senkou: hess: rename %s -> %s failed\n", a.c_str(), b.c_str()); exit(1); }
  }
  // Codex2 #13: 集めるはずの層（[l0, l1] の本体と、mtp なら MTP の層）のどれかに標本がなければ、何も書かずに止める。
  // Codex2 #14: 層ごとに、データを一時の名前に書き → 古い L{il}.meta を消し（その層を未完成にする）→ 本来の名前に rename → 最後に meta を
  // 一時の名前から rename で置く。meta は "run ID" と "file 名前 バイト数" の行で、そろった 1 組を示す（外部の GPTQ 較正スクリプト（未同梱） が照合する）。
  // 同じフォルダへ層の範囲を分けて走らせる使い方（--hess-layers 0:11、12:23 ..）のまま、層の中の H と回数が別の回のものに混ざらない
  void write(bool mtp_expected) {
    SENKOU_CK(cudaStreamSynchronize(st));
    std::map<int, std::vector<long long>> cnts;
    for (auto& kv : exp) {
      std::vector<long long> c(NEXP);
      SENKOU_CK(cudaMemcpy(c.data(), kv.second.second, NEXP * sizeof(long long), cudaMemcpyDeviceToHost));
      cnts[kv.first] = c;
    }
    std::vector<int> layers;
    for (int il = std::max(l0, 0); il <= std::min(l1, n_layer - 1); il++) layers.push_back(il);
    if (mtp_expected && l0 <= n_layer && n_layer <= l1) layers.push_back(n_layer);
    int missing = 0;
    for (int il : layers) {
      std::string why;
      for (int s : {(int)HS_ATTN_IN, (int)HS_OUT_IN, (int)HS_MOE_IN}) {
        auto it = acc.find({il, s});
        if (it == acc.end() || it->second.n <= 0) why += std::string(" ") + hess_slot_name(s);
      }
      long long tot = 0; auto ct = cnts.find(il);
      if (ct != cnts.end()) for (long long v : ct->second) tot += v;
      if (tot <= 0) why += " exp_down";
      if (!why.empty()) { missing++; fprintf(stderr, "senkou: hess: layer %d got no samples for:%s\n", il, why.c_str()); }
    }
    if (layers.empty() || missing) {
      fprintf(stderr, "senkou: hess: %d of %zu requested layers have no samples (prompts need >= 2 tokens; the MTP layer needs --draft >= 1); nothing written\n", missing, layers.size());
      exit(1);
    }
    char run[64];
    snprintf(run, sizeof run, "%llx-%d", (unsigned long long)std::chrono::system_clock::now().time_since_epoch().count(), (int)getpid());
    struct Out { std::string name, tmp; size_t bytes; };
    std::map<int, std::vector<Out>> outs;
    std::map<int, std::string> meta;
    std::vector<float> buf;
    auto stage = [&](int il, const std::string& base, const void* p, size_t n) {
      const std::string fin = dir + "/" + base, tmp = fin + ".tmp." + run;
      wfile(tmp, p, n);
      outs[il].push_back({base, tmp, n});
    };
    for (auto& kv : acc) {
      const int il = kv.first.first, slot = kv.first.second;
      const Acc& a = kv.second;
      buf.resize((size_t)a.K * a.K);
      SENKOU_CK(cudaMemcpy(buf.data(), a.H, buf.size() * 4, cudaMemcpyDeviceToHost));
      char nm[128]; snprintf(nm, sizeof nm, "L%02d.%s.f32", il, hess_slot_name(slot));
      stage(il, nm, buf.data(), buf.size() * 4);
      char ln[128]; snprintf(ln, sizeof ln, "%s %d %lld\n", hess_slot_name(slot), a.K, a.n);
      meta[il] += ln;
    }
    for (auto& kv : exp) {
      const int il = kv.first;
      buf.resize((size_t)NEXP * FF * FF);
      SENKOU_CK(cudaMemcpy(buf.data(), kv.second.first, buf.size() * 4, cudaMemcpyDeviceToHost));
      const std::vector<long long>& c = cnts[il];
      char nm[128]; snprintf(nm, sizeof nm, "L%02d.exp_down.f32", il);
      stage(il, nm, buf.data(), buf.size() * 4);
      snprintf(nm, sizeof nm, "L%02d.exp_down.cnt", il);
      stage(il, nm, c.data(), c.size() * sizeof(long long));
      long long tot = 0; int zero = 0; for (long long v : c) { tot += v; zero += v == 0; }
      char ln[128]; snprintf(ln, sizeof ln, "exp_down %d %lld zero_experts %d\n", FF, tot, zero);
      meta[il] += ln;
    }
    for (auto& kv : meta) {
      const int il = kv.first;
      std::string m = std::string("run ") + run + "\n" + kv.second;
      for (const Out& o : outs[il]) { char ln[256]; snprintf(ln, sizeof ln, "file %s %zu\n", o.name.c_str(), o.bytes); m += ln; }
      char nm[512]; snprintf(nm, sizeof nm, "%s/L%02d.meta", dir.c_str(), il);
      const std::string mfin = nm, mtmp = mfin + ".tmp." + run;
      wfile(mtmp, m.data(), m.size());
      if (unlink(mfin.c_str()) != 0 && errno != ENOENT) { fprintf(stderr, "senkou: hess: cannot remove the old %s\n", mfin.c_str()); exit(1); }
      for (const Out& o : outs[il]) mv(o.tmp, dir + "/" + o.name);
      mv(mtmp, mfin);
    }
    fprintf(stderr, "senkou: hess: wrote %zu slots + %zu expert-down layers to %s (run %s, %.2f GB on GPU)\n", acc.size(), exp.size(), dir.c_str(), run, bytes / 1e9);
  }
};

}  // namespace senkou
