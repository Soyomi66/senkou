// senkou のカーネル単体の速さ（Milestone 4）。実モデルは読まない。形と形式は高速モード（--dense-q4 --hc-q4 --router-q8）に合わせた乱数。
//   ./build/senkou_kbench [hc|moe|router|head|gemv|gemvq|chain|m6]...   （無指定なら全部）
// 1 回ごとに L2（24 MiB）を 64 MiB の読み出しで追い出してから測り、15 回の中央値。GB/s は読むバイト（重み）/ 時間
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include "model.hpp"
#include "prefill.cuh"
#include "prefill_tc.cuh"

using namespace senkou;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  uint32_t u32() { return (uint32_t)(u64() >> 32); }
  float uni() { return (u32() >> 8) * (1.0f / 16777216.0f); }
  float sym() { return uni() * 2.f - 1.f; }
  float gauss() { float a = uni() + 1e-7f, b = uni(); return sqrtf(-2.f * logf(a)) * cosf(6.2831853f * b); }
};
template <class T> T* dev_copy(const std::vector<T>& v) {
  T* p; SENKOU_CK(cudaMalloc((void**)&p, std::max<size_t>(v.size(), 1) * sizeof(T)));
  if (!v.empty()) SENKOU_CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
static QW upload(const Packed& P) {
  QW w{}; w.fmt = P.fmt; w.K = P.K; w.rows = (int)P.rows; w.q_rs = P.q_rs; w.aux_rs = P.aux_rs; w.d_rs = P.d_rs;
  w.q = dev_copy(P.q);
  if (!P.aux.empty()) w.aux = dev_copy(P.aux);
  if (!P.d.empty()) w.d = (const __half*)dev_copy(P.d);
  return w;
}
static double qwb(const QW& w) { return (double)w.rows * (w.q_rs + w.aux_rs + 2.0 * w.d_rs); }
// ggml のブロック列を乱数で（d は小さめ、符号も乱数）
static QW rand_qw(uint32_t type, int64_t rows, int K, Rng& r) {
  const size_t rb = ggml_row_bytes(type, K);
  std::vector<uint8_t> v(rb * rows);
  for (size_t i = 0; i + 8 <= v.size(); i += 8) { const uint64_t x = r.u64(); memcpy(&v[i], &x, 8); }
  int qk, bs; ggml_block(type, qk, bs);
  const int64_t nblk = rows * (K / qk);
  for (int64_t i = 0; i < nblk; i++) {
    uint8_t* B = v.data() + i * bs;
    uint16_t d = f2h(1e-3f + 3e-2f * r.uni()); if (r.u32() & 1) d |= 0x8000;
    if (type == GT_F32) { const float x = r.gauss() * 0.01f; memcpy(B, &x, 4); }
    else if (type == GT_Q6_K) memcpy(B + 208, &d, 2);
    else if (type != GT_Q3F) memcpy(B, &d, 2);
  }
  if (type == GT_Q3F) {  // 0061: 行の u8（1..255）と s（有限の正の値）を整える
    const int nc = K / 32;
    for (int64_t i = 0; i < rows; i++) {
      uint8_t* R = v.data() + i * rb;
      for (int c = 0; c < nc; c++) R[12 * nc + c] = (uint8_t)(1 + r.u32() % 255);
      const float sr = 1e-6f * (0.5f + r.uni()); memcpy(R + 13 * nc, &sr, 4);
    }
  }
  return upload(repack(type, v.data(), rows, K));
}
static QW rand_q4f(int64_t rows, int K, Rng& r, float sc = 0.02f) {
  std::vector<float> x((size_t)rows * K);
  for (auto& v : x) v = r.gauss() * sc;
  return upload(quantize_q4f(x.data(), rows, K));
}

static float* g_flush = nullptr;
__global__ void k_flush_read(const float4* p, size_t n, float* sink) {
  float s = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { const float4 v = p[i]; s += v.x + v.y + v.z + v.w; }
  if (s == 12345.f) *sink = s;
}
template <class F> static double time_med(F&& f, int reps = 15) {
  if (!g_flush) { SENKOU_CK(cudaMalloc(&g_flush, 64 << 20)); SENKOU_CK(cudaMemset(g_flush, 0, 64 << 20)); }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> v;
  for (int i = 0; i < reps + 2; i++) {
    k_flush_read<<<48 * 8, 256>>>((const float4*)g_flush, (64 << 20) / 16, g_flush);
    cudaEventRecord(a); f(); cudaEventRecord(b); SENKOU_CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); if (i >= 2) v.push_back(ms);
  }
  SENKOU_CK(cudaGetLastError());
  std::sort(v.begin(), v.end());
  cudaEventDestroy(a); cudaEventDestroy(b);
  return v[v.size() / 2];
}

static float* g_x = nullptr;  // [TMAX][HCD] の乱数
static float* dalloc(size_t n) { float* p; SENKOU_CK(cudaMalloc(&p, n * 4)); SENKOU_CK(cudaMemset(p, 0, n * 4)); return p; }

static void bench_hc() {
  Rng rng(5);
  QW qd = rand_q4f(LR, HCD, rng), qu = rand_q4f(HCD, LR, rng, 0.05f), qi = rand_qw(GT_F32, HC, HCD, rng);
  float *dwn = dalloc(HCD), *drs = dalloc(TMAX * HC), *dlo = dalloc(TMAX * LR), *dinj = dalloc(TMAX * HC), *dmix = dalloc((size_t)TMAX * E);
  float* dpart = dalloc((size_t)HC * TMAX * HC_PART_LD);
  { std::vector<float> wn(HCD, 1.f); SENKOU_CK(cudaMemcpy(dwn, wn.data(), HCD * 4, cudaMemcpyHostToDevice)); }
  Seg s0{}, s1{};
  s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
  s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
  SegList pre = make_seglist({s0, s1});
  const double mp = (qwb(qd) + qwb(qi)) / 1e6, mm = qwb(qu) / 1e6;
  printf("hc Q4F down+F32 inject %.2f MB, Q4F up %.2f MB\n", mp, mm);
  for (int T = 1; T <= 8; T++) {
    const double tp = time_med([&] { launch_hc_pre(T, pre, g_x, dwn, drs, dpart, 0); });
    const double tm = time_med([&] { launch_hc_mix(T, qu, pre, dpart, dlo, dinj, g_x, drs, dwn, dmix, 0); });
    const double tt = time_med([&] { launch_hc_pre(T, pre, g_x, dwn, drs, dpart, 0); launch_hc_mix(T, qu, pre, dpart, dlo, dinj, g_x, drs, dwn, dmix, 0); });
    printf("  T=%d pre %.4f ms (%.0f GB/s)  mix %.4f ms (%.0f GB/s)  both %.4f ms\n", T, tp, mp / tp, tm, mm / tm, tt);
  }
}

// MoE: 実データ寄りの重なり（T トークンのルーターの logits を共通の base + 雑音で）。n_u を表示
static void bench_moe() {
  Rng rng(7);
  // 0061: Q3F（dn 0 = Q4F。--exp-down-q4 の本体の down）
  struct M { const char* n; uint32_t gu, dn; } ms_[] = {{"IQ3_XXS/Q5_0", GT_IQ3_XXS, GT_Q5_0}, {"IQ4_XS/IQ4_NL", GT_IQ4_XS, GT_IQ4_NL},
                                                        {"IQ3_XXS/Q4F", GT_IQ3_XXS, 0}, {"IQ4_XS/Q4F", GT_IQ4_XS, 0},
                                                        {"Q3F/Q3F", GT_Q3F, GT_Q3F}, {"IQ3_XXS/Q3F", GT_IQ3_XXS, GT_Q3F}};
  float *dlog = dalloc(TMAX * NEXP), *dh = dalloc((size_t)(TMAX * TOPK + 1) * TMAX * FF), *dshg = dalloc(TMAX), *dinj = dalloc(TMAX * HC);
  float *dres = dalloc((size_t)TMAX * HCD), *dgsh = dalloc(TMAX * FF), *dush = dalloc(TMAX * FF), *dpart = dalloc((size_t)TMAX * (TOPK + 1) * E);
  MoeSched* dS; SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
  for (auto& m : ms_) {
    MoeW w{};
    w.gate = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng); w.up = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng);
    w.down = m.dn ? rand_qw(m.dn, (int64_t)NEXP * E, FF, rng) : rand_q4f((int64_t)NEXP * E, FF, rng);
    w.sgate = rand_q4f(FF, E, rng); w.sup = rand_q4f(FF, E, rng); w.sdown = rand_q4f(E, FF, rng);
    const double pg = (qwb(w.gate) + qwb(w.up)) / NEXP / 1e6, pd = qwb(w.down) / NEXP / 1e6, sd = qwb(w.sdown) / 1e6;
    printf("moe %s  per expert gu %.3f MB dn %.3f MB\n", m.n, pg, pd);
    for (int T = 1; T <= 8; T++) {
      std::vector<float> lg((size_t)T * NEXP), base(NEXP);
      for (auto& v : base) v = rng.gauss() * 2.f;
      for (int t = 0; t < T; t++) for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T);
      SENKOU_CK(cudaDeviceSynchronize());
      MoeSched S; SENKOU_CK(cudaMemcpy(&S, dS, sizeof S, cudaMemcpyDeviceToHost));
      const double ts = time_med([&] { k_moe_sched<<<1, NEXP>>>(dlog, dS, T); });
      const double tg = time_med([&] { launch_moe_gu(T, w, dS, g_x, dh, 0); });
      const double tg8 = time_med([&] { launch_moe_gu(T, w, dS, g_x, dh, 0, true); });
      const double td = time_med([&] { launch_moe_dn(T, w, dS, dh, dgsh, dush, dpart, 0); });
      const double tc = time_med([&] { launch_moe_comb(T, dS, dpart, dshg, dinj, dres, 0); });
      printf("  T=%d n_u %2d sched %.4f  gu %.4f ms (%.0f GB/s) i8 %.4f ms (%.0f GB/s)  dn %.4f ms (%.0f GB/s)  comb %.4f\n", T, S.n_u, ts, tg, S.n_u * pg / tg, tg8, S.n_u * pg / tg8, td,
             (S.n_u * pd + sd) / td, tc);
    }
    for (const void* p : {(const void*)w.gate.q, (const void*)w.gate.d, (const void*)w.up.q, (const void*)w.up.d, (const void*)w.down.q,
                          (const void*)w.down.d, (const void*)w.down.aux, (const void*)w.gate.aux, (const void*)w.up.aux})
      if (p) cudaFree((void*)p);
  }
}

// M8B: まとめた prefill の MoE gu / dn（n トークン、ルーティングは乱数の logits から k_pf_route で作る）
static void bench_pfmoe() {
  Rng rng(31);
  // 0061: Q3F（dn 0 = Q4F。--exp-down-q4 の本体の down）
  struct M { const char* n; uint32_t gu, dn; } ms_[] = {{"IQ3_XXS/Q5_0", GT_IQ3_XXS, GT_Q5_0}, {"IQ4_XS/IQ4_NL", GT_IQ4_XS, GT_IQ4_NL},
                                                        {"IQ3_XXS/Q4F", GT_IQ3_XXS, 0}, {"IQ4_XS/Q4F", GT_IQ4_XS, 0},
                                                        {"Q3F/Q3F", GT_Q3F, GT_Q3F}, {"IQ3_XXS/Q3F", GT_IQ3_XXS, GT_Q3F}};
  const int NMAX = 1024;
  float *dlog = dalloc((size_t)NMAX * NEXP), *dx = dalloc((size_t)NMAX * E), *dhb = dalloc((size_t)NMAX * TOPK * FF), *dpart = dalloc((size_t)NMAX * (TOPK + 1) * E);
  float* dsw = dalloc((size_t)NMAX * TOPK);
  int *dse, *dec, *deo, *decur, *del, *dit;
  SENKOU_CK(cudaMalloc(&dit, pf_items_max(NMAX) * 4));
  SENKOU_CK(cudaMalloc(&dse, NMAX * TOPK * 4)); SENKOU_CK(cudaMalloc(&dec, NEXP * 4)); SENKOU_CK(cudaMalloc(&deo, (NEXP + 1) * 4));  // Codex2 #15: k_pf_scan は deo[NEXP] に総数を書く
  SENKOU_CK(cudaMalloc(&decur, NEXP * 4)); SENKOU_CK(cudaMalloc(&del, NMAX * TOPK * 4));
  { std::vector<float> h((size_t)NMAX * E); for (auto& v : h) v = rng.gauss(); SENKOU_CK(cudaMemcpy(dx, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
  for (auto& m : ms_) {
    MoeW w{};
    w.gate = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng); w.up = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng);
    w.down = m.dn ? rand_qw(m.dn, (int64_t)NEXP * E, FF, rng) : rand_q4f((int64_t)NEXP * E, FF, rng);
    const double pg = (qwb(w.gate) + qwb(w.up)) / 1e6, pd = qwb(w.down) / 1e6;
    printf("pfmoe %s  all experts gu %.1f MB dn %.1f MB\n", m.n, pg, pd);
    for (int n : {128, 256, 512, 1024}) {
      std::vector<float> lg((size_t)n * NEXP), base(NEXP);
      const float skew = getenv("M9SKEW") ? (float)atof(getenv("M9SKEW")) : 1.0f;  // 実機は偏りが大きい（中央値 20〜47、最大 2800 トークン）
    for (auto& v : base) v = rng.gauss() * skew;
      for (int t = 0; t < n; t++) for (int e = 0; e < NEXP; e++) lg[(size_t)t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
      SENKOU_CK(cudaMemset(dec, 0, NEXP * 4));
      k_pf_route<<<(n + 7) / 8, 256>>>(dlog, n, dse, dsw, dec);
      k_pf_scan<<<1, NEXP>>>(dec, deo, decur, dit);
      k_pf_fill<<<(n * TOPK + 255) / 256, 256>>>(dse, n * TOPK, decur, del);
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<int> ec(NEXP); SENKOU_CK(cudaMemcpy(ec.data(), dec, NEXP * 4, cudaMemcpyDeviceToHost));
      int used = 0, mx = 0; for (int v : ec) { used += v > 0; mx = std::max(mx, v); }
      const double tg = time_med([&] { launch_pf_gu(w, dec, deo, del, dit, n, dx, dhb, 0); }, 7);
      const double td = time_med([&] { launch_pf_dn(w, dec, deo, del, dit, n, dhb, dpart, 0); }, 7);
      const double tgt = time_med([&] { launch_pf_gu(w, dec, deo, del, dit, n, dx, dhb, 0, true); }, 7);
      const double tdt = time_med([&] { launch_pf_dn(w, dec, deo, del, dit, n, dhb, dpart, 0, true); }, 7);
      printf("  n=%4d tensor core  gu %.3f ms (%.0f GB/s)  dn %.3f ms (%.0f GB/s)\n", n, tgt, pg * used / NEXP / tgt, tdt, pd * used / NEXP / tdt);
      const double fg = 2.0 * n * TOPK * 2 * FF * E / tg / 1e9, fd = 2.0 * n * TOPK * FF * E / td / 1e9;
      printf("  n=%4d used %3d max %3d  gu %.3f ms (%.0f GB/s, %.1f TFLOPS)  dn %.3f ms (%.0f GB/s, %.1f TFLOPS)\n", n, used, mx, tg, pg * used / NEXP / tg,
             fg, td, pd * used / NEXP / td, fd);
    }
    for (const void* p : {(const void*)w.gate.q, (const void*)w.gate.d, (const void*)w.up.q, (const void*)w.up.d, (const void*)w.down.q,
                          (const void*)w.down.d, (const void*)w.down.aux, (const void*)w.gate.aux, (const void*)w.up.aux})
      if (p) cudaFree((void*)p);
  }
}

// ルーター（Q8_0 512 + 1）+ 共有エキスパートの gate / up（Q4F 640 + 640）を 1 回の起動で
static void bench_router() {
  Rng rng(9);
  QW r = rand_qw(GT_Q8_0, NEXP, E, rng), sh = rand_qw(GT_Q8_0, 1, E, rng), sg = rand_q4f(FF, E, rng), su = rand_q4f(FF, E, rng);
  float *rl = dalloc(TMAX * NEXP), *shg = dalloc(TMAX), *gsh = dalloc(TMAX * FF), *ush = dalloc(TMAX * FF);
  auto mk = [](QW w, float* y, int ldy) { Seg s{}; s.w = w; s.y = y; s.ldy = ldy; s.op = OP_STORE; return s; };
  SegList L = make_seglist({mk(r, rl, NEXP), mk(sh, shg, 1), mk(sg, gsh, FF), mk(su, ush, FF)});
  const double mb = (qwb(r) + qwb(sh) + qwb(sg) + qwb(su)) / 1e6;
  printf("router Q8_0 513 + Q4F 1280 rows %.2f MB\n", mb);
  for (int T = 1; T <= 8; T++) {
    const double t = time_med([&] { launch_gemv(T, L, g_x, E, E, nullptr, 0); });
    printf("  T=%d %.4f ms (%.0f GB/s)\n", T, t, mb / t);
  }
}

static void bench_gemv() {
  Rng rng(11);
  struct G { const char* n; int rows, K; } gs[] = {{"gdn_out Q4F 2560x6144", E, VD}, {"attn_out Q4F 2560x6144", E, NH * HD},
                                                   {"gdn_proj Q4F 16384x2560 (qkv+gate)", QKV + VD, E}};
  float* dy = dalloc((size_t)TMAX * 32768);
  for (auto& g : gs) {
    QW w = rand_q4f(g.rows, g.K, rng);
    Seg s{}; s.w = w; s.y = dy; s.ldy = g.rows; s.op = OP_STORE;
    SegList L = make_seglist({s});
    const double mb = qwb(w) / 1e6;
    printf("gemv %s %.2f MB\n", g.n, mb);
    for (int T = 1; T <= 8; T++) {
      const double t = time_med([&] { launch_gemv(T, L, g_x, g.K, g.K, nullptr, 0); });
      printf("  T=%d %.4f ms (%.0f GB/s)\n", T, t, mb / t);
    }
  }
}

// 0060: BF16 の gemv（RadixArk の dense はすべて BF16）。gdn_proj の形（qkv + gate、x 共有）と出力層の形。比べる Q8_0 も
static void bench_gemvbf() {
  Rng rng(23);
  struct G { const char* n; uint32_t t; int rows, K; } gs[] = {{"gdn_proj BF16", GT_BF16, QKV + VD, E}, {"gdn_proj Q8_0", GT_Q8_0, QKV + VD, E},
                                                               {"gdn_out BF16", GT_BF16, E, VD}, {"head BF16", GT_BF16, 248320, E}};
  float* dy = dalloc((size_t)TMAX * 248320);
  for (auto& g : gs) {
    QW w = rand_qw(g.t, g.rows, g.K, rng);
    Seg s{}; s.w = w; s.y = dy; s.ldy = g.rows; s.op = OP_STORE;
    SegList L = make_seglist({s});
    const double mb = qwb(w) / 1e6;
    printf("gemvbf %s %dx%d %.2f MB:", g.n, g.rows, g.K, mb);
    for (int T = 1; T <= 4; T++) {
      const double t = time_med([&] { launch_gemv(T, L, g_x, g.K, g.K, nullptr, 0); });
      printf("  T=%d %.4f ms (%.0f GB/s)", T, t, mb / t);
    }
    printf("\n");
    cudaFree((void*)w.q); if (w.d) cudaFree((void*)w.d);
  }
}

// M4: 形式ごとのデコードの速さ（同じ gemv カーネル、12800×2560。T は 1 / 4 / 8 だけ実体化されている）
static void bench_gemvq() {
  Rng rng(19);
  struct G { const char* n; uint32_t t; } gs[] = {{"IQ3_XXS", GT_IQ3_XXS}, {"IQ4_XS", GT_IQ4_XS}, {"IQ2_S", GT_IQ2_S}, {"Q5_0", GT_Q5_0}, {"IQ4_NL", GT_IQ4_NL}};
  float* dy = dalloc((size_t)TMAX * 131072);
  for (auto& g : gs) {
    // SENKOU_GQ_ROWS で行数（既定 12800 は L2 に収まる。128000 で DRAM から）
    const int rows = getenv("SENKOU_GQ_ROWS") ? atoi(getenv("SENKOU_GQ_ROWS")) : 12800;
    QW w = rand_qw(g.t, rows, E, rng);
    Seg s{}; s.w = w; s.y = dy; s.ldy = rows; s.op = OP_STORE;
    SegList L = make_seglist({s});
    const double mb = qwb(w) / 1e6;
    printf("gemvq %s %dx2560 %.2f MB:", g.n, rows, mb);
    for (int T : {1, 4}) {
      const double t = time_med([&] { launch_gemv(T, L, g_x, E, E, nullptr, 0); });
      printf("  T=%d %.4f ms (%.0f GB/s)", T, t, mb / t);
    }
    printf("\n");
  }
}

static void bench_head() {
  Rng rng(13);
  const int rows = 248320, K = E;
  std::vector<uint32_t> bits((size_t)rows * (K / 32)); for (auto& b : bits) b = rng.u32();
  std::vector<float> sc(rows); for (auto& v : sc) v = 0.01f + 0.001f * rng.uni();
  Head1 h{rows, K, K / 32, dev_copy(bits), dev_copy(sc)};
  float* dscore = dalloc((size_t)TMAX * rows);
  const double mb = rows * (K / 8.0 + 4) / 1e6;
  printf("head1 score %d rows %.1f MB\n", rows, mb);
  for (int T = 1; T <= 8; T++) {
    const double t = time_med([&] { launch_head1_score(T, h, g_x, K, nullptr, dscore, 0); });
    printf("  T=%d %.4f ms (%.0f GB/s)\n", T, t, mb / t);
  }
  {  // 0068 Phase 3A: int8 mma の版（k_head1_quant + k_head1_mma）と topk（上位 128）を行数 1..8 で
    int8_t* xq; float* sct; int* sqt; uint32_t* bk; int* bi; int* cand;
    SENKOU_CK(cudaMalloc(&xq, (size_t)H1M_NMAX * K)); SENKOU_CK(cudaMalloc(&sct, H1M_NMAX * 4)); SENKOU_CK(cudaMalloc(&sqt, H1M_NMAX * 4));
    SENKOU_CK(cudaMalloc(&bk, (size_t)TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&bi, (size_t)TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&cand, (size_t)TMAX * 1025 * 4));
    for (int T = 1; T <= 8; T++) {
      const double t = time_med([&] { launch_head1_mma(h, g_x, K, T, xq, sct, sqt, dscore, 0); });
      const double tk = time_med([&] { launch_topk(dscore, rows, 128, 128, nullptr, T, bk, bi, cand, 0); });
      printf("  mma T=%d %.4f ms (%.0f GB/s)  topk128 %.4f ms\n", T, t, mb / t, tk);
    }
  }
  for (int w : {48, 32}) {  // M5 --draft-head-words（表の先頭の w 語だけを詰め直したもの）
    Head1 hw{rows, K, w, (const uint32_t*)dalloc((size_t)rows * w), h.scale};
    const double t = time_med([&] { launch_head1_score(1, hw, g_x, K, nullptr, dscore, 0); });
    printf("  words %d T=1 %.4f ms (%.0f GB/s)\n", w, t, rows * (w * 4.0 + 4) / 1e6 / t);
  }
}
// M8A: HEAD_2BIT の 1 段目（248,320 行 × 40 塊 × 18 B = 178.8 MB）。帯域達成率は 240 GB/s に対して（0001）
static void bench_head2() {
  Rng rng(29);
  const int rows = 248320, K = E, NB = K / H2_BLK;
  std::vector<uint32_t> q((size_t)rows * NB * 4); for (auto& v : q) v = rng.u32();
  std::vector<__half> d((size_t)rows * NB); for (auto& v : d) v = __float2half(0.001f + 0.001f * rng.uni());
  Head2 h{rows, K, NB, (const uint4*)dev_copy(q), dev_copy(d)};
  float* dscore = dalloc((size_t)TMAX * rows);
  const double mb = rows * (double)NB * 18 / 1e6;
  printf("head2 score %d rows %.1f MB\n", rows, mb);
  for (int T = 1; T <= 8; T++) {
    const double t = time_med([&] { launch_head2_score(T, h, g_x, K, nullptr, dscore, 0); });
    printf("  T=%d %.4f ms (%.0f GB/s, %.1f%% of 240)\n", T, t, mb / t, mb / t / 2.4);
  }
}

// グラフの中で続けて回したときの 1 回の時間（重みは 8 組を順に使い、L2 に残らない大きさにする）。
// 測るのは「同じ種類のカーネルを 32 回続けた」グラフ 1 回の時間 / 32（起動の間の隙間も含む。実際のラウンドに近い）
template <class F> static double time_graph(F&& f, int n = 32, int reps = 9) {
  if (!g_flush) { SENKOU_CK(cudaMalloc(&g_flush, 64 << 20)); SENKOU_CK(cudaMemset(g_flush, 0, 64 << 20)); }  // chain だけを回すとき
  cudaStream_t st; SENKOU_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t g; cudaGraphExec_t ge;
  SENKOU_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < n; i++) f(i, st);
  SENKOU_CK(cudaStreamEndCapture(st, &g));
  SENKOU_CK(cudaGraphInstantiate(&ge, g, 0));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> v;
  for (int r = 0; r < reps + 2; r++) {
    k_flush_read<<<48 * 8, 256, 0, st>>>((const float4*)g_flush, (64 << 20) / 16, g_flush);
    cudaEventRecord(a, st); SENKOU_CK(cudaGraphLaunch(ge, st)); cudaEventRecord(b, st); SENKOU_CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 2) v.push_back(ms);
  }
  SENKOU_CK(cudaGetLastError());
  std::sort(v.begin(), v.end());
  cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
  return v[v.size() / 2] / n;
}
static void bench_chain() {
  Rng rng(17);
  constexpr int NS = 8;
  float* dy = dalloc((size_t)TMAX * 32768);
  // gdn_out の形（Q4F 2560×6144）
  {
    std::vector<SegList> L;
    double mb = 0;
    for (int i = 0; i < NS; i++) {
      QW w = rand_q4f(E, VD, rng);
      Seg s{}; s.w = w; s.y = dy; s.ldy = E; s.op = OP_STORE;
      L.push_back(make_seglist({s})); mb = qwb(w) / 1e6;
    }
    printf("chain gemv Q4F 2560x6144 (%.2f MB):", mb);
    for (int T : {1, 2, 3, 4, 6, 8}) {
      const double t = time_graph([&](int i, cudaStream_t st) { launch_gemv(T, L[i % NS], g_x, VD, VD, nullptr, st); });
      printf("  T=%d %.4f ms (%.0f GB/s)", T, t, mb / t);
    }
    printf("\n");
  }
  // gdn_proj の形（Q4F 16384×2560）
  {
    std::vector<SegList> L;
    double mb = 0;
    for (int i = 0; i < NS; i++) {
      QW w = rand_q4f(QKV + VD, E, rng);
      Seg s{}; s.w = w; s.y = dy; s.ldy = QKV + VD; s.op = OP_STORE;
      L.push_back(make_seglist({s})); mb = qwb(w) / 1e6;
    }
    printf("chain gemv Q4F 16384x2560 (%.2f MB):", mb);
    for (int T : {1, 2, 3, 4, 6, 8}) {
      const double t = time_graph([&](int i, cudaStream_t st) { launch_gemv(T, L[i % NS], g_x, E, E, nullptr, st); });
      printf("  T=%d %.4f ms (%.0f GB/s)", T, t, mb / t);
    }
    printf("\n");
  }
  // hc（pre + mix）
  {
    float *dwn = dalloc(HCD), *drs = dalloc(TMAX * HC), *dlo = dalloc(TMAX * LR), *dinj = dalloc(TMAX * HC), *dmix = dalloc((size_t)TMAX * E);
    float* dpart = dalloc((size_t)HC * TMAX * HC_PART_LD);
    { std::vector<float> wn(HCD, 1.f); SENKOU_CK(cudaMemcpy(dwn, wn.data(), HCD * 4, cudaMemcpyHostToDevice)); }
    std::vector<SegList> P; std::vector<QW> U;
    double mb = 0;
    for (int i = 0; i < NS; i++) {
      QW qd = rand_q4f(LR, HCD, rng), qu = rand_q4f(HCD, LR, rng, 0.05f), qi = rand_qw(GT_F32, HC, HCD, rng);
      Seg s0{}, s1{};
      s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
      s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
      P.push_back(make_seglist({s0, s1})); U.push_back(qu);
      mb = (qwb(qd) + qwb(qi) + qwb(qu)) / 1e6;
    }
    printf("chain hc pre+mix (%.2f MB):", mb);
    for (int T : {1, 2, 3, 4, 6, 8}) {
      const double tp = time_graph([&](int i, cudaStream_t st) { launch_hc_pre(T, P[i % NS], g_x, dwn, drs, dpart, st); });
      const double t = time_graph([&](int i, cudaStream_t st) {
        launch_hc_pre(T, P[i % NS], g_x, dwn, drs, dpart, st);
        launch_hc_mix(T, U[i % NS], P[i % NS], dpart, dlo, dinj, g_x, drs, dwn, dmix, st);
      });
      printf("  T=%d pre %.4f pre+mix %.4f ms (%.0f GB/s)", T, tp, t, mb / t);
      // M5: 1 回の起動にまとめた版
      HcBar bar{}; { unsigned* b; SENKOU_CK(cudaMalloc(&b, 8)); SENKOU_CK(cudaMemset(b, 0, 8)); bar.cnt = b; bar.gen = b + 1; }
      bool fok = true;
      const double tf = time_graph([&](int i, cudaStream_t st) {
        fok &= launch_hc_fused(T, P[i % NS], g_x, dwn, drs, dpart, U[i % NS], dlo, dinj, dmix, bar, st);
      });
      if (fok) printf(" fused %.4f ms (%.0f GB/s)", tf, mb / tf); else printf(" fused -");
    }
    printf("\n");
  }
}

// M6: 変えたもの・試したものの A/B（グラフ内で続けて回す。重み・スケジュールは 32 組で DRAM から）。
// コンパイル時の切り替え（gemv の 2 行同時 SENKOU_GEMV_PAIR、gu の先読み SENKOU_GU_PF）は M6 のプロトタイプで計測した
static void bench_m6() {
  Rng rng(23);
  constexpr int NS = 32;
  // 1) hc: 前の k_hc_pre / k_hc_mix と Q4F 専用（k_hc_pre_q4 / k_hc_mix_q4）
  {
    float *dwn = dalloc(HCD), *drs = dalloc(TMAX * HC), *dlo = dalloc(TMAX * LR), *dinj = dalloc(TMAX * HC), *dmix = dalloc((size_t)TMAX * E);
    float* dpart = dalloc((size_t)HC * TMAX * HC_PART_LD);
    { std::vector<float> wn(HCD); for (auto& v : wn) v = 1.f + 0.1f * rng.gauss(); SENKOU_CK(cudaMemcpy(dwn, wn.data(), HCD * 4, cudaMemcpyHostToDevice)); }
    std::vector<SegList> P; std::vector<QW> U; double mb = 0;
    for (int i = 0; i < NS; i++) {
      QW qd = rand_q4f(LR, HCD, rng), qu = rand_q4f(HCD, LR, rng, 0.05f), qi = rand_qw(GT_F32, HC, HCD, rng);
      Seg s0{}, s1{};
      s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
      s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
      P.push_back(make_seglist({s0, s1})); U.push_back(qu); mb = (qwb(qd) + qwb(qi) + qwb(qu)) / 1e6;
    }
    printf("m6 hc pre+mix 32 sets (%.2f MB): old -> new\n", mb);
    const int keep = hc_q4_flag();
    for (int T = 1; T <= 4; T++) {
      double tp[2], tb[2];
      for (int nw = 0; nw < 2; nw++) {
        hc_q4_flag() = nw;
        tp[nw] = time_graph([&](int i, cudaStream_t st) { launch_hc_pre(T, P[i], g_x, dwn, drs, dpart, st); });
        tb[nw] = time_graph([&](int i, cudaStream_t st) {
          launch_hc_pre(T, P[i], g_x, dwn, drs, dpart, st);
          launch_hc_mix(T, U[i], P[i], dpart, dlo, dinj, g_x, drs, dwn, dmix, st);
        });
      }
      printf("  T=%d pre %.4f -> %.4f ms  pre+mix %.4f -> %.4f ms (%.0f -> %.0f GB/s)\n", T, tp[0], tp[1], tb[0], tb[1], mb / tb[0], mb / tb[1]);
    }
    hc_q4_flag() = keep;
  }
  // 2) gdn_proj: Q4F 10240 + 6144 行 + F32 の alpha / beta 32 + 32 行。F32 を先に（slow_first、M6 の途中で入れて戻した）と後ろ（既定）
  {
    float* dy = dalloc((size_t)TMAX * 20000);
    std::vector<SegList> A, B; double mb = 0;
    for (int i = 0; i < 6; i++) {
      QW q1 = rand_q4f(10240, E, rng), q2 = rand_q4f(6144, E, rng), fa = rand_qw(GT_F32, 32, E, rng), fb = rand_qw(GT_F32, 32, E, rng);
      auto mk = [&](QW w, int off) { Seg s{}; s.w = w; s.y = dy + off; s.ldy = 20000; s.op = OP_STORE; return s; };
      A.push_back(make_seglist({mk(q1, 0), mk(q2, 10240), mk(fa, 16384), mk(fb, 16416)}, false));
      B.push_back(make_seglist({mk(q1, 0), mk(q2, 10240), mk(fa, 16384), mk(fb, 16416)}, true));
      mb = (qwb(q1) + qwb(q2) + qwb(fa) + qwb(fb)) / 1e6;
    }
    printf("m6 gdn_proj Q4F + F32 (%.2f MB): F32 last (default) / F32 first\n", mb);
    for (int T : {1, 4}) {
      const double ta = time_graph([&](int i, cudaStream_t st) { launch_gemv(T, A[i % 6], g_x, E, E, nullptr, st); });
      const double tb = time_graph([&](int i, cudaStream_t st) { launch_gemv(T, B[i % 6], g_x, E, E, nullptr, st); });
      printf("  T=%d %.4f ms (%.0f GB/s) / %.4f ms (%.0f GB/s)\n", T, ta, mb / ta, tb, mb / tb);
    }
  }
  // 3) MoE（T=4、top-p 0.65・mink 4 のスケジュール 32 組。n_u は実機の 12.8 に近い）: gu の rpw 4（前）/ 2（既定）、down + combine の別 / 一緒
  {
    constexpr int T = 4;
    float *dlog = dalloc(TMAX * NEXP), *dh = dalloc((size_t)(TMAX * TOPK + 1) * TMAX * FF), *dpart = dalloc((size_t)TMAX * (TOPK + 1) * E);
    float *dgsh = dalloc(TMAX * FF), *dush = dalloc(TMAX * FF), *dshg = dalloc(TMAX), *dinj = dalloc(TMAX * HC), *dres = dalloc((size_t)TMAX * HCD);
    std::vector<MoeSched*> S(NS); double nu = 0;
    for (int i = 0; i < NS; i++) {
      std::vector<float> lg((size_t)T * NEXP), base(NEXP);
      for (auto& v : base) v = rng.gauss() * 2.f;
      for (int t = 0; t < T; t++) for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
      SENKOU_CK(cudaMalloc(&S[i], sizeof(MoeSched)));
      k_moe_sched<<<1, NEXP>>>(dlog, S[i], T, MoeTopP{0.65f, 0.65f, 4});
      MoeSched h; SENKOU_CK(cudaMemcpy(&h, S[i], sizeof h, cudaMemcpyDeviceToHost)); nu += h.n_u;
    }
    nu /= NS;
    struct Mt { const char* n; uint32_t gu, dn; } mts[] = {{"IQ3_XXS/IQ4_NL", GT_IQ3_XXS, GT_IQ4_NL}, {"IQ4_XS/Q4F", GT_IQ4_XS, 0}};
    for (auto& m : mts) {
      MoeW w{};
      w.gate = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng); w.up = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng);
      w.down = m.dn ? rand_qw(m.dn, (int64_t)NEXP * E, FF, rng) : rand_q4f((int64_t)NEXP * E, FF, rng);
      w.sgate = rand_q4f(FF, E, rng); w.sup = rand_q4f(FF, E, rng); w.sdown = rand_q4f(E, FF, rng);
      const double pg = (qwb(w.gate) + qwb(w.up)) / NEXP / 1e6, pd = qwb(w.down) / NEXP / 1e6 + qwb(w.sdown) / nu / 1e6;
      auto gu = [&](int rpw, int i, cudaStream_t st) {
        const dim3 g(FF / (8 * rpw), T * TOPK);
        if (m.gu == GT_IQ3_XXS) k_moe_gu2<4><<<g, 256, T * E * 4, st>>>(w, S[i], g_x, dh, T, rpw);
        else k_moe_gu<FMT_IQ4_XS, 4><<<g, 256, T * E * 4, st>>>(w, S[i], g_x, dh, T, rpw);
      };
      const double g4 = time_graph([&](int i, cudaStream_t st) { gu(4, i, st); }), g2 = time_graph([&](int i, cudaStream_t st) { gu(2, i, st); });
      const double d0 = time_graph([&](int i, cudaStream_t st) {
        launch_moe_dn(T, w, S[i], dh, dgsh, dush, dpart, st); launch_moe_comb(T, S[i], dpart, dshg, dinj, dres, st); });
      const double d1 = time_graph([&](int i, cudaStream_t st) { launch_moe_dn(T, w, S[i], dh, dgsh, dush, dpart, st, DnComb{dshg, dinj, dres, true}); });
      printf("m6 moe %s T=4 n_u %.2f: gu rpw 4 %.4f -> rpw 2 %.4f ms (%.0f -> %.0f GB/s)  dn+comb %.4f -> fused %.4f ms (%.0f -> %.0f GB/s)\n", m.n, nu,
             g4, g2, nu * pg / g4, nu * pg / g2, d0, d1, nu * pd / d0, nu * pd / d1);
      for (const void* p : {(const void*)w.gate.q, (const void*)w.gate.d, (const void*)w.up.q, (const void*)w.up.d, (const void*)w.down.q,
                            (const void*)w.down.d, (const void*)w.down.aux, (const void*)w.gate.aux, (const void*)w.up.aux})
        if (p) cudaFree((void*)p);
    }
  }
}


// ---------------------------------------------------------------- M9 Step 9A: GB10 の行列演算の実効値
// mma.sync のピーク（レジスタだけで回す）と cuBLAS の fp16 GEMM（16F × 16F → 32F）
template <int MODE>  // 0: f16 m16n8k16 (f32 acc), 1: s8 m16n8k32 (s32 acc), 2: f16 m16n8k16 (f16 acc)
__global__ void __launch_bounds__(256) k_mma_peak(int iters, float* sink) {
  uint32_t a0 = threadIdx.x * 0x01010101u, a1 = a0 ^ 0x5a5a5a5au, a2 = a0 + 7, a3 = a0 * 3, b0 = a0 ^ 0x33u, b1 = a1 + 1;
  float c[4][4] = {};
  int ci[4][4] = {};
  uint32_t ch[4][2] = {};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if constexpr (MODE == 0)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else if constexpr (MODE == 1)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(ci[j][0]), "+r"(ci[j][1]), "+r"(ci[j][2]), "+r"(ci[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                     : "+r"(ch[j][0]), "+r"(ch[j][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  float s = 0.f;
  for (int j = 0; j < 4; j++) for (int q = 0; q < 4; q++) s += c[j][q] + (float)ci[j][q] + (q < 2 ? (float)ch[j][q] : 0.f);
  if (s == 1.2345f) *sink = s;
}
static void bench_m9peak() {
  float* sink = dalloc(1);
  const int iters = 4096;
  const char* nm[3] = {"f16 m16n8k16 f32acc", "s8 m16n8k32 s32acc", "f16 m16n8k16 f16acc"};
  for (int mode = 0; mode < 3; mode++) {
    for (int bpsm : {1, 2, 4}) {
      const int nb = 48 * bpsm;
      auto run = [&] {
        if (mode == 0) k_mma_peak<0><<<nb, 256>>>(iters, sink);
        else if (mode == 1) k_mma_peak<1><<<nb, 256>>>(iters, sink);
        else k_mma_peak<2><<<nb, 256>>>(iters, sink);
      };
      const double t = time_med(run, 7);
      const double macs = (double)nb * 8 * iters * 4 * (mode == 1 ? 16 * 8 * 32 : 16 * 8 * 16);
      printf("m9peak mma %s blocks/SM %d: %.3f ms  %.1f T%s\n", nm[mode], bpsm, t, 2 * macs / t / 1e9, mode == 1 ? "OPS" : "FLOPS");
    }
  }
  // cuBLAS fp16 GEMM: C(R × n) = Wᵀ X（prefill の dense と同じ呼び方）
  cublasHandle_t h; SENKOU_CB(cublasCreate(&h));
  struct S_ { int n, R, K; const char* what; } sh[] = {
      {2048, 2560, 6144, "gdn_out/attn_out"}, {4096, 2560, 6144, "gdn_out/attn_out"}, {2048, 16480, 2560, "gdn_proj"},
      {4096, 16480, 2560, "gdn_proj"}, {2048, 324, 10240, "hc down"}, {4096, 324, 10240, "hc down"}, {2048, 10240, 320, "hc up"},
      {4096, 10240, 320, "hc up"}, {512, 2560, 6144, "gdn_out B512"}, {512, 16480, 2560, "gdn_proj B512"}, {8192, 8192, 8192, "square"}};
  __half *A, *X; float* Y;
  SENKOU_CK(cudaMalloc(&A, (size_t)16480 * 10240 * 2)); SENKOU_CK(cudaMalloc(&X, (size_t)8192 * 10240 * 2)); SENKOU_CK(cudaMalloc(&Y, (size_t)8192 * 16480 * 4));
  SENKOU_CK(cudaMemset(A, 0, (size_t)16480 * 10240 * 2)); SENKOU_CK(cudaMemset(X, 0, (size_t)8192 * 10240 * 2));
  const float one = 1.f, zero = 0.f;
  for (auto& s : sh) {
    if ((size_t)s.R * s.K > (size_t)16480 * 10240 || (size_t)s.n * s.K > (size_t)8192 * 10240) continue;
    for (int fp16acc = 0; fp16acc < 2; fp16acc++) {
      const double t = time_med([&] {
        if (fp16acc) {
          const __half o = __float2half(1.f), z = __float2half(0.f);
          SENKOU_CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.R, s.n, s.K, &o, A, CUDA_R_16F, s.K, X, CUDA_R_16F, s.K, &z, Y, CUDA_R_16F, s.R,
                              CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
        } else
          SENKOU_CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.R, s.n, s.K, &one, A, CUDA_R_16F, s.K, X, CUDA_R_16F, s.K, &zero, Y, CUDA_R_32F, s.R,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      }, 7);
      printf("m9peak cublas fp16 %s n %d R %d K %d (%s): %.3f ms  %.1f TFLOPS\n", fp16acc ? "f16acc" : "f32acc", s.n, s.R, s.K, s.what, t,
             2.0 * s.n * s.R * s.K / t / 1e9);
    }
  }
  // cuBLAS int8 GEMM（s8 × s8 → s32、TN）
  {
    int8_t *Ai, *Xi; int32_t* Yi;
    SENKOU_CK(cudaMalloc(&Ai, (size_t)8192 * 8192)); SENKOU_CK(cudaMalloc(&Xi, (size_t)8192 * 8192)); SENKOU_CK(cudaMalloc(&Yi, (size_t)8192 * 8192 * 4));
    SENKOU_CK(cudaMemset(Ai, 1, (size_t)8192 * 8192)); SENKOU_CK(cudaMemset(Xi, 1, (size_t)8192 * 8192));
    const int32_t io = 1, iz = 0;
    for (int n : {2048, 4096, 8192}) {
      const int R = 8192, K = 8192;
      const double t = time_med([&] {
        SENKOU_CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, R, n, K, &io, Ai, CUDA_R_8I, K, Xi, CUDA_R_8I, K, &iz, Yi, CUDA_R_32I, R, CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT));
      }, 7);
      printf("m9peak cublas int8 n %d R %d K %d: %.3f ms  %.1f TOPS\n", n, R, K, t, 2.0 * n * R * K / t / 1e9);
    }
    cudaFree(Ai); cudaFree(Xi); cudaFree(Yi);
  }
  cudaFree(A); cudaFree(X); cudaFree(Y); cublasDestroy(h);
}

// ---------------------------------------------------------------- M9: 長い prefill のテンソルコア経路の部品（n トークン）
static void bench_m9() {
  Rng rng(41);
  const int n = getenv("M9N") ? atoi(getenv("M9N")) : 4096;
  // 1) GDN の逐次更新（48 ヘッド）
  {
    float *S = dalloc((size_t)NVH * DS * DS), *cb = dalloc((size_t)n * QKV), *gb = dalloc((size_t)n * NVH * 2), *oraw = dalloc((size_t)n * VD), *z = dalloc((size_t)n * VD), *nw = dalloc(DS), *o = dalloc((size_t)n * VD);
    const double t1 = time_med([&] { launch_gdn_rec16(S, cb, gb, n, oraw, 0); }, 5);
    const double a1 = time_med([&] { k_gdn_rec16<128, 1><<<dim3(NVH, 1), 512>>>(S, cb, gb, n, oraw); }, 5);
    const double a2 = time_med([&] { k_gdn_rec16<128, 2><<<dim3(NVH, 1), 256>>>(S, cb, gb, n, oraw); }, 5);
    const double a4 = time_med([&] { k_gdn_rec16<128, 4><<<dim3(NVH, 1), 128>>>(S, cb, gb, n, oraw); }, 5);
    const double b2 = time_med([&] { k_gdn_rec16<64, 2><<<dim3(NVH, 2), 128>>>(S, cb, gb, n, oraw); }, 5);
    const double b4 = time_med([&] { k_gdn_rec16<32, 2><<<dim3(NVH, 4), 64>>>(S, cb, gb, n, oraw); }, 5);
    const double b8 = time_med([&] { k_gdn_rec16<64, 4><<<dim3(NVH, 2), 64>>>(S, cb, gb, n, oraw); }, 5);
    printf("m9 gdn rec16 RB/RPT 128/1 %.3f 128/2 %.3f 128/4 %.3f 64/2 %.3f 32/2 %.3f 64/4 %.3f ms\n", a1, a2, a4, b2, b4, b8);
    const double t0 = time_med([&] { k_pf_gdn_rec<<<NVH, 512>>>(S, cb, gb, z, nw, n, o); }, 5);
    const double t2 = time_med([&] { k_gdn_norm16<<<(n * NVH + 7) / 8, 256>>>(oraw, z, nw, n, o); }, 5);
    printf("m9 gdn n=%d: rec16 %.3f ms (%.2f us/token)  norm16 %.3f ms  | M8 k_pf_gdn_rec %.3f ms\n", n, t1, t1 * 1e3 / n, t2, t0);
    for (float* p : {S, cb, gb, oraw, z, nw, o}) cudaFree(p);
  }
  // 2) MoE（実機の形式: gate/up IQ3_XXS・IQ4_XS・IQ2_S、down Q4F・IQ4_NL）。ルーティングは偏りのある乱数
  {
    float *dlog = dalloc((size_t)n * NEXP), *dx = dalloc((size_t)n * E), *dsw = dalloc((size_t)n * TOPK), *part = dalloc((size_t)n * TOPK * E);
    int *dse, *dec, *deo, *decur, *del, *dit; uint8_t *xa, *hq;
    SENKOU_CK(cudaMalloc(&dit, pf_items_max(n) * 4)); SENKOU_CK(cudaMalloc(&dse, (size_t)n * TOPK * 4)); SENKOU_CK(cudaMalloc(&dec, NEXP * 4)); SENKOU_CK(cudaMalloc(&deo, (NEXP + 1) * 4));
    SENKOU_CK(cudaMalloc(&decur, NEXP * 4)); SENKOU_CK(cudaMalloc(&del, (size_t)n * TOPK * 4));
    SENKOU_CK(cudaMalloc(&xa, (size_t)n * (E / 64) * T8_AB)); SENKOU_CK(cudaMalloc(&hq, (size_t)n * TOPK * (FF / 64) * T8_AB));
    { std::vector<float> h((size_t)n * E); for (auto& v : h) v = rng.gauss(); SENKOU_CK(cudaMemcpy(dx, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    std::vector<float> lg((size_t)n * NEXP), base(NEXP);
    const float skew = getenv("M9SKEW") ? (float)atof(getenv("M9SKEW")) : 1.0f;  // 実機は偏りが大きい（中央値 20〜47、最大 2800 トークン）
    for (auto& v : base) v = rng.gauss() * skew;
    for (int t = 0; t < n; t++) for (int e = 0; e < NEXP; e++) lg[(size_t)t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
    SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    struct Mt { const char* nm; uint32_t gu, dn; } mts[] = {{"IQ3_XXS/Q4F", GT_IQ3_XXS, 0}, {"IQ4_XS/IQ4_NL", GT_IQ4_XS, GT_IQ4_NL}, {"IQ2_S/Q4F", GT_IQ2_S, 0}};
    for (auto& m : mts) {
      MoeW w{};
      w.gate = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng); w.up = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng);
      w.down = m.dn ? rand_qw(m.dn, (int64_t)NEXP * E, FF, rng) : rand_q4f((int64_t)NEXP * E, FF, rng);
      const double pg = (qwb(w.gate) + qwb(w.up)) / 1e6, pd = qwb(w.down) / 1e6;
      for (int ww : {2, 4}) {
        SENKOU_CK(cudaMemset(dec, 0, NEXP * 4));
        k_pf_route<<<(n + 7) / 8, 256>>>(dlog, n, dse, dsw, dec);
        launch_t8_scan(ww, dec, deo, decur, dit, 0);
        k_pf_fill<<<(n * TOPK + 255) / 256, 256>>>(dse, n * TOPK, decur, del);
        k_t8_quant<<<(n * (E / 64) + 7) / 8, 256>>>(dx, E, E, n, xa);
        SENKOU_CK(cudaDeviceSynchronize());
        const int imax = t8_items_max(n * TOPK, t8_tr(ww));
        // M9 修正 #8: 論理帯域は実際に選ばれたエキスパート（トークンが 1 つ以上）の重みだけで数える（前は 512 個全部で、帯域を多く見せていた）
        std::vector<int> c(NEXP); SENKOU_CK(cudaMemcpy(c.data(), dec, NEXP * 4, cudaMemcpyDeviceToHost));
        std::sort(c.begin(), c.end()); int used = 0; for (int v : c) used += v > 0;
        const double pga = pg * used / NEXP, pda = pd * used / NEXP;
        if (ww == 2) printf("m9 moe routing: used %d max %d p50 %d p90 %d\n", used, c[NEXP - 1], c[NEXP / 2], c[NEXP * 9 / 10]);
        g_t8w_gu = g_t8w_dn = false;
        const double og = time_med([&] { launch_t8_gu(w, dec, deo, del, dit, imax, xa, hq, ww, 0); }, 5);
        const double od = time_med([&] { launch_t8_dn(w, dec, deo, del, dit, imax, hq, (__half*)part, ww, 0); }, 5);
        g_t8w_gu = g_t8w_dn = true;
        printf("m9 moe (old k_t8_moe) %s ww %d: gu %.3f dn %.3f ms\n", m.nm, ww, og, od);
        const double tg = time_med([&] { launch_t8_gu(w, dec, deo, del, dit, imax, xa, hq, ww, 0); }, 5);
        const double td = time_med([&] { launch_t8_dn(w, dec, deo, del, dit, imax, hq, (__half*)part, ww, 0); }, 5);
        const double fg = 2.0 * n * TOPK * 2 * FF * E / tg / 1e9, fd = 2.0 * n * TOPK * FF * E / td / 1e9;
        printf("m9 moe %s n=%d ww %d: gu %.3f ms (%.0f GB/s, %.1f TOPS)  dn %.3f ms (%.0f GB/s, %.1f TOPS)  layer %.3f ms\n", m.nm, n, ww, tg, pga / tg, fg, td, pda / td, fd, tg + td);
      }
      for (const void* p : {(const void*)w.gate.q, (const void*)w.gate.d, (const void*)w.up.q, (const void*)w.up.d, (const void*)w.down.q,
                            (const void*)w.down.d, (const void*)w.down.aux, (const void*)w.gate.aux, (const void*)w.up.aux})
        if (p) cudaFree((void*)p);
    }
    for (void* p : {(void*)dlog, (void*)dx, (void*)dsw, (void*)part, (void*)dse, (void*)dec, (void*)deo, (void*)decur, (void*)del, (void*)dit, (void*)xa, (void*)hq}) cudaFree(p);
  }
  // 3) FA（全部見る / QSA）: 文脈 p0 + n
  {
    const int ctx = 2 * n + 64;
    AttnCache C{};
    C.K = dalloc((size_t)ctx * NKV * HD); C.V = dalloc((size_t)ctx * NKV * HD); C.IP = dalloc((size_t)(ctx / IDX_CR + 1) * IDX_D); C.ctx = ctx;
    { std::vector<float> h((size_t)ctx * NKV * HD); for (auto& v : h) v = rng.gauss(); SENKOU_CK(cudaMemcpy((void*)C.K, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy((void*)C.V, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    { std::vector<float> h((size_t)(ctx / IDX_CR + 1) * IDX_D); for (auto& v : h) v = rng.gauss(); SENKOU_CK(cudaMemcpy((void*)C.IP, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    float *q = dalloc((size_t)n * NH * HD), *qf = dalloc((size_t)n * NH * 2 * HD), *iq = dalloc((size_t)n * IDX_H * IDX_D), *o = dalloc((size_t)n * NH * HD);
    { std::vector<float> h((size_t)n * IDX_H * IDX_D); for (auto& v : h) v = rng.gauss(); SENKOU_CK(cudaMemcpy(iq, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    const int mw = (ctx / IDX_CR) / 32 + 2, ldsc = (ctx / IDX_CR + 4) & ~3;
    int *lst, *cnt; uint32_t* selm; float* sc; Round* dR;
    SENKOU_CK(cudaMalloc(&lst, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&cnt, n * 4)); SENKOU_CK(cudaMalloc(&selm, (size_t)n * mw * 4)); SENKOU_CK(cudaMalloc(&sc, (size_t)n * ldsc * 4));
    SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
    smem_prepare((const void*)k_pf_attn, FA_SMEM, "k_pf_attn");
    smem_prepare((const void*)k_idx_sel16, (ctx / IDX_CR + 1) * 4, "k_idx_sel16");
    __half* Kh; SENKOU_CK(cudaMalloc(&Kh, (size_t)2 * ctx * NKV * HD * 2));
    __half* Vh = Kh + (size_t)ctx * NKV * HD;
    k_kv_to16<<<1024, 256>>>(C.K, C.V, 0, ctx, Kh, Vh);
    for (int p0 : {0, n}) {
      Round R{p0, 0, {0, 0}}; SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
      const double ts = time_med([&] { k_idx_score16<<<(n + IX_QT - 1) / IX_QT, 256>>>(iq, C.IP, sc, ldsc, dR, n); }, 3);
      const double tl = time_med([&] { k_idx_sel16<<<n, 1024, (ctx / IDX_CR + 1) * 4>>>(sc, ldsc, lst, cnt, dR); }, 3);
      k_pf_qsa_mask<<<n, 256>>>(lst, cnt, mw, selm);
      // M9 修正 #7: 位置の数は実際の p0 + n（作業域の ctx = 2n + 64 を渡すと n = 32768 で 65600 > F16_MAXPOS で止まり、共有メモリも過大）
      const double tf = time_med([&] { launch_fa16(q, qf, Kh, Vh, cnt, selm, mw, o, dR, n, p0 + n, 0); }, 3);
      const double tfd = time_med([&] { launch_fa16(q, qf, Kh, Vh, nullptr, selm, mw, o, dR, n, p0 + n, 0); }, 3);
      printf("m9 attn n=%d p0=%d: fa16 dense causal %.3f ms (%.1f TFLOPS)\n", n, p0, tfd, 4.0 * NH * HD * ((double)n * p0 + 0.5 * n * n) / tfd / 1e9);
      const double t8 = time_med([&] { k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM>>>(q, qf, C, cnt, selm, mw, o, dR, n); }, 3);
      printf("m9 attn n=%d p0=%d: idx score %.3f ms sel %.3f ms  fa16 %.3f ms  | M8 k_pf_attn %.3f ms\n", n, p0, ts, tl, tf, t8);
    }
    cudaFree(Kh);
    for (void* p : {(void*)C.K, (void*)C.V, (void*)C.IP, (void*)q, (void*)qf, (void*)iq, (void*)o, (void*)lst, (void*)cnt, (void*)selm, (void*)sc, (void*)dR}) cudaFree(p);
  }
}

// 0068 Phase 3A: S = 1 の hc（35B、BF16 の down + F32 の inject、BF16 の up）。T = 1..8、32 組をグラフで続けて。
// mix は k_hc_mix_s（T ≤ 4）/ k_hc_mix_sc と k_hc_mix_s2（reduce-scatter）
static void bench_hcs() {
#ifdef SENKOU_ARCH_35B
  Rng rng(31);
  constexpr int NS = 32;
  float *dwn = dalloc(HCD), *drs = dalloc(TMAX * HC), *dlo = dalloc(TMAX * LR), *dinj = dalloc(TMAX * HC), *dmix = dalloc((size_t)TMAX * E);
  float* dpart = dalloc((size_t)HC * TMAX * HC_PART_LD);
  { std::vector<float> wn(HCD); for (auto& v : wn) v = 1.f + 0.1f * rng.gauss(); SENKOU_CK(cudaMemcpy(dwn, wn.data(), HCD * 4, cudaMemcpyHostToDevice)); }
  std::vector<SegList> P; std::vector<QW> U; double mp = 0, mm = 0;
  for (int i = 0; i < NS; i++) {
    QW qd = rand_qw(GT_BF16, LR, HCD, rng), qu = rand_qw(GT_BF16, HCD, LR, rng), qi = rand_qw(GT_F32, HC, HCD, rng);
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
    s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
    P.push_back(make_seglist({s0, s1})); U.push_back(qu); mp = (qwb(qd) + qwb(qi)) / 1e6; mm = qwb(qu) / 1e6;
  }
  const int keep = hc_s_flag(), keep2 = hcms_rs_flag();
  hc_s_flag() = 1;
  printf("hcs BF16 pre %.2f MB, mix %.2f MB (us per call)\n", mp, mm);
  for (int T = 1; T <= 8; T++) {
    const double tp = time_graph([&](int i, cudaStream_t st) { launch_hc_pre(T, P[i], g_x, dwn, drs, dpart, st); });
    double tm[2];
    for (int v = 0; v < 2; v++) {
      hcms_rs_flag() = v == 0 ? 99 : 1;
      const double tb = time_graph([&](int i, cudaStream_t st) {
        launch_hc_pre(T, P[i], g_x, dwn, drs, dpart, st);
        launch_hc_mix(T, U[i], P[i], dpart, dlo, dinj, g_x, drs, dwn, dmix, st);
      });
      tm[v] = tb - tp;
    }
    printf("  T=%d pre %.2f  mix s/sc %.2f  s2 %.2f\n", T, tp * 1e3, tm[0] * 1e3, tm[1] * 1e3);
  }
  hc_s_flag() = keep; hcms_rs_flag() = keep2;
#endif
}
int main(int argc, char** argv) {
  std::vector<std::string> want(argv + 1, argv + argc);
  auto on = [&](const char* n) { return want.empty() || std::find(want.begin(), want.end(), n) != want.end(); };
  Rng rng(1);
  std::vector<float> x((size_t)TMAX * HCD); for (auto& v : x) v = rng.gauss();
  g_x = dev_copy(x);
  if (on("hc")) bench_hc();
  if (on("router")) bench_router();
  if (on("gemv")) bench_gemv();
  if (on("moe")) bench_moe();
  if (on("head")) bench_head();
  if (on("head2")) bench_head2();
  if (on("pfmoe")) bench_pfmoe();
  if (want.size() && on("m9peak")) bench_m9peak();
  if (want.size() && on("m9")) bench_m9();
  if (on("gemvq")) bench_gemvq();
  if (want.size() && on("gemvbf")) bench_gemvbf();
  if (on("chain")) bench_chain();
  if (on("m6")) bench_m6();
  if (want.size() && on("hcs")) bench_hcs();
  return 0;
}
