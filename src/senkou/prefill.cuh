// senkou M8B: 長いプロンプトのまとめた prefill（B_PF トークンずつ）。
//
// decode の T ≤ 8 の融合カーネル（GEMV）と同じ式を、トークンの多い形で:
//   - dense の射影（attn / GDN / 共有エキスパート / ルーター / HC / PLE / MTP の eh_proj）: 重みを一時バッファへ展開して cuBLAS。
//     厳密（--exact）は fp32 の展開 + cublasSgemm（CUBLAS_PEDANTIC_MATH。TF32 を使わない）、高速（--dense-q4）は fp16 の展開 +
//     cublasGemmEx（16F × 16F → 32F、COMPUTE_32F のテンソルコア）
//   - ルーティングされるエキスパート: ルーターの softmax + top-10（k_moe_sched の 1 トークン分と同じ式）→ エキスパートごとに
//     (トークン, k) を数え上げで並べ、エキスパートの重みはチャンクにつき 1 回だけ（トークン 8 個のタイルごとに L1/L2 から）読む
//   - GDN: conv1d + silu + L2 norm をトークンごとに並べて、v ヘッド 1 個 = 1 ブロックが S を 1 回読み、B_PF トークンを順に進めて 1 回書く
//     （1 トークンの式は k_gdn と同じ命令の並び）
//   - full attention: k_attn_prep / k_idx_select（decode と同じカーネルを T = n で）→ QSA の選択を塊のビットにして、
//     (q ヘッド, クエリ 32 個) のタイルで、どれかの行が見るキーのタイルだけを回す flash attention（fp32）
// 状態（GDN の S と ring、FA の KV と IK / IP、PLE の ring、MTP の KV）は decode と同じ形で残す。GDN は記録（n_pend）を使わずに
// 確定した S を書くので、続きは n_pend = 0 で始める。
#pragma once
#include <cublas_v2.h>
#include <type_traits>
#include <thread>
#include <map>
#include "model.hpp"
#ifndef SENKOU_PF_TC_UNROLL
#define SENKOU_PF_TC_UNROLL 4
#endif
#ifndef SENKOU_PF_GU_UNROLL
#define SENKOU_PF_GU_UNROLL 1
#endif
namespace senkou { constexpr int kPfTcUnroll = SENKOU_PF_TC_UNROLL, kPfGuUnroll = SENKOU_PF_GU_UNROLL; }

namespace senkou {

#define SENKOU_CB(x)                                                                                              \
  do {                                                                                                         \
    cublasStatus_t s_ = (x);                                                                                   \
    if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %d at %s:%d: %s\n", (int)s_, __FILE__, __LINE__, #x); exit(1); } \
  } while (0)

// ---------------------------------------------------------------- 重みの展開（dense の形式）
// 1 ブロック = 1 行。y[blockIdx.x][K] に行 r0 + blockIdx.x の値（OT = float か __half）
template <int F, class OT>
__global__ void __launch_bounds__(128) k_pf_deq(const QW w, int r0, OT* __restrict__ y) {
  constexpr int CH = Dec<F>::CH;
  const size_t row = (size_t)r0 + blockIdx.x;
  const int nch = w.K / CH;
  const Tabs tb = tabs_global();
  OT* yr = y + (size_t)blockIdx.x * w.K;
  for (int c = threadIdx.x; c < nch; c += blockDim.x) {
    Dec<F> d;
    d.load(w, row, c);
#pragma unroll
    for (int g = 0; g < CH / 8; g++) {
      float o[8];
      d.get8(g, o, tb);
      OT* p = yr + (size_t)c * CH + g * 8;
      if constexpr (std::is_same<OT, float>::value) {
        *(float4*)p = make_float4(o[0], o[1], o[2], o[3]);
        *(float4*)(p + 4) = make_float4(o[4], o[5], o[6], o[7]);
      } else {
        __half2 h[4];
#pragma unroll
        for (int i = 0; i < 4; i++) h[i] = __floats2half2_rn(o[2 * i], o[2 * i + 1]);
        *(uint4*)p = *(const uint4*)h;
      }
    }
  }
}
template <class OT>
inline void pf_deq_launch(const QW& w, int r0, int nr, OT* y, cudaStream_t st) {
  switch (w.fmt) {
    case FMT_F32: k_pf_deq<FMT_F32, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
    case FMT_BF16: k_pf_deq<FMT_BF16, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
    case FMT_Q8_0: k_pf_deq<FMT_Q8_0, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
    case FMT_Q6_K: k_pf_deq<FMT_Q6_K, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
    case FMT_Q4F: k_pf_deq<FMT_Q4F, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
#ifdef SENKOU_ARCH_35B
    case FMT_Q4_K: k_pf_deq<FMT_Q4_K, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
    case FMT_Q5_K: k_pf_deq<FMT_Q5_K, OT><<<nr, 128, 0, st>>>(w, r0, y); break;
    case FMT_FP8_B128: k_pf_deq<FMT_FP8_B128, OT><<<nr, 128, 0, st>>>(w, r0, y); break;  // 0069
#endif
    default: fprintf(stderr, "senkou: prefill: dense format %s is not supported\n", fmt_name(w.fmt)); exit(1);
  }
}
// 活性化を fp16 にするときは有限の範囲 ±65504 に飽和させる（8B 修正 #9）。|v| > 65504 をそのまま丸めると ±Inf になり、
// GEMM / mma で 0 の重みと掛けた Inf·0 が NaN になって後のトークンまで広がる（共有エキスパートの silu(gate)·up、エキスパートの hb）。
// NaN の入力は fminf / fmaxf で ±65504 のどちらかになる（NaN を広げない）。重み（展開した値）は小さいので素の変換のまま
constexpr float PF_H_MAX = 65504.f;
__device__ __forceinline__ float pf_sat16(float v) { return fminf(fmaxf(v, -PF_H_MAX), PF_H_MAX); }
__device__ __forceinline__ __half2 pf_h2sat(float a, float b) { return __floats2half2_rn(pf_sat16(a), pf_sat16(b)); }
// x [n][ldx] の先頭 K 列 → fp16 [n][K]（飽和）
__global__ void k_pf_to16(const float* __restrict__ x, int ldx, int K, int n, __half* __restrict__ y) {
  const size_t tot = (size_t)n * K / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const size_t t = i / (K / 4), k = (i - t * (K / 4)) * 4;
    const float4 v = *(const float4*)(x + t * ldx + k);
    __half2 h[2] = {pf_h2sat(v.x, v.y), pf_h2sat(v.z, v.w)};
    *(uint2*)(y + t * K + k) = *(const uint2*)h;
  }
}

// ---------------------------------------------------------------- dense の GEMM（cuBLAS）
// Y[t][r]（ldy）= Σ_k X[t][k]·W[r][k]。W は行優先 [rows][K] = 列優先の K × rows なので C(rows × n) = Wᵀ · X（列優先）
struct PfOut { const QW* w; float* y; int ldy; };
// split-K の部分和を足す: Y[t·ldy + r] = Σ_s ws[s][t][r]（ws は列優先 R × n を S 枚）
__global__ void k_pf_splitk_sum(const float* __restrict__ ws, int S, int R, int n, float* __restrict__ y, int ldy) {
  const size_t tot = (size_t)R * n;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    float v = ws[i];
    for (int s = 1; s < S; s++) v += ws[(size_t)s * tot + i];
    const int t = (int)(i / R), r = (int)(i - (size_t)t * R);
    y[(size_t)t * ldy + r] = v;
  }
}
struct PfGemm {
  cublasHandle_t h = nullptr;
  void* wbuf = nullptr; size_t wcap = 0;  // 展開した重み（要素数）
  __half* xh = nullptr; size_t xcap = 0;  // fp16 の x
  float* ws = nullptr; size_t wscap = 0;  // split-K の部分和
  bool fp16 = false, split_fp32 = false;  // split_fp32: fp32 でも split-K（senkou_test が分けた和そのものを確かめる用）
  bool strict = false;  // --exact: 環境変数（SENKOU_PF_SPLITK=1）でも K を分けない（厳密 fp32 の経路を保証する）
  static constexpr size_t WS_ELEMS = (size_t)4 << 20;  // 16 MB
  // 0064: fp16 の経路で、展開した重みを持ち続ける（重ねた GEMM の組ごと。前は GEMM のたびに展開し直していた）。SENKOU_PF_WCACHE=0 で前の動き
  std::map<std::pair<const void*, int>, __half*> wc;
  bool wc_on = true;
  const __half* wcached(const PfOut* o, int cnt, int K, cudaStream_t st) {
    const auto key = std::make_pair((const void*)o[0].w->q, cnt);
    auto it = wc.find(key);
    if (it != wc.end()) return it->second;
    size_t R = 0;
    for (int k = 0; k < cnt; k++) R += o[k].w->rows;
    __half* p; SENKOU_CK(cudaMalloc(&p, R * K * 2));
    size_t r = 0;
    for (int k = 0; k < cnt; k++) { const QW& wk = *o[k].w; pf_deq_launch<__half>(wk, 0, wk.rows, p + r * K, st); r += wk.rows; }
    wc[key] = p;
    return p;
  }
  PfGemm() = default;
  PfGemm(const PfGemm&) = delete;
  PfGemm& operator=(const PfGemm&) = delete;
  // 8B 修正 #14: 持っている cuBLAS のハンドルと作業域を必ず放す（借りたハンドルを使う側は h を nullptr に戻してから捨てる）
  ~PfGemm() { destroy(); }
  void init(cudaStream_t st) {
    if (!h) { SENKOU_CB(cublasCreate(&h)); }
    SENKOU_CB(cublasSetStream(h, st));
  }
  void destroy() {  // 終了処理: 失敗しても止めない（プロセスの終わりにも呼ばれる）
    if (wbuf) cudaFree(wbuf);
    if (xh) cudaFree(xh);
    if (ws) cudaFree(ws);
    for (auto& kv : wc) cudaFree(kv.second);
    wc.clear();
    wbuf = nullptr; xh = nullptr; ws = nullptr; wcap = xcap = wscap = 0;
    if (h) { cublasDestroy(h); h = nullptr; }
  }
  void alloc(size_t wcap_elems, size_t xcap_elems) {
    wcap = wcap_elems; xcap = xcap_elems; wscap = WS_ELEMS;
    SENKOU_CK(cudaMalloc(&wbuf, wcap * (fp16 ? 2 : 4)));
    if (fp16) SENKOU_CK(cudaMalloc(&xh, xcap * 2));
    SENKOU_CK(cudaMalloc(&ws, wscap * 4));
  }
  void release() {
    if (wbuf) SENKOU_CK(cudaFree(wbuf));
    if (xh) SENKOU_CK(cudaFree(xh));
    if (ws) SENKOU_CK(cudaFree(ws));
    wbuf = nullptr; xh = nullptr; ws = nullptr; wcap = xcap = wscap = 0;
  }
  // 出力のタイル（128 × 128 と見積もる）が SM の数に足りず K が長いときは K を S 等分して batched GEMM + 足し算（fp16 のときだけ）。
  // fp32（--exact）では分けない: 分けた和は丸めの差（相対 2e-6）しかないが、MoE の上位 10 / QSA の上位 512 の選択が反転して後のトークンへ広がり、
  // 長文で旧経路との logits の差が 1e-3 を超えた（qsa-2600 の B 512 で 2.6e-2、B 1024 の qsa-4096 で 0.41。分けなければ 1.5e-5。m8b/diag-*.txt）
  int splits(int R, int n, int K) const {
    const int tiles = ((R + 127) / 128) * ((n + 127) / 128);
    int S = 1;
    static const int env = getenv("SENKOU_PF_SPLITK") ? atoi(getenv("SENKOU_PF_SPLITK")) : -1;  // 0: 分けない、1: fp32 でも分ける（調べる用）
    if (strict || env == 0 || (!fp16 && !split_fp32 && env != 1)) return 1;
    while (S < 16 && tiles * S < 48 && K % (2 * S * 64) == 0 && K / (2 * S) >= 512 && (size_t)2 * S * R * n <= wscap) S *= 2;
    return S;
  }
  // M9: run16 から使う入力（nullptr なら xh）と、fp16 で書く出力
  const __half* xsrc = nullptr; bool out16 = false;
  // 0065: 行モード（小さい n）で Q8_0 の出力を直接読む GEMM（q8g.cuh の q8g_run）。受け持った outs のビットを返す。nullptr なら使わない
  using Q8Hook = unsigned (*)(const PfOut* outs, int cnt, const __half* x, int K, int n, float* ws, size_t wscap, cudaStream_t st);
  Q8Hook q8hook = nullptr;
  std::vector<PfOut> q8rest(const std::vector<PfOut>& outs, const __half* x, int K, int n, cudaStream_t st) {
    const unsigned done = q8hook(outs.data(), (int)outs.size(), x, K, n, ws, wscap, st);
    std::vector<PfOut> r;
    for (size_t i = 0; i < outs.size(); i++) if (!(i < 32 && (done >> i & 1))) r.push_back(outs[i]);
    return r;
  }
  // A = 行優先 R × K（lda = K。fp16 なら __half、そうでなければ float）、x = fp16 なら xh（ld K）、fp32 なら X（ldx）
  void gemm(const void* A, int R, int K, const float* X, int ldx, int n, float* y, int ldy, cudaStream_t st) {
    const float one = 1.f, zero = 0.f;
    const int S = out16 ? 1 : splits(R, n, K);
    const __half* xx = xsrc ? xsrc : xh;
    if (S == 1) {
      if (fp16) SENKOU_CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, R, n, K, &one, A, CUDA_R_16F, K, xx, CUDA_R_16F, K, &zero, y, out16 ? CUDA_R_16F : CUDA_R_32F, ldy,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      else SENKOU_CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, R, n, K, &one, (const float*)A, K, X, ldx, &zero, y, ldy));
      return;
    }
    const int Ks = K / S;
    if (fp16) SENKOU_CB(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, R, n, Ks, &one, A, CUDA_R_16F, K, Ks, xx, CUDA_R_16F, K, Ks, &zero, ws,
                                                CUDA_R_32F, R, (long long)R * n, S, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    else SENKOU_CB(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, R, n, Ks, &one, (const float*)A, K, Ks, X, ldx, Ks, &zero, ws, R,
                                          (long long)R * n, S));
    const int nb = (int)std::min<size_t>(1024, ((size_t)R * n + 255) / 256);
    k_pf_splitk_sum<<<nb, 256, 0, st>>>(ws, S, R, n, y, ldy);
  }
  // M9: x はすでに fp16 [n][K]（xh_in）。o16 なら出力を fp16 で（y は __half* を float* として渡す。重ねない）
  void run16(std::initializer_list<PfOut> outs_, const __half* xh_in, int K, int n, cudaStream_t st, bool o16 = false) {
    if (n <= 0) return;
    if (!fp16) { fprintf(stderr, "senkou: prefill: run16 needs the fp16 GEMM\n"); exit(1); }
    SENKOU_CB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    xsrc = xh_in; out16 = o16;
    const std::vector<PfOut> outs = (q8hook && !o16) ? q8rest(std::vector<PfOut>(outs_), xh_in, K, n, st) : std::vector<PfOut>(outs_);
    static const bool wc_env = !getenv("SENKOU_PF_WCACHE") || atoi(getenv("SENKOU_PF_WCACHE")) != 0;
    for (size_t i = 0; i < outs.size(); i++) {
      const QW& w = *outs[i].w;
      if (w.K != K) { fprintf(stderr, "senkou: prefill: weight K %d != %d\n", w.K, K); exit(1); }
      if (wc_on && wc_env) {  // 0064: 展開済みの重み（出力が続くものは 1 回の GEMM に）
        size_t j = i + 1; int R = w.rows;
        while (!o16 && j < outs.size() && outs[j].w->K == K && outs[j].ldy == outs[i].ldy && outs[j].y == outs[i].y + R && R + outs[j].w->rows <= outs[i].ldy) {
          R += outs[j].w->rows; j++;
        }
        gemm(wcached(&outs[i], (int)(j - i), K, st), R, K, nullptr, K, n, outs[i].y, outs[i].ldy, st);
        i = j - 1;
        continue;
      }
      size_t j = i + 1; int R = w.rows;
      while (!o16 && j < outs.size() && outs[j].w->K == K && outs[j].ldy == outs[i].ldy && outs[j].y == outs[i].y + R && R + outs[j].w->rows <= outs[i].ldy &&
             (size_t)(R + outs[j].w->rows) * K <= wcap) { R += outs[j].w->rows; j++; }
      if (j > i + 1) {
        int r = 0;
        for (size_t k = i; k < j; k++) { const QW& wk = *outs[k].w; pf_deq_launch<__half>(wk, 0, wk.rows, (__half*)wbuf + (size_t)r * K, st); r += wk.rows; }
        gemm(wbuf, R, K, nullptr, K, n, outs[i].y, outs[i].ldy, st);
        i = j - 1;
        continue;
      }
      const int tile = (int)std::max<size_t>(1, std::min<size_t>(w.rows, wcap / K));
      for (int r0 = 0; r0 < w.rows; r0 += tile) {
        const int nr = std::min(tile, w.rows - r0);
        pf_deq_launch<__half>(w, r0, nr, (__half*)wbuf, st);
        float* y = o16 ? (float*)((__half*)outs[i].y + r0) : outs[i].y + r0;
        gemm(wbuf, nr, K, nullptr, K, n, y, outs[i].ldy, st);
      }
    }
    xsrc = nullptr; out16 = false;
  }
  void run(std::initializer_list<PfOut> outs_, const float* X, int ldx, int K, int n, cudaStream_t st) {
    if (n <= 0) return;
    if (fp16) {
      if ((size_t)n * K > xcap) { fprintf(stderr, "senkou: prefill: x buffer too small (%d x %d)\n", n, K); exit(1); }
      if (K % 8 || ldx % 4) { fprintf(stderr, "senkou: prefill: K %d / ldx %d not aligned\n", K, ldx); exit(1); }
      const int nb = (int)std::min<size_t>(4096, ((size_t)n * K / 4 + 255) / 256);
      k_pf_to16<<<nb, 256, 0, st>>>(X, ldx, K, n, xh);
      SENKOU_CB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    } else {
      SENKOU_CB(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
    }
    const std::vector<PfOut> outs = (q8hook && fp16) ? q8rest(std::vector<PfOut>(outs_), xh, K, n, st) : std::vector<PfOut>(outs_);
    const size_t es = fp16 ? 2 : 4;
    static const bool wc_env = !getenv("SENKOU_PF_WCACHE") || atoi(getenv("SENKOU_PF_WCACHE")) != 0;
    for (size_t i = 0; i < outs.size();) {
      const QW& w = *outs[i].w;
      if (w.K != K) { fprintf(stderr, "senkou: prefill: weight K %d != %d\n", w.K, K); exit(1); }
      if (fp16 && wc_on && wc_env) {  // 0064: 展開済みの重み
        size_t j = i + 1; int R = w.rows;
        while (j < outs.size() && outs[j].w->K == K && outs[j].ldy == outs[i].ldy && outs[j].y == outs[i].y + R && R + outs[j].w->rows <= outs[i].ldy) {
          R += outs[j].w->rows; j++;
        }
        gemm(wcached(&outs[i], (int)(j - i), K, st), R, K, X, ldx, n, outs[i].y, outs[i].ldy, st);
        i = j;
        continue;
      }
      if (!fp16 && w.fmt == FMT_F32 && w.q_rs == K * 4) {  // fp32 の行列はそのまま
        gemm(w.q, w.rows, K, X, ldx, n, outs[i].y, outs[i].ldy, st);
        i++;
        continue;
      }
      // 出力が続いている（y が前の出力の直後、ldy が同じ）ものは重ねて 1 回の GEMM に（例: hc の down 320 行 + inject 4 行）。
      // 重ねた行数は ldy 以下に限る（8B 修正 #1: --pf-chunk 1 では共有エキスパートの gsh [1][FF] の直後に ush があり、
      // 「直後」の条件だけだと gate + up の 1280 行を ldy 640 で書く誤った GEMM になっていた）
      size_t j = i + 1; int R = w.rows;
      while (j < outs.size() && outs[j].w->K == K && outs[j].ldy == outs[i].ldy && outs[j].y == outs[i].y + R &&
             R + outs[j].w->rows <= outs[i].ldy &&
             (size_t)(R + outs[j].w->rows) * K <= wcap && !(!fp16 && outs[j].w->fmt == FMT_F32 && outs[j].w->q_rs == K * 4)) {
        R += outs[j].w->rows; j++;
      }
      if (j > i + 1) {
        int r = 0;
        for (size_t k = i; k < j; k++) {
          const QW& wk = *outs[k].w;
          if (fp16) pf_deq_launch<__half>(wk, 0, wk.rows, (__half*)wbuf + (size_t)r * K, st);
          else pf_deq_launch<float>(wk, 0, wk.rows, (float*)wbuf + (size_t)r * K, st);
          r += wk.rows;
        }
        gemm(wbuf, R, K, X, ldx, n, outs[i].y, outs[i].ldy, st);
        i = j;
        continue;
      }
      const int tile = (int)std::max<size_t>(1, std::min<size_t>(w.rows, wcap / K));
      for (int r0 = 0; r0 < w.rows; r0 += tile) {
        const int nr = std::min(tile, w.rows - r0);
        if (fp16) pf_deq_launch<__half>(w, r0, nr, (__half*)wbuf, st);
        else pf_deq_launch<float>(w, r0, nr, (float*)wbuf, st);
        gemm(wbuf, nr, K, X, ldx, n, outs[i].y + r0, outs[i].ldy, st);
      }
      (void)es;
      i++;
    }
  }
};

// ---------------------------------------------------------------- HC（まとめた形）
// xn[t][c·E + i] = (res[t][c][i]·rs)·wn[c·E + i]、rs = 1/√(Σ res² / E + eps)（ストリーム c ごと）。ブロック = (c, t)
__global__ void __launch_bounds__(256) k_pf_hc_norm(const float* __restrict__ res, const float* __restrict__ wn, float* __restrict__ xn) {
  __shared__ float red[8];
  const int c = blockIdx.x, t = blockIdx.y;
  const float* r = res + ((size_t)t * HC + c) * E;
  float ss = 0.f;
  for (int i = threadIdx.x; i < E / 4; i += blockDim.x) { const float4 v = *(const float4*)(r + i * 4); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
  const float rs = 1.0f / sqrtf(block_sum(ss, red) / (float)E + EPS);
  float* o = xn + (size_t)t * HCD + c * E;
  for (int i = threadIdx.x; i < E / 4; i += blockDim.x) {
    const float4 v = *(const float4*)(r + i * 4), w = ldg4f(wn + c * E + i * 4);
    *(float4*)(o + i * 4) = make_float4((v.x * rs) * w.x, (v.y * rs) * w.y, (v.z * rs) * w.z, (v.w * rs) * w.w);
  }
}
// hcp [t][LR + HC]（down | inject の出力）→ lo = silu(v / HC)、inj
__global__ void k_pf_hc_act(const float* __restrict__ hcp, int n, float* __restrict__ lo, float* __restrict__ inj) {
  constexpr int W = LR + HC;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * W; i += gridDim.x * blockDim.x) {
    const int t = i / W, r = i - t * W;
    const float v = hcp[i];
    if (r < LR) lo[(size_t)t * LR + r] = siluf_(v * (1.0f / HC));
    else inj[t * HC + (r - LR)] = v;
  }
}
// mixed[t][n] = mean_c(xn_c[n]·sigmoid(gate[t][c·E + n]))（k_hc_mix と同じ順: ((g0 + g1) + g2) + g3 → × 1/HC）
__global__ void k_pf_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, int n, float* __restrict__ mixed) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * E; i += gridDim.x * blockDim.x) {
    const int t = i / E, k = i - t * E;
    float g[HC];
#pragma unroll
    for (int c = 0; c < HC; c++) g[c] = xn[(size_t)t * HCD + c * E + k] * sigmoidf_(gate[(size_t)t * HCD + c * E + k]);
    mixed[i] = (((g[0] + g[1]) + g[2]) + g[3]) * (1.0f / HC);
  }
}
// res[t][c][n] += y[t][n]·(2·sigmoid(inj[t][c] / HC))（OP_HCCOMB と同じ）
__global__ void k_pf_hccomb(float* __restrict__ res, const float* __restrict__ y, const float* __restrict__ inj, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * E; i += gridDim.x * blockDim.x) {
    const int t = i / E, k = i - t * E;
    const float v = y[i];
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const float w = sigmoidf_(inj[t * HC + c] * 0.25f) * 2.0f;
      float* p = res + ((size_t)t * HC + c) * E + k;
      *p = *p + v * w;
    }
  }
}

// ---------------------------------------------------------------- GDN（まとめた形）
// 1) conv1d + silu（位置 < p0 は ring から）、q / k の L2 norm、g と β。ブロック = トークン 1 個（512 スレッド）。
//    cb[t][QKV] に conv の出力（q 2048 | k 2048 | v 6144。q と k は正規化済み）、gb[t][NVH][2] に (g, β)。式は k_gdn と同じ並び
__global__ void __launch_bounds__(512) k_pf_gdn_prep(const float* __restrict__ qkv, const float* __restrict__ ring, const float* __restrict__ conv_w,
                                                     const float* __restrict__ ab, const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                     int p0, float* __restrict__ cb, float* __restrict__ gb) {
  const int t = blockIdx.x, pos = p0 + t;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  float* o = cb + (size_t)t * QKV;
  for (int ch = threadIdx.x; ch < QKV; ch += blockDim.x) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int pp = pos - 3 + k;
      const float xv = pp >= p0 ? qkv[(size_t)(pp - p0) * QKV + ch] : (pp >= 0 ? ring[(size_t)(pp & (GDN_RING - 1)) * QKV + ch] : 0.f);
      acc += xv * conv_w[(size_t)ch * 4 + k];
    }
    o[ch] = siluf_(acc);
  }
  if (threadIdx.x < NVH) {
    const int h = threadIdx.x;
    const float al = ab[(size_t)t * 2 * NVH + h] + dt[h];
    const float sp = al > 20.0f ? al : logf(1.0f + expf(al));
    gb[((size_t)t * NVH + h) * 2] = sp * ssm_a[h];
    gb[((size_t)t * NVH + h) * 2 + 1] = sigmoidf_(ab[(size_t)t * 2 * NVH + NVH + h]);
  }
  __syncthreads();
  // L2 norm（build_gdn_l2_norm）: 1 warp = q か k の 1 ヘッド（行 hd·DS..、q 16 + k 16）
  for (int hd = wid; hd < 2 * NKH; hd += blockDim.x >> 5) {
    float* v = o + hd * DS;
    float x4[4], ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) { x4[e] = v[lane * 4 + e]; ss += x4[e] * x4[e]; }
    ss = warp_sum(ss);
    const float scale = 1.0f / sqrtf(ss / (float)DS + EPS / (float)DS);
    const float inv = 1.0f / sqrtf((float)DS);
#pragma unroll
    for (int e = 0; e < 4; e++) v[lane * 4 + e] = (x4[e] * scale) * inv;
  }
}
// 2) 逐次の更新: 1 ブロック = v ヘッド 1 個（512 スレッド、S は k_gdn と同じレジスタの並び）。n トークンを順に進め、最後に S を書く。
//    1 トークンの更新・出力・gated norm は k_gdn の「今の T トークン」と同じ式
__global__ void __launch_bounds__(512) k_pf_gdn_rec(float* __restrict__ S, const float* __restrict__ cb, const float* __restrict__ gb,
                                                    const float* __restrict__ z, const float* __restrict__ norm_w, int n, float* __restrict__ out) {
  __shared__ float sq[DS], sk[DS], sv[DS], so[DS], red[16];
  __shared__ float sgb[2];
  const int h = blockIdx.x, kh = h % NKH;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, tid = threadIdx.x;
  float* Sh = S + (size_t)h * DS * DS;
  float4 s[8];
#pragma unroll
  for (int jj = 0; jj < 8; jj++) s[jj] = *(const float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4);
  // スレッド tid < 384 が次のトークンの q / k / v の 1 要素、384..385 が g / β を先に読む
  auto src = [&](int t) -> const float* {
    const float* c = cb + (size_t)t * QKV;
    if (tid < DS) return c + kh * DS + tid;
    if (tid < 2 * DS) return c + NKH * DS + kh * DS + (tid - DS);
    if (tid < 3 * DS) return c + 2 * NKH * DS + h * DS + (tid - 2 * DS);
    if (tid < 3 * DS + 2) return gb + ((size_t)t * NVH + h) * 2 + (tid - 3 * DS);
    return nullptr;
  };
  float nxt = 0.f;
  { const float* p = src(0); if (p && n > 0) nxt = *p; }
  const float qscale = 1.0f / sqrtf((float)DS);
  for (int t = 0; t < n; t++) {
    if (tid < DS) sq[tid] = nxt;
    else if (tid < 2 * DS) sk[tid - DS] = nxt;
    else if (tid < 3 * DS) sv[tid - 2 * DS] = nxt;
    else if (tid < 3 * DS + 2) sgb[tid - 3 * DS] = nxt;
    __syncthreads();
    if (t + 1 < n) { const float* p = src(t + 1); if (p) nxt = *p; }
    const float zv = wid < 4 ? z[(size_t)t * VD + h * DS + tid] : 0.f;
    const float eg = expf(sgb[0]), beta = sgb[1];
    const float4 k4 = *(const float4*)(sk + lane * 4);
    float4 q4 = *(const float4*)(sq + lane * 4);
    q4.x *= qscale; q4.y *= qscale; q4.z *= qscale; q4.w *= qscale;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      float4 v = s[jj];
      v.x *= eg; v.y *= eg; v.z *= eg; v.w *= eg;
      const float skv = warp_sum(v.x * k4.x + v.y * k4.y + v.z * k4.z + v.w * k4.w);
      const float d = (sv[wid * 8 + jj] - skv) * beta;
      v.x += k4.x * d; v.y += k4.y * d; v.z += k4.z * d; v.w += k4.w * d;
      s[jj] = v;
      const float o = warp_sum(v.x * q4.x + v.y * q4.y + v.z * q4.z + v.w * q4.w);
      if (lane == 0) so[wid * 8 + jj] = o;
    }
    __syncthreads();
    if (wid < 4) {
      const int j = tid;
      const float o = so[j];
      float ss = warp_sum(o * o);
      if (lane == 0) red[wid] = ss;
      asm volatile("bar.sync 1, 128;");
      ss = ((red[0] + red[1]) + red[2]) + red[3];
      const float scale = 1.0f / sqrtf(ss / (float)DS + EPS);
      const float nv = (o * scale) * norm_w[j];
      const float gz = sigmoidf_(zv);
      out[(size_t)t * VD + h * DS + j] = nv * gz;
    }
    __syncthreads();
  }
#pragma unroll
  for (int jj = 0; jj < 8; jj++) *(float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4) = s[jj];
}
// 3) conv の ring に最後の GDN_RING 位置（位置 & 15）の W_qkv の出力
__global__ void k_pf_gdn_ring(const float* __restrict__ qkv, int p0, int n, float* __restrict__ ring) {
  const int m = n < GDN_RING ? n : GDN_RING, t0 = n - m;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m * QKV; i += gridDim.x * blockDim.x) {
    const int j = i / QKV, ch = i - j * QKV, t = t0 + j;
    ring[(size_t)((p0 + t) & (GDN_RING - 1)) * QKV + ch] = qkv[(size_t)t * QKV + ch];
  }
}

// ---------------------------------------------------------------- full attention（まとめた形）
// QSA の選択（k_idx_select の一覧）を塊のビット [t][mw] に。cnt < 0（全部見る）の行は触らない
__global__ void __launch_bounds__(256) k_pf_qsa_mask(const int* __restrict__ lst, const int* __restrict__ cnt, int mw, uint32_t* __restrict__ selm) {
  const int t = blockIdx.x;
  if (cnt[t] < 0) return;
  uint32_t* row = selm + (size_t)t * mw;
  for (int w = threadIdx.x; w < mw; w += blockDim.x) row[w] = 0u;
  __syncthreads();
  const int* L = lst + (size_t)t * IDX_LST;
  for (int r = threadIdx.x; r < IDX_NB; r += blockDim.x) {
    const int b = L[r * IDX_CR] / IDX_CR;
    atomicOr(&row[b >> 5], 1u << (b & 31));
  }
}
// (q ヘッド h, クエリ FA_QT 個) のタイル。キーは FA_KT 個（= 8 塊）ずつ、因果 + QSA（cnt[t] ≥ 0 の行は選んだ塊と端数の塊だけ）。
// どの行も見ないキーのタイルは飛ばす。出力 = softmax(q·k / √HD)·v · sigmoid(gate)（k_attn と同じ式、足す順は違う）
constexpr int FA_QT = 32, FA_KT = 32, FA_LD = HD + 4;
constexpr int FA_SMEM = (FA_QT * FA_LD + FA_KT * FA_LD + FA_KT * FA_QT) * 4;
__global__ void __launch_bounds__(256) k_pf_attn(const float* __restrict__ qbuf, const float* __restrict__ qf, AttnCache C, const int* __restrict__ cnt,
                                                 const uint32_t* __restrict__ selm, int mw, float* __restrict__ out, const Round* __restrict__ R, int n) {
  extern __shared__ float fsm[];
  float* Qs = fsm;                    // [QT][LD]
  float* KV = Qs + FA_QT * FA_LD;     // [KT][LD]（K、そのあと V）
  float* PT = KV + FA_KT * FA_LD;     // [KT][QT]
  __shared__ float s_m[FA_QT], s_l[FA_QT], s_c[FA_QT];
  __shared__ uint32_t s_sel[FA_QT];
  const int h = blockIdx.x, j = h / GQA, t0 = blockIdx.y * FA_QT, tid = threadIdx.x;
  const int p0 = R->p0;
  const int nq = min(FA_QT, n - t0);
  const int qlast = p0 + t0 + nq - 1;
  for (int i = tid; i < FA_QT * HD / 4; i += blockDim.x) {
    const int r = i / (HD / 4), c4 = i - r * (HD / 4);
    const float4 v = r < nq ? *(const float4*)(qbuf + ((size_t)(t0 + r) * NH + h) * HD + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    *(float4*)(Qs + r * FA_LD + c4 * 4) = v;
  }
  if (tid < FA_QT) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
  // 行ごとの見方
  int my_full = 1, my_nb = 0, my_q = 0;
  if (tid < FA_QT) {
    my_q = p0 + t0 + tid;
    my_full = tid >= nq ? 1 : (cnt == nullptr || cnt[t0 + tid] < 0);
    my_nb = (my_q + 1) / IDX_CR;
  }
  const int ty = tid >> 4, tx = tid & 15;   // スコア: 行 2ty, 2ty+1 × 列 2tx, 2tx+1
  const int wy = tid >> 5, lane = tid & 31; // PV: 行 4wy..4wy+3 × 次元 lane·4..+3 と 128 + lane·4..+3
  float acc[4][8];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int b = 0; b < 8; b++) acc[a][b] = 0.f;
  const float scale = 1.0f / sqrtf((float)HD);
  __syncthreads();
  for (int kb = 0; kb <= qlast; kb += FA_KT) {
    // このタイルの 8 塊のうち、行が見る塊のビット
    uint32_t sel = 0u;
    if (tid < FA_QT && tid < nq) {
      if (my_full) sel = 0xFFu;
      else {
        const int b0 = kb / IDX_CR;
        sel = (selm[(size_t)(t0 + tid) * mw + (b0 >> 5)] >> (b0 & 31)) & 0xFFu;
#pragma unroll
        for (int e = 0; e < 8; e++) if (b0 + e >= my_nb) sel |= 1u << e;  // 端数の塊は常に見る
      }
      if (kb > my_q) sel = 0u;
      s_sel[tid] = sel;
    } else if (tid < FA_QT) s_sel[tid] = 0u;
    if (!__syncthreads_or(sel != 0u)) continue;
    for (int i = tid; i < FA_KT * HD / 4; i += blockDim.x) {
      const int r = i / (HD / 4), c4 = i - r * (HD / 4), p = kb + r;
      const float4 v = p <= qlast ? kv_ld4(C.K, ((size_t)p * NKV + j) * HD + c4 * 4, C.kv16) : make_float4(0.f, 0.f, 0.f, 0.f);
      *(float4*)(KV + r * FA_LD + c4 * 4) = v;
    }
    __syncthreads();
    float sc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    {
      const float* q0 = Qs + (2 * ty) * FA_LD; const float* q1 = q0 + FA_LD;
      const float* k0 = KV + (2 * tx) * FA_LD; const float* k1 = k0 + FA_LD;
#pragma unroll 8
      for (int d = 0; d < HD; d += 4) {
        const float4 a0 = *(const float4*)(q0 + d), a1 = *(const float4*)(q1 + d);
        const float4 b0 = *(const float4*)(k0 + d), b1 = *(const float4*)(k1 + d);
        sc[0][0] += a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w;
        sc[0][1] += a0.x * b1.x + a0.y * b1.y + a0.z * b1.z + a0.w * b1.w;
        sc[1][0] += a1.x * b0.x + a1.y * b0.y + a1.z * b0.z + a1.w * b0.w;
        sc[1][1] += a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
      }
    }
    // マスク・オンラインの softmax（行は半 warp の 16 レーン）
#pragma unroll
    for (int a = 0; a < 2; a++) {
      const int r = 2 * ty + a;
      const uint32_t rs = s_sel[r];
      const int q = p0 + t0 + r;
      float v[2];
#pragma unroll
      for (int b = 0; b < 2; b++) {
        const int kc = 2 * tx + b, p = kb + kc;
        const bool vis = r < nq && p <= q && ((rs >> (kc / IDX_CR)) & 1u);
        v[b] = vis ? sc[a][b] * scale : -INFINITY;
      }
      float mx = fmaxf(v[0], v[1]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float mold = s_m[r];
      const float mnew = fmaxf(mold, mx);
      const float e0 = v[0] == -INFINITY ? 0.f : expf(v[0] - mnew), e1 = v[1] == -INFINITY ? 0.f : expf(v[1] - mnew);
      float rsum = e0 + e1;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
      PT[(2 * tx) * FA_QT + r] = e0;
      PT[(2 * tx + 1) * FA_QT + r] = e1;
      if (tx == 0) {
        const float cf = mold == -INFINITY ? 0.f : expf(mold - mnew);
        s_m[r] = mnew; s_l[r] = s_l[r] * cf + rsum; s_c[r] = cf;
      }
    }
    __syncthreads();
    for (int i = tid; i < FA_KT * HD / 4; i += blockDim.x) {
      const int r = i / (HD / 4), c4 = i - r * (HD / 4), p = kb + r;
      const float4 v = p <= qlast ? kv_ld4(C.V, ((size_t)p * NKV + j) * HD + c4 * 4, C.kv16) : make_float4(0.f, 0.f, 0.f, 0.f);
      *(float4*)(KV + r * FA_LD + c4 * 4) = v;
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 4; a++) {
      const float cf = s_c[4 * wy + a];
#pragma unroll
      for (int b = 0; b < 8; b++) acc[a][b] *= cf;
    }
#pragma unroll 4
    for (int kc = 0; kc < FA_KT; kc++) {
      const float4 pq = *(const float4*)(PT + kc * FA_QT + 4 * wy);
      const float4 v0 = *(const float4*)(KV + kc * FA_LD + lane * 4), v1 = *(const float4*)(KV + kc * FA_LD + 128 + lane * 4);
      const float pa[4] = {pq.x, pq.y, pq.z, pq.w};
#pragma unroll
      for (int a = 0; a < 4; a++) {
        acc[a][0] += pa[a] * v0.x; acc[a][1] += pa[a] * v0.y; acc[a][2] += pa[a] * v0.z; acc[a][3] += pa[a] * v0.w;
        acc[a][4] += pa[a] * v1.x; acc[a][5] += pa[a] * v1.y; acc[a][6] += pa[a] * v1.z; acc[a][7] += pa[a] * v1.w;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 4; a++) {
    const int r = 4 * wy + a;
    if (r >= nq) continue;
    const int t = t0 + r;
    const float inv = 1.0f / s_l[r];
    const float* g = qf + (size_t)t * NH * 2 * HD + h * 2 * HD + HD;
    float* o = out + ((size_t)t * NH + h) * HD;
#pragma unroll
    for (int b = 0; b < 8; b++) {
      const int d = b < 4 ? lane * 4 + b : 128 + lane * 4 + (b - 4);
      o[d] = (acc[a][b] * inv) * sigmoidf_(g[d]);
    }
  }
}

// ---------------------------------------------------------------- MoE（まとめた形）
// ルーター: 1 warp = 1 トークン。softmax → top-10（同点は番号の小さい方）→ 和で割る（k_moe_sched の tau = 1 と同じ式）。
// sel_e / sel_w [t][k]、ecnt[e] += 1
__global__ void __launch_bounds__(256) k_pf_route(const float* __restrict__ logits, int n, int* __restrict__ sel_e, float* __restrict__ sel_w,
                                                  int* __restrict__ ecnt) {
  const int lane = threadIdx.x & 31, t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (t >= n) return;
  constexpr int NK = NEXP / 32;
  float v[NK];
#pragma unroll
  for (int k = 0; k < NK; k++) v[k] = logits[(size_t)t * NEXP + 32 * k + lane];
  float mx = v[0];
#pragma unroll
  for (int k = 1; k < NK; k++) mx = fmaxf(mx, v[k]);
  mx = warp_max(mx);
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < NK; k++) { v[k] = expf(v[k] - mx); sum += warp_sum(v[k]); }
  const float inv = 1.0f / sum;
#pragma unroll
  for (int k = 0; k < NK; k++) v[k] = v[k] * inv;
  float ws = 0.f, myw = 0.f; int mye = 0;
  for (int kk = 0; kk < TOPK; kk++) {
    float bv = v[0]; int bi = lane;
#pragma unroll
    for (int k = 1; k < NK; k++) if (v[k] > bv) { bv = v[k]; bi = 32 * k + lane; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == kk) { myw = bv; mye = bi; }
    ws += bv;
    if ((bi & 31) == lane) {
#pragma unroll
      for (int k = 0; k < NK; k++) if (32 * k + lane == bi) v[k] = -INFINITY;
    }
  }
  ws = fmaxf(ws, 6.103515625e-5f);
  if (lane < TOPK) {
    sel_e[t * TOPK + lane] = mye;
    sel_w[t * TOPK + lane] = myw / ws;
    atomicAdd(&ecnt[mye], 1);
  }
}
// MoE の仕事 = (エキスパート e, そのトークンの PF_WT 個ずつの塊 j)。トークンの多いエキスパートを 1 ブロックに背負わせない
constexpr int PF_WT = 16;
__host__ __device__ constexpr int pf_items_max(int n) { return NEXP + n * TOPK / PF_WT; }
// eoff[e] = エキスパート e のトークンの先頭、ecur = その写し（fill が使う）、items[i] = (e << 16) | j、eoff[NEXP] = 仕事の数
__global__ void __launch_bounds__(NEXP) k_pf_scan(const int* __restrict__ ecnt, int* __restrict__ eoff, int* __restrict__ ecur, int* __restrict__ items) {
  __shared__ int s[NEXP], si[NEXP];
  const int e = threadIdx.x, c = ecnt[e], ni = (c + PF_WT - 1) / PF_WT;
  s[e] = c; si[e] = ni;
  __syncthreads();
  for (int o = 1; o < NEXP; o <<= 1) {
    const int v = e >= o ? s[e - o] : 0, vi = e >= o ? si[e - o] : 0;
    __syncthreads();
    s[e] += v; si[e] += vi;
    __syncthreads();
  }
  const int ex = s[e] - c, ix = si[e] - ni;
  eoff[e] = ex; ecur[e] = ex;
  for (int j = 0; j < ni; j++) items[ix + j] = (e << 16) | j;
  if (e == NEXP - 1) eoff[NEXP] = si[e];
}
__global__ void k_pf_fill(const int* __restrict__ sel_e, int na, int* __restrict__ ecur, int* __restrict__ elist) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= na) return;
  elist[atomicAdd(&ecur[sel_e[i]], 1)] = i;  // i = t·TOPK + k（エキスパートの中の並びは値に影響しない: 各トークンの内積は独立）
}
// gate/up + SiLU: ブロック = (行のタイル, エキスパート e)。e のトークンを PF_NT 個ずつ x を共有メモリへ写す。
// 1 warp = PG_R 行（前半 16 レーンが gate、後半が up。レーン hl はチャンク hl, hl + 16, ...）。1 レーンが PG_R 行を同時に持ち、
// x の共有メモリの読みを PG_R 行で共有する（1 行ずつだと共有メモリの読みが FMA より先に詰まる）。hb[slot][FF] = silu(gate)·up
constexpr int PF_NT = 8;
constexpr int PG_WARPS = 16, PG_R = 4, PG_RPB = PG_WARPS * PG_R;
template <int F, int T, int R>
__device__ __forceinline__ void chunk_fma_r(const Dec<F> (&d)[R], const Tabs& tb, const float4* __restrict__ xs, int ld4, int cl, float (&acc)[R * T]) {
  constexpr int CH = Dec<F>::CH;
#pragma unroll
  for (int g = 0; g < CH / 8; g++) {
    float o[R][8];
#pragma unroll
    for (int i = 0; i < R; i++) d[i].get8(g, o[i], tb);
    const int s0 = xs_pos<CH>(cl, 2 * g), s1 = xs_pos<CH>(cl, 2 * g + 1);
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float4 a = xs[t * ld4 + s0], b = xs[t * ld4 + s1];
#pragma unroll
      for (int i = 0; i < R; i++) {
        float s = acc[i * T + t];
        s = fmaf(o[i][0], a.x, s); s = fmaf(o[i][1], a.y, s); s = fmaf(o[i][2], a.z, s); s = fmaf(o[i][3], a.w, s);
        s = fmaf(o[i][4], b.x, s); s = fmaf(o[i][5], b.y, s); s = fmaf(o[i][6], b.z, s); s = fmaf(o[i][7], b.w, s);
        acc[i * T + t] = s;
      }
    }
  }
}
// 16 レーンの和を「配って畳む」形で取る（V 個の値 → 各レーンに V/16 個。V < 16 なら残りのずらしは普通の総和）。
// 終わったとき、レーン hl の v[j] は元の添字 j + (V/16)·hl の和（V ≥ 16）。V < 16 なら元の添字 hl / (16/V) の和が v[0]
template <int V>
__device__ __forceinline__ void hw_reduce_scatter(float (&v)[V], int lane) {
  int n = V;
#pragma unroll
  for (int o = 8; o >= 1; o >>= 1) {
    if (n > 1) {
      const bool hi = lane & o;
#pragma unroll
      for (int i = 0; i < V / 2; i++) {
        if (i < n / 2) {
          const float snd = hi ? v[i] : v[i + n / 2], kp = hi ? v[i + n / 2] : v[i];
          v[i] = kp + __shfl_xor_sync(0xffffffffu, snd, o);
        }
      }
      n >>= 1;
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
    }
  }
}
template <int F, int NT>
__device__ __forceinline__ void pf_gu_rows(const MoeW& w, int e, const Tabs& tb, const float4* __restrict__ xs, const int* sl, int nt, float* __restrict__ hb) {
  constexpr int CH = Dec<F>::CH, NCH = E / CH, LD4 = E / 4, V = PG_R * NT;
  static_assert(NCH % 16 == 0, "chunks per half-warp");
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, hl = lane & 15;
  const QW W = lane < 16 ? w.gate : w.up;
  const int r0 = blockIdx.x * PG_RPB + wid * PG_R;
  const size_t row0 = (size_t)e * FF + r0;
  float acc[V];
#pragma unroll
  for (int i = 0; i < V; i++) acc[i] = 0.f;
#pragma unroll kPfGuUnroll
  for (int c = hl; c < NCH; c += 16) {
    Dec<F> d[PG_R];
#pragma unroll
    for (int i = 0; i < PG_R; i++) d[i].load(W, row0 + i, c);
    chunk_fma_r<F, NT, PG_R>(d, tb, xs, LD4, c, acc);
  }
  hw_reduce_scatter<V>(acc, lane);
  constexpr int PER = V >= 16 ? V / 16 : 1;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const float g = acc[j];
    const float u = __shfl_xor_sync(0xffffffffu, g, 16);
    const int idx = V >= 16 ? j + PER * hl : hl / (16 / V);
    const int i = idx / NT, t = idx - i * NT;
    const bool own = V >= 16 ? true : (hl % (16 / V)) == 0;
    if (lane < 16 && own && t < nt) hb[(size_t)sl[t] * FF + r0 + i] = siluf_(g) * u;
  }
}
template <int F>
__global__ void __launch_bounds__(PG_WARPS * 32, 1) k_pf_gu(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                           const int* __restrict__ items, const float* __restrict__ x, float* __restrict__ hb) {
  extern __shared__ float4 xs[];  // [PF_NT][E/4]
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  __shared__ int sl[PF_NT];
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, tb0 = (it & 0xffff) * PF_WT;
  const int cnt = min(ecnt[e], tb0 + PF_WT);
  const int off = eoff[e];
  const Tabs tb = tabs_setup<F, F>(tbuf);
  constexpr int CH = Dec<F>::CH, NS = CH / 4, LD4 = E / 4;
  for (int t0 = tb0; t0 < cnt; t0 += PF_NT) {
    const int nt = min(PF_NT, cnt - t0);
    __syncthreads();
    if (threadIdx.x < PF_NT) sl[threadIdx.x] = threadIdx.x < nt ? elist[off + t0 + threadIdx.x] : 0;
    __syncthreads();
    const int nst = nt <= 2 ? 2 : nt <= 4 ? 4 : PF_NT;
    for (int i = threadIdx.x; i < nst * LD4; i += blockDim.x) {
      const int jx = i / LD4, q = i - jx * LD4;
      const float4 v = jx < nt ? *(const float4*)(x + (size_t)(sl[jx] / TOPK) * E + q * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
      xs[jx * LD4 + xs_pos<CH>(q / NS, q % NS)] = v;
    }
    __syncthreads();
    if (nt <= 2) pf_gu_rows<F, 2>(w, e, tb, xs, sl, nt, hb);
    else if (nt <= 4) pf_gu_rows<F, 4>(w, e, tb, xs, sl, nt, hb);
    else pf_gu_rows<F, PF_NT>(w, e, tb, xs, sl, nt, hb);
  }
}
// down: ブロック = (出力のタイル PD_RPB 行, エキスパート e)。4 レーン = 1 行（レーンはチャンク sub, sub + 4, ...）。
// part[t][k][E]（k = そのトークンの何番目の選択か）
constexpr int PD_WARPS = 8, PD_RPB = 128;
template <int F, int NT>
__device__ __forceinline__ void pf_dn_rows(const MoeW& w, int e, const Tabs& tb, const float4* __restrict__ hs, const int* sl, int nt, float* __restrict__ part) {
  constexpr int CH = Dec<F>::CH, NCH = FF / CH, LD4 = FF / 4;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, sub = lane & 3;
  for (int pass = 0; pass < PD_RPB / (PD_WARPS * 8); pass++) {
    const int nrow = blockIdx.x * PD_RPB + pass * PD_WARPS * 8 + wid * 8 + (lane >> 2);
    const size_t row = (size_t)e * E + nrow;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int c = sub; c < NCH; c += 4) {
      Dec<F> d;
      d.load(w.down, row, c);
      chunk_fma<F, NT>(d, tb, hs, LD4, c, acc);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (sub == 0 && t < nt) {
        const int slot = sl[t], tk = slot / TOPK, k = slot - tk * TOPK;
        part[((size_t)tk * (TOPK + 1) + k) * E + nrow] = v;
      }
    }
  }
}
template <int F>
__global__ void __launch_bounds__(PD_WARPS * 32) k_pf_dn(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                        const int* __restrict__ items, const float* __restrict__ hb, float* __restrict__ part) {
  __shared__ float4 hs[PF_NT * FF / 4];
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  __shared__ int sl[PF_NT];
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, tb0 = (it & 0xffff) * PF_WT;
  const int cnt = min(ecnt[e], tb0 + PF_WT);
  const int off = eoff[e];
  const Tabs tb = tabs_setup<F, F>(tbuf);
  constexpr int CH = Dec<F>::CH, NS = CH / 4, LD4 = FF / 4;
  for (int t0 = tb0; t0 < cnt; t0 += PF_NT) {
    const int nt = min(PF_NT, cnt - t0);
    __syncthreads();
    if (threadIdx.x < PF_NT) sl[threadIdx.x] = threadIdx.x < nt ? elist[off + t0 + threadIdx.x] : 0;
    __syncthreads();
    const int nst = nt <= 2 ? 2 : nt <= 4 ? 4 : PF_NT;
    for (int i = threadIdx.x; i < nst * LD4; i += blockDim.x) {
      const int jx = i / LD4, q = i - jx * LD4;
      const float4 v = jx < nt ? *(const float4*)(hb + (size_t)sl[jx] * FF + q * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
      hs[jx * LD4 + xs_pos<CH>(q / NS, q % NS)] = v;
    }
    __syncthreads();
    if (nt <= 2) pf_dn_rows<F, 2>(w, e, tb, hs, sl, nt, part);
    else if (nt <= 4) pf_dn_rows<F, 4>(w, e, tb, hs, sl, nt, part);
    else pf_dn_rows<F, PF_NT>(w, e, tb, hs, sl, nt, part);
  }
}
// ---- 高速モード（fp16）のエキスパート: tensor core（mma.sync m16n8k16、fp16 × fp16 → fp32）。
// 1 warp = 16 行 × 16 トークン（n タイル 2 個）。k の並びを入れ替える: CH 要素のチャンクの 32 要素の塊 q で、レーン c = lane % 4 は
// Dec::get8(4q + c)（物理の要素 32q + 8c .. +7）を受け持ち、手順 s = 0, 1 の論理 k {2c, 2c+1, 2c+8, 2c+9} に物理 8c + 4s + {0..3} を当てる。
// x 側も同じ入れ替えで読む（x の物理 8c .. 8c+7 を 16 B で 1 回）。内積は k の並びに依らないので値は同じ（丸めの順だけ違う）
__device__ __forceinline__ uint32_t pf_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void pf_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// x の行（fp32）を fp16 の共有メモリ xs[t][ld8] へ（t ≥ nt は 0）。ld8 = (K + 32) / 8（行のずれ 64 B で 16 B 読みの衝突を避ける）
__device__ __forceinline__ void pf_stage16(uint4* xs, int ld8, int K, int ntp, int nt, const float* __restrict__ src, const int* rowof) {
  const int K8 = K / 8;
  for (int i = threadIdx.x; i < ntp * K8; i += blockDim.x) {
    const int t = i / K8, q = i - t * K8;
    uint4 o = make_uint4(0, 0, 0, 0);
    if (t < nt) {
      const float* p = src + (size_t)rowof[t] * K + q * 8;
      const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
      const __half2 h0 = pf_h2sat(a.x, a.y), h1 = pf_h2sat(a.z, a.w), h2 = pf_h2sat(b.x, b.y), h3 = pf_h2sat(b.z, b.w);  // 飽和（#9）
      o = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    }
    xs[t * ld8 + q] = o;
  }
}
// 1 warp の 16 行（W の行 row0 .. row0 + 15）× ntl·8 トークンを K 全体で。A を 2 本（gate と up）まで同時に
template <int F, int NA, int NTL>
__device__ __forceinline__ void pf_tc_rows(const QW (&W)[NA], size_t row0, int K, const Tabs& tb, const uint4* __restrict__ xs, int ld8, float (&acc)[NA][NTL][4]) {
  constexpr int CH = Dec<F>::CH;
  const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int nch = K / CH;
#pragma unroll kPfTcUnroll
  for (int ch = 0; ch < nch; ch++) {
    Dec<F> dl[NA], dh[NA];
#pragma unroll
    for (int a = 0; a < NA; a++) { dl[a].load(W[a], row0 + g, ch); dh[a].load(W[a], row0 + g + 8, ch); }
#pragma unroll
    for (int q = 0; q < CH / 32; q++) {
      uint32_t A[NA][2][4];
#pragma unroll
      for (int a = 0; a < NA; a++) {
        float ol[8], oh[8];
        dl[a].get8(4 * q + c, ol, tb);
        dh[a].get8(4 * q + c, oh, tb);
#pragma unroll
        for (int s = 0; s < 2; s++) {
          A[a][s][0] = pf_h2(ol[4 * s], ol[4 * s + 1]); A[a][s][1] = pf_h2(oh[4 * s], oh[4 * s + 1]);
          A[a][s][2] = pf_h2(ol[4 * s + 2], ol[4 * s + 3]); A[a][s][3] = pf_h2(oh[4 * s + 2], oh[4 * s + 3]);
        }
      }
      const int k8 = (ch * CH + 32 * q) / 8 + c;
#pragma unroll
      for (int j = 0; j < NTL; j++) {
        const uint4 v = xs[(j * 8 + g) * ld8 + k8];
#pragma unroll
        for (int a = 0; a < NA; a++) {
          pf_mma(acc[a][j], A[a][0][0], A[a][0][1], A[a][0][2], A[a][0][3], v.x, v.y);
          pf_mma(acc[a][j], A[a][1][0], A[a][1][1], A[a][1][2], A[a][1][3], v.z, v.w);
        }
      }
    }
  }
}
// gu: 160 行 / ブロック（FF = 640 で 4 ブロック。35B の FF = 512 は 128 行 × 4）、dn: 256 行（E = 2560 で 10 ブロック、2048 で 8）
constexpr int PGT_W = FF % 160 == 0 ? 10 : 8, PDT_W = 16;
static_assert(FF % (PGT_W * 16) == 0 && E % (PDT_W * 16) == 0 && PF_WT == 16, "tc tiles");
constexpr int PGT_LD8 = (E + 32) / 8, PDT_LD8 = (FF + 32) / 8;
template <int F>
__global__ void __launch_bounds__(PGT_W * 32) k_pf_gu_tc(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                          const int* __restrict__ items, const float* __restrict__ x, float* __restrict__ hb) {
  extern __shared__ uint4 xs16[];  // [16][PGT_LD8]
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  __shared__ int sl[PF_WT], tk[PF_WT];
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, tb0 = (it & 0xffff) * PF_WT;
  const int nt = min(ecnt[e] - tb0, PF_WT), off = eoff[e] + tb0;
  const Tabs tb = tabs_setup<F, F>(tbuf);
  if (threadIdx.x < PF_WT) {
    const int v = threadIdx.x < nt ? elist[off + threadIdx.x] : 0;
    sl[threadIdx.x] = v; tk[threadIdx.x] = v / TOPK;
  }
  __syncthreads();
  const int ntl = nt > 8 ? 2 : 1;
  pf_stage16(xs16, PGT_LD8, E, ntl * 8, nt, x, tk);
  __syncthreads();
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int r0 = blockIdx.x * (PGT_W * 16) + wid * 16;
  const QW W[2] = {w.gate, w.up};
  auto fin = [&](auto ntl_c) {
    constexpr int NTL = decltype(ntl_c)::value;
    float acc[2][NTL][4] = {};
    pf_tc_rows<F, 2, NTL>(W, (size_t)e * FF + r0, E, tb, xs16, PGT_LD8, acc);
#pragma unroll
    for (int j = 0; j < NTL; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int t = j * 8 + 2 * c + (i & 1), r = r0 + g + (i >> 1) * 8;
        if (t < nt) hb[(size_t)sl[t] * FF + r] = siluf_(acc[0][j][i]) * acc[1][j][i];
      }
  };
  if (ntl == 2) fin(std::integral_constant<int, 2>{});
  else fin(std::integral_constant<int, 1>{});
}
template <int F>
__global__ void __launch_bounds__(PDT_W * 32) k_pf_dn_tc(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                          const int* __restrict__ items, const float* __restrict__ hb, float* __restrict__ part) {
  __shared__ uint4 xs16[PF_WT * PDT_LD8];
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  __shared__ int sl[PF_WT];
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, tb0 = (it & 0xffff) * PF_WT;
  const int nt = min(ecnt[e] - tb0, PF_WT), off = eoff[e] + tb0;
  const Tabs tb = tabs_setup<F, F>(tbuf);
  if (threadIdx.x < PF_WT) sl[threadIdx.x] = threadIdx.x < nt ? elist[off + threadIdx.x] : 0;
  __syncthreads();
  const int ntl = nt > 8 ? 2 : 1;
  pf_stage16(xs16, PDT_LD8, FF, ntl * 8, nt, hb, sl);
  __syncthreads();
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int r0 = blockIdx.x * (PDT_W * 16) + wid * 16;
  const QW W[1] = {w.down};
  auto fin = [&](auto ntl_c) {
    constexpr int NTL = decltype(ntl_c)::value;
    float acc[1][NTL][4] = {};
    pf_tc_rows<F, 1, NTL>(W, (size_t)e * E + r0, FF, tb, xs16, PDT_LD8, acc);
#pragma unroll
    for (int j = 0; j < NTL; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int t = j * 8 + 2 * c + (i & 1), r = r0 + g + (i >> 1) * 8;
        if (t < nt) {
          const int slot = sl[t], tt = slot / TOPK, k = slot - tt * TOPK;
          part[((size_t)tt * (TOPK + 1) + k) * E + r] = acc[0][j][i];
        }
      }
  };
  if (ntl == 2) fin(std::integral_constant<int, 2>{});
  else fin(std::integral_constant<int, 1>{});
}
inline void launch_pf_gu(const MoeW& w, const int* ecnt, const int* eoff, const int* elist, const int* items, int n, const float* x, float* hb,
                         cudaStream_t st, bool tc = false) {
  if (tc) {
    const dim3 g(FF / (PGT_W * 16), pf_items_max(n));
    const int smem = PF_WT * PGT_LD8 * 16;
    switch (w.gate.fmt) {
#define SENKOU_PF_GUT(FF_)                                                                                        \
  case FF_: smem_prepare((const void*)k_pf_gu_tc<FF_>, smem, "k_pf_gu_tc");                                    \
    k_pf_gu_tc<FF_><<<g, PGT_W * 32, smem, st>>>(w, ecnt, eoff, elist, items, x, hb); return;
      SENKOU_PF_GUT(FMT_IQ3_XXS) SENKOU_PF_GUT(FMT_IQ4_XS) SENKOU_PF_GUT(FMT_IQ2_S) SENKOU_PF_GUT(FMT_Q8_0) SENKOU_PF_GUT(FMT_Q4F) SENKOU_PF_GUT(FMT_Q3F)
#ifdef SENKOU_ARCH_35B
    SENKOU_PF_GUT(FMT_Q5_K) SENKOU_PF_GUT(FMT_NVFP4) SENKOU_PF_GUT(FMT_BF16)  // 0060
    SENKOU_PF_GUT(FMT_Q4_K) SENKOU_PF_GUT(FMT_Q6_K) SENKOU_PF_GUT(FMT_FP8_B128)  // 0069
#endif

#undef SENKOU_PF_GUT
      default: fprintf(stderr, "senkou: prefill: expert gate/up format %s\n", fmt_name(w.gate.fmt)); exit(1);
    }
  }
  const dim3 g(FF / PG_RPB, pf_items_max(n));
  const int smem = PF_NT * E * 4;
  switch (w.gate.fmt) {
#define SENKOU_PF_GU(FF_)                                                                                         \
  case FF_: smem_prepare((const void*)k_pf_gu<FF_>, smem, "k_pf_gu");                                          \
    k_pf_gu<FF_><<<g, PG_WARPS * 32, smem, st>>>(w, ecnt, eoff, elist, items, x, hb); break;
    SENKOU_PF_GU(FMT_IQ3_XXS) SENKOU_PF_GU(FMT_IQ4_XS) SENKOU_PF_GU(FMT_IQ2_S) SENKOU_PF_GU(FMT_Q8_0) SENKOU_PF_GU(FMT_Q4F) SENKOU_PF_GU(FMT_Q3F)
#ifdef SENKOU_ARCH_35B
    SENKOU_PF_GU(FMT_Q5_K) SENKOU_PF_GU(FMT_NVFP4) SENKOU_PF_GU(FMT_BF16)  // 0060
    SENKOU_PF_GU(FMT_Q4_K) SENKOU_PF_GU(FMT_Q6_K) SENKOU_PF_GU(FMT_FP8_B128)  // 0069
#endif

#undef SENKOU_PF_GU
    default: fprintf(stderr, "senkou: prefill: expert gate/up format %s\n", fmt_name(w.gate.fmt)); exit(1);
  }
}
inline void launch_pf_dn(const MoeW& w, const int* ecnt, const int* eoff, const int* elist, const int* items, int n, const float* hb, float* part,
                         cudaStream_t st, bool tc = false) {
  if (tc) {
    const dim3 g(E / (PDT_W * 16), pf_items_max(n));
    switch (w.down.fmt) {
#define SENKOU_PF_DNT(FF_) case FF_: k_pf_dn_tc<FF_><<<g, PDT_W * 32, 0, st>>>(w, ecnt, eoff, elist, items, hb, part); return;
      SENKOU_PF_DNT(FMT_Q5_0) SENKOU_PF_DNT(FMT_IQ4_NL) SENKOU_PF_DNT(FMT_Q2_0) SENKOU_PF_DNT(FMT_Q8_0) SENKOU_PF_DNT(FMT_Q4F) SENKOU_PF_DNT(FMT_Q3F)
#ifdef SENKOU_ARCH_35B
    SENKOU_PF_DNT(FMT_Q4_K) SENKOU_PF_DNT(FMT_Q5_K) SENKOU_PF_DNT(FMT_NVFP4) SENKOU_PF_DNT(FMT_BF16)  // 0060
    SENKOU_PF_DNT(FMT_Q6_K) SENKOU_PF_DNT(FMT_IQ4_XS) SENKOU_PF_DNT(FMT_FP8_B128)  // 0069
#endif

#undef SENKOU_PF_DNT
      default: fprintf(stderr, "senkou: prefill: expert down format %s\n", fmt_name(w.down.fmt)); exit(1);
    }
  }
  const dim3 g(E / PD_RPB, pf_items_max(n));
  switch (w.down.fmt) {
#define SENKOU_PF_DN(FF_) case FF_: k_pf_dn<FF_><<<g, PD_WARPS * 32, 0, st>>>(w, ecnt, eoff, elist, items, hb, part); break;
    SENKOU_PF_DN(FMT_Q5_0) SENKOU_PF_DN(FMT_IQ4_NL) SENKOU_PF_DN(FMT_Q2_0) SENKOU_PF_DN(FMT_Q8_0) SENKOU_PF_DN(FMT_Q4F) SENKOU_PF_DN(FMT_Q3F)
#ifdef SENKOU_ARCH_35B
    SENKOU_PF_DN(FMT_Q4_K) SENKOU_PF_DN(FMT_Q5_K) SENKOU_PF_DN(FMT_NVFP4) SENKOU_PF_DN(FMT_BF16)  // 0060
    SENKOU_PF_DN(FMT_Q6_K) SENKOU_PF_DN(FMT_IQ4_XS) SENKOU_PF_DN(FMT_FP8_B128)  // 0069
#endif

#undef SENKOU_PF_DN
    default: fprintf(stderr, "senkou: prefill: expert down format %s\n", fmt_name(w.down.fmt)); exit(1);
  }
}
__global__ void k_pf_silu_mul(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ h) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) h[i] = siluf_(g[i]) * u[i];
}
// 合わせる（moe_comb_one と同じ式・同じ足す順）
__global__ void k_pf_moe_comb(const float* __restrict__ sel_w, const float* __restrict__ part, const float* __restrict__ shg, const float* __restrict__ inj,
                              float* __restrict__ res, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * E; i += gridDim.x * blockDim.x) {
    const int t = i / E, k0 = i - t * E;
    float moe = 0.f;
    for (int k = 0; k < TOPK; k++) {
      const float ev = part[((size_t)t * (TOPK + 1) + k) * E + k0] * sel_w[t * TOPK + k];
      moe = k == 0 ? ev : moe + ev;
    }
    const float shv = part[((size_t)t * (TOPK + 1) + TOPK) * E + k0] * sigmoidf_(shg[t]);
    const float o = moe + shv;
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const float wc = sigmoidf_(inj[t * HC + c] * 0.25f) * 2.0f;
      float* y = res + ((size_t)t * HC + c) * E + k0;
      *y = *y + o * wc;
    }
  }
}

// ---------------------------------------------------------------- MTP の入力（行 t の h は位置 t − 1 の本体の出力: t = 0 は carry、それ以外は res[t − 1]）
__global__ void __launch_bounds__(1024) k_pf_mtp_in(const float* __restrict__ emb, const float* __restrict__ carry, const float* __restrict__ res,
                                                    const float* __restrict__ enorm, const float* __restrict__ hnorm, float* __restrict__ xin) {
  __shared__ float red[32];
  constexpr int PER = (E + 1023) / 1024;
  const int t = blockIdx.x / HC, c = blockIdx.x % HC, tid = threadIdx.x;
  const float* h = t == 0 ? carry + (size_t)c * E : res + ((size_t)(t - 1) * HC + c) * E;
  float ev[PER], hv[PER], sse = 0.f, ssh = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 1024;
    ev[i] = n < E ? emb[(size_t)t * E + n] : 0.f;
    hv[i] = n < E ? h[n] : 0.f;
    sse += ev[i] * ev[i]; ssh += hv[i] * hv[i];
  }
  const float re = 1.0f / sqrtf(block_sum(sse, red) / (float)E + EPS);
  const float rh = 1.0f / sqrtf(block_sum(ssh, red) / (float)E + EPS);
  float* o = xin + ((size_t)t * HC + c) * 2 * E;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 1024;
    if (n < E) { o[n] = (ev[i] * re) * enorm[n]; o[E + n] = (hv[i] * rh) * hnorm[c * E + n]; }
  }
}

// ---------------------------------------------------------------- 作業域（1 回の cudaMalloc。層の段ごとに共用の領域 U を使い回す）
struct PfBufs {
  int B = 0, mw = 0;
  uint8_t* base = nullptr; size_t size = 0;
  // 常に使う
  float *res, *mixed, *y, *hcp, *lo, *inj, *pemb, *memb;
  int* tok; Round* R; int *ecnt, *eoff, *ecur, *items, *items2 = nullptr, *eoff2 = nullptr, *ecur2 = nullptr;
  int* rec = nullptr;  // 0065: k_moe16w の仕事の記録（{e, 行数, slot 16 個}）  // M9 の down（TR 128）の表（eoff2[NEXP] = 仕事の数が items と違う）
  // HC（U）
  float *xn, *gate;
  // PLE（U）
  float *pkey, *pval;
  // GDN（U）
  float *qkv, *cb, *z, *ab, *gb, *go;
  // FA（U）
  float *qf, *kv, *ix, *qbuf, *iqbuf, *ao; int *lst, *cnt; uint32_t* selm;
  // MoE（U）
  float *rlog, *shg, *gsh, *ush, *hsh, *hb, *part, *sel_w; int *sel_e, *elist;
  // MTP（U）
  float* xin;
  // M9（高速モードのテンソルコア経路。m9 のときだけ確保）
  __half* mixed16 = nullptr;                                   // 常に
  float* rs = nullptr; __half *xh16 = nullptr, *gate16 = nullptr, *lo16 = nullptr;  // HC（U）
  float* oraw = nullptr;                                       // GDN（U）
  float* sc = nullptr; int ldsc = 0, sc_rows = 0;                         // FA（U）: indexer の点数 [B][ldsc]
  uint8_t *xa = nullptr, *hq = nullptr; __half* hsh16 = nullptr;  // MoE（U）
  bool m9 = false;
  // 8B 修正 #13: 大きさだけを数えるとき（b = nullptr）はポインタを作らない（nullptr + off は未定義動作）。オフセットは size_t だけで数える
  template <class T> static T* bump(uint8_t* b, size_t& off, size_t n) {
    off = (off + 255) & ~(size_t)255;
    T* p = b ? reinterpret_cast<T*>(b + off) : nullptr;
    off += n * sizeof(T);
    return p;
  }
  size_t layout(uint8_t* b, int B_, int ctx) {
    B = B_; mw = (ctx / IDX_CR) / 32 + 2;
    const size_t Bz = (size_t)B;
    size_t off = 0;
    res = bump<float>(b, off, Bz * HCD); mixed = bump<float>(b, off, Bz * E); y = bump<float>(b, off, Bz * E);
    hcp = bump<float>(b, off, Bz * (LR + HC)); lo = bump<float>(b, off, Bz * LR); inj = bump<float>(b, off, Bz * HC);
    pemb = bump<float>(b, off, Bz * E); memb = bump<float>(b, off, Bz * E);
    tok = bump<int>(b, off, Bz); R = bump<Round>(b, off, 1);
    ecnt = bump<int>(b, off, NEXP); eoff = bump<int>(b, off, NEXP + 1); ecur = bump<int>(b, off, NEXP);
    items = bump<int>(b, off, pf_items_max(B));
    if (m9) {
      mixed16 = bump<__half>(b, off, Bz * E); items2 = bump<int>(b, off, pf_items_max(B));
      rec = bump<int>(b, off, (size_t)pf_items_max(B) * 18);
      eoff2 = bump<int>(b, off, NEXP + 1); ecur2 = bump<int>(b, off, NEXP);
    }
    const size_t u0 = off;
    size_t umax = off, o;
    o = u0; xn = bump<float>(b, o, Bz * HCD); gate = bump<float>(b, o, Bz * HCD); umax = std::max(umax, o);
    if (m9) { o = u0; rs = bump<float>(b, o, Bz * HC); xh16 = bump<__half>(b, o, Bz * HCD); gate16 = bump<__half>(b, o, Bz * HCD); lo16 = bump<__half>(b, o, Bz * LR); umax = std::max(umax, o); }
    o = u0; pkey = bump<float>(b, o, Bz * HCD); pval = bump<float>(b, o, Bz * E); umax = std::max(umax, o);
    o = u0; qkv = bump<float>(b, o, Bz * QKV); cb = bump<float>(b, o, Bz * QKV); z = bump<float>(b, o, Bz * VD); ab = bump<float>(b, o, Bz * 2 * NVH);
    gb = bump<float>(b, o, Bz * 2 * NVH); go = bump<float>(b, o, Bz * VD);
    if (m9) oraw = bump<float>(b, o, Bz * VD);
    umax = std::max(umax, o);
    o = u0; qf = bump<float>(b, o, Bz * NH * 2 * HD); kv = bump<float>(b, o, Bz * 2 * NKV * HD); ix = bump<float>(b, o, Bz * (IDX_H + 1) * IDX_D);
    qbuf = bump<float>(b, o, Bz * NH * HD); iqbuf = bump<float>(b, o, Bz * IDX_H * IDX_D); ao = bump<float>(b, o, Bz * NH * HD);
    lst = bump<int>(b, o, Bz * IDX_LST); cnt = bump<int>(b, o, Bz); selm = bump<uint32_t>(b, o, Bz * mw);
    if (m9 && ctx / IDX_CR > IDX_NB) {
      // 0065: 点数の行は 4 GiB まで（1M の文脈で 4096 行。超える塊は行を分けて回す）。比較用の前の選択（SENKOU_IDX_OLD / CHECK）は全行
      ldsc = (ctx / IDX_CR + 4) & ~3;
      const bool full = getenv("SENKOU_IDX_OLD") || getenv("SENKOU_IDX_CHECK");
      const size_t cap = ((size_t)4 << 30) / ((size_t)ldsc * 4) / 64 * 64;  // 64 = IX_QT（prefill_tc.cuh）
      sc_rows = full ? B : (int)std::min<size_t>(Bz, std::max<size_t>(64, cap));
      if (const char* e = getenv("SENKOU_SC_ROWS")) if (!full) sc_rows = std::max(64, std::min(B, atoi(e) / 64 * 64));  // 調べる用: 小分けを強制
      sc = bump<float>(b, o, (size_t)sc_rows * ldsc);
    }
    umax = std::max(umax, o);
    o = u0; rlog = bump<float>(b, o, Bz * NEXP); shg = bump<float>(b, o, Bz); gsh = bump<float>(b, o, Bz * FF); ush = bump<float>(b, o, Bz * FF);
    hsh = bump<float>(b, o, Bz * FF); hb = bump<float>(b, o, m9 ? 0 : Bz * TOPK * FF); part = bump<float>(b, o, Bz * (TOPK + 1) * E);
    sel_w = bump<float>(b, o, Bz * TOPK); sel_e = bump<int>(b, o, Bz * TOPK); elist = bump<int>(b, o, Bz * TOPK);
    if (m9) { xa = bump<uint8_t>(b, o, Bz * (E / 64) * 80); hq = bump<uint8_t>(b, o, Bz * TOPK * (FF / 64) * 80); hsh16 = bump<__half>(b, o, Bz * FF); }
    umax = std::max(umax, o);
    o = u0; xin = bump<float>(b, o, Bz * HC * 2 * E); umax = std::max(umax, o);
    return umax;
  }
  void alloc(int B_, int ctx) {
    size = layout(nullptr, B_, ctx);
    SENKOU_CK(cudaMalloc((void**)&base, size));
    layout(base, B_, ctx);
  }
  void release() { if (base) SENKOU_CK(cudaFree(base)); base = nullptr; size = 0; }
};

// 調べる用: 段ごとの GPU 時間（SENKOU_PF_PROF=1 または --pf-profile）
struct PfProf {
  bool on = false; cudaStream_t st = nullptr;
  struct Ev { std::string name; cudaEvent_t a, b; };
  std::vector<Ev> ev; std::map<std::string, double> acc; std::map<std::string, long> calls;
  void begin(const char* name) {
    if (!on) return;
    Ev e{name, nullptr, nullptr};
    SENKOU_CK(cudaEventCreate(&e.a)); SENKOU_CK(cudaEventCreate(&e.b));
    SENKOU_CK(cudaEventRecord(e.a, st)); ev.push_back(e);
  }
  void end() { if (on) SENKOU_CK(cudaEventRecord(ev.back().b, st)); }
  int skip = getenv("SENKOU_PF_PROFILE_SKIP") ? atoi(getenv("SENKOU_PF_PROFILE_SKIP")) : 0;  // M9: 最初の skip 回の prefill は数えない（温まる前）
  void collect() {
    if (!on) return;
    SENKOU_CK(cudaStreamSynchronize(st));
    const bool use = skip <= 0;
    if (skip > 0) skip--;
    for (auto& e : ev) {
      float ms = 0.f; SENKOU_CK(cudaEventElapsedTime(&ms, e.a, e.b));
      if (use) { acc[e.name] += ms; calls[e.name]++; }
      SENKOU_CK(cudaEventDestroy(e.a)); SENKOU_CK(cudaEventDestroy(e.b));
    }
    ev.clear();
  }
};

}  // namespace senkou
