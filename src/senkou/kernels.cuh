// senkou: qwen4exp（Qwen3.8 Flash Next）の層のカーネル。
// 式と演算順は llama.cpp の src/models/qwen4exp.cpp（と delta-net-base.cpp、llama-graph.cpp の
// build_moe_ffn、ggml-cpu の rope / rms_norm / ssm_conv / unary）に合わせる。各カーネルの頭に対応する箇所を書く。
#pragma once
#include <cooperative_groups.h>
#include <map>
#include <tuple>
#include "quants.cuh"

namespace senkou {

// ---------------------------------------------------------------- 形（GGUF のメタデータと起動時に照合する）
#ifdef SENKOU_ARCH_35B
// Qwen4-35B-A3B（UD-IQ4_XS + 内蔵 MTP blk.40。実験 0059）。Qwen/Qwen4-35B-A3B の config.json
constexpr int E = 2048;           // n_embd
constexpr int HC = 4;             // hyper_connection.count
constexpr int HCD = HC * E;       // 8192
constexpr int LR = 256;           // hyper_connection.low_rank
constexpr int NH = 16, NKV = 2, HD = 256, ROT = 64;  // full attention（q ヘッド h は kv ヘッド h / 8）
constexpr int GQA = NH / NKV;
constexpr int NKH = 16, NVH = 32, DS = 128;           // GDN: k ヘッド 16、v ヘッド 32（v ヘッド h は k ヘッド h % 16）
constexpr int QKV = 2 * NKH * DS + NVH * DS;          // 8192（conv のチャンネル）
constexpr int VD = NVH * DS;                          // 4096
constexpr int NEXP = 256, TOPK = 8, FF = 512;
#else
constexpr int E = 2560;           // n_embd
constexpr int HC = 4;             // hyper_connection.count
constexpr int HCD = HC * E;       // 10240
constexpr int LR = 320;           // hyper_connection.low_rank
constexpr int NH = 24, NKV = 2, HD = 256, ROT = 64;  // full attention（q ヘッド h は kv ヘッド h / 12）
constexpr int GQA = NH / NKV;
constexpr int NKH = 16, NVH = 48, DS = 128;           // GDN: k ヘッド 16、v ヘッド 48（v ヘッド h は k ヘッド h % 16）
constexpr int QKV = 2 * NKH * DS + NVH * DS;          // 10240（conv のチャンネル）
constexpr int VD = NVH * DS;                          // 6144
constexpr int NEXP = 512, TOPK = 10, FF = 640;
#endif
constexpr int IDX_H = 4, IDX_D = 128, IDX_TOPK = 2048, IDX_CR = 4;
constexpr int IDX_NB = IDX_TOPK / IDX_CR;             // 512 塊
constexpr int IDX_LST = IDX_TOPK + IDX_CR;            // 一覧の長さの上限（塊 512 × 4 + 端数 3）
#ifdef SENKOU_ARCH_35B
constexpr int PLE_DIM = 128, PLE_NHEADS = 16;         // 2048 = 16 × 128
#else
constexpr int PLE_DIM = 160, PLE_NHEADS = 16;         // 2560 = 16 × 160
#endif
constexpr int PLE_K = 4, PLE_DIL = 3, PLE_RING = 32;  // dilation = ple_ngram_size
constexpr int GDN_RING = 16;
// 0064 の fp16 の prefill / 行モードのカーネル（k_hc_dn16 / k_comb_xh / k_fa16g / k_pf16_ple_*、まとめた decode の行モード）は 35B の形だけ
constexpr bool FAST16 = E == 2048 && HC == 4 && LR == 256 && GQA == 8 && HD == 256;
constexpr int TMAX = 8;
constexpr float EPS = 1e-6f;
constexpr int LOGW = 2 * DS + 2;                      // GDN の記録 1 件: k̂ 128 + v 128 + g + β

// 1 回の通し（verify・prefill・MTP）の位置。GPU が書き換えるので、グラフを作り直さずに使い回せる
struct Round {
  int p0;      // 先頭トークンの位置
  int n_pend;  // GDN: 前の通しの先頭 n_pend トークンを確定してから始める
  int pad[2];
};

// ---------------------------------------------------------------- 共通
__device__ __forceinline__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < nw; i++) s += red[i];
  __syncthreads();  // 次の呼び出しが red を書く前に全員が読み終える
  return s;
}

// ---------------------------------------------------------------- 行列 × ベクトル（T = 1..8）、複数の行列を 1 回の起動で
// 形式 F1 の行列（行 < split）と F2 の行列（それ以降）を、形式ごとに特殊化したコードで（大きな switch を内側に持たない）。
// x は共有メモリへ写してから読む（ブロックの先頭で 1 回。T·K·4 B が収まらないときは K を 32 チャンクの倍数のタイルに分ける）。
// 1 行 = 1 warp、レーン l はチャンク l, l+32, ... を順に足し、warp の和は xor の butterfly（最適化前と同じ順。値はビット単位で同じ）
// 出力の書き方
enum Op : int {
  OP_STORE = 0,   // y[t·ldy + r] = v
  OP_ADD,         // y[t·ldy + r] += v
  OP_RING16,      // y[((pos + t) & 15)·ldy + r] = v（GDN の conv の入力の ring）
  OP_HCCOMB,      // y = res_hc [T][hc][ldy]、p0 = inject [T][hc]: y[t][c][r] += v · (2·sigmoid(inject/hc))
  OP_SILU_SCALE,  // y[t·ldy + r] = silu(v · alpha)
};
struct Seg {
  QW w;
  float* y;
  int ldy, op;
  const float* p0;
  float alpha;
  int row_begin;  // 連結した行番号の先頭
};

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ void seg_store(const Seg& s, int r, int t, float v, int pos) {
  switch (s.op) {
    case OP_STORE: s.y[(size_t)t * s.ldy + r] = v; break;
    case OP_ADD: s.y[(size_t)t * s.ldy + r] += v; break;
    case OP_RING16: s.y[(size_t)((pos + t) & 15) * s.ldy + r] = v; break;
    case OP_HCCOMB: {
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const float w = sigmoidf_(s.p0[t * 4 + c] * 0.25f) * 2.0f;
        float* y = s.y + ((size_t)t * 4 + c) * s.ldy + r;
        *y = *y + v * w;
      }
      break;
    }
    case OP_SILU_SCALE: s.y[(size_t)t * s.ldy + r] = siluf_(v * s.alpha); break;
  }
}

struct GemvArgs {
  const Seg* segs; int nseg, rows_total, split;  // 行 < split は F1、それ以降は F2
  const float* x; int ldx;
  const int* xrow;      // x の先頭行の番号（GPU。null なら 0。MTP の出力層を選んだ 1 行だけで）
  int K, KT;            // KT: 共有メモリに置く x の長さ（K か、32·CH の倍数）
  const int* pos;       // OP_RING16 の位置
  const float* wn; float* rs_out;  // HCX: x = res（[T][HC][E]）の RMSNorm·wn。rs_out に正規化の倍率
};

// M6: 2 行を同時に処理する形式（Dec が小さいもの）と T
#ifndef SENKOU_GEMV_PAIR
#define SENKOU_GEMV_PAIR 1
#endif
template <int F> __host__ __device__ constexpr bool gemv_pair_fmt() { return F == FMT_Q4F; }  // Q8_0 のルーター + Q4F は遅くなった（M6 の計測）
template <int F1, int F2, int T> __host__ __device__ constexpr bool gemv_pair_ok() { return SENKOU_GEMV_PAIR && T <= 4 && (gemv_pair_fmt<F1>() || gemv_pair_fmt<F2>()); }
template <int F1, int F2, int T, bool HCX>
__global__ void __launch_bounds__(512, 1) k_gemv2(const GemvArgs a) {
  extern __shared__ float4 xs[];
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F1, F2>::v];
  __shared__ float rs[TMAX * HC];
  constexpr int CH = Dec<F1>::CH;
  static_assert(Dec<F2>::CH == CH, "F1 と F2 のチャンクの長さが違う");
  const Tabs tb = tabs_setup<F1, F2>(tbuf);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const float* x = a.x + (a.xrow ? (size_t)(*a.xrow) * a.ldx : (size_t)0);
  if constexpr (HCX) {
    for (int p = wid; p < T * HC; p += nw) {
      const float* xr = x + (size_t)p * E;
      float ss = 0.f;
      for (int i = lane * 4; i < E; i += 128) { const float4 v = *(const float4*)(xr + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
      ss = warp_sum(ss);
      if (lane == 0) rs[p] = 1.0f / sqrtf(ss / (float)E + EPS);
    }
    __syncthreads();
    if (blockIdx.x == 0 && a.rs_out) for (int p = threadIdx.x; p < T * HC; p += blockDim.x) a.rs_out[p] = rs[p];
  }
  const int p = a.pos ? *a.pos : 0;
  const int nch = a.K / CH, tch = a.KT / CH, ld4 = a.KT >> 2;
  const int ntile = (nch + tch - 1) / tch;
  auto stage = [&](int k0, int n) {
    if constexpr (HCX) stage_x<CH, T>(xs, ld4, XHc{x, rs, a.wn, E, HCD}, k0, n);
    else stage_x<CH, T>(xs, ld4, XPlain{x, a.ldx}, k0, n);
  };
  auto do_row = [&](int gr, int c0, int c1, float (&acc)[T], const Seg& s) {
    const size_t r = (size_t)(gr - s.row_begin);
    if (gr < a.split) row_tile<F1, T>(s.w, r, xs, ld4, c0, c1, lane, acc, tb);
    else row_tile<F2, T>(s.w, r, xs, ld4, c0, c1, lane, acc, tb);
  };
  auto finish = [&](int gr, float (&acc)[T], const Seg& s) {
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = warp_sum(acc[t]);
    // M6: 書き込みをレーンに分ける（前はレーン 0 が T 個（OP_HCCOMB は 4T 個）を順に書き、OP_HCCOMB / OP_ADD の読み書きで L2 の往復を
    // 直列に待っていた。gdn_out / attn_out が kbench の 47 µs に対して実機 59 µs）。butterfly の和は全レーンで同じ値、式も同じ
    const int r = gr - s.row_begin;
    const int t = s.op == OP_HCCOMB ? (lane >> 2) : lane;
    if (t < T) {
      float v = acc[0];
#pragma unroll
      for (int tt = 1; tt < T; tt++) if (t == tt) v = acc[tt];
      if (s.op == OP_HCCOMB) {
        const int c = lane & 3;
        const float w = sigmoidf_(s.p0[t * 4 + c] * 0.25f) * 2.0f;
        float* y = s.y + ((size_t)t * 4 + c) * s.ldy + r;
        *y = *y + v * w;
      } else seg_store(s, r, t, v, p);
    }
  };
  auto seg_of = [&](int gr) -> const Seg& {
    int si = 0;
    while (si + 1 < a.nseg && gr >= a.segs[si + 1].row_begin) si++;
    return a.segs[si];
  };
  if (ntile == 1) {
    stage(0, a.K);
    __syncthreads();
    if constexpr (gemv_pair_ok<F1, F2, T>()) {
      // M6: 1 warp が隣り合う 2 行を同時に（x の共有メモリの読みが半分。各行の足す順は同じ）。2 行が別の記述子・形式に跨るときは 1 行ずつ
      for (int pr = blockIdx.x * nw + wid; 2 * pr < a.rows_total; pr += gridDim.x * nw) {
        const int g0 = 2 * pr, g1 = g0 + 1;
        int si = 0;
        while (si + 1 < a.nseg && g0 >= a.segs[si + 1].row_begin) si++;
        const Seg& s = a.segs[si];
        const bool pair = g1 < a.rows_total && (si + 1 >= a.nseg || g1 < a.segs[si + 1].row_begin) && (g1 < a.split) == (g0 < a.split) &&
                          (g0 < a.split ? gemv_pair_fmt<F1>() : gemv_pair_fmt<F2>());
        if (pair) {
          float a0[T], a1[T];
#pragma unroll
          for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
          const size_t r = (size_t)(g0 - s.row_begin);
          if (g0 < a.split) { if constexpr (gemv_pair_fmt<F1>()) row_tile2<F1, T>(s.w, r, xs, ld4, 0, nch, lane, a0, a1, tb); }
          else { if constexpr (gemv_pair_fmt<F2>()) row_tile2<F2, T>(s.w, r, xs, ld4, 0, nch, lane, a0, a1, tb); }
          finish(g0, a0, s);
          finish(g1, a1, s);
        } else {
          for (int gr = g0; gr <= g1 && gr < a.rows_total; gr++) {
            const Seg& sg = seg_of(gr);
            float acc[T];
#pragma unroll
            for (int t = 0; t < T; t++) acc[t] = 0.f;
            do_row(gr, 0, nch, acc, sg);
            finish(gr, acc, sg);
          }
        }
      }
    } else {
      for (int gr = blockIdx.x * nw + wid; gr < a.rows_total; gr += gridDim.x * nw) {
        const Seg& s = seg_of(gr);
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; t++) acc[t] = 0.f;
        do_row(gr, 0, nch, acc, s);
        finish(gr, acc, s);
      }
    }
  } else {
    // タイルに分ける: 行の組（warp 数）ごとに、x のタイルを順に写して足す（レーンの受け持ちの順は変わらない）
    const int ngr = (a.rows_total + nw - 1) / nw;
    for (int grp = blockIdx.x; grp < ngr; grp += gridDim.x) {
      const int gr = grp * nw + wid;
      const bool valid = gr < a.rows_total;
      const Seg& s = seg_of(valid ? gr : a.rows_total - 1);
      float acc[T];
#pragma unroll
      for (int t = 0; t < T; t++) acc[t] = 0.f;
      for (int tl = 0; tl < ntile; tl++) {
        const int c0 = tl * tch, c1 = min(nch, c0 + tch);
        __syncthreads();
        stage(c0 * CH, (c1 - c0) * CH);
        __syncthreads();
        if (valid) do_row(gr, c0, c1, acc, s);
      }
      if (valid) finish(gr, acc, s);
    }
  }
}

// ---- 起動（ホスト）
inline int n_sm() {
  static int n = 0;
  if (!n) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0);
  return n;
}
// M7: 共有メモリの opt-in。48 KiB を超えるかは静的な分（__shared__）と動的な分の和で判定し、デバイスの上限
// （cudaDevAttrMaxSharedMemoryPerBlockOptin）を超える構成は起動の前に止める
inline int smem_optin_max() {
  static int v = -1;
  if (v < 0) {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess || v <= 0) {
      fprintf(stderr, "senkou: cannot query the shared memory limit\n"); exit(1);
    }
  }
  return v;
}
inline int smem_static(const void* f) {
  static std::map<const void*, int> cache;
  auto it = cache.find(f);
  if (it != cache.end()) return it->second;
  cudaFuncAttributes at{};
  if (cudaFuncGetAttributes(&at, f) != cudaSuccess) { fprintf(stderr, "senkou: cudaFuncGetAttributes failed\n"); exit(1); }
  return cache[f] = (int)at.sharedSizeBytes;
}
// 動的に dyn B を使えるように（必要なら opt-in）。収まらなければ false（何も変えない）
inline bool smem_try_prepare(const void* f, int dyn) {
  const long long st = smem_static(f);
  if (dyn < 0 || st + dyn > smem_optin_max()) return false;
  // 上限は関数ごとに今までの最大を保つ（小さい値で上書きすると、先に決めた大きい構成が起動できなくなる）
  static std::map<const void*, int> smax;
  if (st + dyn > 48 * 1024 && dyn > smax[f]) {
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn) != cudaSuccess) return false;
    smax[f] = dyn;
  }
  return true;
}
inline void smem_prepare(const void* f, int dyn, const char* name) {
  if (!smem_try_prepare(f, dyn)) {
    fprintf(stderr, "senkou: %s needs %d B static + %d B dynamic shared memory, over the device limit %d B\n", name, smem_static(f), dyn, smem_optin_max());
    exit(1);
  }
}
// 1 SM に同時に置けるブロック数（初回に共有メモリの上限も上げる）
inline int occ_blocks(const void* f, int nthr, int smem) {
  static std::map<std::tuple<const void*, int, int>, int> cache;
  const auto key = std::make_tuple(f, nthr, smem);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  smem_prepare(f, smem, "kernel");
  int n = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, nthr, smem) != cudaSuccess) n = 0;
  if (n < 1) { fprintf(stderr, "senkou: kernel cannot launch (threads %d, smem %d)\n", nthr, smem); exit(1); }
  cache[key] = n;
  return n;
}
constexpr int SMEM_OPTIN = 101376;  // sm_121 の 1 ブロックの共有メモリの上限
template <int F1, int F2, int T, bool HCX>
inline void gemv_go(GemvArgs a, cudaStream_t st) {
  constexpr int CH = Dec<F1>::CH;
  const void* kern = (const void*)k_gemv2<F1, F2, T, HCX>;
  const int lim = SMEM_OPTIN - TabBytes<F1, F2>::v - 1024;
  a.KT = a.K;
  if ((size_t)T * a.K * 4 > (size_t)lim) a.KT = std::max(32 * CH, (lim / (T * 4)) / (32 * CH) * (32 * CH));
  const int smem = T * a.KT * 4, nthr = smem > 48 * 1024 ? 512 : 256, nw = nthr / 32;
  int bps = occ_blocks(kern, nthr, smem);
  // 0067: BF16 の Dec はレーンが 64 B おきに 16 B ずつ 4 回読み、32 B のセクタの残り半分を L1 から取る。1 SM に 16 warp
  // （2 ブロック、または 512 スレッド）を置くと L1 から溢れて取り直し、T = 2 の gdn_proj 形で 200 → 133 GB/s、T = 1 でも
  // 共有メモリを多く取る配分（carveout）だと 134 GB/s に落ちた（0067 の計測）。BF16 の行が
  // バイトの半分以上の起動は 1 SM に 1 ブロック（8 warp）、carveout 0（L1 を最大に）にする。各行の計算は同じなので値は変わらない
  bool l1 = false;
  if constexpr (F1 == FMT_BF16 || F2 == FMT_BF16) {
    static const bool off = getenv("SENKOU_GEMV_BF16_OLD") != nullptr;  // 比べる用: 前の起動
    int q, x, d;
    fmt_row_sizes(F1, a.K, q, x, d); const double b1 = (double)a.split * (q + x + 2.0 * d);
    fmt_row_sizes(F2, a.K, q, x, d); const double b2 = (double)(a.rows_total - a.split) * (q + x + 2.0 * d);
    const double bbf = (F1 == FMT_BF16 ? b1 : 0.0) + (F2 == FMT_BF16 ? b2 : 0.0);
    l1 = !off && nthr == 256 && 2.0 * bbf >= b1 + b2;
  }
  if (l1) bps = 1;
  const int units = (a.rows_total + nw - 1) / nw;
  const int grid = std::max(1, std::min(units, bps * n_sm()));
  if (l1) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(nthr); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[0].val.sharedMemCarveout = 0;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k_gemv2<F1, F2, T, HCX>, a);
    return;
  }
  k_gemv2<F1, F2, T, HCX><<<grid, nthr, smem, st>>>(a);
}
// 使う形式の組だけを実体化する（未対応の組は止める）
template <int T>
inline void gemv_dispatch(int f1, int f2, bool hcx, const GemvArgs& a, cudaStream_t st) {
#define SENKOU_GP(A, B) if (!hcx && f1 == A && f2 == B) { gemv_go<A, B, T, false>(a, st); return; }
#define SENKOU_GH(A, B) if (hcx && f1 == A && f2 == B) { gemv_go<A, B, T, true>(a, st); return; }
  SENKOU_GP(FMT_Q6_K, FMT_Q6_K) SENKOU_GP(FMT_Q8_0, FMT_Q8_0) SENKOU_GP(FMT_Q4F, FMT_Q4F) SENKOU_GP(FMT_F32, FMT_F32)
  SENKOU_GP(FMT_Q6_K, FMT_F32) SENKOU_GP(FMT_Q8_0, FMT_F32) SENKOU_GP(FMT_Q4F, FMT_F32)
  SENKOU_GP(FMT_Q6_K, FMT_BF16) SENKOU_GP(FMT_Q8_0, FMT_BF16) SENKOU_GP(FMT_Q4F, FMT_BF16)
  SENKOU_GP(FMT_F32, FMT_Q6_K) SENKOU_GP(FMT_F32, FMT_Q8_0) SENKOU_GP(FMT_F32, FMT_Q4F) SENKOU_GP(FMT_BF16, FMT_Q4F) SENKOU_GP(FMT_Q8_0, FMT_Q6_K) SENKOU_GP(FMT_Q8_0, FMT_Q4F)
#ifdef SENKOU_ARCH_35B  // 0059: Qwen4-35B-A3B（Q5_K の qkv/gate + Q8_0 の beta/alpha、PLE の BF16、内蔵 MTP の Q5_K と indexer の BF16）
  SENKOU_GP(FMT_Q5_K, FMT_Q8_0) SENKOU_GP(FMT_Q4F, FMT_Q8_0) SENKOU_GP(FMT_Q5_K, FMT_Q5_K) SENKOU_GP(FMT_Q5_K, FMT_BF16) SENKOU_GP(FMT_F32, FMT_Q5_K)
  SENKOU_GP(FMT_Q5_K, FMT_F32) SENKOU_GP(FMT_Q4_K, FMT_Q4_K) if constexpr (T != 1 && T != 4 && T != 8) { SENKOU_GP(FMT_BF16, FMT_BF16) }
  SENKOU_GP(FMT_BF16, FMT_Q8_0)  // 0060: --dense-q8 の router_sh（BF16 のルーターが先、共有エキスパートの Q8_0 が後）
  // 0069: Unsloth の全グレード（UD-Q5_K_M の Q6_K の qkv_gate + Q8_0 の beta/alpha、UD-Q8_K_XL / BF16 の F32 のルーター + BF16 の共有エキスパート）
  SENKOU_GP(FMT_Q6_K, FMT_Q8_0) SENKOU_GP(FMT_Q4_K, FMT_Q8_0) SENKOU_GP(FMT_Q4_K, FMT_BF16) SENKOU_GP(FMT_F32, FMT_BF16)
#endif
  if constexpr (T == 1 || T == 4 || T == 8) {  // テストだけで使う単独の形式
    SENKOU_GP(FMT_BF16, FMT_BF16) SENKOU_GP(FMT_Q5_0, FMT_Q5_0) SENKOU_GP(FMT_Q2_0, FMT_Q2_0) SENKOU_GP(FMT_IQ4_NL, FMT_IQ4_NL)
    SENKOU_GP(FMT_IQ4_XS, FMT_IQ4_XS) SENKOU_GP(FMT_IQ3_XXS, FMT_IQ3_XXS) SENKOU_GP(FMT_IQ2_S, FMT_IQ2_S)
    SENKOU_GP(FMT_Q3F, FMT_Q3F)  // 0061
#ifdef SENKOU_ARCH_35B
    SENKOU_GP(FMT_FP8_B128, FMT_FP8_B128)  // 0069（試験だけ。エンジンの FP8 は routed experts だけ）
#endif
  }
#undef SENKOU_GP
#undef SENKOU_GH
  fprintf(stderr, "senkou: gemv: unsupported format pair %s/%s (hcx %d, T %d)\n", fmt_name(f1), fmt_name(f2), (int)hcx, T);
  exit(1);
}
// M7: エンジンが T = 1..8 のすべてで使える形式の組（gemv_dispatch の T に依らない組と同じ）。読み込みのときに照合する
inline bool gemv_pair_supported(int f1, int f2) {
  static const int P[][2] = {{FMT_Q6_K, FMT_Q6_K}, {FMT_Q8_0, FMT_Q8_0}, {FMT_Q4F, FMT_Q4F}, {FMT_F32, FMT_F32}, {FMT_Q6_K, FMT_F32},
                             {FMT_Q8_0, FMT_F32}, {FMT_Q4F, FMT_F32}, {FMT_Q6_K, FMT_BF16}, {FMT_Q8_0, FMT_BF16}, {FMT_Q4F, FMT_BF16},
                             {FMT_F32, FMT_Q6_K}, {FMT_F32, FMT_Q8_0}, {FMT_F32, FMT_Q4F}, {FMT_BF16, FMT_Q4F}, {FMT_Q8_0, FMT_Q6_K}, {FMT_Q8_0, FMT_Q4F}
#ifdef SENKOU_ARCH_35B
                             , {FMT_Q5_K, FMT_Q8_0}, {FMT_Q4F, FMT_Q8_0}, {FMT_Q5_K, FMT_Q5_K}, {FMT_Q5_K, FMT_BF16}, {FMT_F32, FMT_Q5_K},
                             {FMT_Q5_K, FMT_F32}, {FMT_Q4_K, FMT_Q4_K}, {FMT_BF16, FMT_BF16}, {FMT_BF16, FMT_Q8_0},
                             {FMT_Q6_K, FMT_Q8_0}, {FMT_Q4_K, FMT_Q8_0}, {FMT_Q4_K, FMT_BF16}, {FMT_F32, FMT_BF16}  // 0069
#endif
  };
  for (auto& p : P) if (p[0] == f1 && p[1] == f2) return true;
  return false;
}
// hc_pre（hc_pre_dispatch）と hc_mix（launch_hc_mix）が扱う形式
inline bool hc_pre_pair_supported(int f1, int f2) {
  return (f1 == FMT_Q8_0 && (f2 == FMT_F32 || f2 == FMT_Q8_0)) || (f1 == FMT_Q4F && (f2 == FMT_F32 || f2 == FMT_Q8_0 || f2 == FMT_Q4F))
#ifdef SENKOU_ARCH_35B
         || (f1 == FMT_Q5_K && (f2 == FMT_F32 || f2 == FMT_Q5_K))  // 0059: 内蔵 MTP（blk.40）の hc と head は Q5_K
         || (f1 == FMT_BF16 && (f2 == FMT_F32 || f2 == FMT_BF16))   // 0060: HF の BF16（inject は F32 に。出力層の hc は BF16 だけ）
         || ((f1 == FMT_Q6_K || f1 == FMT_Q4_K) && (f2 == FMT_F32 || f2 == f1))  // 0069: UD-Q5_K_* の内蔵 MTP の hc / head は Q6_K
#endif
      ;
}
inline bool hc_up_supported(int f) {
  return f == FMT_Q8_0 || f == FMT_Q4F || f == FMT_Q6_K || f == FMT_Q5_K
#ifdef SENKOU_ARCH_35B
         || f == FMT_BF16 || f == FMT_Q4_K  // 0060、0069
#endif
      ;
}
// 記述子の列（GPU）。形式 f1 の行列を先に、f2 を後に並べる
struct SegList {
  Seg* d = nullptr;
  int n = 0, rows = 0, split = 0, f1 = -1, f2 = -1;
};
inline SegList make_seglist(std::vector<Seg> v, bool slow_first = false) {
  SegList L;
  if (v.empty()) return L;
  // M6: slow_first（既定オフ。実測では gdn_proj T=4 117 → 128 µs、attn_proj 109 → 118 µs と遅くなった）なら、Q4F と F32 / BF16 が混ざるとき（gdn の alpha / beta、indexer）は F32 / BF16 の行を先に（1 行が遅いので最後に回すと
  // 末尾で待つ。各行の値は変わらない）。厳密モードの組（Q6_K / Q8_0 と F32 / BF16）は前のまま。hc の down + inject は使わない（split = LR が前提）
  if (slow_first) {
    bool q4 = false, slow = false, other = false;
    for (auto& s : v) { if (s.w.fmt == FMT_Q4F) q4 = true; else if (s.w.fmt == FMT_F32 || s.w.fmt == FMT_BF16) slow = true; else other = true; }
    if (q4 && slow && !other) std::stable_partition(v.begin(), v.end(), [](const Seg& s) { return s.w.fmt != FMT_Q4F; });
  }
  L.f1 = v[0].w.fmt;
  std::stable_partition(v.begin(), v.end(), [&](const Seg& s) { return s.w.fmt == L.f1; });
  int rb = 0;
  for (auto& s : v) {
    if (s.w.fmt != L.f1) {
      if (L.f2 < 0) { L.f2 = s.w.fmt; L.split = rb; }
      else if (s.w.fmt != L.f2) { fprintf(stderr, "senkou: segs with 3 formats (%s %s %s)\n", fmt_name(L.f1), fmt_name(L.f2), fmt_name(s.w.fmt)); exit(1); }
    }
    s.row_begin = rb; rb += s.w.rows;
  }
  if (L.f2 < 0) { L.f2 = L.f1; L.split = rb; }
  L.rows = rb; L.n = (int)v.size();
  if (cudaMalloc((void**)&L.d, v.size() * sizeof(Seg)) != cudaSuccess) { fprintf(stderr, "senkou: cudaMalloc segs\n"); exit(1); }
  cudaMemcpy(L.d, v.data(), v.size() * sizeof(Seg), cudaMemcpyHostToDevice);
  return L;
}
// x [T][ldx]（xrow が非 null なら x + (*xrow)·ldx から）で、L の行列すべて
#ifndef SENKOU_LITE  // M6: プロトタイプでは重い起動関数を外してビルドを速くする
inline void launch_gemv(int T, const SegList& L, const float* x, int ldx, int K, const int* pos, cudaStream_t st, const int* xrow = nullptr) {
  GemvArgs a{};
  a.segs = L.d; a.nseg = L.n; a.rows_total = L.rows; a.split = L.split; a.x = x; a.ldx = ldx; a.xrow = xrow; a.K = K; a.pos = pos;
  switch (T) {
    case 1: gemv_dispatch<1>(L.f1, L.f2, false, a, st); break; case 2: gemv_dispatch<2>(L.f1, L.f2, false, a, st); break;
    case 3: gemv_dispatch<3>(L.f1, L.f2, false, a, st); break; case 4: gemv_dispatch<4>(L.f1, L.f2, false, a, st); break;
    case 5: gemv_dispatch<5>(L.f1, L.f2, false, a, st); break; case 6: gemv_dispatch<6>(L.f1, L.f2, false, a, st); break;
    case 7: gemv_dispatch<7>(L.f1, L.f2, false, a, st); break; case 8: gemv_dispatch<8>(L.f1, L.f2, false, a, st); break;
    default: fprintf(stderr, "senkou: bad T %d\n", T); exit(1);
  }
}
#endif  // SENKOU_LITE

// IMROPE（ggml_mrope_cache_init + rotate_pairs、テキストは 4 つの位置が同じ）。rot 次元の前半と後半を組にする（NEOX 型）。
// theta は ggml と同じく位置から theta_scale を掛け続けて作る
__device__ __forceinline__ void rope_cs(int pos4[4], int i, const int sec[4], float theta_scale, float& c, float& s) {
  float th_t = (float)pos4[0], th_h = (float)pos4[1], th_w = (float)pos4[2], th_e = (float)pos4[3];
  for (int k = 0; k < i; k++) { th_t *= theta_scale; th_h *= theta_scale; th_w *= theta_scale; th_e *= theta_scale; }
  const int sect_dims = sec[0] + sec[1] + sec[2] + sec[3];
  const int sector = i % sect_dims;
  float theta;
  if (sector % 3 == 1 && sector < 3 * sec[1]) theta = th_h;
  else if (sector % 3 == 2 && sector < 3 * sec[2]) theta = th_w;
  else if (sector % 3 == 0 && sector < 3 * sec[0]) theta = th_t;
  else theta = th_e;
  c = cosf(theta); s = sinf(theta);
}
struct RopeP { int sec[4]; float theta_scale; };

// x[0..n) を RMSNorm（ggml_rms_norm + ggml_mul）。blockDim.x == n の 1 要素 1 スレッド
__device__ __forceinline__ float rms_1(float x, const float* w, int n, float* red) {
  const float ss = block_sum(x * x, red);
  const float scale = 1.0f / sqrtf(ss / (float)n + EPS);
  return (x * scale) * w[threadIdx.x];
}

// ---------------------------------------------------------------- 埋め込み
// token_embd の行を取り出して、HC の 4 本に写す（qwen4exp.cpp: res_hc = repeat(inpL)）。hc_out が null なら x だけ
__global__ void k_embed(QW emb, const int* __restrict__ tok, float* __restrict__ x, float* __restrict__ hc_out) {
  const int t = blockIdx.x;
  float* xr = x + (size_t)t * E;
  dequant_row_dev(emb, (size_t)tok[t], xr, threadIdx.x, blockDim.x);
  if (!hc_out) return;
  __syncthreads();
  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    const float v = xr[i];
#pragma unroll
    for (int c = 0; c < HC; c++) hc_out[((size_t)t * HC + c) * E + i] = v;
  }
}

// ---------------------------------------------------------------- HC（build_hc_mix / build_hc_combine）
// hc_pre（M4: Split-K = 4）: xn = rms_norm(x_c)·w_norm（ストリーム c ごと）、lo = silu(W_down·xn / hc)、inject = W_inject·xn。
// K = HCD = 4 × E をストリーム c ごとに分け、ブロック (x, c) がストリーム c の E 要素だけを正規化して共有メモリに置き、8 行（1 行 1 warp）の
// 部分和を part[c][t][r]（[HC][TMAX][rows]、L2 に残る 40 KB 以下）へ書く。4 本の和と silu / inject の確定は次の k_hc_mix の先頭で。
// segs = {down（OP_SILU_SCALE、alpha = 1/hc）, inject（OP_STORE、無いこともある）}。rs_out[t][c] に正規化の倍率を残す。
// 足す順は前（1 行を 32 レーンで K 全体）と違う（ストリームごとの部分和を ((p0 + p1) + p2) + p3）。値は丸めの差だけ変わる
constexpr int HC_PART_LD = 512;  // part の行の長さ（rows ≤ 512）
struct HcPreArgs {
  const Seg* segs; int nseg, rows_total, split;
  const float* res; const float* wn; float* rs_out;
  float* part;  // [HC][TMAX][HC_PART_LD]
};
// 1 warp = 2 行（半 warp 16 レーンで 1 行）、レーンはストリーム c の 80 チャンク（CH = 32）のうち連続した 5 個。
// 重み（5 チャンク）を先に読んでから正規化と x の写しをする（DRAM の待ちと前処理を重ねる）。1 ブロック 16 行、21 × 4 = 84 ブロック
constexpr int HC_PRE_RPB = 16;   // 1 ブロックの行数（8 warp × 2 行）
template <int F1, int F2, int T>
__global__ void __launch_bounds__(256) k_hc_pre(const HcPreArgs a) {
  extern __shared__ float4 xs[];  // [T][E/4]
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F1, F2>::v];
  __shared__ float rs[TMAX];
  constexpr int CH = Dec<F1>::CH, NCH = E / CH, LD4 = E / 4;
  static_assert(Dec<F2>::CH == CH, "F1 と F2 のチャンクの長さが違う");
  const Tabs tb = tabs_setup<F1, F2>(tbuf);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int c = blockIdx.y;
  const float* res = a.res + (size_t)c * E;
  // この warp の 2 行（半 warp ごとに 1 行）
  const int gr = blockIdx.x * HC_PRE_RPB + wid * 2 + (lane >> 4), hl = lane & 15;
  const bool ok = gr < a.rows_total;
  const int grc = ok ? gr : a.rows_total - 1;
  int si = 0;
  while (si + 1 < a.nseg && grc >= a.segs[si + 1].row_begin) si++;
  const Seg& sg = a.segs[si];
  const size_t r = (size_t)(grc - sg.row_begin);
  // 前処理（重みの読み出しを出したあと）: 生の res を共有メモリへ（wn もレジスタへ先読み）→ 正規化の倍率（前の k_gemv2 の HCX と
  // 同じ順: レーン 4 要素ずつ 128 おき → warp の和）→ その場で (x·rs)·wn。値は前の XHc と同じ（足す順だけが Split-K で変わる）
  constexpr int NQ = (LD4 + 255) / 256;  // スレッドの受け持つ float4 の列（blockDim = 256）
  auto prologue = [&]() {
    float4 wv[NQ];
#pragma unroll
    for (int b = 0; b < NQ; b++) { const int q = threadIdx.x + 256 * b; if (q < LD4) wv[b] = ldg4f(a.wn + (size_t)c * E + q * 4); }
    stage_x<CH, T>(xs, LD4, XPlain{res, HCD}, 0, E);
    __syncthreads();
    for (int t = wid; t < T; t += nw) {
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < E / 128; k++) {
        const int q = lane + 32 * k;
        const float4 v = xs[t * LD4 + xs_pos<CH>(q / (CH / 4), q % (CH / 4))];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
      ss = warp_sum(ss);
      if (lane == 0) rs[t] = 1.0f / sqrtf(ss / (float)E + EPS);
    }
    __syncthreads();
    if (blockIdx.x == 0 && a.rs_out && threadIdx.x < T) a.rs_out[threadIdx.x * HC + c] = rs[threadIdx.x];
#pragma unroll
    for (int b = 0; b < NQ; b++) {
      const int q = threadIdx.x + 256 * b;
      if (q < LD4) {
        const float4 w = wv[b];
#pragma unroll
        for (int t = 0; t < T; t++) {
          float4& x = xs[t * LD4 + xs_pos<CH>(q / (CH / 4), q % (CH / 4))];
          const float s = rs[t];
          x = make_float4((x.x * s) * w.x, (x.y * s) * w.y, (x.z * s) * w.z, (x.w * s) * w.w);
        }
      }
    }
  };
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
  // 2 行は split の同じ側（split = LR は偶数）なので、warp の中で形式は一様。先に読むのは F1（down）だけ。
  // F2（inject の 4 行）は写しのあとで読む（両方を先に読むとレジスタが倍になる）。__syncthreads は分岐の外で
  constexpr int NPL = NCH / 16;
  const bool f1 = grc < a.split;
  Dec<F1> d[NPL];
  if (f1) {
#pragma unroll
    for (int i = 0; i < NPL; i++) d[i].load(sg.w, r, c * NCH + hl * NPL + i);
  }
  prologue();
  __syncthreads();
  if (f1) {
#pragma unroll
    for (int i = 0; i < NPL; i++) chunk_fma<F1, T>(d[i], tb, xs, LD4, hl * NPL + i, acc);
  } else {
#pragma unroll
    for (int i = 0; i < NPL; i++) {
      Dec<F2> e;
      e.load(sg.w, r, c * NCH + hl * NPL + i);
      chunk_fma<F2, T>(e, tb, xs, LD4, hl * NPL + i, acc);
    }
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
    float v = acc[t];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    acc[t] = v;
  }
  if (ok && hl == 0) {
#pragma unroll
    for (int t = 0; t < T; t++) a.part[((size_t)c * TMAX + t) * HC_PART_LD + gr] = acc[t];
  }
}
template <int F1, int F2, int T>
inline void hc_pre_go(const HcPreArgs& a, cudaStream_t st) {
  const int smem = T * E * 4;
  occ_blocks((const void*)k_hc_pre<F1, F2, T>, 256, smem);
  k_hc_pre<F1, F2, T><<<dim3((a.rows_total + HC_PRE_RPB - 1) / HC_PRE_RPB, HC), 256, smem, st>>>(a);
}
// ---- M6: Q4F の down + F32 の inject 専用の hc_pre（T ≤ 4）。前の k_hc_pre は 1 行を半 warp で読み、レーンごとに x を共有メモリから読み直していた。
// 共有メモリの読みが重みの約 28 倍（T = 4 で 1 回 52 MB）になり、重みの読み（9.5 µs の床）より内積が長かった（M6 の計測）。
// ここでは 1 ブロック = 16 行（8 行 × 2 組）× ストリーム c、スレッド = チャンクの列（80 列 × 2 組 = 160 スレッド）。スレッドは自分の列の
// x を 1 回だけ読み、8 行に使う（共有メモリの読みが 1/8）。1 命令で 1 行の連続 32 チャンク（512 B）を読む。inject（F32 4 行）は
// 最後のブロック（行 ≥ split）が受け持つ（スレッド = 行 tid / 40 の float4 列 tid % 40 + 40i）。正規化（xn）は前と同じ式・順。
// 値は内積の足す順だけ変わる（チャンクの中は前と同じ順、チャンクの間は半 warp の butterfly → 5 個を順に）。厳密モード（down が Q8_0）は前のまま
#ifndef SENKOU_HCQ_NG
#define SENKOU_HCQ_NG 4
#endif
constexpr int HCQ_RPT = 8;  // スレッドの行数
template <int T, int NG>    // NG: 行の組の数。ブロック = 80·NG スレッド、8·NG 行
__global__ void __launch_bounds__((E / 32) * NG) k_hc_pre_q4(const HcPreArgs a) {
  constexpr int HCQ_NT = (E / 32) * NG, HCQ_RPB = HCQ_RPT * NG;
  extern __shared__ float4 xs[];  // [T][E/4]
  __shared__ float rs[TMAX];
  __shared__ float red[HCQ_NT / 16][HCQ_RPT][T];
  constexpr int CH = 32, NCH = E / CH, LD4 = E / 4, IPR = HCQ_NT / HC, NIF = LD4 / IPR, NQ = (LD4 + HCQ_NT - 1) / HCQ_NT;
  static_assert(NCH * NG == HCQ_NT && T <= 4 && LD4 % IPR == 0 && IPR % 8 == 0, "形");
  const Tabs tb = tabs_global();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int c = blockIdx.y;
  const float* res = a.res + (size_t)c * E;
  const bool injb = blockIdx.x * HCQ_RPB >= a.split;  // ブロックで一様
  const int col = tid % NCH, rh = tid / NCH;
  const int r0 = blockIdx.x * HCQ_RPB + rh * HCQ_RPT;
  // 重みの読み出しを先に出す（down の行は split より前、segs[0]。inject は segs[1]）
  Dec<FMT_Q4F> d[HCQ_RPT];
  float4 wv[NIF];
  const int ij = tid / IPR, ik = tid % IPR;  // inject: 1 行 IPR スレッド
  if (injb) {
    if (a.split + ij < a.rows_total) {
      const Seg& sg = a.segs[a.nseg - 1];
      const float* wr = (const float*)(sg.w.q + (size_t)(a.split + ij - sg.row_begin) * sg.w.q_rs) + (size_t)c * E;
#pragma unroll
      for (int i = 0; i < NIF; i++) wv[i] = ldg4f(wr + 4 * (ik + IPR * i));
    }
  } else {
    const Seg& sg = a.segs[0];
#pragma unroll
    for (int k = 0; k < HCQ_RPT; k++) d[k].load(sg.w, (size_t)(r0 + k), c * NCH + col);
  }
  // 正規化（k_hc_pre と同じ式・順）
  {
    float4 wn4[NQ];
#pragma unroll
    for (int b = 0; b < NQ; b++) { const int q = tid + HCQ_NT * b; if (q < LD4) wn4[b] = ldg4f(a.wn + (size_t)c * E + q * 4); }
    stage_x<CH, T>(xs, LD4, XPlain{res, HCD}, 0, E);
    __syncthreads();
    if (wid < T) {
      const int t = wid;
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < E / 128; k++) {
        const int q = lane + 32 * k;
        const float4 v = xs[t * LD4 + xs_pos<CH>(q / (CH / 4), q % (CH / 4))];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
      ss = warp_sum(ss);
      if (lane == 0) rs[t] = 1.0f / sqrtf(ss / (float)E + EPS);
    }
    __syncthreads();
    if (blockIdx.x == 0 && a.rs_out && tid < T) a.rs_out[tid * HC + c] = rs[tid];
#pragma unroll
    for (int b = 0; b < NQ; b++) {
      const int q = tid + HCQ_NT * b;
      if (q < LD4) {
        const float4 w = wn4[b];
#pragma unroll
        for (int t = 0; t < T; t++) {
          float4& x = xs[t * LD4 + xs_pos<CH>(q / (CH / 4), q % (CH / 4))];
          const float s = rs[t];
          x = make_float4((x.x * s) * w.x, (x.y * s) * w.y, (x.z * s) * w.z, (x.w * s) * w.w);
        }
      }
    }
  }
  __syncthreads();
  if (injb) {
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
#pragma unroll
    for (int i = 0; i < NIF; i++) {
      const int k4 = ik + IPR * i;
      const float4 w = wv[i];
#pragma unroll
      for (int t = 0; t < T; t++) {
        const float4 x = xs[t * LD4 + xs_pos<CH>(k4 >> 3, k4 & 7)];
        float s = acc[t];
        s = fmaf(w.x, x.x, s); s = fmaf(w.y, x.y, s); s = fmaf(w.z, x.z, s); s = fmaf(w.w, x.w, s);
        acc[t] = s;
      }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 4);
      acc[t] = v;
    }
    float* r8 = &red[0][0][0];  // [HCQ_NT / 8 組（8 スレッド）][T]
    if ((tid & 7) == 0) {
#pragma unroll
      for (int t = 0; t < T; t++) r8[(tid >> 3) * T + t] = acc[t];
    }
    __syncthreads();
    if (tid < HC * T) {
      const int j = tid / T, t = tid - j * T;
      if (a.split + j < a.rows_total) {
        constexpr int G8 = IPR / 8;
        float v = r8[(j * G8) * T + t];
#pragma unroll
        for (int g = 1; g < G8; g++) v += r8[(j * G8 + g) * T + t];
        a.part[((size_t)c * TMAX + t) * HC_PART_LD + a.split + j] = v;
      }
    }
    return;
  }
  float acc[HCQ_RPT][T];
#pragma unroll
  for (int k = 0; k < HCQ_RPT; k++)
#pragma unroll
    for (int t = 0; t < T; t++) acc[k][t] = 0.f;
#pragma unroll
  for (int g = 0; g < CH / 8; g++) {
    const int s0 = xs_pos<CH>(col, 2 * g), s1 = xs_pos<CH>(col, 2 * g + 1);
    float4 xa[T], xb[T];
#pragma unroll
    for (int t = 0; t < T; t++) { xa[t] = xs[t * LD4 + s0]; xb[t] = xs[t * LD4 + s1]; }
#pragma unroll
    for (int k = 0; k < HCQ_RPT; k++) {
      float o[8];
      d[k].get8(g, o, tb);
#pragma unroll
      for (int t = 0; t < T; t++) {
        float s = acc[k][t];
        s = fmaf(o[0], xa[t].x, s); s = fmaf(o[1], xa[t].y, s); s = fmaf(o[2], xa[t].z, s); s = fmaf(o[3], xa[t].w, s);
        s = fmaf(o[4], xb[t].x, s); s = fmaf(o[5], xb[t].y, s); s = fmaf(o[6], xb[t].z, s); s = fmaf(o[7], xb[t].w, s);
        acc[k][t] = s;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < HCQ_RPT; k++)
#pragma unroll
    for (int t = 0; t < T; t++) {
      float v = acc[k][t];
      v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 8);
      acc[k][t] = v;
    }
  if ((tid & 15) == 0) {
#pragma unroll
    for (int k = 0; k < HCQ_RPT; k++)
#pragma unroll
      for (int t = 0; t < T; t++) red[tid >> 4][k][t] = acc[k][t];
  }
  __syncthreads();
  if (tid < HCQ_RPB * T) {
    constexpr int NH16 = (E / 32) / 16;  // 行の組の 16 スレッドの束の数（125B: 5、35B: 4）
    const int rr = tid / T, t = tid - rr * T, h0 = (rr / HCQ_RPT) * NH16, k = rr % HCQ_RPT;
    float v = red[h0][k][t];
#pragma unroll
    for (int g = 1; g < NH16; g++) v += red[h0 + g][k][t];
    a.part[((size_t)c * TMAX + t) * HC_PART_LD + blockIdx.x * HCQ_RPB + rr] = v;
  }
}
// M6 の hc 専用カーネルを使うか（SENKOU_HC_OLD=1 で前の k_hc_pre / k_hc_mix に戻す。比較用）
// senkou_test は hc_q4_flag() = 0 で前のカーネルに戻して比べる（M5 の --hc-fused のビット一致）
inline int& hc_q4_flag() { static int v = getenv("SENKOU_HC_OLD") ? 0 : 1; return v; }
inline bool hc_q4_new() { return hc_q4_flag() == 1; }
template <int T>
inline void hc_pre_q4_launch(const HcPreArgs& a, cudaStream_t st) {
  constexpr int NG = SENKOU_HCQ_NG, NT = (E / 32) * NG, RPB = HCQ_RPT * NG;
  const int smem = T * E * 4;
  occ_blocks((const void*)k_hc_pre_q4<T, NG>, NT, smem);
  k_hc_pre_q4<T, NG><<<dim3((a.rows_total + RPB - 1) / RPB, HC), NT, smem, st>>>(a);
}
// down が 1 本（segs[0]）で split が 8·NG の倍数、inject（F32）は segs[1] の 4 行以下。T > 4 は 4 トークンずつ 2 回（どの T でも行ごとの値が
// T = 1 と同じになるように。senkou_test の「T rows == T=1」）
template <int T>
inline bool hc_pre_q4_go(const HcPreArgs& a, cudaStream_t st) {
  if (!hc_q4_new() || a.rows_total - a.split > HC || a.nseg > 2 || a.split % (HCQ_RPT * SENKOU_HCQ_NG) != 0) return false;
  if constexpr (T > 4) {
    hc_pre_q4_launch<4>(a, st);
    HcPreArgs b = a;
    b.res += 4 * HCD; if (b.rs_out) b.rs_out += 4 * HC; b.part += 4 * HC_PART_LD;
    hc_pre_q4_launch<T - 4>(b, st);
  } else hc_pre_q4_launch<T>(a, st);
  return true;
}
// ---- 0067: S = 1 の hc（35B の形、T ≤ 4、down / up が BF16 か Q8_0、inject は F32）。前の k_hc_pre / k_hc_mix は 1 レーンが
// 64〜256 B の連続を 16 B ずつ読み、半分しか使わない 32 B のセクタの残りを L1 に頼っていた（BF16 / Q8_0 とも 120〜135 GB/s。
// ブロックも 68 / 64 個で 48 SM に偏る）。ここでは 1 warp の 1 命令が行の連続 512 B を読み（レーン l は 16 l + 512 j）、
// x は共有メモリの入れ替えた並び（hcs_sw: 8 個の float4 の組の中を回す。BF16 / Q8_0 / F32 の読み方のどれでもバンクが重ならない）から。
// 足す順が前と違う（値は丸めだけ変わる）ので --exact では使わない（hc_s_flag。既定は切。senkou.cu が --exact でないときに立てる。SENKOU_HCS=0/1 で上書き）
inline int& hc_s_flag() { static int v = getenv("SENKOU_HCS") ? atoi(getenv("SENKOU_HCS")) : 0; return v; }
inline bool hc_s_env_set() { return getenv("SENKOU_HCS") != nullptr; }
__device__ __forceinline__ int hcs_sw(int q) { return q ^ ((q >> 3) & 7); }
#ifndef SENKOU_HCS_NW
#define SENKOU_HCS_NW 8
#endif
constexpr int HCS_NW = SENKOU_HCS_NW;  // hc_pre のブロックの warp 数（1 warp = 1 行 × ストリーム c）
template <int F>
__device__ __forceinline__ void hcs_dot16(const uint4& w, float dq, const float4* __restrict__ xs, int q0, float& acc) {
  // q0: この 16 B の先頭要素の float4 の番号（入れ替える前）。BF16 は 8 要素（float4 2 個）、Q8_0 は 16 要素（4 個）
  if constexpr (F == FMT_BF16) {
    const float4 a = xs[hcs_sw(q0)], b = xs[hcs_sw(q0 + 1)];
    float s = acc;
    s = fmaf(__uint_as_float(w.x << 16), a.x, s); s = fmaf(__uint_as_float(w.x & 0xffff0000u), a.y, s);
    s = fmaf(__uint_as_float(w.y << 16), a.z, s); s = fmaf(__uint_as_float(w.y & 0xffff0000u), a.w, s);
    s = fmaf(__uint_as_float(w.z << 16), b.x, s); s = fmaf(__uint_as_float(w.z & 0xffff0000u), b.y, s);
    s = fmaf(__uint_as_float(w.w << 16), b.z, s); s = fmaf(__uint_as_float(w.w & 0xffff0000u), b.w, s);
    acc = s;
  } else {
    float s = acc;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 x = xs[hcs_sw(q0 + i)];
      const uint32_t u = u4w(w, i) ^ 0x80808080u;  // int8 → b + 128（Dec<FMT_Q8_0> と同じ値）
      s = fmaf(ubf<128>(u, 0) * dq, x.x, s); s = fmaf(ubf<128>(u, 1) * dq, x.y, s);
      s = fmaf(ubf<128>(u, 2) * dq, x.z, s); s = fmaf(ubf<128>(u, 3) * dq, x.w, s);
    }
    acc = s;
  }
}
// 0068 Phase 3A: T ≤ 8。トークンを 4 個までの塊（TC0 = min(T, 4)、TC1 = T − TC0）に分け、重みはレジスタに 1 回だけ読んで塊ごとに
// 前処理（rs と xs）→ 内積を回す（共有メモリの xs は 4 トークンぶんのまま、退避 0）。トークン t の値は T = 1 と同じ式・同じ順
template <int F, int TC, int NJ>
__device__ __forceinline__ void hcs_pre_chunk(const HcPreArgs& a, int t0, int c, bool f1, const QW& w, size_t r, const uint4 (&wv)[NJ],
                                              const float (&dq)[NJ], float* acc, float4* xs, float (*red)[4], float* rsv) {
  constexpr int NT = HCS_NW * 32, LD4 = E / 4, NQ = LD4 / NT;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  // 前処理: res のストリーム c を読み、二乗和 → 倍率 rs → (x·rs)·wn を共有メモリへ（式は前と同じ、足す順だけ違う）
  const float* res = a.res + (size_t)t0 * HCD + (size_t)c * E;
  float4 v[TC][NQ], wn4[NQ];
#pragma unroll
  for (int b = 0; b < NQ; b++) {
    const int q = threadIdx.x + NT * b;
    wn4[b] = ldg4f(a.wn + (size_t)c * E + 4 * q);
#pragma unroll
    for (int t = 0; t < TC; t++) v[t][b] = *(const float4*)(res + (size_t)t * HCD + 4 * q);
  }
#pragma unroll
  for (int t = 0; t < TC; t++) {
    float ss = 0.f;
#pragma unroll
    for (int b = 0; b < NQ; b++) ss += v[t][b].x * v[t][b].x + v[t][b].y * v[t][b].y + v[t][b].z * v[t][b].z + v[t][b].w * v[t][b].w;
    ss = warp_sum(ss);
    if (lane == 0) red[wid][t] = ss;
  }
  __syncthreads();
  if (threadIdx.x < TC) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < HCS_NW; i++) s += red[i][threadIdx.x];
    const float rr = 1.0f / sqrtf(s / (float)E + EPS);
    rsv[threadIdx.x] = rr;
    if (blockIdx.x == 0 && a.rs_out) a.rs_out[(t0 + threadIdx.x) * HC + c] = rr;
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < NQ; b++) {
    const int q = threadIdx.x + NT * b;
    const float4 wn = wn4[b];
#pragma unroll
    for (int t = 0; t < TC; t++) {
      const float s = rsv[t];
      const float4 x = v[t][b];
      xs[t * LD4 + hcs_sw(q)] = make_float4((x.x * s) * wn.x, (x.y * s) * wn.y, (x.z * s) * wn.z, (x.w * s) * wn.w);
    }
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < TC; t++) acc[t] = 0.f;
  if (f1) {
    constexpr int QPJ = F == FMT_BF16 ? 2 : 4;  // 16 B の要素の float4 の数
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int q0 = QPJ * (lane + 32 * j);
#pragma unroll
      for (int t = 0; t < TC; t++) hcs_dot16<F>(wv[j], F == FMT_Q8_0 ? dq[j] : 0.f, xs + t * LD4, q0, acc[t]);
    }
  } else {  // F32 の inject（1 命令 512 B = float4 32 個。塊ごとに読み直す。4 行だけ）
    const float* p = (const float*)(w.q + r * (size_t)w.q_rs) + (size_t)c * E + 4 * lane;
    constexpr int NJF = E / 128;
#pragma unroll 4
    for (int j = 0; j < NJF; j++) {
      const float4 wf = ldg4f(p + 128 * j);
#pragma unroll
      for (int t = 0; t < TC; t++) {
        const float4 x = xs[t * LD4 + hcs_sw(lane + 32 * j)];
        float s = acc[t];
        s = fmaf(wf.x, x.x, s); s = fmaf(wf.y, x.y, s); s = fmaf(wf.z, x.z, s); s = fmaf(wf.w, x.w, s);
        acc[t] = s;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TC; t++) acc[t] = warp_sum(acc[t]);
}
template <int F, int T>
__global__ void __launch_bounds__(HCS_NW * 32) k_hc_pre_s(const HcPreArgs a) {
  constexpr int NT = HCS_NW * 32, LD4 = E / 4, NQ = LD4 / NT;
  constexpr int RB = F == FMT_BF16 ? E * 2 : E;  // ストリーム 1 本ぶんの行の q のバイト
  constexpr int NJ = RB / 512;                   // レーンの 16 B の読みの数
  constexpr int TC0 = T < 4 ? T : 4, TC1 = T - TC0;
  static_assert(LD4 % NT == 0 && NQ >= 1 && RB % 512 == 0 && (E * 4) % 512 == 0 && T <= 8, "k_hc_pre_s の形");
  __shared__ float4 xs[TC0 * LD4];
  __shared__ float red[HCS_NW][4];
  __shared__ float rsv[4];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, c = blockIdx.y;
  const int gr = blockIdx.x * HCS_NW + wid;
  const bool ok = gr < a.rows_total;
  const int grc = ok ? gr : a.rows_total - 1;
  const bool f1 = grc < a.split;
  int si = 0;
  while (si + 1 < a.nseg && grc >= a.segs[si + 1].row_begin) si++;
  const QW& w = a.segs[si].w;
  const size_t r = (size_t)(grc - a.segs[si].row_begin);
  // 重みの読み出しを先に出す（F32 の inject は写しのあとで）
  uint4 wv[NJ];
  float dq[NJ];
#pragma unroll
  for (int j = 0; j < NJ; j++) dq[j] = 0.f;
  if (f1) {
    const uint8_t* p = w.q + r * (size_t)w.q_rs + (size_t)c * RB + lane * 16;
#pragma unroll
    for (int j = 0; j < NJ; j++) wv[j] = ldg16(p + 512 * j);
    if constexpr (F == FMT_Q8_0) {
      const __half* d = w.d + r * (size_t)w.d_rs + c * (E / 32) + lane / 2;
#pragma unroll
      for (int j = 0; j < NJ; j++) dq[j] = __half2float(d[16 * j]);
    }
  }
  float acc[T];
  hcs_pre_chunk<F, TC0, NJ>(a, 0, c, f1, w, r, wv, dq, acc, xs, red, rsv);
  if constexpr (TC1 > 0) {
    __syncthreads();  // xs / red / rsv を次の塊で上書きする前に
    hcs_pre_chunk<F, TC1, NJ>(a, TC0, c, f1, w, r, wv, dq, acc + TC0, xs, red, rsv);
  }
  if (ok && lane < T) {
    float o = acc[0];
#pragma unroll
    for (int t = 1; t < T; t++) if (lane == t) o = acc[t];
    a.part[((size_t)c * TMAX + lane) * HC_PART_LD + gr] = o;
  }
}
// 使えるなら k_hc_pre_s で起動して true（down が BF16 / Q8_0、inject は F32 か down と同じ形式）
// 0068 Phase 3A: T = 5..8 の新しい形（k_hc_pre_s・k_hc_mix_s2 / sc・MoE gate/up の rpw 2）を使ってよい場所（S = 1 の decode のラウンド =
// round_body の間だけ 8。ほかは 4）。前の k_hc_pre / k_hc_mix とは丸めが違うので、prefill の出力層の hc（MTP の入力 h、T = 8 ずつ）や
// serve の prefill の端数の通しまで替えると、MTP と std の列が前の版と変わる（J15 × 1024 で 4 題）。
// decode の検証の行は T に依らず T = 1 とビット一致（試験 m67）
inline int& hcps_tmax_now() { static int v = getenv("SENKOU_HCPS_ALL8") ? 8 : 4; return v; }  // SENKOU_HCPS_ALL8: 調べる用（prefill の T ≤ 8 の通しも 8）
template <int T>
inline bool hc_pre_s_go(int f1, int f2, const HcPreArgs& a, cudaStream_t st) {
  if constexpr (!FAST16 || T > 8) return false;
  else {
    if (!hc_s_flag() || !(f1 == FMT_BF16 || f1 == FMT_Q8_0) || !(f2 == FMT_F32 || f2 == f1)) return false;
    static const int tmax = getenv("SENKOU_HCPS_TMAX") ? atoi(getenv("SENKOU_HCPS_TMAX")) : 8;  // 0068 Phase 3A: T ≤ 8 へ拡張（SENKOU_HCPS_TMAX=4 で Phase 2 の範囲）
    if (T > std::min(tmax, hcps_tmax_now())) return false;
    const dim3 grid((a.rows_total + HCS_NW - 1) / HCS_NW, HC);
    if (f1 == FMT_BF16) k_hc_pre_s<FMT_BF16, T><<<grid, HCS_NW * 32, 0, st>>>(a);
    else k_hc_pre_s<FMT_Q8_0, T><<<grid, HCS_NW * 32, 0, st>>>(a);
    return true;
  }
}
template <int T>
inline void hc_pre_dispatch(int f1, int f2, const HcPreArgs& a, cudaStream_t st) {
  if (hc_pre_s_go<T>(f1, f2, a, st)) return;  // 0067
#define SENKOU_HP(A, B) if (f1 == A && f2 == B) { hc_pre_go<A, B, T>(a, st); return; }
  if (f1 == FMT_Q4F && (f2 == FMT_F32 || a.rows_total == a.split) && hc_pre_q4_go<T>(a, st)) return;
  // M7: 厳密モードの Q8_0 + Q8_0（MTP の hc、inject も Q8_0）の T = 3 は 4 B 退避する。T = 4 の版（退避 0）で回す。行ごとの計算は
  // 独立なので行 0..2 の値は同じ。4 行目は TMAX 行ぶん確保した作業域（res / part / rs_out）の使わない行
  if constexpr (T == 3) { if (f1 == FMT_Q8_0 && f2 == FMT_Q8_0) { hc_pre_go<FMT_Q8_0, FMT_Q8_0, 4>(a, st); return; } }
#ifdef SENKOU_ARCH_35B
  // 0059: Q5_K + Q5_K（内蔵 MTP の hc）の T = 2 / 3 も同じ理由で T = 4 の版で回す（T = 2 / 3 は 24 B 退避、T = 4 は 0）
  if constexpr (T == 2 || T == 3) { if (f1 == FMT_Q5_K && f2 == FMT_Q5_K) { hc_pre_go<FMT_Q5_K, FMT_Q5_K, 4>(a, st); return; } }
  if constexpr (T == 2 || T == 3) { if (f1 == FMT_Q6_K && f2 == FMT_Q6_K) { hc_pre_go<FMT_Q6_K, FMT_Q6_K, 4>(a, st); return; } }  // 0069: 同じ理由
#endif
  SENKOU_HP(FMT_Q8_0, FMT_F32) if constexpr (T != 3) { SENKOU_HP(FMT_Q8_0, FMT_Q8_0) } SENKOU_HP(FMT_Q4F, FMT_F32) SENKOU_HP(FMT_Q4F, FMT_Q8_0) SENKOU_HP(FMT_Q4F, FMT_Q4F)
#ifdef SENKOU_ARCH_35B
  SENKOU_HP(FMT_Q5_K, FMT_F32) if constexpr (T != 2 && T != 3) { SENKOU_HP(FMT_Q5_K, FMT_Q5_K) }
  SENKOU_HP(FMT_BF16, FMT_F32) SENKOU_HP(FMT_BF16, FMT_BF16)  // 0060: HF の BF16 の hc（down は BF16、inject は値どおりの F32。出力層は BF16 だけ）
  // 0069: UD-Q5_K_* の内蔵 MTP（hc の down は Q6_K + inject F32、head の down は Q6_K だけ）。Q4_K は試験と将来のグレード用
  SENKOU_HP(FMT_Q6_K, FMT_F32) if constexpr (T != 2 && T != 3) { SENKOU_HP(FMT_Q6_K, FMT_Q6_K) } SENKOU_HP(FMT_Q4_K, FMT_F32) SENKOU_HP(FMT_Q4_K, FMT_Q4_K)
#endif
#undef SENKOU_HP
  fprintf(stderr, "senkou: hc_pre: unsupported format pair %s/%s (T %d)\n", fmt_name(f1), fmt_name(f2), T);
  exit(1);
}
#ifndef SENKOU_LITE  // M6: プロトタイプでは重い起動関数を外してビルドを速くする
inline void launch_hc_pre(int T, const SegList& L, const float* res, const float* wn, float* rs_out, float* part, cudaStream_t st) {
  if (L.rows > HC_PART_LD) { fprintf(stderr, "senkou: hc_pre: %d rows > %d\n", L.rows, HC_PART_LD); exit(1); }
  HcPreArgs a{L.d, L.n, L.rows, L.split, res, wn, rs_out, part};
  switch (T) {
    case 1: hc_pre_dispatch<1>(L.f1, L.f2, a, st); break; case 2: hc_pre_dispatch<2>(L.f1, L.f2, a, st); break;
    case 3: hc_pre_dispatch<3>(L.f1, L.f2, a, st); break; case 4: hc_pre_dispatch<4>(L.f1, L.f2, a, st); break;
    case 5: hc_pre_dispatch<5>(L.f1, L.f2, a, st); break; case 6: hc_pre_dispatch<6>(L.f1, L.f2, a, st); break;
    case 7: hc_pre_dispatch<7>(L.f1, L.f2, a, st); break; case 8: hc_pre_dispatch<8>(L.f1, L.f2, a, st); break;
    default: fprintf(stderr, "senkou: bad T %d\n", T); exit(1);
  }
}
#endif  // SENKOU_LITE
// hc_pre の部分和の確定: v = ((p0 + p1) + p2) + p3。行 < lr は lo = silu(v·alpha)、残り（inject）は inj[t·HC + (r − lr)] = v
struct HcFin {
  const float* part; int rows, lr; float alpha;
  float* lo;   // [T][lr]（グローバルへも残す。null なら残さない）
  float* inj;  // [T][HC]（null なら inject なし）
};
__device__ __forceinline__ float hc_fin_val(const float* part, int t, int r) {
  const float* p = part + (size_t)t * HC_PART_LD + r;
  constexpr size_t S = (size_t)TMAX * HC_PART_LD;
  return ((p[0] + p[S]) + p[2 * S]) + p[3 * S];
}
// M6: hc_pre の部分和を確定して lo = silu(v·alpha) を共有メモリ xs（stage_x と同じ並び）へ。ブロック 0 は lo と inject をグローバルにも。
// 4 本の部分和は行方向に連続なので float4 で先にすべて読む（前は 1 要素ずつ 4 回の読みを 4 要素ぶん順に待ち、T = 4 で L2 の往復 8 回）。
// 値は hc_fin_val と同じ ((p0 + p1) + p2) + p3
template <int CH, int T, int NTH = 256>  // NTH = blockDim.x
__device__ __forceinline__ void hc_lo_stage(const HcFin& fin, float4* xs) {
  constexpr int NS = CH / 4, N4 = T * (LR / 4);
  constexpr size_t S = (size_t)TMAX * HC_PART_LD;
  constexpr int NB = (N4 + NTH - 1) / NTH;
  float4 pv[NB][HC];
#pragma unroll
  for (int b = 0; b < NB; b++) {
    const int i = threadIdx.x + NTH * b;
    if (i < N4) {
      const int t = i / (LR / 4), q = i - t * (LR / 4);
      const float* p = fin.part + (size_t)t * HC_PART_LD + q * 4;
#pragma unroll
      for (int c = 0; c < HC; c++) pv[b][c] = *(const float4*)(p + c * S);
    }
  }
#pragma unroll
  for (int b = 0; b < NB; b++) {
    const int i = threadIdx.x + NTH * b;
    if (i < N4) {
      const int t = i / (LR / 4), q = i - t * (LR / 4);
      const float4 a = pv[b][0], bb = pv[b][1], cc = pv[b][2], dd = pv[b][3];
      const float v0 = siluf_((((a.x + bb.x) + cc.x) + dd.x) * fin.alpha), v1 = siluf_((((a.y + bb.y) + cc.y) + dd.y) * fin.alpha);
      const float v2 = siluf_((((a.z + bb.z) + cc.z) + dd.z) * fin.alpha), v3 = siluf_((((a.w + bb.w) + cc.w) + dd.w) * fin.alpha);
      xs[t * (LR / 4) + xs_pos<CH>(q / NS, q % NS)] = make_float4(v0, v1, v2, v3);
      if (blockIdx.x == 0 && fin.lo) *(float4*)(fin.lo + (size_t)t * LR + q * 4) = make_float4(v0, v1, v2, v3);
    }
  }
  if (blockIdx.x == 0 && fin.inj)
    for (int i = threadIdx.x; i < T * (fin.rows - fin.lr); i += blockDim.x) {
      const int nj = fin.rows - fin.lr, t = i / nj, j = i - t * nj;
      fin.inj[t * HC + j] = hc_fin_val(fin.part, t, fin.lr + j);
    }
}
// ---- 0067: S = 1 の hc_mix（k_hc_pre_s と組。35B の形、T ≤ 4、up が BF16 か Q8_0）。BF16 は 1 命令 = 1 行 512 B（レーン l は
// 要素 8l..8l+7）、warp は出力 2 個 × ストリーム 4 本 = 8 行を先に読む。Q8_0 は 1 命令 = 隣の 2 行（半 warp ずつ、レーンは
// 要素 16(l & 15)..+15）、半 warp h が出力 n0 + h の 4 行。lo はブロックで確定して共有メモリへ置き、レーンの受け持ちをレジスタへ。
// 式は k_hc_mix と同じ（gate の内積の足す順だけ違う）。1 ブロック 8 warp = 16 出力、128 ブロック
constexpr int HCMS_NW = 8, HCMS_OPB = HCMS_NW * 2;
template <int F, int T>
__global__ void __launch_bounds__(HCMS_NW * 32) k_hc_mix_s(QW up, const HcFin fin, const float* __restrict__ res,
                                                         const float* __restrict__ rs, const float* __restrict__ wn, float* __restrict__ out) {
  constexpr int NT = HCMS_NW * 32, L4 = LR / 4, NL = F == FMT_BF16 ? 2 * HC : HC;
  static_assert(LR * 2 == 512 && T <= 4 && T * L4 <= NT, "k_hc_mix_s の形");
  __shared__ float4 los[T * L4];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * HCMS_NW + wid) * 2;
  const int hl = lane & 15;
  uint4 wv[NL];
  float dq[NL];
  if constexpr (F == FMT_BF16) {
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
      for (int c = 0; c < HC; c++) wv[o * HC + c] = ldg16(up.q + (size_t)(c * E + n0 + o) * up.q_rs + lane * 16);
  } else {
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const size_t row = (size_t)(c * E + n0 + (lane >> 4));
      wv[c] = ldg16(up.q + row * up.q_rs + hl * 16);
      dq[c] = __half2float(up.d[row * up.d_rs + hl / 2]);
    }
  }
  // 書く役のレーン（BF16: レーン o·T + t、Q8_0: 半 warp o のレーン t）が終わりの xn の入力を先に読む
  const int wo = F == FMT_BF16 ? lane / T : lane >> 4, wt = F == FMT_BF16 ? lane % T : hl;
  const bool writer = F == FMT_BF16 ? lane < 2 * T : hl < T;
  const int n = n0 + wo;
  float rv[HC], sv[HC], wnv[HC];
  if (writer) {
#pragma unroll
    for (int c = 0; c < HC; c++) { rv[c] = res[((size_t)wt * HC + c) * E + n]; sv[c] = rs[wt * HC + c]; wnv[c] = __ldg(wn + c * E + n); }
  }
  // 部分和を確定して lo を共有メモリへ（式は hc_lo_stage と同じ。並びは素直な [t][LR/4]）。ブロック 0 は lo と inject をグローバルにも
  {
    constexpr size_t S = (size_t)TMAX * HC_PART_LD;
    const int i = threadIdx.x;
    if (i < T * L4) {
      const int t = i / L4, q = i - t * L4;
      const float* p = fin.part + (size_t)t * HC_PART_LD + q * 4;
      const float4 a = *(const float4*)p, b = *(const float4*)(p + S), cc = *(const float4*)(p + 2 * S), dd = *(const float4*)(p + 3 * S);
      const float v0 = siluf_((((a.x + b.x) + cc.x) + dd.x) * fin.alpha), v1 = siluf_((((a.y + b.y) + cc.y) + dd.y) * fin.alpha);
      const float v2 = siluf_((((a.z + b.z) + cc.z) + dd.z) * fin.alpha), v3 = siluf_((((a.w + b.w) + cc.w) + dd.w) * fin.alpha);
      los[i] = make_float4(v0, v1, v2, v3);
      if (blockIdx.x == 0 && fin.lo) *(float4*)(fin.lo + (size_t)t * LR + q * 4) = make_float4(v0, v1, v2, v3);
    }
    if (blockIdx.x == 0 && fin.inj)
      for (int k = threadIdx.x; k < T * (fin.rows - fin.lr); k += NT) {
        const int nj = fin.rows - fin.lr, t = k / nj, j = k - t * nj;
        fin.inj[t * HC + j] = hc_fin_val(fin.part, t, fin.lr + j);
      }
  }
  __syncthreads();
  if constexpr (F == FMT_BF16) {
    float4 la[T], lb[T];
#pragma unroll
    for (int t = 0; t < T; t++) { la[t] = los[t * L4 + 2 * lane]; lb[t] = los[t * L4 + 2 * lane + 1]; }
    float g[2][T];
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
      for (int t = 0; t < T; t++) g[o][t] = 0.f;
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
      for (int c = 0; c < HC; c++) {
        const uint4 w = wv[o * HC + c];
        float s[T];
#pragma unroll
        for (int t = 0; t < T; t++) {
          float x = 0.f;
          x = fmaf(__uint_as_float(w.x << 16), la[t].x, x); x = fmaf(__uint_as_float(w.x & 0xffff0000u), la[t].y, x);
          x = fmaf(__uint_as_float(w.y << 16), la[t].z, x); x = fmaf(__uint_as_float(w.y & 0xffff0000u), la[t].w, x);
          x = fmaf(__uint_as_float(w.z << 16), lb[t].x, x); x = fmaf(__uint_as_float(w.z & 0xffff0000u), lb[t].y, x);
          x = fmaf(__uint_as_float(w.w << 16), lb[t].z, x); x = fmaf(__uint_as_float(w.w & 0xffff0000u), lb[t].w, x);
          s[t] = warp_sum(x);
        }
        // 書く役のレーンだけが xn·sigmoid(gate) を順に足す（((g0 + g1) + g2) + g3）
#pragma unroll
        for (int t = 0; t < T; t++) {
          if (writer && wo == o && wt == t) {
            const float xn = (rv[c] * sv[c]) * wnv[c];
            g[o][t] = c == 0 ? xn * sigmoidf_(s[t]) : g[o][t] + xn * sigmoidf_(s[t]);
          }
        }
      }
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
      for (int t = 0; t < T; t++)
        if (writer && wo == o && wt == t) out[(size_t)t * E + n] = g[o][t] * (1.0f / HC);
  } else {
    float4 lq[T][4];
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
      for (int i = 0; i < 4; i++) lq[t][i] = los[t * L4 + 4 * hl + i];
    float g[T];
#pragma unroll
    for (int t = 0; t < T; t++) g[t] = 0.f;
#pragma unroll
    for (int c = 0; c < HC; c++) {
      float s[T];
#pragma unroll
      for (int t = 0; t < T; t++) {
        float x = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t u = u4w(wv[c], i) ^ 0x80808080u;
          x = fmaf(ubf<128>(u, 0) * dq[c], lq[t][i].x, x); x = fmaf(ubf<128>(u, 1) * dq[c], lq[t][i].y, x);
          x = fmaf(ubf<128>(u, 2) * dq[c], lq[t][i].z, x); x = fmaf(ubf<128>(u, 3) * dq[c], lq[t][i].w, x);
        }
        x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2);
        x += __shfl_xor_sync(0xffffffffu, x, 4); x += __shfl_xor_sync(0xffffffffu, x, 8);
        s[t] = x;
      }
#pragma unroll
      for (int t = 0; t < T; t++) {
        if (writer && wt == t) {
          const float xn = (rv[c] * sv[c]) * wnv[c];
          g[t] = c == 0 ? xn * sigmoidf_(s[t]) : g[t] + xn * sigmoidf_(s[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < T; t++)
      if (writer && wt == t) out[(size_t)t * E + n] = g[t] * (1.0f / HC);
  }
}
// 0068 Phase 3A: Q8_0 の T = 5..8。書く役のレーンは 1 つの (o, t) だけを持つので g は 1 個。lo のレジスタへの写しはトークン 4 個ずつ
// （T = 8 でも退避 0）。(o, t) ごとの足す順（c = 0..3）は前と同じなので、トークン t の値は T = 1 と同じ
template <int F, int T>
__global__ void __launch_bounds__(HCMS_NW * 32) k_hc_mix_sc(QW up, const HcFin fin, const float* __restrict__ res,
                                                         const float* __restrict__ rs, const float* __restrict__ wn, float* __restrict__ out) {
  constexpr int NT = HCMS_NW * 32, L4 = LR / 4, NL = F == FMT_BF16 ? 2 * HC : HC;
  constexpr int TCH = 4;  // レジスタに写すトークンの塊
  static_assert(LR * 2 == 512 && T <= 8 && 2 * T <= 32 && T <= 16, "k_hc_mix_sc の形");
  __shared__ float4 los[T * L4];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * HCMS_NW + wid) * 2;
  const int hl = lane & 15;
  uint4 wv[NL];
  float dq[NL];
  if constexpr (F == FMT_BF16) {
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
      for (int c = 0; c < HC; c++) wv[o * HC + c] = ldg16(up.q + (size_t)(c * E + n0 + o) * up.q_rs + lane * 16);
  } else {
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const size_t row = (size_t)(c * E + n0 + (lane >> 4));
      wv[c] = ldg16(up.q + row * up.q_rs + hl * 16);
      dq[c] = __half2float(up.d[row * up.d_rs + hl / 2]);
    }
  }
  // 書く役のレーン（BF16: レーン o·T + t、Q8_0: 半 warp o のレーン t）が終わりの xn の入力を先に読む
  const int wo = F == FMT_BF16 ? lane / T : lane >> 4, wt = F == FMT_BF16 ? lane % T : hl;
  const bool writer = F == FMT_BF16 ? lane < 2 * T : hl < T;
  const int n = n0 + wo;
  float rv[HC], sv[HC], wnv[HC];
  if (writer) {
#pragma unroll
    for (int c = 0; c < HC; c++) { rv[c] = res[((size_t)wt * HC + c) * E + n]; sv[c] = rs[wt * HC + c]; wnv[c] = __ldg(wn + c * E + n); }
  }
  // 部分和を確定して lo を共有メモリへ（式は hc_lo_stage と同じ。並びは素直な [t][LR/4]）。ブロック 0 は lo と inject をグローバルにも
  {
    constexpr size_t S = (size_t)TMAX * HC_PART_LD;
#pragma unroll
    for (int i = threadIdx.x; i < T * L4; i += NT) {
      const int t = i / L4, q = i - t * L4;
      const float* p = fin.part + (size_t)t * HC_PART_LD + q * 4;
      const float4 a = *(const float4*)p, b = *(const float4*)(p + S), cc = *(const float4*)(p + 2 * S), dd = *(const float4*)(p + 3 * S);
      const float v0 = siluf_((((a.x + b.x) + cc.x) + dd.x) * fin.alpha), v1 = siluf_((((a.y + b.y) + cc.y) + dd.y) * fin.alpha);
      const float v2 = siluf_((((a.z + b.z) + cc.z) + dd.z) * fin.alpha), v3 = siluf_((((a.w + b.w) + cc.w) + dd.w) * fin.alpha);
      los[i] = make_float4(v0, v1, v2, v3);
      if (blockIdx.x == 0 && fin.lo) *(float4*)(fin.lo + (size_t)t * LR + q * 4) = make_float4(v0, v1, v2, v3);
    }
    if (blockIdx.x == 0 && fin.inj)
      for (int k = threadIdx.x; k < T * (fin.rows - fin.lr); k += NT) {
        const int nj = fin.rows - fin.lr, t = k / nj, j = k - t * nj;
        fin.inj[t * HC + j] = hc_fin_val(fin.part, t, fin.lr + j);
      }
  }
  __syncthreads();
  float g = 0.f;  // 書く役のレーンの (wo, wt) の ((g0 + g1) + g2) + g3
  if constexpr (F == FMT_BF16) {
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += TCH) {
      float4 la[TCH], lb[TCH];
#pragma unroll
      for (int u = 0; u < TCH; u++)
        if (t0 + u < T) { la[u] = los[(t0 + u) * L4 + 2 * lane]; lb[u] = los[(t0 + u) * L4 + 2 * lane + 1]; }
#pragma unroll
      for (int o = 0; o < 2; o++)
#pragma unroll
        for (int c = 0; c < HC; c++) {
          const uint4 w = wv[o * HC + c];
#pragma unroll
          for (int u = 0; u < TCH; u++) {
            if (t0 + u >= T) continue;
            float x = 0.f;
            x = fmaf(__uint_as_float(w.x << 16), la[u].x, x); x = fmaf(__uint_as_float(w.x & 0xffff0000u), la[u].y, x);
            x = fmaf(__uint_as_float(w.y << 16), la[u].z, x); x = fmaf(__uint_as_float(w.y & 0xffff0000u), la[u].w, x);
            x = fmaf(__uint_as_float(w.z << 16), lb[u].x, x); x = fmaf(__uint_as_float(w.z & 0xffff0000u), lb[u].y, x);
            x = fmaf(__uint_as_float(w.w << 16), lb[u].z, x); x = fmaf(__uint_as_float(w.w & 0xffff0000u), lb[u].w, x);
            const float s = warp_sum(x);
            // 書く役のレーンだけが xn·sigmoid(gate) を順に足す（((g0 + g1) + g2) + g3）
            if (writer && wo == o && wt == t0 + u) {
              const float xn = (rv[c] * sv[c]) * wnv[c];
              g = c == 0 ? xn * sigmoidf_(s) : g + xn * sigmoidf_(s);
            }
          }
        }
    }
  } else {
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += TCH) {
      float4 lq[TCH][4];
#pragma unroll
      for (int u = 0; u < TCH; u++)
        if (t0 + u < T)
#pragma unroll
          for (int i = 0; i < 4; i++) lq[u][i] = los[(t0 + u) * L4 + 4 * hl + i];
#pragma unroll
      for (int c = 0; c < HC; c++) {
#pragma unroll
        for (int u = 0; u < TCH; u++) {
          if (t0 + u >= T) continue;
          float x = 0.f;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const uint32_t uu = u4w(wv[c], i) ^ 0x80808080u;
            x = fmaf(ubf<128>(uu, 0) * dq[c], lq[u][i].x, x); x = fmaf(ubf<128>(uu, 1) * dq[c], lq[u][i].y, x);
            x = fmaf(ubf<128>(uu, 2) * dq[c], lq[u][i].z, x); x = fmaf(ubf<128>(uu, 3) * dq[c], lq[u][i].w, x);
          }
          x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2);
          x += __shfl_xor_sync(0xffffffffu, x, 4); x += __shfl_xor_sync(0xffffffffu, x, 8);
          if (writer && wt == t0 + u) {
            const float xn = (rv[c] * sv[c]) * wnv[c];
            g = c == 0 ? xn * sigmoidf_(x) : g + xn * sigmoidf_(x);
          }
        }
      }
    }
  }
  if (writer) out[(size_t)wt * E + n] = g * (1.0f / HC);
}
// ---- 0068 Phase 3A: BF16 の hc_mix（T = 1..8。k_hc_mix_s とビット単位で同じ値。hcms_rs_flag で選ぶ、既定は全 T）。k_hc_mix_s の T > 4 はレジスタが 159 になり
// 1 SM 1 ブロック、warp の和（shuffle 5 回）が 2 × 4 × T 回で、T = 8 で 1 起動 47 µs（T = 4 は 23 µs）だった。
// ここではトークン 4 個ずつ、レーンの 32 個の部分和（行 r = o·4 + c、トークン u）を reduce-scatter（xor 16, 8, 4, 2, 1 で半分ずつ相手へ渡して
// 足す）で畳み、レーン l が (r = l >> 2, u = l & 3) の和を持つ（shuffle 31 回。warp_sum と同じ組を同じ順に足すので値はビット単位で同じ）。
// 書く役は c = 0 のレーン（l = 16 o + u）で、c = 0..3 の和を shuffle で集めて ((g0 + g1) + g2) + g3（k_hc_mix_s と同じ式）
template <int NV>
__device__ __forceinline__ float hcms_rscatter(float (&a)[NV], int lane) {
  static_assert(NV == 32, "32 個");
#pragma unroll
  for (int m = 16, h = 16; m >= 1; m >>= 1, h >>= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < h; j++) {
      const float send = hi ? a[j] : a[j + h], keep = hi ? a[j + h] : a[j];
      a[j] = keep + __shfl_xor_sync(0xffffffffu, send, m);
    }
  }
  return a[0];
}
template <int T>
__global__ void __launch_bounds__(HCMS_NW * 32) k_hc_mix_s2(QW up, const HcFin fin, const float* __restrict__ res,
                                                          const float* __restrict__ rs, const float* __restrict__ wn, float* __restrict__ out) {
  constexpr int NT = HCMS_NW * 32, L4 = LR / 4, NH = (T + 3) / 4;
  static_assert(LR * 2 == 512 && T <= 8, "k_hc_mix_s2 の形");
  __shared__ float4 los[T * L4];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * HCMS_NW + wid) * 2;
  uint4 wv[2 * HC];
#pragma unroll
  for (int o = 0; o < 2; o++)
#pragma unroll
    for (int c = 0; c < HC; c++) wv[o * HC + c] = ldg16(up.q + (size_t)(c * E + n0 + o) * up.q_rs + lane * 16);
  // 書く役（レーン 16 o + u、u < 4）は出力 n0 + o のトークン u と u + 4 の xn の入力を先に読む
  const int wo = lane >> 4, wu = lane & 3, n = n0 + wo;
  const bool wl = (lane & 12) == 0;
  float rv[NH][HC], sv[NH][HC], wnv[HC];
  if (wl) {
#pragma unroll
    for (int c = 0; c < HC; c++) wnv[c] = __ldg(wn + c * E + n);
#pragma unroll
    for (int h = 0; h < NH; h++) {
      const int t = 4 * h + wu;
      if (t < T) {
#pragma unroll
        for (int c = 0; c < HC; c++) { rv[h][c] = res[((size_t)t * HC + c) * E + n]; sv[h][c] = rs[t * HC + c]; }
      }
    }
  }
  {
    constexpr size_t S = (size_t)TMAX * HC_PART_LD;
#pragma unroll
    for (int i = threadIdx.x; i < T * L4; i += NT) {
      const int t = i / L4, q = i - t * L4;
      const float* p = fin.part + (size_t)t * HC_PART_LD + q * 4;
      const float4 a = *(const float4*)p, b = *(const float4*)(p + S), cc = *(const float4*)(p + 2 * S), dd = *(const float4*)(p + 3 * S);
      const float v0 = siluf_((((a.x + b.x) + cc.x) + dd.x) * fin.alpha), v1 = siluf_((((a.y + b.y) + cc.y) + dd.y) * fin.alpha);
      const float v2 = siluf_((((a.z + b.z) + cc.z) + dd.z) * fin.alpha), v3 = siluf_((((a.w + b.w) + cc.w) + dd.w) * fin.alpha);
      los[i] = make_float4(v0, v1, v2, v3);
      if (blockIdx.x == 0 && fin.lo) *(float4*)(fin.lo + (size_t)t * LR + q * 4) = make_float4(v0, v1, v2, v3);
    }
    if (blockIdx.x == 0 && fin.inj)
      for (int k = threadIdx.x; k < T * (fin.rows - fin.lr); k += NT) {
        const int nj = fin.rows - fin.lr, t = k / nj, j = k - t * nj;
        fin.inj[t * HC + j] = hc_fin_val(fin.part, t, fin.lr + j);
      }
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < NH; h++) {
    float a[32];  // [r = o·4 + c][u]
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int t = 4 * h + u;
      float4 la = make_float4(0.f, 0.f, 0.f, 0.f), lb = la;
      if (t < T) { la = los[t * L4 + 2 * lane]; lb = los[t * L4 + 2 * lane + 1]; }
#pragma unroll
      for (int r = 0; r < 2 * HC; r++) {
        const uint4 w = wv[r];
        float x = 0.f;
        x = fmaf(__uint_as_float(w.x << 16), la.x, x); x = fmaf(__uint_as_float(w.x & 0xffff0000u), la.y, x);
        x = fmaf(__uint_as_float(w.y << 16), la.z, x); x = fmaf(__uint_as_float(w.y & 0xffff0000u), la.w, x);
        x = fmaf(__uint_as_float(w.z << 16), lb.x, x); x = fmaf(__uint_as_float(w.z & 0xffff0000u), lb.y, x);
        x = fmaf(__uint_as_float(w.w << 16), lb.z, x); x = fmaf(__uint_as_float(w.w & 0xffff0000u), lb.w, x);
        a[r * 4 + u] = x;
      }
    }
    const float sum = hcms_rscatter<32>(a, lane);  // レーン l: r = l >> 2（o = l >> 4、c = (l >> 2) & 3）、u = l & 3
    float g = 0.f;
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const float sg = __shfl_sync(0xffffffffu, sum, (lane & 16) | (c << 2) | (lane & 3));
      if (wl) {
        const float xn = (rv[h][c] * sv[h][c]) * wnv[c];
        g = c == 0 ? xn * sigmoidf_(sg) : g + xn * sigmoidf_(sg);
      }
    }
    const int t = 4 * h + wu;
    if (wl && t < T) out[(size_t)t * E + n] = g * (1.0f / HC);
  }
}
inline int& hcms_rs_flag() { static int v = getenv("SENKOU_HCMS_RS") ? atoi(getenv("SENKOU_HCMS_RS")) : 1; return v; }  // この T 以上で k_hc_mix_s2（既定 1 = 全 T。kbench hcs で T = 1..8 のすべてで速い。SENKOU_HCMS_RS=99 で前の k_hc_mix_s / sc）
// 使えるなら k_hc_mix_s で起動して true
inline bool hc_mix_s_go(int T, const QW& up, const HcFin& fin, const float* res, const float* rs, const float* wn, float* out, cudaStream_t st) {
#ifndef SENKOU_ARCH_35B
  (void)T; (void)up; (void)fin; (void)res; (void)rs; (void)wn; (void)out; (void)st;
  return false;
#else
  static_assert(FAST16, "35B の形");
  {
    if (!hc_s_flag() || T > 8 || T > hcps_tmax_now() || !(up.fmt == FMT_BF16 || up.fmt == FMT_Q8_0)) return false;  // T = 5..8 は検証のラウンドだけ
    const int nb = E / HCMS_OPB;
#define SENKOU_HMS(K, Fm, Tv) K<Fm, Tv><<<nb, HCMS_NW * 32, 0, st>>>(up, fin, res, rs, wn, out)
#define SENKOU_HMS2(Tv) k_hc_mix_s2<Tv><<<nb, HCMS_NW * 32, 0, st>>>(up, fin, res, rs, wn, out)
#define SENKOU_HMS8(Fm) switch (T) { case 1: SENKOU_HMS(k_hc_mix_s, Fm, 1); break; case 2: SENKOU_HMS(k_hc_mix_s, Fm, 2); break; \
                                  case 3: SENKOU_HMS(k_hc_mix_s, Fm, 3); break; case 4: SENKOU_HMS(k_hc_mix_s, Fm, 4); break; \
                                  case 5: SENKOU_HMS(k_hc_mix_sc, Fm, 5); break; case 6: SENKOU_HMS(k_hc_mix_sc, Fm, 6); break; \
                                  case 7: SENKOU_HMS(k_hc_mix_sc, Fm, 7); break; default: SENKOU_HMS(k_hc_mix_sc, Fm, 8); }
    if (up.fmt == FMT_BF16 && T >= hcms_rs_flag()) {
      switch (T) { case 1: SENKOU_HMS2(1); break; case 2: SENKOU_HMS2(2); break; case 3: SENKOU_HMS2(3); break; case 4: SENKOU_HMS2(4); break;
                   case 5: SENKOU_HMS2(5); break; case 6: SENKOU_HMS2(6); break; case 7: SENKOU_HMS2(7); break; default: SENKOU_HMS2(8); }
    } else if (up.fmt == FMT_BF16) { SENKOU_HMS8(FMT_BF16) } else { SENKOU_HMS8(FMT_Q8_0) }
#undef SENKOU_HMS2
#undef SENKOU_HMS8
#undef SENKOU_HMS
    return true;
  }
#endif
}
// hc_mix: gate = W_up·lo、mixed = mean_c(xn_c · sigmoid(gate_c))。1 warp = 出力 4 個（n0..n0+3）× ストリーム 4 本 = 16 行、
// レーン l は行 (n0 + (l >> 3), c = (l >> 1) & 3) の連続 5 チャンク（K = 320 = 10 チャンクの前半か後半）。重みを先に読んでから
// hc_pre の部分和を確定する（lo は共有メモリ）。1 ブロック 8 warp = 32 出力、80 ブロック
#ifndef SENKOU_HC_MIX_OPB
#define SENKOU_HC_MIX_OPB 32
#endif
constexpr int HC_MIX_OPB = SENKOU_HC_MIX_OPB;  // 1 ブロックの出力数（warp 数 = OPB / 4）。M4: 80 ブロックだと 48 SM に 1〜2 個で偏る
constexpr int HC_MIX_NT = HC_MIX_OPB * 8;
template <int F, int T>
__global__ void __launch_bounds__(HC_MIX_NT) k_hc_mix(QW up, const HcFin fin, const float* __restrict__ res,
                                                const float* __restrict__ rs, const float* __restrict__ wn, float* __restrict__ out) {
  constexpr int CH = Dec<F>::CH, NPL = (LR / CH) / 2;
  static_assert((LR / CH) % 2 == 0, "LR のチャンク数が奇数");
  __shared__ float4 xs[T * LR / 4];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n = blockIdx.x * HC_MIX_OPB + wid * 4 + (lane >> 3), c = (lane >> 1) & 3, half = lane & 1;
  Dec<F> d[NPL];
#pragma unroll
  for (int i = 0; i < NPL; i++) d[i].load(up, (size_t)(c * E + n), half * NPL + i);
  // 終わりの xn = (res·rs)·wn の入力も先に読む（往復を待つのを 1 回に）
  float rv[T], sv[T];
  const float wv = __ldg(wn + c * E + n);
#pragma unroll
  for (int t = 0; t < T; t++) { rv[t] = res[((size_t)t * HC + c) * E + n]; sv[t] = rs[t * HC + c]; }
  // 部分和を確定して lo を共有メモリへ（stage_x と同じ並び）。ブロック 0 は lo と inject をグローバルにも書く
  hc_lo_stage<CH, T, HC_MIX_NT>(fin, xs);
  __syncthreads();
  const Tabs tb = tabs_global();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
#pragma unroll
  for (int i = 0; i < NPL; i++) chunk_fma<F, T>(d[i], tb, xs, LR / 4, half * NPL + i, acc);
#pragma unroll
  for (int t = 0; t < T; t++) {
    const float v = acc[t] + __shfl_xor_sync(0xffffffffu, acc[t], 1);
    // レーン 8m + 2c にストリーム c の gate
    const float xn = (rv[t] * sv[t]) * wv;
    const float g = xn * sigmoidf_(v);
    const float g1 = __shfl_down_sync(0xffffffffu, g, 2), g2 = __shfl_down_sync(0xffffffffu, g, 4), g3 = __shfl_down_sync(0xffffffffu, g, 6);
    if ((lane & 7) == 0) out[(size_t)t * E + n] = (((g + g1) + g2) + g3) * (1.0f / HC);
  }
}
// ---- M6: Q4F の hc_mix（T ≤ 4）。1 ブロック = 4 warp（warp = ストリーム c）× 同じ 15 個の出力 n0..n0+14。レーン l < 30 は
// 行 n0 + 3i + l / 10（i < 5）のチャンク l % 10 を受け持つ（1 命令で連続 3 行 = 480 B）。チャンクの列がレーンで決まっているので、
// x（lo）は 1 回だけ共有メモリから読み、5 行に使う（前は 1 チャンクごとに読み直し、内積が重みの読みより長かった）。
// 行の 10 チャンクの内積を共有メモリで順に足し、gate・xn・4 本の平均は k_hc_mix と同じ式（gate の足す順だけ違う）
#ifndef SENKOU_HCM_G
#define SENKOU_HCM_G 1
#endif
constexpr int HCM_RPL = 32 / (LR / 32);  // 1 命令で読む連続の行数（125B: LR 320 = 10 チャンクで 3、35B: 8 チャンクで 4）
constexpr int HCM_R = HCM_RPL * 5;     // 125B: 15、35B: 20
template <int T, int G>  // G: ブロックの 15 出力の組の数（ブロック = 4G warp）
__global__ void __launch_bounds__(128 * G) k_hc_mix_q4(QW up, const HcFin fin, const float* __restrict__ res,
                                                   const float* __restrict__ rs, const float* __restrict__ wn, float* __restrict__ out) {
  constexpr int F = FMT_Q4F, CH = 32, NCR = LR / CH;  // 1 行 10 チャンク
  static_assert(T <= 4 && NCR * HCM_RPL <= 32 && HCM_R <= 32, "形");
  __shared__ float4 xs[T * LR / 4];
  __shared__ float red[4 * G][HCM_R][NCR][T];
  __shared__ float gs[HC][HCM_R * G][T];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, c = wid & 3, grp = wid >> 2;
  const int nb = blockIdx.x * HCM_R * G, n0 = nb + grp * HCM_R, ci = lane % NCR, rl = lane / NCR;  // rl < 3（レーン 30, 31 は 3）
  Dec<F> d[5];
#pragma unroll
  for (int i = 0; i < 5; i++) {
    const int n = n0 + HCM_RPL * i + rl;
    if (rl < HCM_RPL && n < E) d[i].load(up, (size_t)(c * E + n), ci);
    else { d[i].qs = make_uint4(0, 0, 0, 0); d[i].d = 0.f; }
  }
  float rv[T], sv[T], wv = 0.f;
  const int nn = n0 + lane;
  if (lane < HCM_R && nn < E) {
    wv = __ldg(wn + c * E + nn);
#pragma unroll
    for (int t = 0; t < T; t++) { rv[t] = res[((size_t)t * HC + c) * E + nn]; sv[t] = rs[t * HC + c]; }
  }
  hc_lo_stage<CH, T, 128 * G>(fin, xs);
  __syncthreads();
  const Tabs tb = tabs_global();
  float acc[5][T];
#pragma unroll
  for (int i = 0; i < 5; i++)
#pragma unroll
    for (int t = 0; t < T; t++) acc[i][t] = 0.f;
#pragma unroll
  for (int g = 0; g < CH / 8; g++) {
    const int s0 = xs_pos<CH>(ci, 2 * g), s1 = xs_pos<CH>(ci, 2 * g + 1);
    float4 xa[T], xb[T];
#pragma unroll
    for (int t = 0; t < T; t++) { xa[t] = xs[t * (LR / 4) + s0]; xb[t] = xs[t * (LR / 4) + s1]; }
#pragma unroll
    for (int i = 0; i < 5; i++) {
      float o[8];
      d[i].get8(g, o, tb);
#pragma unroll
      for (int t = 0; t < T; t++) {
        float s = acc[i][t];
        s = fmaf(o[0], xa[t].x, s); s = fmaf(o[1], xa[t].y, s); s = fmaf(o[2], xa[t].z, s); s = fmaf(o[3], xa[t].w, s);
        s = fmaf(o[4], xb[t].x, s); s = fmaf(o[5], xb[t].y, s); s = fmaf(o[6], xb[t].z, s); s = fmaf(o[7], xb[t].w, s);
        acc[i][t] = s;
      }
    }
  }
  if (rl < HCM_RPL) {
#pragma unroll
    for (int i = 0; i < 5; i++)
#pragma unroll
      for (int t = 0; t < T; t++) red[wid][HCM_RPL * i + rl][ci][t] = acc[i][t];
  }
  __syncwarp();
  if (lane < HCM_R) {
#pragma unroll
    for (int t = 0; t < T; t++) {
      float v = red[wid][lane][0][t];
#pragma unroll
      for (int k = 1; k < NCR; k++) v += red[wid][lane][k][t];
      const float xn = (rv[t] * sv[t]) * wv;
      gs[c][grp * HCM_R + lane][t] = xn * sigmoidf_(v);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < HCM_R * G * T; i += blockDim.x) {
    const int t = i / (HCM_R * G), o = i - t * (HCM_R * G);
    if (nb + o < E) out[(size_t)t * E + nb + o] = (((gs[0][o][t] + gs[1][o][t]) + gs[2][o][t]) + gs[3][o][t]) * (1.0f / HC);
  }
}
inline bool hc_mix_q4_go(int T, QW up, const HcFin& fin, const float* res, const float* rs, const float* wn, float* out, cudaStream_t st) {
  if (!hc_q4_new() || up.fmt != FMT_Q4F || T > TMAX) return false;
  if (T > 4) {  // 4 トークンずつ 2 回（hc_pre_q4_go と同じ理由）
    hc_mix_q4_go(4, up, fin, res, rs, wn, out, st);
    const HcFin f2{fin.part + 4 * HC_PART_LD, fin.rows, fin.lr, fin.alpha, fin.lo ? fin.lo + 4 * LR : nullptr, fin.inj ? fin.inj + 4 * HC : nullptr};
    return hc_mix_q4_go(T - 4, up, f2, res + 4 * HCD, rs + 4 * HC, wn, out + 4 * E, st);
  }
  constexpr int G = SENKOU_HCM_G, NB = (E + HCM_R * G - 1) / (HCM_R * G);
  switch (T) {
    case 1: k_hc_mix_q4<1, G><<<NB, 128 * G, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 2: k_hc_mix_q4<2, G><<<NB, 128 * G, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 3: k_hc_mix_q4<3, G><<<NB, 128 * G, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 4: k_hc_mix_q4<4, G><<<NB, 128 * G, 0, st>>>(up, fin, res, rs, wn, out); break;
  }
  return true;
}
#ifndef SENKOU_LITE  // M6: プロトタイプでは重い起動関数を外してビルドを速くする
template <int F>
inline void launch_hc_mix_f(int T, QW up, const HcFin& fin, const float* res, const float* rs, const float* wn, float* out, cudaStream_t st) {
  switch (T) {
    case 1: k_hc_mix<F, 1><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 2: k_hc_mix<F, 2><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 3: k_hc_mix<F, 3><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 4: k_hc_mix<F, 4><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 5: k_hc_mix<F, 5><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
    case 6: k_hc_mix<F, 6><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
    // Q4F の T = 7 は ptxas がどの上限でも 8 B のスタックに退避する（3B: 上限 51〜85 で 4〜12 B、(256, 2) の 118 レジスタでだけ 0）。
    // T = 8 の版（48 レジスタ、退避 0）で回す。8 行目は TMAX 行ぶん確保した作業域（part / lo / res / rs / out）の使わない行
    case 7:
      if constexpr (F == FMT_Q4F) k_hc_mix<F, 8><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out);
      else k_hc_mix<F, 7><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out);
      break;
    case 8: k_hc_mix<F, 8><<<E / HC_MIX_OPB, HC_MIX_NT, 0, st>>>(up, fin, res, rs, wn, out); break;
  }
}
// pre: launch_hc_pre に渡した SegList（down が先頭 LR 行、inject があれば続く）。part は launch_hc_pre の出力
inline void launch_hc_mix(int T, QW up, const SegList& pre, const float* part, float* lo, float* inj, const float* res, const float* rs,
                          const float* wn, float* out, cudaStream_t st) {
  const HcFin fin{part, pre.rows, LR, 1.0f / HC, lo, pre.rows > LR ? inj : nullptr};
  if (hc_mix_s_go(T, up, fin, res, rs, wn, out, st)) return;  // 0067
  if (hc_mix_q4_go(T, up, fin, res, rs, wn, out, st)) return;
  if (up.fmt == FMT_Q8_0) launch_hc_mix_f<FMT_Q8_0>(T, up, fin, res, rs, wn, out, st);
  else if (up.fmt == FMT_Q4F) launch_hc_mix_f<FMT_Q4F>(T, up, fin, res, rs, wn, out, st);
#ifdef SENKOU_ARCH_35B
  else if (up.fmt == FMT_Q6_K) launch_hc_mix_f<FMT_Q6_K>(T, up, fin, res, rs, wn, out, st);  // 0059: 本体の hc_*_up
  else if (up.fmt == FMT_Q5_K) launch_hc_mix_f<FMT_Q5_K>(T, up, fin, res, rs, wn, out, st);  // 内蔵 MTP
  else if (up.fmt == FMT_BF16) launch_hc_mix_f<FMT_BF16>(T, up, fin, res, rs, wn, out, st);  // 0060: HF の BF16
  else if (up.fmt == FMT_Q4_K) launch_hc_mix_f<FMT_Q4_K>(T, up, fin, res, rs, wn, out, st);  // 0069
#endif
  else { fprintf(stderr, "senkou: hc_mix: unsupported format %s\n", fmt_name(up.fmt)); exit(1); }
}
#endif  // SENKOU_LITE

// ---- M5: hc_pre + hc_mix を 1 回の起動で。ブロック b（< 84 = 21 × 4）が hc_pre のブロック (b % 21, b / 21) の仕事をし、部分和を書いて
// グリッド全体の同期。そのあとブロック b < 80 が hc_mix のブロック b の仕事をする。hc_mix の重み（up）は同期の前に読み出しを出しておく（PFU = 1）。
// 計算の順番は k_hc_pre + k_hc_mix と同じ（値はビット単位で同じ）。
// M7: 前の版の自前のスピンバリア（atomic のカウンタ + 世代）は、全ブロックが同時に常駐する保証がない通常の起動で待ち合わせていた（
// 占有率の見積もりが合っていても、他のカーネルと並ぶと先に終われないブロックが出てデッドロックし得る）。
// cudaLaunchCooperativeKernel（全ブロックの同時常駐をドライバが保証）+ cooperative_groups の grid.sync() に置き換えた。
// 協調起動に対応しない・常駐できる数が足りないときは呼び出し側が既定の 2 カーネル（hc_pre + hc_mix）に戻す
struct HcBar { unsigned* cnt; unsigned* gen; };  // 前の版の引数の形を残す（使わない）
__device__ __forceinline__ float hc_fin_val_cg(const float* part, int t, int r) {
  const float* p = part + (size_t)t * HC_PART_LD + r;
  constexpr size_t S = (size_t)TMAX * HC_PART_LD;
  return ((__ldcg(p) + __ldcg(p + S)) + __ldcg(p + 2 * S)) + __ldcg(p + 3 * S);
}
constexpr int HC_F_NB_PRE_X = (LR + HC + HC_PRE_RPB - 1) / HC_PRE_RPB;  // 21
constexpr int HC_F_NB = HC_F_NB_PRE_X * HC;                              // 84
static_assert(HC_MIX_NT == 256 && E / HC_MIX_OPB <= HC_F_NB, "hc_fused の形");
template <int F1, int F2, int FU, int T>
__global__ void __launch_bounds__(256, 2) k_hc_fused(const HcPreArgs a, QW up, const HcFin fin, const float* __restrict__ wn,
                                                     float* __restrict__ out) {
  extern __shared__ float4 xs[];  // pre: [T][E/4]、mix: [T][LR/4]
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F1, F2>::v];
  __shared__ float rs[TMAX];
  constexpr int CH = Dec<F1>::CH, NCH = E / CH, LD4 = E / 4;
  static_assert(Dec<F2>::CH == CH, "F1 と F2 のチャンクの長さが違う");
  const Tabs tb = tabs_setup<F1, F2>(tbuf);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  // ---- mix の重みの読み出しを先に出す
  constexpr int UCH = Dec<FU>::CH, UNS = UCH / 4, UNPL = (LR / UCH) / 2;
  const bool mixb = blockIdx.x < E / HC_MIX_OPB;
  const int mn = blockIdx.x * HC_MIX_OPB + wid * 4 + (lane >> 3), mc = (lane >> 1) & 3, mhalf = lane & 1;
  Dec<FU> du[UNPL];
#ifndef SENKOU_HCF_LATE
#define SENKOU_HCF_LATE 1
#endif
  if (mixb && !SENKOU_HCF_LATE) {
#pragma unroll
    for (int i = 0; i < UNPL; i++) du[i].load(up, (size_t)(mc * E + mn), mhalf * UNPL + i);
  }
  // ---- pre（k_hc_pre と同じ）
  {
    const int c = blockIdx.x / HC_F_NB_PRE_X, bx = blockIdx.x - c * HC_F_NB_PRE_X;
    const float* res = a.res + (size_t)c * E;
    const int gr = bx * HC_PRE_RPB + wid * 2 + (lane >> 4), hl = lane & 15;
    const bool ok = gr < a.rows_total;
    const int grc = ok ? gr : a.rows_total - 1;
    int si = 0;
    while (si + 1 < a.nseg && grc >= a.segs[si + 1].row_begin) si++;
    const Seg& sg = a.segs[si];
    const size_t r = (size_t)(grc - sg.row_begin);
    constexpr int NQ = (LD4 + 255) / 256;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    constexpr int NPL = NCH / 16;
    const bool f1 = grc < a.split;
    Dec<F1> d[NPL];
    if (f1) {
#pragma unroll
      for (int i = 0; i < NPL; i++) d[i].load(sg.w, r, c * NCH + hl * NPL + i);
    }
    {
      float4 wv[NQ];
#pragma unroll
      for (int b = 0; b < NQ; b++) { const int q = threadIdx.x + 256 * b; if (q < LD4) wv[b] = ldg4f(a.wn + (size_t)c * E + q * 4); }
      stage_x<CH, T>(xs, LD4, XPlain{res, HCD}, 0, E);
      __syncthreads();
      for (int t = wid; t < T; t += nw) {
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < E / 128; k++) {
          const int q = lane + 32 * k;
          const float4 v = xs[t * LD4 + xs_pos<CH>(q / (CH / 4), q % (CH / 4))];
          ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_sum(ss);
        if (lane == 0) rs[t] = 1.0f / sqrtf(ss / (float)E + EPS);
      }
      __syncthreads();
      if (bx == 0 && a.rs_out && threadIdx.x < T) __stcg(a.rs_out + threadIdx.x * HC + c, rs[threadIdx.x]);
#pragma unroll
      for (int b = 0; b < NQ; b++) {
        const int q = threadIdx.x + 256 * b;
        if (q < LD4) {
          const float4 w = wv[b];
#pragma unroll
          for (int t = 0; t < T; t++) {
            float4& x = xs[t * LD4 + xs_pos<CH>(q / (CH / 4), q % (CH / 4))];
            const float s = rs[t];
            x = make_float4((x.x * s) * w.x, (x.y * s) * w.y, (x.z * s) * w.z, (x.w * s) * w.w);
          }
        }
      }
    }
    __syncthreads();
    if (f1) {
#pragma unroll
      for (int i = 0; i < NPL; i++) chunk_fma<F1, T>(d[i], tb, xs, LD4, hl * NPL + i, acc);
    } else {
#pragma unroll
      for (int i = 0; i < NPL; i++) {
        Dec<F2> e;
        e.load(sg.w, r, c * NCH + hl * NPL + i);
        chunk_fma<F2, T>(e, tb, xs, LD4, hl * NPL + i, acc);
      }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      acc[t] = v;
    }
    if (ok && hl == 0) {
#pragma unroll
      for (int t = 0; t < T; t++) __stcg(a.part + ((size_t)c * TMAX + t) * HC_PART_LD + gr, acc[t]);
    }
  }
  if (mixb && SENKOU_HCF_LATE) {  // 先読みをバリアの直前に（pre のあいだレジスタを持たない）
#pragma unroll
    for (int i = 0; i < UNPL; i++) du[i].load(up, (size_t)(mc * E + mn), mhalf * UNPL + i);
  }
  __threadfence();
  cooperative_groups::this_grid().sync();
  if (!mixb) return;
  // ---- mix（k_hc_mix と同じ。部分和と rs は他のブロックが書いたので ld.cg）
  const int n = mn, c = mc, half = mhalf;
  float4* xm = xs;
  float rv[T], sv[T];
  const float wv = __ldg(wn + c * E + n);
#pragma unroll
  for (int t = 0; t < T; t++) { rv[t] = a.res[((size_t)t * HC + c) * E + n]; sv[t] = __ldcg(a.rs_out + t * HC + c); }
  for (int i = threadIdx.x; i < T * (LR / 4); i += blockDim.x) {
    const int t = i / (LR / 4), q = i - t * (LR / 4);
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { const float x = hc_fin_val_cg(fin.part, t, q * 4 + k) * fin.alpha; v[k] = siluf_(x); }
    xm[t * (LR / 4) + xs_pos<UCH>(q / UNS, q % UNS)] = make_float4(v[0], v[1], v[2], v[3]);
    if (blockIdx.x == 0 && fin.lo) *(float4*)(fin.lo + (size_t)t * LR + q * 4) = make_float4(v[0], v[1], v[2], v[3]);
  }
  if (blockIdx.x == 0 && fin.inj)
    for (int i = threadIdx.x; i < T * (fin.rows - fin.lr); i += blockDim.x) {
      const int nj = fin.rows - fin.lr, t = i / nj, j = i - t * nj;
      fin.inj[t * HC + j] = hc_fin_val_cg(fin.part, t, fin.lr + j);
    }
  __syncthreads();
  const Tabs tbg = tabs_global();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
#pragma unroll
  for (int i = 0; i < UNPL; i++) chunk_fma<FU, T>(du[i], tbg, xm, LR / 4, half * UNPL + i, acc);
#pragma unroll
  for (int t = 0; t < T; t++) {
    const float v = acc[t] + __shfl_xor_sync(0xffffffffu, acc[t], 1);
    const float xn = (rv[t] * sv[t]) * wv;
    const float g = xn * sigmoidf_(v);
    const float g1 = __shfl_down_sync(0xffffffffu, g, 2), g2 = __shfl_down_sync(0xffffffffu, g, 4), g3 = __shfl_down_sync(0xffffffffu, g, 6);
    if ((lane & 7) == 0) out[(size_t)t * E + n] = (((g + g1) + g2) + g3) * (1.0f / HC);
  }
}
// 使えるか（協調起動に対応し、全ブロックが同時に常駐できるか）。形式の組と T ごとに 1 回だけ数える。
// 起動に失敗したら（グラフの取り込み中の非対応など）以後は使わない
template <int F1, int F2, int FU, int T>
inline bool hc_fused_go(const HcPreArgs& a, QW up, const HcFin& fin, const float* wn, float* out, cudaStream_t st) {
  static int ok = -1;
  const int smem = T * E * 4;
  const void* kern = (const void*)k_hc_fused<F1, F2, FU, T>;
  if (ok < 0) {
    int dev = 0, coop = 0, nb = 0;
    ok = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop &&
        smem_try_prepare(kern, smem) && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, 256, smem) == cudaSuccess)
      ok = nb * n_sm() >= HC_F_NB ? 1 : 0;
    if (!ok) fprintf(stderr, "senkou: --hc-fused: cooperative launch unavailable for T=%d (coop %d, %d blocks/SM); using hc_pre + hc_mix\n", T, coop, nb);
  }
  if (!ok) return false;
  HcPreArgs a_ = a; QW up_ = up; HcFin fin_ = fin; const float* wn_ = wn; float* out_ = out;
  void* args[] = {(void*)&a_, (void*)&up_, (void*)&fin_, (void*)&wn_, (void*)&out_};
  const cudaError_t e = cudaLaunchCooperativeKernel(kern, dim3(HC_F_NB), dim3(256), args, (size_t)smem, st);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    fprintf(stderr, "senkou: --hc-fused: cooperative launch failed (%s); using hc_pre + hc_mix\n", cudaGetErrorString(e));
    ok = 0;
    return false;
  }
  return true;
}
// 高速モードの形（down / up が Q4F、inject が F32 か Q4F）だけ。使えなければ false（呼び出し側が 2 回の起動に戻す）
#ifndef SENKOU_LITE  // M6: プロトタイプでは重い起動関数を外してビルドを速くする
inline bool launch_hc_fused(int T, const SegList& L, const float* res, const float* wn, float* rs_out, float* part, QW up, float* lo, float* inj,
                            float* out, const HcBar& /*bar（M7: 使わない）*/, cudaStream_t st) {
  if (L.rows > HC_PART_LD || L.rows > HC_F_NB_PRE_X * HC_PRE_RPB || L.f1 != FMT_Q4F || up.fmt != FMT_Q4F) return false;
  HcPreArgs a{L.d, L.n, L.rows, L.split, res, wn, rs_out, part};
  const HcFin fin{part, L.rows, LR, 1.0f / HC, lo, L.rows > LR ? inj : nullptr};
#define SENKOU_HF(A, B) if (L.f2 == B) { switch (T) { \
    case 1: return hc_fused_go<A, B, FMT_Q4F, 1>(a, up, fin, wn, out, st); case 2: return hc_fused_go<A, B, FMT_Q4F, 2>(a, up, fin, wn, out, st); \
    case 3: return hc_fused_go<A, B, FMT_Q4F, 3>(a, up, fin, wn, out, st); case 4: return hc_fused_go<A, B, FMT_Q4F, 4>(a, up, fin, wn, out, st); \
    default: return false; } }  /* T ≥ 5 は 128 レジスタに収まらず退避するので 2 回の起動 */
  SENKOU_HF(FMT_Q4F, FMT_F32) SENKOU_HF(FMT_Q4F, FMT_Q4F)
#undef SENKOU_HF
  return false;
}
#endif  // SENKOU_LITE

// ---------------------------------------------------------------- GDN（build_layer_attn_linear + build_delta_net_autoregressive）
// 1 ブロック = v ヘッド 1 個、512 スレッド（16 warp × v の列 8 本、lane は k の 4 行）。
// 状態 S（ggml の [S_v(k), S_v(v), H] = S[h][j][i]）は確定済みの値だけを持つ。通しの始めに、前の通しの記録の先頭 n_pend 件を当てて確定し、
// そのあと今の T トークンを S の写し（レジスタ）で進めて出力する（S は書かない）。記録は次の通しで採用数ぶんだけ当てる
struct GdnArgs {
  float* S;            // [48][128][128]
  const float* ring;   // [16][QKV]（W_qkv の出力、位置で引く）
  const float* z;      // [T][VD]
  const float* ab;     // [T][2][48]（alpha | beta の生の値）
  const float* conv_w; // [QKV][4]
  const float* dt;     // [48]
  const float* ssm_a;  // [48]
  const float* norm_w; // [128]
  float* log;          // [TMAX][48][LOGW]
  float* out;          // [T][VD]
};
template <int T>
__global__ void __launch_bounds__(512) k_gdn(GdnArgs a, const Round* __restrict__ R) {
  __shared__ float sq[DS], sk[DS], sv[DS], so[DS], red[16];
  __shared__ float sgb[2];
  const int h = blockIdx.x, kh = h % NKH;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int p0 = R->p0, n_pend = R->n_pend;
  float* Sh = a.S + (size_t)h * DS * DS;
  float4 s[8];
#pragma unroll
  for (int jj = 0; jj < 8; jj++) s[jj] = *(const float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4);

  // 1) 前の通しで採用されたトークンを確定
  for (int i = 0; i < n_pend; i++) {
    const float* L = a.log + ((size_t)i * NVH + h) * LOGW;
    if (threadIdx.x < DS) { sk[threadIdx.x] = L[threadIdx.x]; sv[threadIdx.x] = L[DS + threadIdx.x]; }
    if (threadIdx.x < 2) sgb[threadIdx.x] = L[2 * DS + threadIdx.x];
    __syncthreads();
    const float eg = expf(sgb[0]), beta = sgb[1];
    const float4 k4 = *(const float4*)(sk + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      float4 v = s[jj];
      v.x *= eg; v.y *= eg; v.z *= eg; v.w *= eg;
      const float skv = warp_sum(v.x * k4.x + v.y * k4.y + v.z * k4.z + v.w * k4.w);
      const float d = (sv[wid * 8 + jj] - skv) * beta;
      v.x += k4.x * d; v.y += k4.y * d; v.z += k4.z * d; v.w += k4.w * d;
      s[jj] = v;
    }
    __syncthreads();
  }
  if (n_pend > 0) {
#pragma unroll
    for (int jj = 0; jj < 8; jj++) *(float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4) = s[jj];
  }

  // 2) 今の T トークン
  const float qscale = 1.0f / sqrtf((float)DS);
  for (int t = 0; t < T; t++) {
    const int pos = p0 + t;
    // conv1d（ggml_ssm_conv: out = Σ_k w[k]·in[t + k]、in の最後が今のトークン）+ silu
    if (threadIdx.x < 3 * DS) {
      const int part = threadIdx.x / DS, d = threadIdx.x % DS;
      const int ch = part == 0 ? kh * DS + d : part == 1 ? NKH * DS + kh * DS + d : 2 * NKH * DS + h * DS + d;
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int pp = pos - 3 + k;
        const float xv = pp >= 0 ? a.ring[(size_t)(pp & (GDN_RING - 1)) * QKV + ch] : 0.f;
        acc += xv * a.conv_w[(size_t)ch * 4 + k];
      }
      const float y = siluf_(acc);
      (part == 0 ? sq : part == 1 ? sk : sv)[d] = y;
    }
    if (threadIdx.x == 0) {
      // g = softplus(alpha + dt_bias) · ssm_a、β = sigmoid(beta)
      const float al = a.ab[(size_t)t * 2 * NVH + h] + a.dt[h];
      const float sp = al > 20.0f ? al : logf(1.0f + expf(al));
      sgb[0] = sp * a.ssm_a[h];
      sgb[1] = sigmoidf_(a.ab[(size_t)t * 2 * NVH + NVH + h]);
    }
    __syncthreads();
    // L2 norm（build_gdn_l2_norm = rms_norm(x, eps/n) · 1/√n）: warp 0 が q、warp 1 が k
    if (wid < 2) {
      float* v = wid == 0 ? sq : sk;
      float x4[4], ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; e++) { x4[e] = v[lane * 4 + e]; ss += x4[e] * x4[e]; }
      ss = warp_sum(ss);
      const float scale = 1.0f / sqrtf(ss / (float)DS + EPS / (float)DS);
      const float inv = 1.0f / sqrtf((float)DS);
#pragma unroll
      for (int e = 0; e < 4; e++) v[lane * 4 + e] = (x4[e] * scale) * inv;
    }
    __syncthreads();
    // 記録（次の通しで確定するため）
    float* L = a.log + ((size_t)t * NVH + h) * LOGW;
    if (threadIdx.x < DS) { L[threadIdx.x] = sk[threadIdx.x]; L[DS + threadIdx.x] = sv[threadIdx.x]; }
    if (threadIdx.x < 2) L[2 * DS + threadIdx.x] = sgb[threadIdx.x];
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
    // RMSNorm(128)·w · sigmoid(z)（build_norm_gated）
    if (wid < 4) {
      const int j = threadIdx.x;
      const float o = so[j];
      float ss = warp_sum(o * o);
      if (lane == 0) red[wid] = ss;
      asm volatile("bar.sync 1, 128;");
      ss = ((red[0] + red[1]) + red[2]) + red[3];
      const float scale = 1.0f / sqrtf(ss / (float)DS + EPS);
      const float nv = (o * scale) * a.norm_w[j];
      const float gz = sigmoidf_(a.z[(size_t)t * VD + h * DS + j]);
      a.out[(size_t)t * VD + h * DS + j] = nv * gz;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- full attention（build_layer_attn）
// 射影の出力: qf [T][NH·2·HD]（ヘッドごとに q 256 | gate 256）、kv [T][2·NKV·HD]（k | v）、ix [T][IDX_H·IDX_D + IDX_D]（indexer q | k）
struct AttnCache {
  float* K;   // [ctx][NKV][HD]（kv16 なら __half）
  float* V;   // [ctx][NKV][HD]（kv16 なら __half）
  float* IK;  // [ctx][IDX_D]（indexer の生の k）
  float* IP;  // [ctx/4][IDX_D]（塊の k: RMSNorm + RoPE 済み）
  int ctx;
  int kv16;   // 0067 wave4 --kv-fp16: K / V を fp16 で持つ（ポインタの型は float* のまま。要素の単位で進めるのは kv_at）
};
// 0067 wave4: K / V の基底から elems 要素先（kv16 なら half の要素）
__host__ __device__ __forceinline__ float* kv_at(float* base, size_t elems, int kv16) {
  return kv16 ? (float*)((__half*)base + elems) : base + elems;
}
__device__ __forceinline__ void kv_st(float* base, size_t i, float v, int kv16) {
  if (kv16) ((__half*)base)[i] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));  // pf_h2sat と同じ飽和
  else base[i] = v;
}
// 8 要素（i は 8 の倍数）
__device__ __forceinline__ void kv_ld8(const float* base, size_t i, int kv16, float (&o)[8]) {
  if (kv16) {
    const uint4 u = *(const uint4*)((const __half*)base + i);
    const __half2* h = (const __half2*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) { const float2 f = __half22float2(h[e]); o[2 * e] = f.x; o[2 * e + 1] = f.y; }
  } else {
    const float4 a = *(const float4*)(base + i), b = *(const float4*)(base + i + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
  }
}
// 4 要素（i は 4 の倍数）
__device__ __forceinline__ float4 kv_ld4(const float* base, size_t i, int kv16) {
  if (kv16) {
    const uint2 u = *(const uint2*)((const __half*)base + i);
    const float2 a = __half22float2(*(const __half2*)&u.x), b = __half22float2(*(const __half2*)&u.y);
    return make_float4(a.x, a.y, b.x, b.y);
  }
  return *(const float4*)(base + i);
}
struct AttnW {
  const float* q_norm; const float* k_norm;   // [HD]
  const float* iq_norm; const float* ik_norm; // [IDX_D]
};
// 1 ブロック（256 スレッド）で (ヘッド, トークン) 1 組。h < NH: q、NH..NH+1: k と v、NH+2..NH+5: indexer の q、NH+6: indexer の k と塊
__global__ void __launch_bounds__(256) k_attn_prep(const float* __restrict__ qf, const float* __restrict__ kv, const float* __restrict__ ix,
                                                   AttnW w, AttnCache C, float* __restrict__ qbuf, float* __restrict__ iqbuf,
                                                   const Round* __restrict__ R, RopeP rp, int T, int use_idx) {
  __shared__ float buf[HD], red[8];
  const int hh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const int pos = R->p0 + t;
  if (t >= T) return;
  if (hh < NH + NKV) {
    const bool isq = hh < NH;
    const float x = isq ? qf[(size_t)t * NH * 2 * HD + hh * 2 * HD + d] : kv[(size_t)t * 2 * NKV * HD + (hh - NH) * HD + d];
    float y = rms_1(x, isq ? w.q_norm : w.k_norm, HD, red);
    buf[d] = y;
    __syncthreads();
    if (d < ROT) {
      int p4[4] = {pos, pos, pos, pos};
      float c, s;
      rope_cs(p4, d % (ROT / 2), rp.sec, rp.theta_scale, c, s);
      y = d < ROT / 2 ? buf[d] * c - buf[d + ROT / 2] * s : buf[d - ROT / 2] * s + buf[d] * c;
    }
    if (isq) qbuf[((size_t)t * NH + hh) * HD + d] = y;
    else {
      const int j = hh - NH;
      kv_st(C.K, ((size_t)pos * NKV + j) * HD + d, y, C.kv16);
      kv_st(C.V, ((size_t)pos * NKV + j) * HD + d, kv[(size_t)t * 2 * NKV * HD + NKV * HD + j * HD + d], C.kv16);
    }
    return;
  }
  if (!use_idx) return;
  // indexer は 128 次元。block_sum は全員が通る必要があるので、d >= 128 のスレッドも return しない
  const int ih = hh - NH - NKV;
  if (ih < IDX_H) {
    const float x = d < IDX_D ? ix[(size_t)t * (IDX_H + 1) * IDX_D + ih * IDX_D + d] : 0.f;
    const float ss = block_sum(x * x, red);
    const float scale = 1.0f / sqrtf(ss / (float)IDX_D + EPS);
    float y = d < IDX_D ? (x * scale) * w.iq_norm[d] : 0.f;
    if (d < IDX_D) buf[d] = y;
    __syncthreads();
    if (d < ROT) {
      int p4[4] = {pos, pos, pos, pos};
      float c, s;
      rope_cs(p4, d % (ROT / 2), rp.sec, rp.theta_scale, c, s);
      y = d < ROT / 2 ? buf[d] * c - buf[d + ROT / 2] * s : buf[d - ROT / 2] * s + buf[d] * c;
    }
    if (d < IDX_D) iqbuf[((size_t)t * IDX_H + ih) * IDX_D + d] = y;
    return;
  }
  // indexer の k: 生の値を残し、位置で塊が完成したら（(pos+1) % 4 == 0）塊の k を作る
  const float* kraw = ix + (size_t)t * (IDX_H + 1) * IDX_D + IDX_H * IDX_D;
  if (d < IDX_D) C.IK[(size_t)pos * IDX_D + d] = kraw[d];
  if ((pos + 1) % IDX_CR) return;
  const int b = (pos + 1) / IDX_CR - 1;
  float m[IDX_CR];
#pragma unroll
  for (int e = 0; e < IDX_CR; e++) {
    const int pe = b * IDX_CR + e, te = pe - R->p0;  // 同じ通しの位置は ix から（他のブロックが書く IK を読まない）
    m[e] = d < IDX_D ? (te >= 0 ? ix[(size_t)te * (IDX_H + 1) * IDX_D + IDX_H * IDX_D + d] : C.IK[(size_t)pe * IDX_D + d]) : 0.f;
  }
  // qwen4exp.cpp: pooled = Σ slice（順に足す）× 1/r → rms_norm·k_norm → rope（位置 = 塊の先頭 b·r）
  const float x = (((m[0] + m[1]) + m[2]) + m[3]) * (1.0f / IDX_CR);
  const float ss = block_sum(x * x, red);
  const float scale = 1.0f / sqrtf(ss / (float)IDX_D + EPS);
  float y = d < IDX_D ? (x * scale) * w.ik_norm[d] : 0.f;
  if (d < IDX_D) buf[d] = y;
  __syncthreads();
  if (d < ROT) {
    const int bp = b * IDX_CR;
    int p4[4] = {bp, bp, bp, bp};
    float c, s;
    rope_cs(p4, d % (ROT / 2), rp.sec, rp.theta_scale, c, s);
    y = d < ROT / 2 ? buf[d] * c - buf[d + ROT / 2] * s : buf[d - ROT / 2] * s + buf[d] * c;
  }
  if (d < IDX_D) C.IP[(size_t)b * IDX_D + d] = y;
}

// QSA の選択（build_qsa_top_k）: 位置 q までに完成した塊の数 nb = (q+1)/4 が 512 以下なら全部見る（cnt = −1）。
// 超えたら、点数 Σ_h relu(q_h · k_b) の上位 512 塊（同点は番号の小さい方）の 4 位置と、端数の塊の位置（常に見る）だけを見る。
// 動的共有メモリ: (ctx / 4) × float
__global__ void __launch_bounds__(1024) k_idx_select(const float* __restrict__ iq, const float* __restrict__ IP, int* __restrict__ lst_out,
                                                     int* __restrict__ cnt_out, const Round* __restrict__ R) {
  extern __shared__ float scs[];
  __shared__ float qs[IDX_H * IDX_D];
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int q = R->p0 + t;
  const int nb = (q + 1) / IDX_CR;
  if (nb <= IDX_NB) { if (tid == 0) cnt_out[t] = -1; return; }
  for (int i = tid; i < IDX_H * IDX_D; i += blockDim.x) qs[i] = iq[(size_t)t * IDX_H * IDX_D + i];
  __syncthreads();
  for (int b = wid; b < nb; b += blockDim.x >> 5) {
    const float* kb = IP + (size_t)b * IDX_D;
    float k4[4];
#pragma unroll
    for (int e = 0; e < 4; e++) k4[e] = kb[lane + 32 * e];
    float tot = 0.f;
#pragma unroll
    for (int h = 0; h < IDX_H; h++) {
      float a = 0.f;
#pragma unroll
      for (int e = 0; e < 4; e++) a += qs[h * IDX_D + lane + 32 * e] * k4[e];
      a = warp_sum(a);
      tot = h == 0 ? fmaxf(a, 0.f) : tot + fmaxf(a, 0.f);
    }
    if (lane == 0) scs[b] = tot;
  }
  __syncthreads();
  // 基数選択（値は 0 以上なので float のビット列の大小 = 値の大小）
  if (tid == 0) { s_prefix = 0u; s_need = IDX_NB; }
  uint32_t hmask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t pre = s_prefix;
    for (int b = tid; b < nb; b += blockDim.x) {
      const uint32_t u = __float_as_uint(scs[b]);
      if ((u & hmask) == pre) atomicAdd(&hist[(u >> shift) & 255u], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int cum = 0; const int need = s_need;
      for (int bin = 255; bin >= 0; bin--) {
        if (cum + hist[bin] >= need) { s_prefix = pre | ((uint32_t)bin << shift); s_need = need - cum; break; }
        cum += hist[bin];
      }
    }
    hmask |= 255u << shift;
    __syncthreads();
  }
  const uint32_t thr = s_prefix;
  // 選んだ塊に印（scs を −1 に。値は 0 以上なので区別できる）。同点は番号の小さい順に need 個
  for (int b = tid; b < nb; b += blockDim.x) if (__float_as_uint(scs[b]) > thr) scs[b] = -1.f;
  __syncthreads();
  if (tid == 0) {
    int left = s_need;
    for (int b = 0; b < nb && left > 0; b++) if (scs[b] >= 0.f && __float_as_uint(scs[b]) == thr) { scs[b] = -1.f; left--; }
  }
  __syncthreads();
  // 位置の一覧（塊の昇順）。1 warp で順に詰める
  int* lst = lst_out + (size_t)t * IDX_LST;
  if (wid == 0) {
    int base = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
      const int b = b0 + lane;
      const bool sel = b < nb && scs[b] < 0.f;
      const uint32_t m = __ballot_sync(0xffffffffu, sel);
      if (sel) {
        const int r = base + __popc(m & ((1u << lane) - 1));
        for (int e = 0; e < IDX_CR; e++) lst[r * IDX_CR + e] = b * IDX_CR + e;
      }
      base += __popc(m);
    }
    const int tail0 = nb * IDX_CR;
    for (int p = tail0 + lane; p <= q; p += 32) lst[IDX_NB * IDX_CR + (p - tail0)] = p;
    if (lane == 0) cnt_out[t] = IDX_NB * IDX_CR + (q + 1 - tail0);
  }
}

// attention 本体: 1 ブロック（256 スレッド = 8 warp）で (q ヘッド, トークン)。warp が位置を分け持ち、オンラインの softmax を最後に合わせる。
// 出力 = attn · sigmoid(gate)（qwen4exp.cpp: cur = cur * sigmoid(gate)）
template <bool KV16>
__global__ void __launch_bounds__(256) k_attn_t(const float* __restrict__ qbuf, const float* __restrict__ qf, AttnCache C,
                                              const int* __restrict__ lst, const int* __restrict__ cnt, float* __restrict__ out,
                                              const Round* __restrict__ R, int T) {
  __shared__ float sm[8], sl[8], so[8][HD];
  const int h = blockIdx.x, t = blockIdx.y;
  if (t >= T) return;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int q = R->p0 + t, j = h / GQA;
  const int lc = cnt ? cnt[t] : -1;
  const int* L = lc >= 0 ? lst + (size_t)t * IDX_LST : nullptr;
  const int n = lc >= 0 ? lc : q + 1;
  const float scale = 1.0f / sqrtf((float)HD);
  float qv[8];
  {
    const float4 a = *(const float4*)(qbuf + ((size_t)t * NH + h) * HD + lane * 8);
    const float4 b = *(const float4*)(qbuf + ((size_t)t * NH + h) * HD + lane * 8 + 4);
    qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w; qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
  }
  float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
  for (int e = 0; e < 8; e++) acc[e] = 0.f;
  for (int i = wid; i < n; i += 8) {
    const int p = L ? L[i] : i;
    if constexpr (!KV16) {  // 前（0066）と同じ本文（ptxas の FMA のまとめ方まで同じにして、fp32 の値をビット一致に保つ）
    const float* kr = C.K + ((size_t)p * NKV + j) * HD + lane * 8;
    const float4 a = *(const float4*)kr, b = *(const float4*)(kr + 4);
    float sdot = qv[0] * a.x + qv[1] * a.y + qv[2] * a.z + qv[3] * a.w + qv[4] * b.x + qv[5] * b.y + qv[6] * b.z + qv[7] * b.w;
    sdot = warp_sum(sdot) * scale;
    const float mn = fmaxf(m, sdot);
    const float cf = expf(m - mn), pw = expf(sdot - mn);
    l = l * cf + pw;
    const float* vr = C.V + ((size_t)p * NKV + j) * HD + lane * 8;
    const float4 va = *(const float4*)vr, vb = *(const float4*)(vr + 4);
    acc[0] = acc[0] * cf + pw * va.x; acc[1] = acc[1] * cf + pw * va.y; acc[2] = acc[2] * cf + pw * va.z; acc[3] = acc[3] * cf + pw * va.w;
    acc[4] = acc[4] * cf + pw * vb.x; acc[5] = acc[5] * cf + pw * vb.y; acc[6] = acc[6] * cf + pw * vb.z; acc[7] = acc[7] * cf + pw * vb.w;
    m = mn;
    } else {  // 0067 wave4: fp16 の K / V（16 B ずつ）
    const size_t ko = ((size_t)p * NKV + j) * HD + lane * 8;
    float kk[8], vv[8];
    kv_ld8(C.K, ko, 1, kk);
    kv_ld8(C.V, ko, 1, vv);  // 0067 wave4: V も先に出す（fp16 では 16 B ずつ）
    // 式の形は前（fp32 の float4 版）と同じにする（FMA のまとめ方が変わると fp32 の値が 1 ulp ずれる）
    float sdot = qv[0] * kk[0] + qv[1] * kk[1] + qv[2] * kk[2] + qv[3] * kk[3] + qv[4] * kk[4] + qv[5] * kk[5] + qv[6] * kk[6] + qv[7] * kk[7];
    sdot = warp_sum(sdot) * scale;
    const float mn = fmaxf(m, sdot);
    const float cf = expf(m - mn), pw = expf(sdot - mn);
    l = l * cf + pw;
    acc[0] = acc[0] * cf + pw * vv[0]; acc[1] = acc[1] * cf + pw * vv[1]; acc[2] = acc[2] * cf + pw * vv[2]; acc[3] = acc[3] * cf + pw * vv[3];
    acc[4] = acc[4] * cf + pw * vv[4]; acc[5] = acc[5] * cf + pw * vv[5]; acc[6] = acc[6] * cf + pw * vv[6]; acc[7] = acc[7] * cf + pw * vv[7];
    m = mn;
    }
  }
  if (lane == 0) { sm[wid] = m; sl[wid] = l; }
#pragma unroll
  for (int e = 0; e < 8; e++) so[wid][lane * 8 + e] = acc[e];
  __syncthreads();
  const int d = threadIdx.x;
  float M = -INFINITY;
  for (int w = 0; w < 8; w++) M = fmaxf(M, sm[w]);
  float Ls = 0.f, O = 0.f;
  for (int w = 0; w < 8; w++) {
    if (sm[w] == -INFINITY) continue;
    const float f = expf(sm[w] - M);
    Ls += sl[w] * f; O += so[w][d] * f;
  }
  const float g = qf[(size_t)t * NH * 2 * HD + h * 2 * HD + HD + d];
  out[((size_t)t * NH + h) * HD + d] = (O / Ls) * sigmoidf_(g);
}

// ---------------------------------------------------------------- MoE（build_moe_ffn: softmax → top-10 → 重みを和で割る、+ 共有エキスパート）
// 和集合の表: T トークンの選んだエキスパートを番号の昇順に 1 回ずつ並べ、各トークンの k 番目の選択がどの番号か
struct MoeSched {
  int n_u;
  int ue[TMAX * TOPK];              // 和集合 u → エキスパート番号
  int umask[TMAX * TOPK];           // u を選んだトークンのビット
  int sel_u[TMAX * TOPK];           // [t][k] → u（k は確率の降順 = ggml の top-k の順）
  float sel_w[TMAX * TOPK];         // [t][k] → 重み
};
// 1 ブロック 512 スレッド。logits[t][512]。M4: トークン t を warp t が受け持つ（前は 512 スレッドで 1 トークンずつ、同期 30 回強 × T）。
// レーン l がエキスパート 32k + l（k = 0..15）を持ち、softmax の和は前の block_sum と同じ順（warp k の butterfly の和を k の順に）。
// 確率・選択（同点は番号の小さい方）・重みは前とビット単位で同じ
// M5: 和集合を意識した top-p（tau < 1 のときだけ。tau ≥ 1 は前と同じ命令列）。トークン t は正規化した top-10 の累積が tau（t = T−1 は tau_last）
// に達する最小の先頭（最低 mink 個）を「核」とし、全トークンの核の和集合 U を作る。各トークンは自分の top-10 ∩ U をすべて使い、重みを和 1 に戻す
// 0062: indep = 1 なら行ごとに独立（別の要求をまとめた decode。各行は T = 1 と同じ: 核の閾値は tau_last、他の行の核を足さない）
struct MoeTopP { float tau = 1.f, tau_last = 1.f; int mink = 4; int indep = 0; };
__global__ void __launch_bounds__(NEXP) k_moe_sched(const float* __restrict__ logits, MoeSched* __restrict__ S, int T, const MoeTopP P = MoeTopP{}) {
  __shared__ int sidx[16];
  __shared__ int selE[TMAX * TOPK];
  __shared__ float selW[TMAX * TOPK];
  __shared__ int used[NEXP];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  // M7: tail だけ（tau == 1、tau_last < 1）でも、T = 1（行は末尾だけ）でも、末尾の行に tau_last を当てる
  const bool tp = P.tau < 1.f || P.tau_last < 1.f;
  used[tid] = 0;
  __syncthreads();
  if (wid < T) {
    const int t = wid;
    constexpr int NK = NEXP / 32;
    float v[NK];
#pragma unroll
    for (int k = 0; k < NK; k++) v[k] = logits[(size_t)t * NEXP + 32 * k + lane];
    // softmax（ggml_soft_max: max を引いて exp、和で割る）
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
    // top-10（同点は番号の小さい方）
    float ws = 0.f;
    for (int kk = 0; kk < TOPK; kk++) {
      float bv = v[0]; int bi = lane;
#pragma unroll
      for (int k = 1; k < NK; k++) if (v[k] > bv) { bv = v[k]; bi = 32 * k + lane; }  // 同じ値なら k の小さい方（番号の小さい方）を残す
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) { selE[t * TOPK + kk] = bi; selW[t * TOPK + kk] = bv; if (!tp) atomicOr(&used[bi], 1 << t); }
      ws += bv;  // 前と同じ順（k = 0 から）
      if ((bi & 31) == lane) {
#pragma unroll
        for (int k = 0; k < NK; k++) if (32 * k + lane == bi) v[k] = -INFINITY;
      }
    }
    // weights / clamp(Σ weights, 6.103515625e-5)
    ws = fmaxf(ws, 6.103515625e-5f);
    __syncwarp();
    if (lane < TOPK) selW[t * TOPK + lane] = selW[t * TOPK + lane] / ws;
    if (tp) {  // 核（累積が tau に達する最小の先頭、最低 mink 個）だけを和集合に
      __syncwarp();
      if (lane == 0) {
        const float tau = (t == T - 1 || P.indep) ? P.tau_last : P.tau;
        float c = 0.f;
        for (int k = 0; k < TOPK; k++) {
          atomicOr(&used[selE[t * TOPK + k]], 1 << t);
          c += selW[t * TOPK + k];
          if (k + 1 >= P.mink && c >= tau) break;
        }
      }
    }
  }
  __syncthreads();
  if (tp) {
    // 自分の top-10 のうち U に入ったものをすべて使う（used が 0 の番号は 0 のまま。0 でない番号にビットを足すだけなので判定は競合しない）
    if (!P.indep && tid < T * TOPK && used[selE[tid]] != 0) atomicOr(&used[selE[tid]], 1 << (tid / TOPK));
    __syncthreads();
    if (wid < T && lane == 0) {
      const int t = wid;
      float s = 0.f;
      for (int k = 0; k < TOPK; k++) if (used[selE[t * TOPK + k]] & (1 << t)) s += selW[t * TOPK + k];
      const float inv = 1.0f / s;
      for (int k = 0; k < TOPK; k++) selW[t * TOPK + k] = (used[selE[t * TOPK + k]] & (1 << t)) ? selW[t * TOPK + k] * inv : 0.f;
    }
    __syncthreads();
  }
  // 和集合（番号の昇順）
  __shared__ int uidx[NEXP];
  const bool u = used[tid] != 0;
  const uint32_t bm = __ballot_sync(0xffffffffu, u);
  if (lane == 0) sidx[wid] = __popc(bm);
  __syncthreads();
  int base = 0;
  for (int i = 0; i < wid; i++) base += sidx[i];
  const int r = base + __popc(bm & ((1u << lane) - 1));
  uidx[tid] = u ? r : -1;
  if (u) { S->ue[r] = tid; S->umask[r] = used[tid]; }
  if (tid == NEXP - 1) S->n_u = base + __popc(bm);
  __syncthreads();
  // top-p で落とした選択は uidx = −1（used が 0）で、重み 0
  if (tid < T * TOPK) { S->sel_u[tid] = (used[selE[tid]] >> (tid / TOPK)) & 1 ? uidx[selE[tid]] : -1; S->sel_w[tid] = selW[tid]; }
}

// gate/up + SiLU（ルーティングされたエキスパート）: ブロック = (和集合 u, 行のタイル)。u を選んだトークン（umask）だけの x を共有メモリへ写し、
// その nt 本だけを計算する。h[u][t][r] = silu(gate)·up（ggml_swiglu_split と同じ）。共有エキスパートの gate/up はルーターと同じ起動（k_gemv2）で
struct MoeW {
  QW gate, up, down;          // ルーティングされるエキスパート（rows = 512 × FF または 512 × E）
  QW sgate, sup, sdown;       // 共有エキスパート
};
// u を選んだトークンの j 番目（ビットの低い順）
__device__ __forceinline__ int nth_bit(uint32_t m, int j) {
  for (int k = 0; k < j; k++) m &= m - 1;
  return __ffs(m) - 1;
}
// M4: 1 warp = 1 行ずつ。前半 16 レーンが gate、後半 16 レーンが up の同じ行を受け持ち、レーン hl はチャンク hl + 16i（i = 0..4。
// K = 2560 = 80 チャンクを 16 レーンで均等に、1 命令で 16 レーンが連続 16 チャンクを読む）。最初の行は x の写しの前に読み出しを出し、
// 次の行は今の行の和を取る前に出す。トークン数 nt は NMAX（T を 1, 2, 3, 4, 6, 8 に切り上げたもの）までの特殊化で
// （前は 1..8 の全部を 1 つのカーネルに入れてレジスタが 112 本）。足す順は前（1 行 32 レーン、レーン l がチャンク l, l+32, l+64）と違う
constexpr int GU_NPL = E / 32 / 16;  // レーンのチャンク数（125B: 80 / 16 = 5、35B: 64 / 16 = 4）
#ifndef SENKOU_GU_PF
#define SENKOU_GU_PF 1
#endif
// 先に読んでおくチャンクの数（行をまたいで流す）。M6: decode（NMAX ≤ 4）は 4 → 1。行ごとに飛び飛びの読みを多く出すほど DRAM の効率が落ちる
// （読みだけの版で 4: 182、2: 201 GB/s、ブロックの領域を線形に読むと 244。gu2 は 4 → 1 で 156 → 185 GB/s。M6 の計測）。
// T ≥ 5（prefill）は 1 にすると IQ4_XS の T=8 が 0.420 → 0.457 ms と遅くなったので 4 のまま（M6 の計測）
constexpr int GU_PF = SENKOU_GU_PF;
constexpr int GU_PF_BIG = 4;
template <int NMAX> __host__ __device__ constexpr int gu_pf() { return NMAX <= 4 ? GU_PF : GU_PF_BIG; }
// レーンの受け持ちを「行 rr のチャンク i（= hl + 16i）」の列 s = rr·5 + i として流し、GU_PF 個先まで読みを出しておく。
// 全部を展開すると ptxas が共有メモリの読みを前に寄せてレジスタが溢れた（M4 の 1 版: 128〜255 本、spill 0.4〜21 KB）
template <int F>
__device__ __forceinline__ void moe_gu_ld(const QW& wm, size_t rbase, int r0, int hl, int s, Dec<F>& d) {
  const int rr = s / GU_NPL, i = s - rr * GU_NPL;
  d.load(wm, rbase + r0 + rr, hl + 16 * i);
}
template <int F, int NT, int PF>
__device__ __forceinline__ void moe_gu_rows(const QW& wm, size_t rbase, int r0, int nrow, int hl, const float4* __restrict__ xs, const Tabs& tb,
                                            Dec<F> (&d)[PF], uint32_t mask, int u, int T, float* __restrict__ hbuf) {
  static_assert(Dec<F>::CH == 32 && E / 32 == 16 * GU_NPL, "gate/up は CH 32、16·GU_NPL チャンク");
  constexpr int ld4 = E / 4;
  const int lane = threadIdx.x & 31;
  const int tot = nrow * GU_NPL;
  float acc[NT];
#pragma unroll
  for (int j = 0; j < NT; j++) acc[j] = 0.f;
  int i = 0, rr = 0;
#pragma unroll 1
  for (int s = 0; s < tot; s++) {
    const int cl = hl + 16 * i;
#pragma unroll
    for (int g = 0; g < 4; g++) {
      float o[8];
      d[0].get8(g, o, tb);
      const int s0 = xs_pos<32>(cl, 2 * g), s1 = xs_pos<32>(cl, 2 * g + 1);
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const float4 a = xs[j * ld4 + s0], b = xs[j * ld4 + s1];
        float sv = acc[j];
        sv = fmaf(o[0], a.x, sv); sv = fmaf(o[1], a.y, sv); sv = fmaf(o[2], a.z, sv); sv = fmaf(o[3], a.w, sv);
        sv = fmaf(o[4], b.x, sv); sv = fmaf(o[5], b.y, sv); sv = fmaf(o[6], b.z, sv); sv = fmaf(o[7], b.w, sv);
        acc[j] = sv;
      }
    }
#pragma unroll
    for (int k = 0; k + 1 < PF; k++) d[k] = d[k + 1];
    if (s + PF < tot) moe_gu_ld<F>(wm, rbase, r0, hl, s + PF, d[PF - 1]);
    if (++i == GU_NPL) {
#pragma unroll
      for (int j = 0; j < NT; j++) {
        float v = acc[j];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const float up = __shfl_sync(0xffffffffu, v, 16);  // レーン 0 に gate、16 に up
        if (lane == 0) hbuf[((size_t)u * T + nth_bit(mask, j)) * FF + r0 + rr] = siluf_(v) * up;
        acc[j] = 0.f;
      }
      i = 0; rr++;
    }
  }
}
template <int F, int NT, int NMAX, int PF>
__device__ __forceinline__ void moe_gu_sw(int nt, const QW& wm, size_t rbase, int r0, int nrow, int hl, const float4* xs, const Tabs& tb,
                                          Dec<F> (&d)[PF], uint32_t mask, int u, int T, float* hbuf) {
  if constexpr (NT <= NMAX) {
    if (nt == NT) { moe_gu_rows<F, NT>(wm, rbase, r0, nrow, hl, xs, tb, d, mask, u, T, hbuf); return; }
    moe_gu_sw<F, NT + 1, NMAX>(nt, wm, rbase, r0, nrow, hl, xs, tb, d, mask, u, T, hbuf);
  }
}
// ブロック = (行のタイル, 和集合 u)。256 スレッド、1 warp は rpw 行
template <int F, int NMAX, int PF = gu_pf<NMAX>()>
__global__ void __launch_bounds__(256, 2) k_moe_gu(const MoeW w, const MoeSched* __restrict__ S, const float* __restrict__ x, float* __restrict__ hbuf,
                                                int T, int rpw) {
  extern __shared__ float4 xs[];
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  constexpr int CH = Dec<F>::CH, NS = CH / 4, ld4 = E / 4;
  const int u = blockIdx.y;
  if (u >= S->n_u) return;
  const Tabs tb = tabs_setup<F, F>(tbuf);
  const uint32_t mask = (uint32_t)S->umask[u];
  const int nt = __popc(mask);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, hl = lane & 15;
  const int r0 = (blockIdx.x * (blockDim.x >> 5) + wid) * rpw;
  const size_t rbase = (size_t)S->ue[u] * FF;
  const QW wm = lane < 16 ? w.gate : w.up;
  Dec<F> d[PF];
  const int ntot = rpw * GU_NPL;
#pragma unroll
  for (int k = 0; k < PF; k++) if (k < ntot) moe_gu_ld<F>(wm, rbase, r0, hl, k, d[k]);
  // u を選んだトークンの x を共有メモリへ（8 個ずつ読みを先に出す）
  const int tot = nt * ld4;
  for (int i0 = threadIdx.x; i0 < tot; i0 += 8 * 256) {
    float4 v[8];
#pragma unroll
    for (int b = 0; b < 8; b++) { const int i = i0 + b * 256; if (i < tot) { const int j = i / ld4, q = i - j * ld4; v[b] = ldg4f(x + (size_t)nth_bit(mask, j) * E + q * 4); } }
#pragma unroll
    for (int b = 0; b < 8; b++) { const int i = i0 + b * 256; if (i < tot) { const int j = i / ld4, q = i - j * ld4; xs[j * ld4 + xs_pos<CH>(q / NS, q % NS)] = v[b]; } }
  }
  __syncthreads();
  moe_gu_sw<F, 1, NMAX>(nt, wm, rbase, r0, rpw, hl, xs, tb, d, mask, u, T, hbuf);
}

// down: ブロック = (和集合 u または共有エキスパート, 行のタイル)。1 行 = 4 レーン（K = FF = 640 の 20 チャンクを 5 個ずつ。Q2_0 は 10 を 3/3/2/2）。
// 足す順は最適化前（1 行 32 レーン、レーン c がチャンク c、xor の butterfly）と同じ木を、レーンの中で組み直して再現する:
//   段 16: q_c = p_c + p_{c+16}、段 8: r_c = q_c + q_{c+8}、段 4: r_c + r_{c+4}、段 2・1: shuffle（チャンクのないレーンの値は +0）
// 結果は重みを掛けずに part[t][k][n]（k = トークン t の何番目の選択か、共有は TOPK）へ。合わせるのは k_moe_combine（決まった順）
#ifndef SENKOU_DN_RT
#define SENKOU_DN_RT 128
#endif
constexpr int MOE_DN_RT = SENKOU_DN_RT;  // 1 ブロックの行数
template <int F, int NT>
__device__ __forceinline__ void moe_dn_chunk(const QW& w, size_t row, int c, const float4* __restrict__ hs, const Tabs& tb, float (&a)[NT]) {
  constexpr int CH = Dec<F>::CH, NCH = FF / CH;
#pragma unroll
  for (int j = 0; j < NT; j++) a[j] = 0.f;
  if (c < NCH) {
    Dec<F> dec;
    dec.load(w, row, c);
    chunk_fma<F, NT>(dec, tb, hs, FF / 4, c, a);
  }
}
template <int F, int NT>
__device__ __forceinline__ void moe_dn_rows(const QW& w, size_t rbase, int n0, int npass, int rstride, const float4* __restrict__ hs, int sub,
                                            const Tabs& tb, const int* __restrict__ st, const int* __restrict__ sk, float* __restrict__ part) {
  static_assert(FF / Dec<F>::CH <= 20, "down の K は 20 チャンク以下");
#pragma unroll 1
  for (int ps = 0; ps < npass; ps++) {
    const int n = n0 + ps * rstride;
    const size_t row = rbase + n;
    float acc[NT], q0[NT], r0[NT], r1[NT];
    moe_dn_chunk<F, NT>(w, row, sub, hs, tb, acc);                                   // p_s
#pragma unroll
    for (int j = 0; j < NT; j++) q0[j] = acc[j];
    moe_dn_chunk<F, NT>(w, row, sub + 16, hs, tb, acc);                              // p_{s+16}
#pragma unroll
    for (int j = 0; j < NT; j++) q0[j] = q0[j] + acc[j];
    moe_dn_chunk<F, NT>(w, row, sub + 8, hs, tb, acc);                               // p_{s+8}（相手 s+24 は無い）
#pragma unroll
    for (int j = 0; j < NT; j++) r0[j] = q0[j] + (acc[j] + 0.0f);
    moe_dn_chunk<F, NT>(w, row, sub + 4, hs, tb, acc);                               // p_{s+4}
#pragma unroll
    for (int j = 0; j < NT; j++) r1[j] = acc[j] + 0.0f;
    moe_dn_chunk<F, NT>(w, row, sub + 12, hs, tb, acc);                              // p_{s+12}
#pragma unroll
    for (int j = 0; j < NT; j++) {
      r1[j] = r1[j] + (acc[j] + 0.0f);
      float v = r0[j] + r1[j];
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (sub == 0) part[((size_t)st[j] * (TOPK + 1) + sk[j]) * E + n] = v;
    }
  }
}
// M4: 1 行 = LPR レーン（8 か 16）、レーン sub はチャンク sub + LPR·i（連続した順。1 命令で LPR レーンが 1 行の連続 LPR チャンクを読む）。
// 最初の行の重みは h の写しの前に読み出しを出す（ルーティングのブロックだけ）。足す順は前の 4 レーンの版と違う
#ifndef SENKOU_DN_LPR
#define SENKOU_DN_LPR 8
#endif
template <int F, int LPR> struct DnPre { static constexpr int NCL = (FF / Dec<F>::CH + LPR - 1) / LPR; Dec<F> d[NCL]; };
template <int F, int LPR>
__device__ __forceinline__ void moe_dn_load(const QW& w, size_t row, int sub, DnPre<F, LPR>& p) {
  constexpr int NCH = FF / Dec<F>::CH;
#pragma unroll
  for (int i = 0; i < DnPre<F, LPR>::NCL; i++) { const int c = sub + LPR * i; if (c < NCH) p.d[i].load(w, row, c); }
}
template <int F, int NT, int LPR>
__device__ __forceinline__ void moe_dn_rows_c(const QW& w, size_t rbase, int n0, int npass, int rstride, const float4* __restrict__ hs, int sub,
                                              const Tabs& tb, const int* __restrict__ st, const int* __restrict__ sk, float* __restrict__ part,
                                              DnPre<F, LPR>& pre, bool have) {
  constexpr int NCH = FF / Dec<F>::CH, NCL = DnPre<F, LPR>::NCL;
#pragma unroll 1
  for (int ps = 0; ps < npass; ps++) {
    const int n = n0 + ps * rstride;
    if (ps > 0 || !have) moe_dn_load<F, LPR>(w, rbase + n, sub, pre);
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j] = 0.f;
#pragma unroll
    for (int i = 0; i < NCL; i++) { const int c = sub + LPR * i; if (c < NCH) chunk_fma<F, NT>(pre.d[i], tb, hs, FF / 4, c, acc); }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float v = acc[j];
#pragma unroll
      for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (sub == 0) part[((size_t)st[j] * (TOPK + 1) + sk[j]) * E + n] = v;
    }
  }
}
template <int F, int NT, int NMAX, int LPR>
__device__ __forceinline__ void moe_dn_sw_c(int nt, const QW& w, size_t rbase, int n0, int npass, int rstride, const float4* hs, int sub,
                                            const Tabs& tb, const int* st, const int* sk, float* part, DnPre<F, LPR>& pre, bool have) {
  if constexpr (NT <= NMAX) {
    if (nt == NT) { moe_dn_rows_c<F, NT, LPR>(w, rbase, n0, npass, rstride, hs, sub, tb, st, sk, part, pre, have); return; }
    moe_dn_sw_c<F, NT + 1, NMAX, LPR>(nt, w, rbase, n0, npass, rstride, hs, sub, tb, st, sk, part, pre, have);
  }
}
// nt（そのブロックのトークン数、≤ NMAX）で分ける。NMAX は T を 2 の冪に切り上げたもの（T = 1 の起動に T = 8 の経路を入れない）
template <int F, int NT, int NMAX>
__device__ __forceinline__ void moe_dn_sw(int nt, const QW& w, size_t rbase, int n0, int npass, int rstride, const float4* hs, int sub,
                                          const Tabs& tb, const int* st, const int* sk, float* part) {
  if constexpr (NT <= NMAX) {
    if (nt == NT) { moe_dn_rows<F, NT>(w, rbase, n0, npass, rstride, hs, sub, tb, st, sk, part); return; }
    moe_dn_sw<F, NT + 1, NMAX>(nt, w, rbase, n0, npass, rstride, hs, sub, tb, st, sk, part);
  }
}
template <int CH>
__device__ __forceinline__ void stage_h(float4* hs, const float* __restrict__ src, int ldsrc, const int* st, int nt) {
  constexpr int NS = CH / 4, ld4 = FF / 4;
  for (int i = threadIdx.x; i < nt * ld4; i += blockDim.x) {
    const int j = i / ld4, q = i - j * ld4;
    hs[j * ld4 + xs_pos<CH>(q / NS, q % NS)] = *(const float4*)(src + (size_t)st[j] * ldsrc + q * 4);
  }
}
// M6: combine の 1 要素（k_moe_combine と、k_moe_dn の最後のブロックで共通。式と足す順は前の k_moe_combine と同じ）。
// CG: 他のブロックが書いた part を L1 を通さずに読む（k_moe_dn の中で使うとき）
template <bool CG>
__device__ __forceinline__ void moe_comb_one(const MoeSched* __restrict__ S, const float* part, const float* __restrict__ shgate,
                                             const float* __restrict__ inject, float* __restrict__ res, int t, int n) {
  auto ld = [&](const float* p) { if constexpr (CG) return __ldcg(p); else return *p; };
  float moe = 0.f;
  for (int k = 0; k < TOPK; k++) {
    // M5: top-p で落とした選択（sel_u < 0）は part を書いていないので読まない
    const float ev = S->sel_u[t * TOPK + k] < 0 ? 0.f : ld(part + ((size_t)t * (TOPK + 1) + k) * E + n) * S->sel_w[t * TOPK + k];
    moe = k == 0 ? ev : moe + ev;
  }
  const float shv = ld(part + ((size_t)t * (TOPK + 1) + TOPK) * E + n) * sigmoidf_(shgate[t]);
  const float out = moe + shv;
#pragma unroll
  for (int c = 0; c < HC; c++) {
    const float wc = sigmoidf_(inject[t * HC + c] * 0.25f) * 2.0f;
    float* y = res + ((size_t)t * HC + c) * E + n;
    *y = *y + out * wc;
  }
}
// M6: combine を down に入れる（カーネルを 1 本減らす）。n のタイルごとに数え、そのタイルの最後のブロック（n_u + 共有 1 本）が合わせる
struct DnComb { const float* shgate; const float* inject; float* res; bool on; };  // on == false なら合わせない（k_moe_combine を別に）
// n のタイルごとの数（読み込み時に 0。最後のブロックが 0 に戻す）。ホストで確保しないのはグラフのキャプチャ中に cudaMemset できないため
__device__ int g_moe_dn_cnt[E / MOE_DN_RT];
template <int F, int FS, int NMAX>
__global__ void __launch_bounds__(256, 2) k_moe_dn(const MoeW w, const MoeSched* __restrict__ S, const float* __restrict__ hbuf,
                                                const float* __restrict__ gsh, const float* __restrict__ ush, float* __restrict__ part, int T,
                                                const DnComb cb = DnComb{}) {
  extern __shared__ float4 hs[];  // [nt][FF/4]
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, FS>::v];
  __shared__ int st[TMAX], sk[TMAX];
  const int ub = blockIdx.y;
  const bool shx = ub == (int)gridDim.y - 1;
  if (!shx && ub >= S->n_u) return;
  const Tabs tb = tabs_setup<F, FS>(tbuf);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
#if SENKOU_DN_LPR != 4
  constexpr int LPR = SENKOU_DN_LPR;
  const int sub = lane % LPR, rw = lane / LPR;
  const int rstride = (32 / LPR) * nw, npass = MOE_DN_RT / rstride;
  const int n0 = blockIdx.x * MOE_DN_RT + wid * (32 / LPR) + rw;
  DnPre<F, LPR> pre;
  if (!shx) moe_dn_load<F, LPR>(w.down, (size_t)S->ue[ub] * E + n0, sub, pre);
#endif
  const uint32_t mask = shx ? (1u << T) - 1u : (uint32_t)S->umask[ub];
  const int nt = __popc(mask);
  if (threadIdx.x < nt) {
    const int j = threadIdx.x, t = nth_bit(mask, j);
    int k = TOPK;
    if (!shx) for (int kk = 0; kk < TOPK; kk++) if (S->sel_u[t * TOPK + kk] == ub) k = kk;
    st[j] = t; sk[j] = k;
  }
  __syncthreads();
  if (shx) {
    // 共有エキスパートの h = silu(gate)·up（gate/up はルーターの起動で [T][FF] に）
    constexpr int CH = Dec<FS>::CH, NS = CH / 4, ld4 = FF / 4;
    for (int i = threadIdx.x; i < nt * ld4; i += blockDim.x) {
      const int j = i / ld4, q = i - j * ld4;
      const float4 g = *(const float4*)(gsh + (size_t)j * FF + q * 4), v = *(const float4*)(ush + (size_t)j * FF + q * 4);
      hs[j * ld4 + xs_pos<CH>(q / NS, q % NS)] = make_float4(siluf_(g.x) * v.x, siluf_(g.y) * v.y, siluf_(g.z) * v.z, siluf_(g.w) * v.w);
    }
  } else {
    stage_h<Dec<F>::CH>(hs, hbuf + (size_t)ub * T * FF, FF, st, nt);
  }
  __syncthreads();
#if SENKOU_DN_LPR != 4
  if (shx) { DnPre<FS, LPR> ps; moe_dn_sw_c<FS, 1, NMAX, LPR>(nt, w.sdown, 0, n0, npass, rstride, hs, sub, tb, st, sk, part, ps, false); }
  else moe_dn_sw_c<F, 1, NMAX, LPR>(nt, w.down, (size_t)S->ue[ub] * E, n0, npass, rstride, hs, sub, tb, st, sk, part, pre, true);
#else
  const int sub = lane & 3, rw = lane >> 2;
  const int rstride = 8 * nw, npass = MOE_DN_RT / rstride;
  const int n0 = blockIdx.x * MOE_DN_RT + wid * 8 + rw;
  if (shx) moe_dn_sw<FS, 1, NMAX>(nt, w.sdown, 0, n0, npass, rstride, hs, sub, tb, st, sk, part);
  else moe_dn_sw<F, 1, NMAX>(nt, w.down, (size_t)S->ue[ub] * E, n0, npass, rstride, hs, sub, tb, st, sk, part);
#endif
  if (cb.on) {
    __shared__ int s_last;
    __threadfence();  // この block の part の書き込みを、数える前に見えるように
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(&g_moe_dn_cnt[blockIdx.x], 1) == S->n_u;
    __syncthreads();
    if (s_last) {
      __threadfence();
      for (int i = threadIdx.x; i < T * MOE_DN_RT; i += blockDim.x) {
        const int t = i / MOE_DN_RT, n = blockIdx.x * MOE_DN_RT + (i - t * MOE_DN_RT);
        moe_comb_one<true>(S, part, cb.shgate, cb.inject, cb.res, t, n);
      }
      if (threadIdx.x == 0) g_moe_dn_cnt[blockIdx.x] = 0;  // 次の起動のために戻す
    }
  }
}
// 合わせる: Σ_k part[t][k]·w_k（k = 0 から順に）+ part[t][TOPK]·sigmoid(shgate) → hc_combine（最適化前の k_moe_down の最後と同じ式）
__global__ void __launch_bounds__(256) k_moe_combine(const MoeSched* __restrict__ S, const float* __restrict__ part, const float* __restrict__ shgate,
                                                     const float* __restrict__ inject, float* __restrict__ res) {
  const int t = blockIdx.y, n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= E) return;
  moe_comb_one<false>(S, part, shgate, inject, res, t, n);
}
// ---- M4: IQ3_XXS の gate/up を「1 レーン = 隣り合う 2 チャンク」で（idx 16 B + aux 8 B + d 2 B の 3 回の読みで 2 チャンク。
// 1 チャンクずつ（8 B + 4 B + 2 B）だと DRAM から 176 GB/s（gemv）/ 140 GB/s（gu）で頭打ちだった）。
// 1 warp = 2 行 × gate/up: レーン 0-7 が行 A の gate、8-15 が A の up、16-23 が B の gate、24-31 が B の up。
// レーン q（0..7）はチャンクの組 p = q + 8i（i = 0..4）、組の中は e = (q >> 2) & 1 から（8 レーンの x の読みのバンクを分ける）
struct Iq3Pair { uint4 idx; uint2 aux; float d; };
__device__ __forceinline__ void iq3p_load(const QW& w, size_t row, int p, Iq3Pair& o) {
  const int b = p >> 2, ib = (p & 3) * 2;
  const uint8_t* B = w.q + row * (size_t)w.q_rs + (size_t)b * 96;
  o.idx = ldg16(B + 8 * ib);
  o.aux = __ldg((const uint2*)(B + 64 + 4 * ib));
  o.d = __half2float(w.d[row * (size_t)w.d_rs + b]);
}
__device__ __forceinline__ Dec<FMT_IQ3_XXS> iq3p_dec(const Iq3Pair& P, int e) {
  Dec<FMT_IQ3_XXS> d;
  d.idx = e ? make_uint2(P.idx.z, P.idx.w) : make_uint2(P.idx.x, P.idx.y);
  d.aux32 = e ? P.aux.y : P.aux.x;
  d.db = P.d * (0.5f + (float)(d.aux32 >> 28)) * 0.5f;
  return d;
}
constexpr int GU2_NS = E / 64 / 8;  // 1 行の組（64 要素）/ 8 レーン（125B: 40 / 8 = 5、35B: 32 / 8 = 4）
static_assert(E % 512 == 0, "k_moe_gu2 の形");
template <int NT, int PF>
__device__ __forceinline__ void moe_gu2_rows(const QW& wm, size_t rbase, int r0, int npair, int q, const float4* __restrict__ xs, const Tabs& tb,
                                             Iq3Pair (&d)[PF], uint32_t mask, int u, int T, float* __restrict__ hbuf) {
  constexpr int ld4 = E / 4;
  const int lane = threadIdx.x & 31;
  const int e0 = (q >> 2) & 1;
  const int tot = npair * GU2_NS;
  float acc[NT];
#pragma unroll
  for (int j = 0; j < NT; j++) acc[j] = 0.f;
  int i = 0, rr = 0;
#pragma unroll 1
  for (int s = 0; s < tot; s++) {
    const int p = q + 8 * i;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int e = e0 ^ h;
      const Dec<FMT_IQ3_XXS> dc = iq3p_dec(d[0], e);
      const int cl = 2 * p + e;
#pragma unroll
      for (int g = 0; g < 4; g++) {
        float o[8];
        dc.get8(g, o, tb);
        const int s0 = xs_pos<32>(cl, 2 * g), s1 = xs_pos<32>(cl, 2 * g + 1);
#pragma unroll
        for (int j = 0; j < NT; j++) {
          const float4 a = xs[j * ld4 + s0], b = xs[j * ld4 + s1];
          float sv = acc[j];
          sv = fmaf(o[0], a.x, sv); sv = fmaf(o[1], a.y, sv); sv = fmaf(o[2], a.z, sv); sv = fmaf(o[3], a.w, sv);
          sv = fmaf(o[4], b.x, sv); sv = fmaf(o[5], b.y, sv); sv = fmaf(o[6], b.z, sv); sv = fmaf(o[7], b.w, sv);
          acc[j] = sv;
        }
      }
    }
#pragma unroll
    for (int k = 0; k + 1 < PF; k++) d[k] = d[k + 1];
    if (s + PF < tot) { const int s2 = s + PF, r2 = s2 / GU2_NS, i2 = s2 - r2 * GU2_NS; iq3p_load(wm, rbase + r0 + 2 * r2 + (lane >> 4), q + 8 * i2, d[PF - 1]); }
    if (++i == GU2_NS) {
#pragma unroll
      for (int j = 0; j < NT; j++) {
        float v = acc[j];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        const float up = __shfl_down_sync(0xffffffffu, v, 8);  // レーン 0 / 16 に gate、8 / 24 に up
        if ((lane & 15) == 0) hbuf[((size_t)u * T + nth_bit(mask, j)) * FF + r0 + 2 * rr + (lane >> 4)] = siluf_(v) * up;
        acc[j] = 0.f;
      }
      i = 0; rr++;
    }
  }
}
template <int NT, int NMAX, int PF>
__device__ __forceinline__ void moe_gu2_sw(int nt, const QW& wm, size_t rbase, int r0, int npair, int q, const float4* xs, const Tabs& tb,
                                           Iq3Pair (&d)[PF], uint32_t mask, int u, int T, float* hbuf) {
  if constexpr (NT <= NMAX) {
    if (nt == NT) { moe_gu2_rows<NT>(wm, rbase, r0, npair, q, xs, tb, d, mask, u, T, hbuf); return; }
    moe_gu2_sw<NT + 1, NMAX>(nt, wm, rbase, r0, npair, q, xs, tb, d, mask, u, T, hbuf);
  }
}
template <int NMAX>
__global__ void __launch_bounds__(256, 2) k_moe_gu2(const MoeW w, const MoeSched* __restrict__ S, const float* __restrict__ x, float* __restrict__ hbuf,
                                                    int T, int rpw) {
  constexpr int F = FMT_IQ3_XXS;
  extern __shared__ float4 xs[];
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  constexpr int CH = 32, NS = CH / 4, ld4 = E / 4;
  const int u = blockIdx.y;
  if (u >= S->n_u) return;
  const Tabs tb = tabs_setup<F, F>(tbuf);
  const uint32_t mask = (uint32_t)S->umask[u];
  const int nt = __popc(mask);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, q = lane & 7;
  const int r0 = (blockIdx.x * (blockDim.x >> 5) + wid) * rpw;  // rpw は偶数
  const size_t rbase = (size_t)S->ue[u] * FF;
  const QW wm = (lane & 8) ? w.up : w.gate;
  constexpr int PF = gu_pf<NMAX>();
  Iq3Pair d[PF];
  const int ntot = (rpw / 2) * GU2_NS;
#pragma unroll
  for (int k = 0; k < PF; k++) if (k < ntot) { const int r2 = k / GU2_NS, i2 = k - r2 * GU2_NS; iq3p_load(wm, rbase + r0 + 2 * r2 + (lane >> 4), q + 8 * i2, d[k]); }
  const int tot = nt * ld4;
  for (int i0 = threadIdx.x; i0 < tot; i0 += 8 * 256) {
    float4 v[8];
#pragma unroll
    for (int b = 0; b < 8; b++) { const int i = i0 + b * 256; if (i < tot) { const int j = i / ld4, qq = i - j * ld4; v[b] = ldg4f(x + (size_t)nth_bit(mask, j) * E + qq * 4); } }
#pragma unroll
    for (int b = 0; b < 8; b++) { const int i = i0 + b * 256; if (i < tot) { const int j = i / ld4, qq = i - j * ld4; xs[j * ld4 + xs_pos<CH>(qq / NS, qq % NS)] = v[b]; } }
  }
  __syncthreads();
  moe_gu2_sw<1, NMAX>(nt, wm, rbase, r0, rpw / 2, q, xs, tb, d, mask, u, T, hbuf);
}
// SENKOU_GU2=0 で 1 チャンクずつの版に戻す
inline bool moe_gu2_on() {
  static int v = -1;
  if (v < 0) { const char* e = getenv("SENKOU_GU2"); v = e ? atoi(e) : 1; }
  return v != 0;
}

// ---- M4: gate/up の int8 版（--gu-i8、高速モード）。x を 32 要素ごとに int8（d = amax / 127、q = rint(x / d)。llama.cpp の q8_1 と同じ）にして
// 共有メモリへ置き、重みは DecI で int8 の語にして __dp4a で足す（要素ごとの浮動小数の変換と積がなくなる）。
// xq: チャンク c の 32 B を uint4 2 個に。半分 h は 2c + (h ^ ((c >> 2) & 1)) に置く（16 レーンが連続チャンクを読むときバンクが重ならない）
__device__ __forceinline__ int gu_xq_pos(int c, int h) { return 2 * c + (h ^ ((c >> 2) & 1)); }
template <int F, int NT, int PF>
__device__ __forceinline__ void moe_gu_rows_i8(const QW& wm, size_t rbase, int r0, int nrow, int hl, const uint4* __restrict__ xq, const float* __restrict__ sx,
                                               const Tabs& tb, Dec<F> (&d)[PF], uint32_t mask, int u, int T, float* __restrict__ hbuf) {
  constexpr int NC = E / 32, ldq = E / 16;
  const int lane = threadIdx.x & 31;
  const int tot = nrow * GU_NPL;
  float acc[NT];
#pragma unroll
  for (int j = 0; j < NT; j++) acc[j] = 0.f;
  int i = 0, rr = 0;
#pragma unroll 1
  for (int s = 0; s < tot; s++) {
    const int cl = hl + 16 * i;
    uint32_t w[8];
#pragma unroll
    for (int g = 0; g < 4; g++) DecI<F>::get(d[0], g, w[2 * g], w[2 * g + 1], tb);
    const float s0 = DecI<F>::sc(d[0], 0), s1 = DecI<F>::sc(d[0], DecI<F>::NSC - 1);
    const int p0 = gu_xq_pos(cl, 0), p1 = gu_xq_pos(cl, 1);
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const uint4 a = xq[j * ldq + p0], b = xq[j * ldq + p1];
      const float xs_ = sx[j * NC + cl];
      if constexpr (DecI<F>::NSC == 1) {
        int t = 0;
        t = __dp4a((int)w[0], (int)a.x, t); t = __dp4a((int)w[1], (int)a.y, t); t = __dp4a((int)w[2], (int)a.z, t); t = __dp4a((int)w[3], (int)a.w, t);
        t = __dp4a((int)w[4], (int)b.x, t); t = __dp4a((int)w[5], (int)b.y, t); t = __dp4a((int)w[6], (int)b.z, t); t = __dp4a((int)w[7], (int)b.w, t);
        acc[j] = fmaf((float)t, s0 * xs_, acc[j]);
      } else {
        int t0 = 0, t1 = 0;
        t0 = __dp4a((int)w[0], (int)a.x, t0); t0 = __dp4a((int)w[1], (int)a.y, t0); t0 = __dp4a((int)w[2], (int)a.z, t0); t0 = __dp4a((int)w[3], (int)a.w, t0);
        t1 = __dp4a((int)w[4], (int)b.x, t1); t1 = __dp4a((int)w[5], (int)b.y, t1); t1 = __dp4a((int)w[6], (int)b.z, t1); t1 = __dp4a((int)w[7], (int)b.w, t1);
        acc[j] = fmaf((float)t0 * s0 + (float)t1 * s1, xs_, acc[j]);
      }
    }
#pragma unroll
    for (int k = 0; k + 1 < PF; k++) d[k] = d[k + 1];
    if (s + PF < tot) moe_gu_ld<F>(wm, rbase, r0, hl, s + PF, d[PF - 1]);
    if (++i == GU_NPL) {
#pragma unroll
      for (int j = 0; j < NT; j++) {
        float v = acc[j];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const float up = __shfl_sync(0xffffffffu, v, 16);
        if (lane == 0) hbuf[((size_t)u * T + nth_bit(mask, j)) * FF + r0 + rr] = siluf_(v) * up;
        acc[j] = 0.f;
      }
      i = 0; rr++;
    }
  }
}
template <int F, int NT, int NMAX, int PF>
__device__ __forceinline__ void moe_gu_sw_i8(int nt, const QW& wm, size_t rbase, int r0, int nrow, int hl, const uint4* xq, const float* sx, const Tabs& tb,
                                             Dec<F> (&d)[PF], uint32_t mask, int u, int T, float* hbuf) {
  if constexpr (NT <= NMAX) {
    if (nt == NT) { moe_gu_rows_i8<F, NT>(wm, rbase, r0, nrow, hl, xq, sx, tb, d, mask, u, T, hbuf); return; }
    moe_gu_sw_i8<F, NT + 1, NMAX>(nt, wm, rbase, r0, nrow, hl, xq, sx, tb, d, mask, u, T, hbuf);
  }
}
// x[t] の 32 要素を int8 に（1 スレッド 8 要素、4 スレッドで 1 チャンク）。xq / sx は共有メモリ、j はブロックの中のトークンの番号
__device__ __forceinline__ void gu_quant_x(const float* __restrict__ x, uint32_t mask, int nt, uint4* xq, float* sx) {
  constexpr int NC = E / 32, ldq = E / 16;
  const int tot = nt * NC * 4;  // 32 の倍数（warp の中で揃う）
  for (int i = threadIdx.x; i < tot; i += blockDim.x) {
    const int j = i / (NC * 4), r = i - j * (NC * 4), c = r >> 2, p = r & 3;
    const float* src = x + (size_t)nth_bit(mask, j) * E + c * 32 + p * 8;
    const float4 v0 = ldg4f(src), v1 = ldg4f(src + 4);
    float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))), fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    // Codex #10: 127 / am は am が小さい（1e-37 など）と Inf になり、0 の要素が 0·Inf = NaN。小さい am は 2^100 倍してから（q127_prep。
    // 普通の am では前と同じ符号）、±127 に収める
    const float dq = am / 127.f;
    float ks, id; q127_prep(am, ks, id);
    auto q = [&](float f) { return (uint32_t)(q127s_dev(f, ks, id) & 0xff); };
    const uint32_t lo = q(v0.x) | (q(v0.y) << 8) | (q(v0.z) << 16) | (q(v0.w) << 24);
    const uint32_t hi = q(v1.x) | (q(v1.y) << 8) | (q(v1.z) << 16) | (q(v1.w) << 24);
    uint2* dst = (uint2*)&xq[j * ldq + gu_xq_pos(c, p >> 1)] + (p & 1);
    *dst = make_uint2(lo, hi);
    if (p == 0) sx[j * NC + c] = dq;
  }
}
template <int F, int NMAX>
__global__ void __launch_bounds__(256, 2) k_moe_gu_i8(const MoeW w, const MoeSched* __restrict__ S, const float* __restrict__ x, float* __restrict__ hbuf,
                                                      int T, int rpw) {
  extern __shared__ uint4 xq[];  // [nt][E/16]、続けて sx [nt][E/32]
  __shared__ __align__(16) uint8_t tbuf[TabBytes<F, F>::v];
  const int u = blockIdx.y;
  if (u >= S->n_u) return;
  const Tabs tb = tabs_setup<F, F>(tbuf);
  const uint32_t mask = (uint32_t)S->umask[u];
  const int nt = __popc(mask);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, hl = lane & 15;
  const int r0 = (blockIdx.x * (blockDim.x >> 5) + wid) * rpw;
  const size_t rbase = (size_t)S->ue[u] * FF;
  const QW wm = lane < 16 ? w.gate : w.up;
  constexpr int PF = gu_pf<NMAX>();
  Dec<F> d[PF];
  const int ntot = rpw * GU_NPL;
#pragma unroll
  for (int k = 0; k < PF; k++) if (k < ntot) moe_gu_ld<F>(wm, rbase, r0, hl, k, d[k]);
  float* sx = (float*)(xq + nt * (E / 16));
  gu_quant_x(x, mask, nt, xq, sx);
  __syncthreads();
  moe_gu_sw_i8<F, 1, NMAX>(nt, wm, rbase, r0, rpw, hl, xq, sx, tb, d, mask, u, T, hbuf);
}

// 起動（ホスト）。gsh / ush: 共有エキスパートの gate / up の出力 [T][FF]、part: [TMAX][TOPK+1][E]
// 1 warp の行数（SENKOU_GU_RPW で上書き。FF / (8·rpw) が整数）
// 0068 Phase 3A: gate / up の T = 5..8 を decode の形（rpw 2、先読み 1）で回すか。T ≥ 5 の形（rpw 4、先読み 4）は 125B の prefill（IQ4_XS の T = 8）で
// 決めたもの。35B の投機の検証では rpw 2 が T = 5..6 だけ速い（既定はビット 2 = T ≤ 6 の rpw 2。SENKOU_GU_DEC58 で上書き）。行の受け持ちと先読みだけなので値は同じ
// SENKOU_GU_DEC58 のビット: 1 = 先読み 1、2 = rpw 2、4 = NMAX を T そのもの（5 / 7 も専用の版）
inline int moe_gu_dec58_bits() {
#ifdef SENKOU_ARCH_35B
  static const int v = getenv("SENKOU_GU_DEC58") ? atoi(getenv("SENKOU_GU_DEC58")) : 2;  // nsys（phase3a/nsys/g*_）: rpw 2 は T = 5 で −0.27 ms、T = 7 で +0.33 ms、先読み・NMAX は差なし
#else
  static const int v = getenv("SENKOU_GU_DEC58") ? atoi(getenv("SENKOU_GU_DEC58")) : 0;
#endif
  return v;
}
inline bool moe_gu_dec58() { return (moe_gu_dec58_bits() & 1) != 0; }
inline int moe_gu_rpw(int T) {
  static int v = -1;
  if (v < 0) { const char* e = getenv("SENKOU_GU_RPW"); v = e ? atoi(e) : 0; if (v < 0 || (v && FF % (8 * v))) v = 0; }
  if (v) return v;
  // 0067: 35B の S = 1（T ≤ 2）は 1（ブロックが倍になり、std の moe.gu が --profile で 3.40 → 3.25 ms。行ごとの計算は同じ）
  if (FAST16 && T <= 2) return 1;
  if (T > 4 && T <= 6 && (moe_gu_dec58_bits() & 2) && hcps_tmax_now() >= T) return 2;  // 0068 Phase 3A（検証のラウンドだけ）
  return T <= 4 ? 2 : 4;  // M6: decode は 4 → 2（先読み 1 と合わせて最速）。prefill は前の 4
}
template <int F, int NMAX>
inline void moe_gu_go2(int T, const MoeW& w, const MoeSched* S, const float* x, float* hbuf, bool i8, cudaStream_t st) {
  const int rpw = moe_gu_rpw(T);
  const dim3 g(FF / (8 * rpw), T * TOPK);
  if constexpr (F == FMT_IQ3_XXS || F == FMT_IQ2_S || F == FMT_IQ4_XS || F == FMT_Q4F || F == FMT_Q8_0 || F == FMT_NVFP4) {
    if (i8) {
      const int smem = T * (E + E / 32 * 4);
      occ_blocks((const void*)k_moe_gu_i8<F, NMAX>, 256, smem);
      k_moe_gu_i8<F, NMAX><<<g, 256, smem, st>>>(w, S, x, hbuf, T, rpw);
      return;
    }
  }
  const int smem = T * E * 4;
  if constexpr (F == FMT_IQ3_XXS) {
    if (moe_gu2_on() && rpw % 2 == 0) {
      occ_blocks((const void*)k_moe_gu2<NMAX>, 256, smem);
      k_moe_gu2<NMAX><<<g, 256, smem, st>>>(w, S, x, hbuf, T, rpw);
      return;
    }
  }
  if constexpr (NMAX > 4 && gu_pf<NMAX>() != GU_PF) {
    if (moe_gu_dec58()) {  // 0068 Phase 3A: decode の T = 5..8（投機の検証）は T ≤ 4 と同じ先読み（行ごとの値は同じ）
      occ_blocks((const void*)k_moe_gu<F, NMAX, GU_PF>, 256, smem);
      k_moe_gu<F, NMAX, GU_PF><<<g, 256, smem, st>>>(w, S, x, hbuf, T, rpw);
      return;
    }
  }
  occ_blocks((const void*)k_moe_gu<F, NMAX>, 256, smem);
  k_moe_gu<F, NMAX><<<g, 256, smem, st>>>(w, S, x, hbuf, T, rpw);
}
template <int F>
inline void moe_gu_go(int T, const MoeW& w, const MoeSched* S, const float* x, float* hbuf, bool i8, cudaStream_t st) {
  switch (T) {
    case 1: moe_gu_go2<F, 1>(T, w, S, x, hbuf, i8, st); break;
    case 2: moe_gu_go2<F, 2>(T, w, S, x, hbuf, i8, st); break;
    case 3: moe_gu_go2<F, 3>(T, w, S, x, hbuf, i8, st); break;
    case 4: moe_gu_go2<F, 4>(T, w, S, x, hbuf, i8, st); break;
    case 5: if (FAST16 && (moe_gu_dec58_bits() & 4)) { moe_gu_go2<F, 5>(T, w, S, x, hbuf, i8, st); break; } [[fallthrough]];
    case 6: moe_gu_go2<F, 6>(T, w, S, x, hbuf, i8, st); break;
    case 7: if (FAST16 && (moe_gu_dec58_bits() & 4)) { moe_gu_go2<F, 7>(T, w, S, x, hbuf, i8, st); break; } [[fallthrough]];
    default: moe_gu_go2<F, 8>(T, w, S, x, hbuf, i8, st); break;
  }
}
// T = 5..6 の経路の NMAX。Q2_0 + Q4F（--dense-q4 の共有 down）は NMAX 6 だと 64 レジスタで 88/152 B 退避する
// （上限 128 でも同じ。ptxas のロードの先出し）が、NMAX 8 の版は 73 レジスタで退避 0（3B）
template <int F, int FS> constexpr int moe_dn_nmax6() { return (F == FMT_Q2_0 && FS == FMT_Q4F) ? TMAX : 6; }
template <int F, int FS>
inline void moe_dn_go(int T, const MoeW& w, const MoeSched* S, const float* hbuf, const float* gsh, const float* ush, float* part, cudaStream_t st, const DnComb& cb = DnComb{}) {
  const int smem = T * FF * 4;
  const dim3 g(E / MOE_DN_RT, T * TOPK + 1);
  if (T == 1) k_moe_dn<F, FS, 1><<<g, 256, smem, st>>>(w, S, hbuf, gsh, ush, part, T, cb);
  else if (T == 2) k_moe_dn<F, FS, 2><<<g, 256, smem, st>>>(w, S, hbuf, gsh, ush, part, T, cb);
  else if (T <= 4) k_moe_dn<F, FS, 4><<<g, 256, smem, st>>>(w, S, hbuf, gsh, ush, part, T, cb);
  else if (T <= 6) k_moe_dn<F, FS, moe_dn_nmax6<F, FS>()><<<g, 256, smem, st>>>(w, S, hbuf, gsh, ush, part, T, cb);  // 8 の経路を入れると IQ4_NL + Q8_0 で spill する
  else k_moe_dn<F, FS, TMAX><<<g, 256, smem, st>>>(w, S, hbuf, gsh, ush, part, T, cb);
}
// i8: x を int8 にして __dp4a で（--gu-i8。値は変わる）
#ifndef SENKOU_LITE  // M6: プロトタイプでは重い起動関数を外してビルドを速くする
inline void launch_moe_gu(int T, const MoeW& w, const MoeSched* S, const float* x, float* hbuf, cudaStream_t st, bool i8 = false) {
  if (w.gate.fmt != w.up.fmt) { fprintf(stderr, "senkou: moe gate/up formats differ\n"); exit(1); }
  switch (w.gate.fmt) {
    case FMT_IQ3_XXS: moe_gu_go<FMT_IQ3_XXS>(T, w, S, x, hbuf, i8, st); break;
    case FMT_IQ4_XS: moe_gu_go<FMT_IQ4_XS>(T, w, S, x, hbuf, i8, st); break;
    case FMT_IQ2_S: moe_gu_go<FMT_IQ2_S>(T, w, S, x, hbuf, i8, st); break;
    case FMT_Q8_0: moe_gu_go<FMT_Q8_0>(T, w, S, x, hbuf, i8, st); break;
    case FMT_Q4F: moe_gu_go<FMT_Q4F>(T, w, S, x, hbuf, i8, st); break;
    case FMT_Q3F: moe_gu_go<FMT_Q3F>(T, w, S, x, hbuf, false, st); break;  // 0061（--gu-i8 は使わない）
#ifdef SENKOU_ARCH_35B
    case FMT_Q5_K: moe_gu_go<FMT_Q5_K>(T, w, S, x, hbuf, false, st); break;  // 0059: 内蔵 MTP の experts
    case FMT_NVFP4: moe_gu_go<FMT_NVFP4>(T, w, S, x, hbuf, i8, st); break;   // 0060: RadixArk の routed experts
    case FMT_BF16: moe_gu_go<FMT_BF16>(T, w, S, x, hbuf, false, st); break;  // 0060: HF の MTP の experts
    case FMT_Q4_K: moe_gu_go<FMT_Q4_K>(T, w, S, x, hbuf, false, st); break;  // 0069: Unsloth の UD-IQ4_NL〜UD-Q5_K_S の gate/up
    case FMT_Q6_K: moe_gu_go<FMT_Q6_K>(T, w, S, x, hbuf, false, st); break;  // 0069: UD-Q5_K_XL〜UD-Q6_K_XL、UD-Q5_K_* の内蔵 MTP
    case FMT_FP8_B128: moe_gu_go<FMT_FP8_B128>(T, w, S, x, hbuf, false, st); break;  // 0069: 公式 FP8
#endif
    default: fprintf(stderr, "senkou: moe gate/up: unsupported %s\n", fmt_name(w.gate.fmt)); exit(1);
  }
}
// M6: 合わせる（combine）も down の中で（SENKOU_DN_COMB=1）。既定はオフ: kbench で dn+comb 0.0715 → 0.0726 ms（IQ4_NL）、0.0706 → 0.0721（Q4F）と
// わずかに遅く、実機も 26.46 → 26.41 ms/round でばらつきの内（M6 の計測）
inline bool moe_dn_comb_on() { static int v = -1; if (v < 0) { const char* e = getenv("SENKOU_DN_COMB"); v = e ? atoi(e) : 0; } return v != 0; }
inline void launch_moe_dn(int T, const MoeW& w, const MoeSched* S, const float* hbuf, const float* gsh, const float* ush, float* part, cudaStream_t st,
                          const DnComb& cb = DnComb{}) {
#define SENKOU_MD(A, B) if (w.down.fmt == A && w.sdown.fmt == B) { moe_dn_go<A, B>(T, w, S, hbuf, gsh, ush, part, st, cb); } else
  SENKOU_MD(FMT_Q5_0, FMT_Q8_0) SENKOU_MD(FMT_IQ4_NL, FMT_Q8_0) SENKOU_MD(FMT_Q2_0, FMT_Q8_0) SENKOU_MD(FMT_Q8_0, FMT_Q8_0) SENKOU_MD(FMT_Q4F, FMT_Q8_0)
  SENKOU_MD(FMT_Q5_0, FMT_Q4F) SENKOU_MD(FMT_IQ4_NL, FMT_Q4F) SENKOU_MD(FMT_Q2_0, FMT_Q4F) SENKOU_MD(FMT_Q8_0, FMT_Q4F) SENKOU_MD(FMT_Q4F, FMT_Q4F)
  SENKOU_MD(FMT_Q3F, FMT_Q8_0) SENKOU_MD(FMT_Q3F, FMT_Q4F)  // 0061
#ifdef SENKOU_ARCH_35B
  SENKOU_MD(FMT_Q4_K, FMT_Q8_0) SENKOU_MD(FMT_Q4_K, FMT_Q4F) SENKOU_MD(FMT_Q5_K, FMT_Q5_K) SENKOU_MD(FMT_Q4F, FMT_Q5_K) SENKOU_MD(FMT_Q5_K, FMT_Q8_0)
  SENKOU_MD(FMT_NVFP4, FMT_BF16) SENKOU_MD(FMT_NVFP4, FMT_Q4F) SENKOU_MD(FMT_NVFP4, FMT_Q8_0) SENKOU_MD(FMT_BF16, FMT_BF16)  // 0060（Q8_0 は --dense-q8。Q4F + BF16 は使う所がなく T = 4 で 4 B 退避したので外した）
  // 0069: Unsloth の全グレード（Q6_K の down + Q8_0 の共有 down、UD-Q5_K_* の内蔵 MTP は Q6_K + Q6_K、UD-Q8_K_XL は Q8_0 + BF16）、
  // 公式 FP8（FP8_B128 + BF16、--dense-q8 / --dense-q4）、公式 BF16 + --dense-q8（BF16 + Q8_0）
  SENKOU_MD(FMT_Q6_K, FMT_Q8_0) SENKOU_MD(FMT_Q6_K, FMT_Q4F) SENKOU_MD(FMT_Q6_K, FMT_Q5_K) SENKOU_MD(FMT_Q6_K, FMT_BF16) SENKOU_MD(FMT_Q6_K, FMT_Q6_K)
  SENKOU_MD(FMT_IQ4_XS, FMT_Q8_0) SENKOU_MD(FMT_IQ4_XS, FMT_Q4F) SENKOU_MD(FMT_Q8_0, FMT_BF16) SENKOU_MD(FMT_BF16, FMT_Q8_0) SENKOU_MD(FMT_Q5_K, FMT_Q4F)
  SENKOU_MD(FMT_FP8_B128, FMT_BF16) SENKOU_MD(FMT_FP8_B128, FMT_Q8_0) SENKOU_MD(FMT_FP8_B128, FMT_Q4F)
#endif
  { fprintf(stderr, "senkou: moe down: unsupported %s/%s\n", fmt_name(w.down.fmt), fmt_name(w.sdown.fmt)); exit(1); }
#undef SENKOU_MD
}
inline void launch_moe_comb(int T, const MoeSched* S, const float* part, const float* shgate, const float* inject, float* res, cudaStream_t st) {
  k_moe_combine<<<dim3(E / 256, T), 256, 0, st>>>(S, part, shgate, inject, res);
}
inline void launch_moe(int T, const MoeW& w, const MoeSched* S, const float* x, float* hbuf, const float* gsh, const float* ush, float* part,
                       const float* shgate, const float* inject, float* res, cudaStream_t st) {
  launch_moe_gu(T, w, S, x, hbuf, st);
  if (moe_dn_comb_on()) launch_moe_dn(T, w, S, hbuf, gsh, ush, part, st, DnComb{shgate, inject, res, true});
  else { launch_moe_dn(T, w, S, hbuf, gsh, ush, part, st); launch_moe_comb(T, S, part, shgate, inject, res, st); }
}
#endif  // SENKOU_LITE

// ---------------------------------------------------------------- PLE（build_ple）。1 ブロック = HC のストリーム 1 本、トークンは順に
struct PleArgs {
  const float* key;    // [T][HCD]（ple_key · emb）
  const float* value;  // [T][E]（ple_value · emb）
  const float* nk; const float* nq; const float* nc;  // [HCD]
  const float* conv_w; // [HCD][4]
  float* ring;         // [32][HCD]（正規化した gated、位置で引く）
  float* res;          // [T][HC][E]（in place）
};
__global__ void __launch_bounds__(1024) k_ple(PleArgs a, const Round* __restrict__ R, int T) {
  __shared__ float red[32];
  constexpr int PER = (E + 1023) / 1024;  // 3
  const int c = blockIdx.x, tid = threadIdx.x;
  const int p0 = R->p0;
  for (int t = 0; t < T; t++) {
    const int pos = p0 + t;
    float kv[PER], qv[PER], gv[PER];
    float ssk = 0.f, ssq = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int n = tid + i * 1024;
      kv[i] = n < E ? a.key[(size_t)t * HCD + c * E + n] : 0.f;
      qv[i] = n < E ? a.res[((size_t)t * HC + c) * E + n] : 0.f;
      ssk += kv[i] * kv[i]; ssq += qv[i] * qv[i];
    }
    const float rk = 1.0f / sqrtf(block_sum(ssk, red) / (float)E + EPS);
    const float rq = 1.0f / sqrtf(block_sum(ssq, red) / (float)E + EPS);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int n = tid + i * 1024;
      if (n < E) dot += ((kv[i] * rk) * a.nk[c * E + n]) * ((qv[i] * rq) * a.nq[c * E + n]);
    }
    float s = block_sum(dot, red) * (1.0f / sqrtf((float)E));
    const float mag = sqrtf(fminf(fmaxf(fabsf(s), 1e-6f), INFINITY));
    const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
    const float gate = sigmoidf_(sg * mag);
    float ssg = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int n = tid + i * 1024;
      gv[i] = n < E ? a.value[(size_t)t * E + n] * gate : 0.f;
      ssg += gv[i] * gv[i];
    }
    const float rg = 1.0f / sqrtf(block_sum(ssg, red) / (float)E + EPS);
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int n = tid + i * 1024;
      if (n < E) a.ring[(size_t)(pos & (PLE_RING - 1)) * HCD + c * E + n] = (gv[i] * rg) * a.nc[c * E + n];
    }
    __syncthreads();
    // out[ch, t] = Σ_k w[k, ch] · x[ch, t − (K−1−k)·dil]（k = 0 から順に足す）→ silu → hidden + (gated + conv)
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int n = tid + i * 1024;
      if (n >= E) continue;
      const int ch = c * E + n;
      float co = 0.f;
#pragma unroll
      for (int k = 0; k < PLE_K; k++) {
        const int pp = pos - (PLE_K - 1 - k) * PLE_DIL;
        const float xv = pp >= 0 ? a.ring[(size_t)(pp & (PLE_RING - 1)) * HCD + ch] : 0.f;
        const float term = xv * a.conv_w[(size_t)ch * 4 + k];
        co = k == 0 ? term : co + term;
      }
      co = siluf_(co);
      float* y = a.res + ((size_t)t * HC + c) * E + n;
      *y = qv[i] + (gv[i] + co);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- MTP の入力（graph_mtp: hnorm, enorm, concat）
// xin[t][c] = [rms_norm(emb_t)·enorm (E) ; rms_norm(h_t,c)·hnorm[c] (E)]。1 ブロック = (t, c)
__global__ void __launch_bounds__(1024) k_mtp_in(const float* __restrict__ emb, const float* __restrict__ h, const float* __restrict__ enorm,
                                                 const float* __restrict__ hnorm, float* __restrict__ xin) {
  __shared__ float red[32];
  constexpr int PER = (E + 1023) / 1024;
  const int t = blockIdx.x / HC, c = blockIdx.x % HC, tid = threadIdx.x;
  float ev[PER], hv[PER], sse = 0.f, ssh = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 1024;
    ev[i] = n < E ? emb[(size_t)t * E + n] : 0.f;
    hv[i] = n < E ? h[((size_t)t * HC + c) * E + n] : 0.f;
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

// ---------------------------------------------------------------- HEAD_1BIT（出力層の 2 段）
// 1 段目: 行ごとに符号 1 bit（K/32 語）と行スケール（平均 |w|）。点数 = scale_r · Σ_j sign_j · x_j
// 2 段目: 点数の上位 KTOP 行（+ 本体ではその位置のドラフトのトークン）だけを元の形式（Q6_K）で厳密に計算する
struct Head1 {
  int rows, K, words;     // words = K / 32
  const uint32_t* bits;   // [rows][words]
  const float* scale;     // [rows]
};
inline void build_head1_host(const float* w, int64_t rows, int K, std::vector<uint32_t>& bits, std::vector<float>& scale) {
  const int words = K / 32;
  bits.assign((size_t)rows * words, 0u);
  scale.assign(rows, 0.f);
  for (int64_t r = 0; r < rows; r++) {
    double s = 0;
    for (int k = 0; k < K; k++) {
      const float v = w[(size_t)r * K + k];
      s += fabs(v);
      if (v >= 0.f) bits[(size_t)r * words + k / 32] |= 1u << (k % 32);
    }
    scale[r] = (float)(s / K);
  }
}
// 1 段目（M4: __dp4a）: x[t] をトークンごとに対称 int8（q = rn(x / s_t)、s_t = max|x| / 127）にし、語 w（32 要素）の 32 bit を
// m_j = (w >> j) & 0x01010101（j = 0..7: 要素 j, j+8, j+16, j+24 の符号ビットを 0/1 のバイトに）として、x を同じ並び
// （xq[t][w][j] = q[32w+j] | q[32w+j+8] << 8 | q[32w+j+16] << 16 | q[32w+j+24] << 24）に詰めたものと __dp4a で S1 = Σ_{bit=1} q を取る。
// Σ sign·q = 2·S1 − Σ q なので、点数 = scale_r · s_t · (2·S1 − Sq_t)（前の fp32 の Σ sign·x を int8 の x で近似したもの。順位だけに使う）。
// 1 語の計算は前の 96 命令/トークンから、ビットの取り出し 16 命令（トークンで共有）+ __dp4a 8 回/トークンに。
// 1 行 = 4 レーン（uint4 で 5 回、1 行 320 B）、warp で 8 行ずつ（前と同じ）
// xq の uint4 の位置: 語 w の半分 hh。行の 4 レーン（sub = (w >> 2) & 3）が同じ e の語を同時に読むので、128 B の組の中で
// 2·sub と XOR して置く（前は 4 レーンが同じバンクで 4-way の衝突。M4）
__device__ __forceinline__ int h1_xq_pos(int tw, int w, int hh) {
  const int u = 2 * tw + hh;
  return (u & ~7) | ((u & 7) ^ (((w >> 2) & 3) << 1));
}
// M5: NK = 1 レーンが読む uint4 の数（5 = 80 語 = 全次元。3 / 2 = 先頭の 48 / 32 語だけ = MTP のドラフト用の縮めた表 --draft-head-words）
template <int T, int NK = 5>
__global__ void __launch_bounds__(256) k_head1_score(Head1 h, const float* __restrict__ x, int ldx, const int* __restrict__ xrow, float* __restrict__ score) {
  constexpr int K = E, NW = K / 32;          // 1 行の語数 80
  constexpr int NWU = 16 * NK;               // 使う語数
  __shared__ uint4 xq[T * NW * 2];           // [T][NW][8 int32]
  __shared__ float s_amax[T][8], s_sc[T];
  __shared__ int s_sq[T];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* xb = x + (xrow ? (size_t)(*xrow) * ldx : (size_t)0);
  // 1) トークンごとの max|x|（8 個ずつ読みを先に出す）
  if (tid < T) s_sq[tid] = 0;
#pragma unroll
  for (int t = 0; t < T; t++) {
    constexpr int NQ = K / 4 / 256 + ((K / 4) % 256 ? 1 : 0);
    float4 v[NQ];
#pragma unroll
    for (int b = 0; b < NQ; b++) { const int q = tid + 256 * b; v[b] = q < K / 4 ? ldg4f(xb + (size_t)t * ldx + q * 4) : make_float4(0.f, 0.f, 0.f, 0.f); }
    float m = 0.f;
#pragma unroll
    for (int b = 0; b < NQ; b++) m = fmaxf(m, fmaxf(fmaxf(fabsf(v[b].x), fabsf(v[b].y)), fmaxf(fabsf(v[b].z), fabsf(v[b].w))));
    m = warp_max(m);
    if (lane == 0) s_amax[t][wid] = m;
  }
  __syncthreads();
  if (tid < T) {
    float m = 0.f;
    for (int i = 0; i < 8; i++) m = fmaxf(m, s_amax[tid][i]);
    s_sc[tid] = m > 0.f ? m / 127.f : 1.f;
  }
  __syncthreads();
  // 2) 量子化して詰める: 1 スレッド = (t, 語 w, j) の int32 1 個（x の 4 要素 32w + j + {0, 8, 16, 24}）
  for (int i = tid; i < T * NW * 8; i += 256) {
    const int t = i / (NW * 8), r = i - t * NW * 8, w = r >> 3, j = r & 7;
    const float inv = 1.0f / s_sc[t];
    const float* xp = xb + (size_t)t * ldx + 32 * w + j;
    int pk = 0, sq = 0;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int q = max(-127, min(127, __float2int_rn(__ldg(xp + 8 * e) * inv)));
      sq += q; pk |= (q & 0xff) << (8 * e);
    }
    if (w >= NWU) sq = 0;
    ((int*)&xq[h1_xq_pos(t * NW + w, w, j >> 2)])[j & 3] = pk;
    sq = __reduce_add_sync(0xffffffffu, sq);  // 256 は (t, w, j) の並びで 32 の倍数ごとに t が同じ（NW·8 = 640 は 32 の倍数）
    if (lane == 0) atomicAdd(&s_sq[t], sq);
  }
  __syncthreads();
  float sct[T]; int sqt[T];
#pragma unroll
  for (int t = 0; t < T; t++) { sct[t] = s_sc[t]; sqt[t] = s_sq[t]; }
  const int sub = lane & 3, rw = lane >> 2;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  for (int r0 = warp * 8; r0 < h.rows; r0 += nwarps * 8) {
    const int r = r0 + rw;
    const bool ok = r < h.rows;
    int acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0;
    const uint4* rowp = (const uint4*)(h.bits + (size_t)(ok ? r : 0) * h.words);
    uint4 vv[NK];
#pragma unroll
    for (int k = 0; k < NK; k++) vv[k] = ldg16(rowp + sub + 4 * k);
#pragma unroll
    for (int k = 0; k < NK; k++) {
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const uint32_t wd = u4w(vv[k], e);
        const int w = 4 * (sub + 4 * k) + e;
#pragma unroll
        for (int t = 0; t < T; t++) {
          const uint4 a = xq[h1_xq_pos(t * NW + w, w, 0)], b = xq[h1_xq_pos(t * NW + w, w, 1)];
          int s = acc[t];
          s = __dp4a((int)(wd & 0x01010101u), (int)a.x, s); s = __dp4a((int)((wd >> 1) & 0x01010101u), (int)a.y, s);
          s = __dp4a((int)((wd >> 2) & 0x01010101u), (int)a.z, s); s = __dp4a((int)((wd >> 3) & 0x01010101u), (int)a.w, s);
          s = __dp4a((int)((wd >> 4) & 0x01010101u), (int)b.x, s); s = __dp4a((int)((wd >> 5) & 0x01010101u), (int)b.y, s);
          s = __dp4a((int)((wd >> 6) & 0x01010101u), (int)b.z, s); s = __dp4a((int)((wd >> 7) & 0x01010101u), (int)b.w, s);
          acc[t] = s;
        }
      }
    }
    const float sc = ok ? __ldg(h.scale + r) : 0.f;
#pragma unroll
    for (int t = 0; t < T; t++) {
      int v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (ok && sub == 0) score[(size_t)t * h.rows + r] = (float)(2 * v - sqt[t]) * (sc * sct[t]);
    }
  }
}
template <int T, int NK>
inline void head1_score_nk(const Head1& h, const float* x, int ldx, const int* xrow, float* score, cudaStream_t st) {
  const int bps = occ_blocks((const void*)k_head1_score<T, NK>, 256, 0);
  k_head1_score<T, NK><<<bps * n_sm(), 256, 0, st>>>(h, x, ldx, xrow, score);
}
template <int T>
inline void head1_score_go(const Head1& h, const float* x, int ldx, const int* xrow, float* score, cudaStream_t st) {
  if (h.K != E) { fprintf(stderr, "senkou: head1: K %d (want %d)\n", h.K, E); exit(1); }
  switch (h.words) {
    case E / 32: head1_score_nk<T, E / 512>(h, x, ldx, xrow, score, st); break;  // 1 レーン E / 512 個の uint4（125B: 5、35B: 4）
    case 48: if constexpr (T == 1) { head1_score_nk<T, 3>(h, x, ldx, xrow, score, st); break; } [[fallthrough]];
    case 32: if constexpr (T == 1) { head1_score_nk<T, 2>(h, x, ldx, xrow, score, st); break; } [[fallthrough]];
    default: fprintf(stderr, "senkou: head1: words %d (T %d) は未対応\n", h.words, T); exit(1);
  }
}
// ---- 0067 wave2: 行の多いとき（まとめた decode の 16〜32 行）の 1 段目を int8 の mma（m16n8k32、s32 で足す）で。
// k_head1_score は 1 起動 8 行までで、x の共有メモリの読みが律速（8 行で 415 µs、表 64.6 MB を行 8 個ごとに読み直す）。
// 値は k_head1_score と同じ: x の量子化（k_head1_quant）は同じ式、S1 = Σ_{bit=1} q は整数の和で厳密、点数の式も同じ → ビット単位で一致。
//  - A（16 行 × 32 要素）: 行の 1 バイト B（要素 8B .. 8B+7）をレーン c が受け持つ。下の 4 bit → a0 / a1、上の 4 bit → a2 / a3
//    （nib·0x00204081 & 0x01010101 で 4 bit を 4 バイトの 0/1 に）。レーン (g, c) は行 g / g + 8 の 32 B（128i + 32c ..）を読み、
//    その 32 バイト m = 0..31 がタイル (i, m)。タイルの k の枠 4c + j ↔ 要素 8(128i + 32c + m) + j、16 + 4c + j ↔ + 4 + j
//  - B（x の int8）: トークン n の要素 8B .. 8B + 7 の 8 バイト = (b0, b1)。m の 2 つ分を 16 B で 1 回読む（共有メモリの行 2112 B、
//    16 B のかたまり ch を ch ^ ((ch >> 4) & 3) に置いて 1/4 warp の読みの衝突をなくす）
constexpr int H1M_XS = E + 64;  // 共有メモリの x の行（バイト）
__device__ __forceinline__ int h1m_ch(int ch) { return ch ^ ((ch >> 4) & 3); }
// 0067 wave2: レーンあたり 32 B の読み（sm_121 の ld.global.nc.v8）。warp の命令が 8 行 × 128 B になる（16 B 読みの 8 行 × 64 B は
// 読みだけの計測で 215〜219 GB/s、32 B 読みは 235〜239 GB/s。0067 の計測）
struct u4x2 { uint4 a, b; };
__device__ __forceinline__ u4x2 ldg32(const void* p) {
  u4x2 v;
  asm volatile("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=r"(v.a.x), "=r"(v.a.y), "=r"(v.a.z), "=r"(v.a.w), "=r"(v.b.x), "=r"(v.b.y), "=r"(v.b.z), "=r"(v.b.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t h1m_spread(uint32_t nib) { return (nib * 0x00204081u) & 0x01010101u; }
__device__ __forceinline__ void imma16832(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// x [n][E]（fp32、行の間隔 ldx）→ xq [n][E]（int8）、sct[t] = s_t、sqt[t] = Σ q。k_head1_score の 1) 2) と同じ式（1 ブロック 1 トークン）
__global__ void __launch_bounds__(256) k_head1_quant(const float* __restrict__ x, int ldx, int8_t* __restrict__ xq, float* __restrict__ sct, int* __restrict__ sqt) {
  __shared__ float s_m[8];
  __shared__ int s_q[8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* xb = x + (size_t)t * ldx;
  float v[E / 256];
  float m = 0.f;
#pragma unroll
  for (int b = 0; b < E / 256; b++) { v[b] = xb[tid + 256 * b]; m = fmaxf(m, fabsf(v[b])); }
  m = warp_max(m);
  if (lane == 0) s_m[wid] = m;
  __syncthreads();
  float mm = 0.f;
  for (int i = 0; i < 8; i++) mm = fmaxf(mm, s_m[i]);
  const float sc = mm > 0.f ? mm / 127.f : 1.f;
  const float inv = 1.0f / sc;
  int sq = 0;
#pragma unroll
  for (int b = 0; b < E / 256; b++) {
    const int q = max(-127, min(127, __float2int_rn(v[b] * inv)));
    sq += q;
    xq[(size_t)t * E + tid + 256 * b] = (int8_t)q;
  }
  sq = __reduce_add_sync(0xffffffffu, sq);
  if (lane == 0) s_q[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    int s = 0;
    for (int i = 0; i < 8; i++) s += s_q[i];
    sct[t] = sc; sqt[t] = s;
  }
}
// score[t][r]（t < n ≤ 8·NT）。ブロック 512 スレッド（16 warp）、1 SM 1 ブロック。warp は 16 行の組を順に（次の組の 8 個の 16 B 読みを先に出す）
template <int NT>
__global__ void __launch_bounds__(512, 1) k_head1_mma(Head1 h, const int8_t* __restrict__ xq, const float* __restrict__ sct, const int* __restrict__ sqt, int n,
                                                      float* __restrict__ score) {
  extern __shared__ __align__(16) uint8_t h1m_sm[];  // [8·NT][H1M_XS]
  __shared__ float s_sc[8 * NT];
  __shared__ int s_sq[8 * NT];
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, c = lane & 3;
  for (int i = tid; i < 8 * NT * (E / 16); i += blockDim.x) {
    const int r = i / (E / 16), ch = i - r * (E / 16);
    const bool ok = r < n;
    const int8_t* p = xq + (size_t)(ok ? r : 0) * E + ch * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(h1m_sm + r * H1M_XS + h1m_ch(ch) * 16)), "l"(p), "r"(ok ? 16 : 0));
  }
  asm volatile("cp.async.commit_group;\n" ::);
  if (tid < 8 * NT) { s_sc[tid] = tid < n ? sct[tid] : 0.f; s_sq[tid] = tid < n ? sqt[tid] : 0; }
  const int ngr = (h.rows + 15) / 16;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5, nwarps = (gridDim.x * blockDim.x) >> 5;
  uint4 wa[4], wb[4], na[4], nb[4];
  auto ldw = [&](int gr, uint4 (&A)[4], uint4 (&B)[4]) {
    const int r0 = 16 * gr + g, r1 = r0 + 8;
    const uint8_t* p0 = (const uint8_t*)(h.bits + (size_t)min(r0, h.rows - 1) * h.words) + 32 * c;
    const uint8_t* p1 = (const uint8_t*)(h.bits + (size_t)min(r1, h.rows - 1) * h.words) + 32 * c;
#pragma unroll
    for (int i = 0; i < 2; i++) { const u4x2 v = ldg32(p0 + 128 * i); A[2 * i] = v.a; A[2 * i + 1] = v.b; }
#pragma unroll
    for (int i = 0; i < 2; i++) { const u4x2 v = ldg32(p1 + 128 * i); B[2 * i] = v.a; B[2 * i + 1] = v.b; }
  };
  if (warp < ngr) ldw(warp, wa, wb);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  for (int gr = warp; gr < ngr; gr += nwarps) {
    if (gr + nwarps < ngr) ldw(gr + nwarps, na, nb);
    int acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int mp = 0; mp < 16; mp++) {
        uint4 xb[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) xb[nt] = *(const uint4*)(h1m_sm + (8 * nt + g) * H1M_XS + h1m_ch(64 * i + 16 * c + mp) * 16);
#pragma unroll
        for (int hm = 0; hm < 2; hm++) {
          const int m = 2 * mp + hm;  // レーンの 32 B の中のバイト（wa[2i + (m >> 4)] の語 (m & 15) >> 2）
          const uint32_t ba = (u4w(wa[2 * i + (m >> 4)], (m & 15) >> 2) >> (8 * (m & 3))) & 0xffu;
          const uint32_t bb = (u4w(wb[2 * i + (m >> 4)], (m & 15) >> 2) >> (8 * (m & 3))) & 0xffu;
          const uint32_t a0 = h1m_spread(ba & 15u), a1 = h1m_spread(bb & 15u), a2 = h1m_spread(ba >> 4), a3 = h1m_spread(bb >> 4);
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            if (hm == 0) imma16832(acc[nt], a0, a1, a2, a3, xb[nt].x, xb[nt].y);
            else imma16832(acc[nt], a0, a1, a2, a3, xb[nt].z, xb[nt].w);
          }
        }
      }
    // acc[nt][q]: 行 16gr + g（q < 2）/ + 8、トークン 8nt + 2c + (q & 1)
    const int r0 = 16 * gr + g, r1 = r0 + 8;
    const float sc0 = r0 < h.rows ? __ldg(h.scale + r0) : 0.f, sc1 = r1 < h.rows ? __ldg(h.scale + r1) : 0.f;
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int t = 8 * nt + 2 * c + e;
        if (t >= n) continue;
        if (r0 < h.rows) score[(size_t)t * h.rows + r0] = (float)(2 * acc[nt][e] - s_sq[t]) * (sc0 * s_sc[t]);
        if (r1 < h.rows) score[(size_t)t * h.rows + r1] = (float)(2 * acc[nt][2 + e] - s_sq[t]) * (sc1 * s_sc[t]);
      }
#pragma unroll
    for (int i = 0; i < 4; i++) { wa[i] = na[i]; wb[i] = nb[i]; }
  }
}
constexpr int H1M_NMAX = 32;
// n ≤ H1M_NMAX。xq: [n][E] int8、sct / sqt: [n]（作業域）
inline void launch_head1_mma(const Head1& h, const float* x, int ldx, int n, int8_t* xq, float* sct, int* sqt, float* score, cudaStream_t st) {
  if (h.K != E || h.words != E / 32 || n < 1 || n > H1M_NMAX) { fprintf(stderr, "senkou: head1_mma: K %d words %d n %d\n", h.K, h.words, n); exit(1); }
  static bool prep = false;
  if (!prep) {
    smem_prepare((const void*)k_head1_mma<2>, 16 * H1M_XS, "k_head1_mma");
    smem_prepare((const void*)k_head1_mma<4>, 32 * H1M_XS, "k_head1_mma");
    prep = true;
  }
  k_head1_quant<<<n, 256, 0, st>>>(x, ldx, xq, sct, sqt);
  if (n <= 16) k_head1_mma<2><<<n_sm(), 512, 16 * H1M_XS, st>>>(h, xq, sct, sqt, n, score);
  else k_head1_mma<4><<<n_sm(), 512, 32 * H1M_XS, st>>>(h, xq, sct, sqt, n, score);
}
// 0068 Phase 3A: S = 1 の出力層の 1 段目（検証の T 行、DFlash2 の K + 1 行）を、行が h1mma_min() 以上なら k_head1_mma で（ビット単位で同じ点数。
// kbench head: 35B の表で T = 3 0.324 → 0.293、T = 5 0.338 → 0.296、T = 8 0.420 → 0.307 ms）。SENKOU_H1MMA_MIN=99 で前の k_head1_score
inline int h1mma_min() { static const int v = getenv("SENKOU_H1MMA_MIN") ? atoi(getenv("SENKOU_H1MMA_MIN")) : 3; return v; }
inline bool h1mma_ok(const Head1& h, int T, const int* xrow) { return !xrow && T >= h1mma_min() && T <= H1M_NMAX && h.K == E && h.words == E / 32; }
#ifndef SENKOU_LITE  // M6: プロトタイプでは重い起動関数を外してビルドを速くする
inline void launch_head1_score(int T, const Head1& h, const float* x, int ldx, const int* xrow, float* score, cudaStream_t st) {
  switch (T) {
    case 1: head1_score_go<1>(h, x, ldx, xrow, score, st); break; case 2: head1_score_go<2>(h, x, ldx, xrow, score, st); break;
    case 3: head1_score_go<3>(h, x, ldx, xrow, score, st); break; case 4: head1_score_go<4>(h, x, ldx, xrow, score, st); break;
    case 5: head1_score_go<5>(h, x, ldx, xrow, score, st); break; case 6: head1_score_go<6>(h, x, ldx, xrow, score, st); break;
    case 7: head1_score_go<7>(h, x, ldx, xrow, score, st); break; case 8: head1_score_go<8>(h, x, ldx, xrow, score, st); break;
  }
}
#endif  // SENKOU_LITE
// 上位 KTOP（≤ 1024）行の選択（同点は番号の小さい順、結果は番号の昇順で決定的）。2 段:
//   A: 行を NB 個の連続した区間に分け、ブロックごとに区間の上位 KTOP を基数選択（共有メモリ）→ buf[t][NB][KTOP]（番号順、足りない欄は番兵）
//   B: 1 トークン 1 ブロックで NB·KTOP 個から上位 KTOP → cand[t][nc]（nc = KTOP + 1 なら最後の欄に extra[t+1]）
// 前の 1 ブロック版は、しきい値と同じ値の行を 1 スレッドで先頭から探していて、24 万行で 11 ms かかっていた
// 区間数 nb は B 段の共有メモリ（2·nb·ktop·4 B）が収まるように ktop から決める（ktop = 64 なら 96、1024 なら 11）
constexpr int TOPK_NB = 96, TOPK_NBK = 12000;
inline int topk_nb(int ktop) { return std::max(1, std::min(TOPK_NB, TOPK_NBK / ktop)); }
__device__ __forceinline__ uint32_t fkey(float f) { const uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
// ブロック全体の排他的な前置和（2 本同時）。sh は 2·32 個の int
__device__ __forceinline__ void block_scan2(int a, int b, int& pa, int& pb, int& ta, int& tb, int* sh) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int xa = a, xb = b;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int ya = __shfl_up_sync(0xffffffffu, xa, o), yb = __shfl_up_sync(0xffffffffu, xb, o);
    if (lane >= o) { xa += ya; xb += yb; }
  }
  if (lane == 31) { sh[wid] = xa; sh[32 + wid] = xb; }
  __syncthreads();
  if (threadIdx.x == 0) {
    int sa = 0, sb = 0;
    for (int i = 0; i < nw; i++) { const int va = sh[i], vb = sh[32 + i]; sh[i] = sa; sh[32 + i] = sb; sa += va; sb += vb; }
    sh[64] = sa; sh[65] = sb;
  }
  __syncthreads();
  pa = sh[wid] + xa - a; pb = sh[32 + wid] + xb - b; ta = sh[64]; tb = sh[65];
  __syncthreads();
}
// keys[0..n) の上位 k 個のしきい値（k 番目に大きいキー）と、それと同じキーから取る数 need。hist は 256 個
__device__ __forceinline__ void radix_select(const uint32_t* keys, int n, int k, int* hist, uint32_t* s_thr, int* s_need) {
  if (threadIdx.x == 0) { *s_thr = 0u; *s_need = k; }
  uint32_t hmask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t pre = *s_thr;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
      const int i = i0 + threadIdx.x;
      const bool in = i < n && (keys[i] & hmask) == pre;
      const uint32_t bin = in ? (keys[i] >> shift) & 255u : 256u + (threadIdx.x & 31);
      const uint32_t act = __ballot_sync(0xffffffffu, in);
      const uint32_t same = __match_any_sync(0xffffffffu, bin);  // 同じ bin のレーンをまとめて 1 回の atomic に
      if (in && (__ffs(same & act) - 1) == (int)(threadIdx.x & 31)) atomicAdd(&hist[bin], __popc(same & act));
    }
    __syncthreads();
    if (threadIdx.x < 32) {  // 0067 wave2: 前は thread 0 が 256 個を順に（4 段で 1024 回の依存した読み）。warp で 8 個ずつ、レーンの前置和で同じ位置を探す
      const int l = threadIdx.x, need = *s_need;
      int h8[8], s = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) { h8[i] = hist[255 - 8 * l - i]; s += h8[i]; }
      int inc = s;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += y; }
      if (inc - s < need && need <= inc) {
        int cum = inc - s;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          if (cum + h8[i] >= need) { *s_thr = pre | ((uint32_t)(255 - 8 * l - i) << shift); *s_need = need - cum; break; }
          cum += h8[i];
        }
      }
    }
    hmask |= 255u << shift;
    __syncthreads();
  }
}
// keys[0..n)（番号 idx[i]、番号の昇順に並んでいる）から、キー > thr のものと、キー == thr のうち先頭 need 個を、番号順に out へ
__device__ __forceinline__ void ordered_pick(const uint32_t* keys, const int* idx, int n, uint32_t thr, int need, uint32_t* okey, int* oidx, int* sh) {
  const int per = (n + blockDim.x - 1) / blockDim.x, b0 = threadIdx.x * per, b1 = min(n, b0 + per);
  int gt = 0, eq = 0;
  for (int i = b0; i < b1; i++) { gt += keys[i] > thr; eq += keys[i] == thr; }
  int pg, pe, tg, te;
  block_scan2(gt, eq, pg, pe, tg, te, sh);
  for (int i = b0; i < b1; i++) {
    const uint32_t kk = keys[i];
    if (kk > thr) { const int pos = pg + min(pe, need); okey[pos] = kk; oidx[pos] = idx ? idx[i] : i; pg++; }
    else if (kk == thr) { if (pe < need) { const int pos = pg + pe; okey[pos] = kk; oidx[pos] = idx ? idx[i] : i; } pe++; }
  }
}
__global__ void __launch_bounds__(256) k_topk_a(const float* __restrict__ score, int rows, int ktop, uint32_t* __restrict__ bkey, int* __restrict__ bidx) {
  extern __shared__ uint32_t keys[];  // [slice]
  __shared__ int hist[256], sh[66];
  __shared__ uint32_t s_thr;
  __shared__ int s_need;
  const int t = blockIdx.y, b = blockIdx.x;
  const int slice = (rows + gridDim.x - 1) / gridDim.x, r0 = b * slice, n = max(0, min(rows, r0 + slice) - r0);
  const float* sc = score + (size_t)t * rows + r0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) keys[i] = fkey(sc[i]);
  __syncthreads();
  uint32_t* ok = bkey + ((size_t)t * gridDim.x + b) * ktop;
  int* oi = bidx + ((size_t)t * gridDim.x + b) * ktop;
  const int kk = min(ktop, n);
  for (int i = kk + threadIdx.x; i < ktop; i += blockDim.x) { ok[i] = 0u; oi[i] = 0x7fffffff; }  // 番兵（キー 0 は最小）
  if (kk == 0) return;
  radix_select(keys, n, kk, hist, &s_thr, &s_need);
  const uint32_t thr = s_thr; const int need = s_need;
  // 番号は r0 + i（keys の位置 i）。ordered_pick は idx = null なら位置を書くので、あとで r0 を足す
  ordered_pick(keys, nullptr, n, thr, need, ok, oi, sh);
  __syncthreads();
  for (int i = threadIdx.x; i < kk; i += blockDim.x) oi[i] += r0;
}
__global__ void __launch_bounds__(1024) k_topk_b(const uint32_t* __restrict__ bkey, const int* __restrict__ bidx, int nb, int ktop, int nc,
                                                 const int* __restrict__ extra, int T, int* __restrict__ cand) {
  extern __shared__ uint32_t sm[];  // keys[n] | idx[n] | okey[ktop]
  __shared__ int hist[256], sh[66];
  __shared__ uint32_t s_thr;
  __shared__ int s_need;
  const int t = blockIdx.x, n = nb * ktop;
  uint32_t* keys = sm; int* idx = (int*)(sm + n); uint32_t* okey = sm + 2 * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { keys[i] = bkey[(size_t)t * n + i]; idx[i] = bidx[(size_t)t * n + i]; }
  __syncthreads();
  radix_select(keys, n, ktop, hist, &s_thr, &s_need);
  int* o = cand + (size_t)t * nc;
  ordered_pick(keys, idx, n, s_thr, s_need, okey, o, sh);
  __syncthreads();
  if (threadIdx.x == 0 && nc > ktop) o[ktop] = (extra && t + 1 < T) ? extra[t + 1] : o[0];
}
// ---- 0068 Phase 3A: 上位 KTOP の選択を 2 起動で（topk2）。前の 2 段（A: 行あたり 93 ブロックが区間の上位 KTOP を基数選択、B: 合わせる）は
// A の基数選択（2,670 個 × 4 段）が律速で、35B の出力層（248,320 行、KTOP 128）で T = 1 0.074、T = 4 0.139、T = 8 0.200 ms。
//   G: 32 個ずつの組の最大のキー gmax[t][g]（g < G = ⌈rows / 32⌉。組を warp で、行あたり TOPK2_NB ブロック）
//   S: 1 行 1 ブロック（1024 スレッド）。gmax の上位 KTOP 番目 thr0 を基数選択（KTOP 個の組の最大が thr0 以上なので、全体の KTOP 番目のキー ≥ thr0）。
//      キー ≥ thr0 の行を番号順に共有メモリへ詰め（8192 個ずつの塊、スレッドが連続 8 個）、その中で前と同じ基数選択 + 番号順の取り出し。
//      候補が TOPK2_CAP を超えたら（同じ値が多いとき）行全体から直接（遅いが同じ結果）
// 結果（キーの降順で上位 KTOP、同点は番号の小さい順の集合を、番号の昇順に）は前の 2 段と同じ（senkou_test の topk2 で全一致を確かめる）
constexpr int TOPK2_NB = 96, TOPK2_CAP = 4096;
// 0068 Phase 3A の kbench head（35B、KTOP 128）: T = 1 0.074 → 0.172、T = 4 0.139 → 0.186、T = 8 0.200 → 0.200 ms で遅い（S が 1 行 1 ブロックで 1 MB を読む）。
// 既定は切（SENKOU_TOPK2=1 で入る）。保留: S の詰めを多ブロックに分ける形は未検証
inline int& topk2_flag() { static int v = getenv("SENKOU_TOPK2") ? atoi(getenv("SENKOU_TOPK2")) : 0; return v; }
__global__ void __launch_bounds__(256) k_topk2_gmax(const float* __restrict__ score, int rows, uint32_t* __restrict__ gmax) {
  const int t = blockIdx.y, lane = threadIdx.x & 31;
  const int G = (rows + 31) >> 5, nw = gridDim.x * 8;
  const float* sc = score + (size_t)t * rows;
  for (int g = blockIdx.x * 8 + (threadIdx.x >> 5); g < G; g += nw) {
    const int i = g * 32 + lane;
    uint32_t k = i < rows ? fkey(__ldcg(sc + i)) : 0u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, o));
    if (lane == 0) gmax[(size_t)t * G + g] = k;
  }
}
// 行全体（global のキー）から上位 k: radix_select / ordered_pick と同じ手順を global の読みで（候補が溢れたときだけ）
__device__ void topk2_full(const float* __restrict__ sc, int n, int k, int* hist, uint32_t* s_thr, int* s_need, int* sh, uint32_t* okey, int* out) {
  if (threadIdx.x == 0) { *s_thr = 0u; *s_need = k; }
  uint32_t hmask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t pre = *s_thr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const uint32_t kk = fkey(sc[i]);
      if ((kk & hmask) == pre) atomicAdd(&hist[(kk >> shift) & 255u], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int need = *s_need, cum = 0;
      for (int b = 255; b >= 0; b--) { if (cum + hist[b] >= need) { *s_thr = pre | ((uint32_t)b << shift); *s_need = need - cum; break; } cum += hist[b]; }
    }
    hmask |= 255u << shift;
    __syncthreads();
  }
  const uint32_t thr = *s_thr; const int need = *s_need;
  const int per = (n + blockDim.x - 1) / blockDim.x, b0 = threadIdx.x * per, b1 = min(n, b0 + per);
  int gt = 0, eq = 0;
  for (int i = b0; i < b1; i++) { const uint32_t kk = fkey(sc[i]); gt += kk > thr; eq += kk == thr; }
  int pg, pe, tg, te;
  block_scan2(gt, eq, pg, pe, tg, te, sh);
  for (int i = b0; i < b1; i++) {
    const uint32_t kk = fkey(sc[i]);
    if (kk > thr) { const int pos = pg + min(pe, need); okey[pos] = kk; out[pos] = i; pg++; }
    else if (kk == thr) { if (pe < need) { const int pos = pg + pe; okey[pos] = kk; out[pos] = i; } pe++; }
  }
}
__global__ void __launch_bounds__(1024) k_topk2_sel(const float* __restrict__ score, int rows, const uint32_t* __restrict__ gmax, int ktop, int nc,
                                                    const int* __restrict__ extra, int T, int* __restrict__ cand) {
  extern __shared__ uint32_t sm2[];  // gk[G] | ck[CAP] | ci[CAP] | okey[ktop]
  __shared__ int hist[256], sh[66], s_cnt;
  __shared__ uint32_t s_thr;
  __shared__ int s_need;
  const int t = blockIdx.x, G = (rows + 31) >> 5;
  uint32_t* gk = sm2; uint32_t* ck = sm2 + G; int* ci = (int*)(ck + TOPK2_CAP); uint32_t* okey = (uint32_t*)(ci + TOPK2_CAP);
  const float* sc = score + (size_t)t * rows;
  int* o = cand + (size_t)t * nc;
  for (int i = threadIdx.x; i < G; i += blockDim.x) gk[i] = gmax[(size_t)t * G + i];
  if (threadIdx.x == 0) s_cnt = 0;
  __syncthreads();
  uint32_t thr0 = 0u;
  if (G >= ktop) { radix_select(gk, G, ktop, hist, &s_thr, &s_need); thr0 = s_thr; }
  // キー ≥ thr0 を番号順に詰める（塊 8192 個、スレッド j は連続 8 個 [8j, 8j + 8)）
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  for (int base = 0; base < rows; base += 8192) {
    const int i0 = base + 8 * threadIdx.x;
    uint32_t kk[8];
    int c = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) { const int i = i0 + j; kk[j] = i < rows ? fkey(__ldcg(sc + i)) : 0u; c += i < rows && kk[j] >= thr0; }
    int x = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += y; }
    if (lane == 31) sh[wid] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
      int v = sh[threadIdx.x], w = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, w, d); if (threadIdx.x >= d) w += y; }
      sh[32 + threadIdx.x] = w - v;  // 排他的な前置和
      if (threadIdx.x == 31) sh[64] = w;
    }
    __syncthreads();
    int pos = s_cnt + sh[32 + wid] + x - c;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int i = i0 + j;
      if (i < rows && kk[j] >= thr0) { if (pos < TOPK2_CAP) { ck[pos] = kk[j]; ci[pos] = i; } pos++; }
    }
    __syncthreads();
    if (threadIdx.x == 0) s_cnt += sh[64];
    __syncthreads();
  }
  const int n = s_cnt;
  if (n <= TOPK2_CAP) {
    radix_select(ck, n, ktop, hist, &s_thr, &s_need);
    ordered_pick(ck, ci, n, s_thr, s_need, okey, o, sh);
  } else {
    topk2_full(sc, rows, ktop, hist, &s_thr, &s_need, sh, okey, o);
  }
  __syncthreads();
  if (threadIdx.x == 0 && nc > ktop) o[ktop] = (extra && t + 1 < T) ? extra[t + 1] : o[0];
}
// 作業領域 bkey/bidx は T·topk_nb(ktop)·ktop 個（≤ TMAX·TOPK_NBK·… なので TMAX·12288 あれば足りる）
constexpr size_t TOPK_WS = 12288;
inline void launch_topk(const float* score, int rows, int ktop, int nc, const int* extra, int T, uint32_t* bkey, int* bidx, int* cand, cudaStream_t st) {
  // 0068 Phase 3A: topk2（gmax は bkey に [T][G]。G ≤ TOPK_WS のとき = rows ≤ 393,216）
  const int G = (rows + 31) / 32;
  const int s2 = (G + 2 * TOPK2_CAP + ktop) * 4;
  if (topk2_flag() && ktop <= rows && G <= (int)TOPK_WS && s2 + 2048 <= SMEM_OPTIN) {
    occ_blocks((const void*)k_topk2_sel, 1024, s2);
    k_topk2_gmax<<<dim3(TOPK2_NB, T), 256, 0, st>>>(score, rows, bkey);
    k_topk2_sel<<<T, 1024, s2, st>>>(score, rows, bkey, ktop, nc, extra, T, cand);
    return;
  }
  const int nb = topk_nb(ktop), slice = (rows + nb - 1) / nb;
  const int sa = slice * 4, sb = (2 * nb * ktop + ktop) * 4;
  occ_blocks((const void*)k_topk_a, 256, sa);
  occ_blocks((const void*)k_topk_b, 1024, sb);
  k_topk_a<<<dim3(nb, T), 256, sa, st>>>(score, rows, ktop, bkey, bidx);
  k_topk_b<<<T, 1024, sb, st>>>(bkey, bidx, nb, ktop, nc, extra, T, cand);
}
// 2 段目: 選んだ行だけを厳密に（warp で 1 行）。out[t][j]（j < nc）。x は xrow があればその行から
__global__ void __launch_bounds__(256) k_head_exact_rows(QW w, const int* __restrict__ cand, int nc, const float* __restrict__ x, int ldx,
                                                         const int* __restrict__ xrow, float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int t = blockIdx.y;
  if (warp >= nc) return;
  const int r = cand[(size_t)t * nc + warp];
  float acc[1] = {0.f};
  const float* xb = x + (xrow ? (size_t)(*xrow) * ldx : (size_t)0);
  const XPlain xl{xb + (size_t)t * ldx, ldx};
  if (w.fmt == FMT_Q6_K) row_dot_lane<FMT_Q6_K, 1>(w, (size_t)r, xl, acc, lane, tabs_global());
  else row_dot_any<1>(w, (size_t)r, xl, acc, lane);
  const float v = warp_sum(acc[0]);
  if (lane == 0) out[(size_t)t * nc + warp] = v;
}
// 候補の中の最大（同点は番号の小さい方）、上位 2 つの差を見るための logsumexp（候補 ktop 行の中で）、
// ドラフトの logit（nc > ktop のとき最後の欄）、上位 NCAND（--ban-ngram 用）。1 warp で 1 トークン
constexpr int NCAND = 8;
__global__ void __launch_bounds__(32) k_cand_finish(const float* __restrict__ vals, const int* __restrict__ cand, int ktop, int nc,
                                                    int* __restrict__ out_idx, float* __restrict__ out_val, float* __restrict__ out_lse,
                                                    float* __restrict__ out_dlog, int* __restrict__ out_top) {
  const int t = blockIdx.x, lane = threadIdx.x;
  const float* v = vals + (size_t)t * nc;
  const int* c = cand + (size_t)t * nc;
  uint32_t picked[(1025 + 31) / 32];  // 候補の位置ごとの「選んだ」印（レーンの受け持ちだけ）
#pragma unroll
  for (int i = 0; i < (1025 + 31) / 32; i++) picked[i] = 0u;
  float B = -INFINITY; int BI = 0x7fffffff;
  for (int k = 0; k < NCAND; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff, bj = -1;
    for (int j = lane, ii = 0; j < nc; j += 32, ii++) {
      if ((picked[ii >> 5] >> (ii & 31)) & 1u) continue;
      const float x = v[j]; const int r = c[j];
      if (x > bv || (x == bv && r < bi)) { bv = x; bi = r; bj = j; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o), oj = __shfl_xor_sync(0xffffffffu, bj, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bj = oj; }
    }
    if (k == 0) { B = bv; BI = bi; }
    if (bj >= 0 && (bj & 31) == lane) { const int ii = bj >> 5; picked[ii >> 5] |= 1u << (ii & 31); }
    if (out_top && lane == 0) out_top[(size_t)t * NCAND + k] = bi == 0x7fffffff ? BI : bi;
    if (!out_top) break;
  }
  if (out_lse) {
    // M7: 分母は重複を除いた全候補（nc > ktop なら最後の欄のドラフトも。上位 ktop 行に同じ番号があれば数えない）。
    // ドラフトの logit が候補の最大より大きいこともあるので、最大は両方から取る
    bool dup = true;
    float xd = -INFINITY;
    if (nc > ktop) {
      const int cd = c[ktop];
      bool f = false;
      for (int j = lane; j < ktop; j += 32) f |= c[j] == cd;
      dup = __any_sync(0xffffffffu, f);
      xd = v[ktop];
    }
    const float M = dup ? B : fmaxf(B, xd);
    float s = 0.f;
    for (int j = lane; j < ktop; j += 32) s += expf(v[j] - M);
    s = warp_sum(s);
    if (!dup) s += expf(xd - M);
    if (lane == 0) out_lse[t] = M + logf(s);
  }
  if (lane == 0) {
    out_idx[t] = BI;
    if (out_val) out_val[t] = B;
    if (out_dlog) out_dlog[t] = nc > ktop ? v[ktop] : B;
  }
}

// ---------------------------------------------------------------- 出力の選択
// 行ごとの最大（同点は番号の小さい方）と logsumexp。1 ブロック 1024 スレッドで 1 行
__global__ void __launch_bounds__(1024) k_argmax(const float* __restrict__ logits, int n, int* __restrict__ out_idx, float* __restrict__ out_val,
                                                 float* __restrict__ out_lse) {
  __shared__ float rv[32]; __shared__ int ri[32]; __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* x = logits + (size_t)t * n;
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (int i = tid; i < n; i += 1024) { const float v = x[i]; if (v > bv) { bv = v; bi = i; } }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { rv[wid] = bv; ri[wid] = bi; }
  __syncthreads();
  float B = rv[0]; int BI = ri[0];
  for (int i = 1; i < 32; i++) if (rv[i] > B || (rv[i] == B && ri[i] < BI)) { B = rv[i]; BI = ri[i]; }
  if (out_lse) {
    float s = 0.f;
    for (int i = tid; i < n; i += 1024) s += expf(x[i] - B);
    s = block_sum(s, red);
    if (tid == 0) out_lse[t] = B + logf(s);
  }
  if (tid == 0) { out_idx[t] = BI; if (out_val) out_val[t] = B; }
}
// 候補の上位 NCAND 個（--ban-ngram 用）。1 ブロックで 1 行、NCAND 回の最大探し
__global__ void __launch_bounds__(1024) k_topn(const float* __restrict__ logits, int n, int* __restrict__ cand) {
  __shared__ float rv[32]; __shared__ int ri[32]; __shared__ int picked[NCAND];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* x = logits + (size_t)t * n;
  for (int k = 0; k < NCAND; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) {
      bool skip = false;
      for (int j = 0; j < k; j++) skip |= picked[j] == i;
      const float v = x[i];
      if (!skip && v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[wid] = bv; ri[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float B = rv[0]; int BI = ri[0];
      for (int i = 1; i < 32; i++) if (rv[i] > B || (rv[i] == B && ri[i] < BI)) { B = rv[i]; BI = ri[i]; }
      picked[k] = BI; cand[(size_t)t * NCAND + k] = BI;
    }
    __syncthreads();
  }
}
}  // namespace senkou
