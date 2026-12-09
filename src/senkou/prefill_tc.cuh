// senkou M9: 長い prefill のテンソルコア版（高速モード専用。値は fp32 / fp16 の経路から変わる）
//
// 1) 融合 INT8 MoE（k_t8_moe<F, GU, WW>）: Strata（MIT。THIRD_PARTY_LICENSES.md）の src/prefill/moe_fused_iq.cu と同じ算術。
//    活性化は 32 要素ごとに int8 + fp32 の倍率（64 要素 = 80 B: 符号 64 + {d0, d1} + 8 B の空き）、重みは senkou の SOA から
//    Dec / DecI で 32 要素ずつ int8 + 倍率に直して共有メモリへ（2 枚を交互に）、mma.sync m16n8k32（s8 × s8 → s32）。
//    int32 の内積は C = 0x4B400000（1.5·2^23 のビット）から始めるので、float として読んで 1.5·2^23 を引けば内積（I2F なし）。
//    重みの倍率が 16 要素ごと（IQ2_S）は m16n8k16 を 2 回。gate/up は SwiGLU の後 H を 32 特徴ごとに int8 にして書き、down はそれを読む。
//    1 ブロック = (エキスパート e の TR 行のトークン, WR 行の重み)。トークンの並び（perm）は ecnt / eoff / elist / items で受ける
//    （prefill の k_pf_route → k_pf_fill の表。decode のまとめた検証でも同じ表を作れば使える）。
//    各エキスパートの重みは (トークン TR 行のタイル) ごとに 1 回読む（B = 4096 で 1 エキスパートの平均 80 トークン）。
// 2) FP16 テンソルコアの flash attention（k_fa16）: 因果 + QSA の塊のビット、オンラインの softmax、出力に sigmoid(gate) を掛ける。
// 3) QSA の indexer のスコア（k_idx_score16）: 64 クエリで圧縮鍵の読みを共有する（Hibana 方式）。
#pragma once
#include "prefill.cuh"

namespace senkou {

// ---------------------------------------------------------------- 足りない形式の int8 の取り出し（DecI の続き。get8 と同じ要素の並び）
template <> struct DecI<FMT_Q5_0> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q5_0>& d, int) { return d.d; }
  __device__ __forceinline__ static void get(const Dec<FMT_Q5_0>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const int hi = g >> 1, j0 = (g & 1) * 8;
    uint32_t o[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int j = j0 + 4 * h;
      const uint32_t wq = u4w(d.qs, j >> 2);
      const uint32_t nb = hi ? (wq >> 4) & 0x0F0F0F0Fu : wq & 0x0F0F0F0Fu;
      const uint32_t bits = (d.qh >> (j + 16 * hi)) & 0xFu;
      const uint32_t q = nb | (((bits * 0x00204081u) & 0x01010101u) << 4);  // 各バイト 0..31
      o[h] = (q + 0x70707070u) ^ 0x80808080u;                               // q − 16 の int8
    }
    w0 = o[0]; w1 = o[1];
  }
};
template <> struct DecI<FMT_IQ4_NL> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_IQ4_NL>& d, int) { return d.d; }
  __device__ __forceinline__ static void get(const Dec<FMT_IQ4_NL>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const int hi = g >> 1, j0 = (g & 1) * 8;
    const uint32_t a = u4w(d.qs, j0 >> 2), b = u4w(d.qs, (j0 >> 2) + 1);
    w0 = iq4_lut4(hi ? (a >> 4) & 0x0F0F0F0Fu : a & 0x0F0F0F0Fu) ^ 0x80808080u;
    w1 = iq4_lut4(hi ? (b >> 4) & 0x0F0F0F0Fu : b & 0x0F0F0F0Fu) ^ 0x80808080u;
  }
};
template <> struct DecI<FMT_Q2_0> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q2_0>& d, int) { return d.d; }
  __device__ __forceinline__ static void get(const Dec<FMT_Q2_0>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const uint32_t wd = u4w(d.qs, g >> 1);
    const uint32_t bits = (wd >> (16 * (g & 1))) & 0xffffu;
    uint32_t o[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t t = (bits >> (8 * h)) & 0xFFu;
      const uint32_t q = (t | (t << 6) | (t << 12) | (t << 18)) & 0x03030303u;  // 各バイト 0..3
      o[h] = (q + 0x7F7F7F7Fu) ^ 0x80808080u;                                   // q − 1
    }
    w0 = o[0]; w1 = o[1];
  }
};

// 0059: Q4_K / Q5_K（値 = d1·q − m1 のずれのある形式）。int8 の内積は対称な形式しか扱わないので、副ブロック（32 要素）ごとに
// 範囲の上限 B = max(|m1|, |d1·qmax − m1|) で int8 に量子化し直す（倍率 B / 127。誤差は 1 要素 B / 254 以下 ≈ 0.03·d1。高速モードだけ）
template <int QMAX, class D>
__device__ __forceinline__ float k_req_scale(const D& d) { return fmaxf(fabsf(d.m1), fabsf(d.d1 * (float)QMAX - d.m1)) * (1.0f / 127.0f); }
template <int QMAX, class D>
__device__ __forceinline__ uint32_t k_req4(const D& d, uint32_t q) {  // 各バイト 0..QMAX → int8 4 個
  const float s = k_req_scale<QMAX>(d), inv = s > 0.f ? 1.0f / s : 0.f;
  uint32_t o = 0;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int v = __float2int_rn((d.d1 * (float)((q >> (8 * k)) & 0xFFu) - d.m1) * inv);
    o |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, v)) << (8 * k);
  }
  return o;
}
template <> struct DecI<FMT_Q4_K> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q4_K>& d, int) { return k_req_scale<15>(d); }
  __device__ __forceinline__ static void get(const Dec<FMT_Q4_K>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    w0 = k_req4<15>(d, d.q4(g, 0));
    w1 = k_req4<15>(d, d.q4(g, 1));
  }
};
template <> struct DecI<FMT_Q5_K> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q5_K>& d, int) { return k_req_scale<31>(d); }
  __device__ __forceinline__ static void get(const Dec<FMT_Q5_K>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    w0 = k_req4<31>(d, d.q4(g, 0));
    w1 = k_req4<31>(d, d.q4(g, 1));
  }
};

// 0060: BF16（HF の MTP の experts を --mtp-q4 なしで高速 prefill に通すとき）。16 要素ごとに absmax / 127 で int8 にし直す（高速モードだけ）
template <> struct DecI<FMT_BF16> {
  static constexpr int NSC = 2;
  __device__ __forceinline__ static float amax16(const Dec<FMT_BF16>& d, int h) {
    float m = 0.f;
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const uint4 v = ldg16(d.p + h * 32 + q * 16);
#pragma unroll
      for (int i = 0; i < 4; i++) { const uint32_t x = u4w(v, i); m = fmaxf(m, fmaxf(fabsf(__uint_as_float(x << 16)), fabsf(__uint_as_float(x & 0xffff0000u)))); }
    }
    return m;
  }
  __device__ __forceinline__ static float sc(const Dec<FMT_BF16>& d, int h) { return amax16(d, h) * (1.0f / 127.0f); }
  __device__ __forceinline__ static void get(const Dec<FMT_BF16>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs& tb) {
    float ks, inv;  // Codex #10: 127 / a は a が小さいと Inf（0·Inf = NaN）。小さい a は 2^100 倍してから（q127_prep）
    q127_prep(amax16(d, g >> 1), ks, inv);
    float o[8];
    d.get8(g, o, tb);
    uint32_t r[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < 8; k++) r[k >> 2] |= (uint32_t)(uint8_t)(int8_t)q127s_dev(o[k], ks, inv) << (8 * (k & 3));
    w0 = r[0]; w1 = r[1];
  }
};

// 0069: Q6_K（UD-Q5_K_* / UD-Q6_K* の routed experts）。q − 32 は int8 にそのまま（値は厳密）、倍率は 16 要素ごとの d·sc（NSC 2）
template <> struct DecI<FMT_Q6_K> {
  static constexpr int NSC = 2;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q6_K>& d, int h) { return h ? d.ds1 : d.ds0; }
  __device__ __forceinline__ static void get(const Dec<FMT_Q6_K>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const uint4& L = g < 2 ? d.l0 : d.l1;
    const uint4& H = g < 2 ? d.h0 : d.h1;
    uint32_t o[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t lw = u4w(L, (g & 1) * 2 + h), hw = u4w(H, (g & 1) * 2 + h);
      const uint32_t q = ((lw >> d.shl) & 0x0F0F0F0Fu) | (((hw >> d.shh) & 0x03030303u) << 4);  // 各バイト 0..63
      o[h] = ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;                                    // q − 32 の int8（バイトをまたぐ借りなし）
    }
    w0 = o[0]; w1 = o[1];
  }
};
// 0069: FP8_B128（公式 FP8 の routed experts）。16 要素ごとに absmax / 127 で int8 にし直す（BF16 と同じ。高速モードだけ）
template <> struct DecI<FMT_FP8_B128> {
  static constexpr int NSC = 2;
  __device__ __forceinline__ static float amax16(const Dec<FMT_FP8_B128>& d, int h, const Tabs& tb) {
    float o[8], m = 0.f;
#pragma unroll
    for (int q = 0; q < 2; q++) {
      d.get8(2 * h + q, o, tb);
#pragma unroll
      for (int k = 0; k < 8; k++) m = fmaxf(m, fabsf(o[k]));
    }
    return m;
  }
  __device__ __forceinline__ static float sc(const Dec<FMT_FP8_B128>& d, int h) { return amax16(d, h, Tabs{}) * (1.0f / 127.0f); }
  __device__ __forceinline__ static void get(const Dec<FMT_FP8_B128>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs& tb) {
    float ks, inv;
    q127_prep(amax16(d, g >> 1, tb), ks, inv);
    float o[8];
    d.get8(g, o, tb);
    uint32_t r[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < 8; k++) r[k >> 2] |= (uint32_t)(uint8_t)(int8_t)q127s_dev(o[k], ks, inv) << (8 * (k & 3));
    w0 = r[0]; w1 = r[1];
  }
};

// ---------------------------------------------------------------- 融合 INT8 MoE
constexpr int T8_AB = 80;                 // 活性化 64 要素のバイト数: 符号 64 + {d0, d1}（fp32）+ 空き 8
constexpr int T8_MAGIC = 0x4B400000;      // 1.5·2^23 のビット
constexpr float T8_MAGICF = 12582912.0f;
constexpr int T8_THREADS = 512;           // 16 warp
constexpr int T8_WLD = 80;                // 共有メモリの重み 1 行（64 要素）: int8 64 + 16（ldmatrix のバンクずらし）
constexpr int T8_ASTAGES = 4;             // 活性化の cp.async の深さ（64 要素ずつ）
__host__ __device__ constexpr int t8_tr(int ww) { return 256 / ww; }   // 1 ブロックのトークン行
__host__ __device__ constexpr int t8_wr(int ww) { return 64 * ww; }    // 1 ブロックの重み行
template <int F> struct T8Grid { static constexpr int v = F == FMT_IQ2_S ? 8192 : F == FMT_IQ3_XXS ? 1024 : 0; };
template <int F> __host__ __device__ constexpr bool t8_k16() { return DecI<F>::NSC == 2; }
template <int F, int WW>
__host__ __device__ constexpr int t8_smem() {
  return 2 * t8_wr(WW) * T8_WLD + 2 * t8_wr(WW) * 4 * 4 + T8_ASTAGES * t8_tr(WW) * T8_AB + t8_tr(WW) * 4 + T8Grid<F>::v;
}
// 仕事の表: items[i] = (e << 16) | j（エキスパート e のトークンのタイル j、TR 行ずつ）、eoff[NEXP] = 仕事の数
template <int TR>
__global__ void __launch_bounds__(NEXP) k_t8_scan(const int* __restrict__ ecnt, int* __restrict__ eoff, int* __restrict__ ecur, int* __restrict__ items) {
  __shared__ int s[NEXP], si[NEXP];
  const int e = threadIdx.x, c = ecnt[e], ni = (c + TR - 1) / TR;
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
__host__ __device__ constexpr int t8_items_max(int nslots, int tr) { return NEXP + nslots / tr; }

// int8 の符号: (v / amax)·127（M9 修正 #5。127 / amax は amax が 1e-37 などで Inf になり、v = 0 で NaN）
__device__ __forceinline__ float t8_q127(float v, float amax) { return q127_dev(v, amax); }
// 活性化の int8 化: 行 t（src[t·ldx ..] の K 要素）→ dst[t][K/64][80]。1 warp = 64 要素
__global__ void k_t8_quant(const float* __restrict__ x, int ldx, int K, int n, uint8_t* __restrict__ dst) {
  const int nb = K / 64;
  const long w = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (w >= (long)n * nb) return;
  const int t = (int)(w / nb), b = (int)(w - (long)t * nb);
  const float* p = x + (size_t)t * ldx + b * 64;
  const float v0 = p[lane], v1 = p[32 + lane];
  float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o)); a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o)); }
  a0 = fminf(a0, 3.0e38f); a1 = fminf(a1, 3.0e38f);  // inf / NaN の行で倍率を有限に（NaN は fminf で 3e38 になり、符号は 0 か ±127）
  uint8_t* o = dst + ((size_t)t * nb + b) * T8_AB;
  // M9 修正 #5: 127 / amax は amax が小さい（1e-37 など）と Inf になり、v = 0 で 0·Inf = NaN。(v / amax)·127 なら |v / amax| ≤ 1 で有限
  const int c0 = max(-127, min(127, __float2int_rn(t8_q127(v0, a0)))), c1 = max(-127, min(127, __float2int_rn(t8_q127(v1, a1))));
  o[lane] = (uint8_t)(int8_t)c0;
  o[32 + lane] = (uint8_t)(int8_t)c1;
  if (lane == 0) *(float2*)(o + 64) = make_float2(a0 / 127.0f, a1 / 127.0f);
}

__device__ __forceinline__ void t8_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
// M9 修正 #2: 読む長さ nbytes（0..16）を指定し、残りを 0 で埋める（無効な行は 0、行の末尾 16 B は倍率の 8 B だけ）。
// 前は無効な行を飛ばし、末尾の空き 8 B も global の未初期化を写していたので、ldmatrix.x4 が初期化していない SMEM を読んでいた
__device__ __forceinline__ void t8_cp16z(void* dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(nbytes));
}
__device__ __forceinline__ void t8_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void t8_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void t8_ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void t8_mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(T8_MAGIC));
}
__device__ __forceinline__ void t8_mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(T8_MAGIC));
}
__device__ __forceinline__ float t8_dot(int d) { return __int_as_float(d) - T8_MAGICF; }

// 表（共有メモリの grid）
template <int F>
__device__ __forceinline__ Tabs t8_tabs(uint8_t* buf) {
  Tabs tb = tabs_global();
  if constexpr (F == FMT_IQ2_S) {
    uint64_t* g = (uint64_t*)buf;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) g[i] = d_iq2s_grid[i];
    tb.g2 = g;
  } else if constexpr (F == FMT_IQ3_XXS) {
    uint32_t* g = (uint32_t*)buf;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) g[i] = d_iq3xxs_grid[i];
    tb.g3 = g;
  }
  return tb;
}

// GU: gate / up の WR/2 特徴ぶんの行（形式 F）とトークンの活性化 → SwiGLU → H を 32 特徴ごとに int8 で hq[slot] へ。
// !GU: down の WR 行と H → part[(t·(TOPK+1) + k)·E + 行]（fp32）。
// warp (wf, wt): 重み行 64·wf.. を m16 のタイル 4 個、トークン行 16·wt.. を n8 の 2 個。GU のタイルは 8 特徴で、mma の行 0..7 が gate、
// 8..15 が up（レーンが同じ特徴の gate と up を持つ）
// 行 [r0, r0 + nr) の重み（q / aux / d）を L2 へ先読みする。ブロックの最初に全部出しておくと、ステージごとの復号の読みが
// DRAM の待ち（1 ステージ先しか出していない）ではなく L2 の待ちになる
__device__ __forceinline__ void t8_pf_span(const void* p, size_t bytes, int tid, int nt) {
  const char* c = (const char*)((uintptr_t)p & ~(uintptr_t)127);
  const size_t lines = ((uintptr_t)p + bytes - (uintptr_t)c + 127) / 128;
  for (size_t i = tid; i < lines; i += nt) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(c + 128 * i));
}
__device__ __forceinline__ void t8_pf_rows(const QW& W, size_t r0, int nr, int tid, int nt) {
  t8_pf_span(W.q + r0 * W.q_rs, (size_t)nr * W.q_rs, tid, nt);
  if (W.aux && W.aux_rs) t8_pf_span(W.aux + r0 * W.aux_rs, (size_t)nr * W.aux_rs, tid, nt);
  if (W.d && W.d_rs) t8_pf_span(W.d + r0 * W.d_rs, (size_t)nr * W.d_rs * 2, tid, nt);
}
template <int F, bool GU, int WW>
__global__ void __launch_bounds__(T8_THREADS, 1) k_t8_moe(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff,
                                                         const int* __restrict__ elist, const int* __restrict__ items,
                                                         const uint8_t* __restrict__ act, uint8_t* __restrict__ hq, __half* __restrict__ part) {
  constexpr int TR = t8_tr(WW), WR = t8_wr(WW);
  constexpr int K = GU ? E : FF, NS = K / 64, ACT_LD = NS * T8_AB;
  constexpr int WT_BYTES = WR * T8_WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * T8_AB;
  constexpr bool K16 = t8_k16<F>();
  constexpr int CH = Dec<F>::CH;
  extern __shared__ __align__(16) uint8_t t8sm[];
  uint8_t* wt = t8sm;                                             // [2][WR][WLD]
  float* ws = (float*)(t8sm + 2 * WT_BYTES);                      // [2][WR][4]
  uint8_t* stages = (uint8_t*)(ws + 2 * WS_FLOATS);               // [ASTAGES][TR][AB]
  int* srow = (int*)(stages + T8_ASTAGES * ACT_STAGE);            // [TR]（GU: 活性化の行 = トークン、!GU: slot）
  uint8_t* sgrid = (uint8_t*)(srow + TR);
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, j = it & 0xffff;
  const int r0 = j * TR, nrows = min(TR, ecnt[e] - r0), off = eoff[e] + r0;
  const int fb = blockIdx.x, rbase = fb * WR;
  const Tabs tb = t8_tabs<F>(sgrid);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int wf = warp % WW, nb0 = 16 * (warp / WW);
  if constexpr (GU) {
    t8_pf_rows(w.gate, (size_t)e * FF + (size_t)fb * (WR / 2), WR / 2, tid, T8_THREADS);
    t8_pf_rows(w.up, (size_t)e * FF + (size_t)fb * (WR / 2), WR / 2, tid, T8_THREADS);
  } else {
    t8_pf_rows(w.down, (size_t)e * E + rbase, WR, tid, T8_THREADS);
  }
  if (tid < TR) {
    int v = -1;
    if (tid < nrows) { const int slot = elist[off + tid]; v = GU ? slot / TOPK : slot; }
    srow[tid] = v;
  }
  // 復号の受け持ち（先頭の 2·WR スレッド）: 行 ur の、ステージの 32 要素の半分 uj
  const bool dec = tid < 2 * WR;
  const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
  QW W;
  size_t grow;
  if constexpr (GU) {
    W = (ur & 8) ? w.up : w.gate;
    grow = (size_t)e * FF + (size_t)fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7);
  } else {
    W = w.down;
    grow = (size_t)e * E + rbase + ur;
  }
  __syncthreads();  // srow・grid
  auto load_act = [&](int s) {
    uint8_t* st = stages + (s % T8_ASTAGES) * ACT_STAGE;
    for (int c = tid; c < TR * 5; c += T8_THREADS) {
      const int r = c / 5, q = c - r * 5;
      const int src = srow[r];
      t8_cp16z(st + r * T8_AB + q * 16, src >= 0 ? act + (size_t)src * ACT_LD + s * T8_AB + q * 16 : act, src < 0 ? 0 : q == 4 ? 8 : 16);  // M9 修正 #2
    }
  };
  Dec<F> dq;
  auto load_w = [&](int s) {
    if (!dec) return;
    const int k0 = 64 * s + 32 * uj;
    dq.load(W, grow, k0 / CH);
  };
  float* ws2 = ws;  // 倍率 [buf][WR][半分 uj][2]（K16 は 16 要素ずつの 2 個、それ以外は同じ値を 2 個）
  auto put2 = [&](int s, int buf) {
    if (!dec) return;
    const int k0 = 64 * s + 32 * uj, g0 = (k0 % CH) / 8;
    uint32_t q[8];
#pragma unroll
    for (int gg = 0; gg < 4; gg++) DecI<F>::get(dq, g0 + gg, q[2 * gg], q[2 * gg + 1], tb);
    uint4* d = (uint4*)(wt + buf * WT_BYTES + ur * T8_WLD + 32 * uj);
    d[0] = make_uint4(q[0], q[1], q[2], q[3]);
    d[1] = make_uint4(q[4], q[5], q[6], q[7]);
    const float s0 = DecI<F>::sc(dq, 0), s1 = K16 ? DecI<F>::sc(dq, 1) : s0;
    *(float2*)(ws2 + ((size_t)buf * WR + ur) * 4 + 2 * uj) = make_float2(s0, s1);
  };
#pragma unroll
  for (int s = 0; s < T8_ASTAGES - 1; ++s) {
    if (s < NS) load_act(s);
    t8_commit();
  }
  load_w(0);
  put2(0, 0);
  if (NS > 1) load_w(1);
  const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
  const int lm = lane >> 3, l8 = lane & 7;
  const int a_off = (64 * wf + 8 * (lm & 1) + l8) * T8_WLD + 16 * (lm >> 1);
  const int b_off = (nb0 + 8 * (lm >> 1) + l8) * T8_AB + 16 * (lm & 1);
  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
  for (int s = 0; s < NS; ++s) {
    t8_wait<T8_ASTAGES - 2>();
    __syncthreads();
    if (s + T8_ASTAGES - 1 < NS) load_act(s + T8_ASTAGES - 1);
    t8_commit();
    if (on0) {
      const uint8_t* Wb = wt + (s & 1) * WT_BYTES;
      const float* Sb = ws2 + (size_t)(s & 1) * WS_FLOATS;
      const uint8_t* sa = stages + (s % T8_ASTAGES) * ACT_STAGE;
      float2 dx[2][2];  // [n8][列 2·tig + cc] の {d0, d1}
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*)(sa + (nb0 + 8 * n + 2 * tig + cc) * T8_AB + 64);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t bq[4];
        t8_ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t a[4];
          t8_ldsm4(a, Wb + a_off + 16 * i * T8_WLD + 32 * h);
          const float2 swa = *(const float2*)(Sb + (64 * wf + 16 * i + g) * 4 + 2 * h);
          const float2 swb = *(const float2*)(Sb + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            if (n == 1 && !on1) break;
            if constexpr (K16) {
              int d0[4], d1[4];
              t8_mma16(d0, a[0], a[1], bq[2 * n]);
              t8_mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float v = fmaf(q < 2 ? swa.y : swb.y, t8_dot(d1[q]), (q < 2 ? swa.x : swb.x) * t8_dot(d0[q]));
                acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
              }
            } else {
              int d[4];
              t8_mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float p = (q < 2 ? swa.x : swb.x) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                acc[i][n][q] = fmaf(p, t8_dot(d[q]), acc[i][n][q]);
              }
            }
          }
        }
      }
    }
    if (s + 1 < NS) {
      put2(s + 1, (s + 1) & 1);
      if (s + 2 < NS) load_w(s + 2);
    }
  }
  t8_wait<0>();
  if (!on0) return;
  if constexpr (GU) {
    // 特徴 (WR/2)·fb + 32·wf + 8·i + g、トークン行 nb0 + 8n + 2·tig + c。H を warp の 32 特徴（down の K の 32 要素の半分）ごとに int8 に
    const int blk = WW * fb + wf;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      if (n == 1 && !on1) break;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float hv[4], am = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float gt = acc[i][n][c], up = acc[i][n][2 + c];
          hv[i] = siluf_(gt) * up;
          am = fmaxf(am, fabsf(hv[i]));
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        am = fminf(am, 3.0e38f);
        const int r = nb0 + 8 * n + 2 * tig + c;
        if (r < nrows) {
          const int slot = elist[off + r];
          uint8_t* o = hq + (size_t)slot * (FF / 64 * T8_AB) + (blk >> 1) * T8_AB;
          const int hh = blk & 1;
#pragma unroll
          for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(t8_q127(hv[i], am))));
          if (g == 0) *(float*)(o + 64 + 4 * hh) = am / 127.0f;
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      if (n == 1 && !on1) break;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
        if (r < nrows) {
          const int slot = srow[r], tt = slot / TOPK, k = slot - tt * TOPK;
          __half* o = part + ((size_t)tt * TOPK + k) * E + rbase + 64 * wf + 8 * (q >> 1) + g;  // part [t][TOPK][E]（fp16、飽和）
#pragma unroll
          for (int i = 0; i < 4; ++i) o[16 * i] = __float2half_rn(pf_sat16(acc[i][n][q]));
        }
      }
    }
  }
}
// ---- warp を役割で分けた版（k_t8w<F, GU, TR>）: 1 ブロック 512 スレッド = 復号 8 warp（重み WR = 128 行 × 64 要素を 1 ステージ）+ mma 8 warp。
// 重みのステージは T8W_NW 枚の輪で、名前付きバリア（FULL / EMPTY）で受け渡す。活性化は mma 側が自分で cp.async の輪に読む。
// 1 ブロック/SM で復号・重みの読み・mma が直列に足し算になっていた（M9 の切り分け: DRAM の床 2.7 ms に対し 8〜9 ms）のを重ねる
constexpr int T8W_WR = 128, T8W_NW = 4, T8W_CONS = 256;
template <int F, int TR>
__host__ __device__ constexpr int t8w_smem() {
  return T8W_NW * T8W_WR * T8_WLD + T8W_NW * T8W_WR * 4 * 4 + T8_ASTAGES * TR * T8_AB + TR * 4 + T8Grid<F>::v;
}
__device__ __forceinline__ void t8_bar_sync(int id, int cnt) { asm volatile("barrier.sync %0, %1;\n" ::"r"(id), "r"(cnt) : "memory"); }
__device__ __forceinline__ void t8_bar_arrive(int id, int cnt) { asm volatile("barrier.arrive %0, %1;\n" ::"r"(id), "r"(cnt) : "memory"); }
template <int F, bool GU, int TR>
__global__ void __launch_bounds__(T8_THREADS, 1) k_t8w(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff,
                                                      const int* __restrict__ elist, const int* __restrict__ items,
                                                      const uint8_t* __restrict__ act, uint8_t* __restrict__ hq, __half* __restrict__ part) {
  // 常駐: ブロック b は仕事 b, b + G, …（仕事 = (items の i, 重み行のタイル fb)、fb が速く回る）を順に。重みの輪のステージ番号は仕事をまたいで通す
  constexpr int WR = T8W_WR, NW = T8W_NW, NFB = (GU ? 2 * FF : E) / T8W_WR;
  constexpr int K = GU ? E : FF, NS = K / 64, ACT_LD = NS * T8_AB;
  constexpr int WT_BYTES = WR * T8_WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * T8_AB;
  constexpr int TW = TR / 4, NB = TW / 8;  // mma warp 1 個のトークン行と n8 のタイル数
  constexpr bool K16 = t8_k16<F>();
  constexpr int CH = Dec<F>::CH;
  constexpr int BAR_C = 1, BAR_F = 2, BAR_E = 2 + NW;  // mma 側だけ / 重みの満 / 空
  extern __shared__ __align__(16) uint8_t t8sm[];
  uint8_t* wt = t8sm;                                   // [NW][WR][WLD]
  float* ws = (float*)(t8sm + NW * WT_BYTES);           // [NW][WR][4]
  uint8_t* stages = (uint8_t*)(ws + NW * WS_FLOATS);    // [ASTAGES][TR][AB]
  int* srow = (int*)(stages + T8_ASTAGES * ACT_STAGE);  // [TR]
  uint8_t* sgrid = (uint8_t*)(srow + TR);
  const int nwork = eoff[NEXP] * NFB, G = gridDim.x, b0 = blockIdx.x;
  if (b0 >= nwork) return;
  const int nmine = (nwork - b0 + G - 1) / G, T = nmine * NS;  // このブロックの仕事の数と重みのステージの総数
  const Tabs tb = t8_tabs<F>(sgrid);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __syncthreads();  // grid
  if (tid >= T8W_CONS) {
    // ---- 復号側: 行 ur の、ステージの 32 要素の半分 uj
    const int pt = tid - T8W_CONS, ur = pt >> 1, uj = pt & 1;
    auto pf = [&](int wk) {  // 仕事 wk の重み行を L2 へ
      const int e = items[wk / NFB] >> 16, fb = wk % NFB;
      if constexpr (GU) {
        t8_pf_rows(w.gate, (size_t)e * FF + (size_t)fb * (WR / 2), WR / 2, pt, T8W_CONS);
        t8_pf_rows(w.up, (size_t)e * FF + (size_t)fb * (WR / 2), WR / 2, pt, T8W_CONS);
      } else {
        t8_pf_rows(w.down, (size_t)e * E + (size_t)fb * WR, WR, pt, T8W_CONS);
      }
    };
    pf(b0);
    int gs = 0;
    for (int wk = b0; wk < nwork; wk += G) {
      if (wk + G < nwork) pf(wk + G);
      const int e = items[wk / NFB] >> 16, fb = wk % NFB;
      QW W;
      size_t grow;
      if constexpr (GU) {
        W = (ur & 8) ? w.up : w.gate;
        grow = (size_t)e * FF + (size_t)fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7);
      } else {
        W = w.down;
        grow = (size_t)e * E + (size_t)fb * WR + ur;
      }
      Dec<F> d0, d1;
      auto put = [&](int s, const Dec<F>& dq) {
        const int buf = (gs + s) % NW, k0 = 64 * s + 32 * uj, g0 = (k0 % CH) / 8;
        uint32_t q[8];
#pragma unroll
        for (int gg = 0; gg < 4; gg++) DecI<F>::get(dq, g0 + gg, q[2 * gg], q[2 * gg + 1], tb);
        uint4* d = (uint4*)(wt + buf * WT_BYTES + ur * T8_WLD + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        const float s0 = DecI<F>::sc(dq, 0), s1 = K16 ? DecI<F>::sc(dq, 1) : s0;
        *(float2*)(ws + ((size_t)buf * WR + ur) * 4 + 2 * uj) = make_float2(s0, s1);
      };
      auto ld = [&](int s, Dec<F>& dq) { if (s < NS) dq.load(W, grow, (64 * s + 32 * uj) / CH); };
      ld(0, d0);
      ld(1, d1);
      for (int s = 0; s < NS; s += 2) {
        if (gs + s >= NW) t8_bar_sync(BAR_E + (gs + s) % NW, T8_THREADS);
        put(s, d0);
        ld(s + 2, d0);
        t8_bar_arrive(BAR_F + (gs + s) % NW, T8_THREADS);
        if (s + 1 < NS) {
          if (gs + s + 1 >= NW) t8_bar_sync(BAR_E + (gs + s + 1) % NW, T8_THREADS);
          put(s + 1, d1);
          ld(s + 3, d1);
          t8_bar_arrive(BAR_F + (gs + s + 1) % NW, T8_THREADS);
        }
      }
      gs += NS;
    }
    return;
  }
  // ---- mma 側: warp c = tid / 32（0..7）: 重み行 64·wf..（m16 × 4）、トークン行 TW·tg..（n8 × NB）
  const int g = lane >> 2, tig = lane & 3, wf = warp & 1, nb0 = TW * (warp >> 1);
  const int lm = lane >> 3, l8 = lane & 7;
  const int a_off = (64 * wf + 8 * (lm & 1) + l8) * T8_WLD + 16 * (lm >> 1);
  const int b_off = (nb0 + 8 * (lm >> 1) + l8) * T8_AB + 16 * (lm & 1);
  int gs = 0;
  for (int wk = b0; wk < nwork; wk += G) {
    const int it = items[wk / NFB], e = it >> 16, j = it & 0xffff, fb = wk % NFB, rbase = fb * WR;
    const int r0 = j * TR, nrows = min(TR, ecnt[e] - r0), off = eoff[e] + r0;
    t8_bar_sync(BAR_C, T8W_CONS);  // 前の仕事の srow / 活性化の読みが終わった
    if (tid < TR) {
      int v = -1;
      if (tid < nrows) { const int slot = elist[off + tid]; v = GU ? slot / TOPK : slot; }
      srow[tid] = v;
    }
    t8_bar_sync(BAR_C, T8W_CONS);
    auto load_act = [&](int s) {
      uint8_t* st = stages + (s % T8_ASTAGES) * ACT_STAGE;
      for (int c = tid; c < TR * 5; c += T8W_CONS) {
        const int r = c / 5, q = c - r * 5;
        const int src = srow[r];
        t8_cp16z(st + r * T8_AB + q * 16, src >= 0 ? act + (size_t)src * ACT_LD + s * T8_AB + q * 16 : act, src < 0 ? 0 : q == 4 ? 8 : 16);  // M9 修正 #2
      }
    };
#pragma unroll
    for (int s = 0; s < T8_ASTAGES - 1; ++s) {
      if (s < NS) load_act(s);
      t8_commit();
    }
    int non = 0;  // 有効な n8 のタイル数（先頭から）
#pragma unroll
    for (int n = 0; n < NB; ++n) non += (nb0 + 8 * n < nrows);
    float acc[4][NB][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int n = 0; n < NB; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
    for (int s = 0; s < NS; ++s) {
      const int buf = (gs + s) % NW;
      t8_wait<T8_ASTAGES - 2>();
      t8_bar_sync(BAR_C, T8W_CONS);  // 活性化のステージ s が見える・s − 1 の読みが終わった
      if (s + T8_ASTAGES - 1 < NS) load_act(s + T8_ASTAGES - 1);
      t8_commit();
      t8_bar_sync(BAR_F + buf, T8_THREADS);
      if (non > 0) {
        const uint8_t* Wb = wt + buf * WT_BYTES;
        const float* Sb = ws + (size_t)buf * WS_FLOATS;
        const uint8_t* sa = stages + (s % T8_ASTAGES) * ACT_STAGE;
        float2 dx[NB][2];
#pragma unroll
        for (int n = 0; n < NB; ++n)
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*)(sa + (nb0 + 8 * n + 2 * tig + cc) * T8_AB + 64);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t bq[NB / 2][4];
#pragma unroll
          for (int p = 0; p < NB / 2; ++p)
            if (2 * p < non) t8_ldsm4(bq[p], sa + b_off + 16 * p * T8_AB + 32 * h);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            uint32_t a[4];
            t8_ldsm4(a, Wb + a_off + 16 * i * T8_WLD + 32 * h);
            const float2 swa = *(const float2*)(Sb + (64 * wf + 16 * i + g) * 4 + 2 * h);
            const float2 swb = *(const float2*)(Sb + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
#pragma unroll
            for (int n = 0; n < NB; ++n) {
              if (n >= non) break;
              const uint32_t b0r = bq[n >> 1][2 * (n & 1)], b1r = bq[n >> 1][2 * (n & 1) + 1];
              if constexpr (K16) {
                int d0[4], d1[4];
                t8_mma16(d0, a[0], a[1], b0r);
                t8_mma16(d1, a[2], a[3], b1r);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float v = fmaf(q < 2 ? swa.y : swb.y, t8_dot(d1[q]), (q < 2 ? swa.x : swb.x) * t8_dot(d0[q]));
                  acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                }
              } else {
                int d[4];
                t8_mma32(d, a, b0r, b1r);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float p = (q < 2 ? swa.x : swb.x) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                  acc[i][n][q] = fmaf(p, t8_dot(d[q]), acc[i][n][q]);
                }
              }
            }
          }
        }
      }
      if (gs + s + NW < T) t8_bar_arrive(BAR_E + buf, T8_THREADS);
    }
    gs += NS;
    t8_wait<0>();
    if (non == 0) continue;
    if constexpr (GU) {
      const int blk = 2 * fb + wf;  // 32 特徴ごとのブロック（down の K の 32 要素の半分）
#pragma unroll
      for (int n = 0; n < NB; ++n) {
        if (n >= non) break;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float hv[4], am = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float gt = acc[i][n][c], up = acc[i][n][2 + c];
            hv[i] = siluf_(gt) * up;
            am = fmaxf(am, fabsf(hv[i]));
          }
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
          am = fminf(am, 3.0e38f);
          const int r = nb0 + 8 * n + 2 * tig + c;
          if (r < nrows) {
            const int slot = elist[off + r];
            uint8_t* o = hq + (size_t)slot * (FF / 64 * T8_AB) + (blk >> 1) * T8_AB;
            const int hh = blk & 1;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(t8_q127(hv[i], am))));
            if (g == 0) *(float*)(o + 64 + 4 * hh) = am / 127.0f;
          }
        }
      }
    } else {
#pragma unroll
      for (int n = 0; n < NB; ++n) {
        if (n >= non) break;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int r = nb0 + 8 * n + 2 * tig + (q & 1);
          if (r < nrows) {
            const int slot = srow[r], tt = slot / TOPK, k = slot - tt * TOPK;
            __half* o = part + ((size_t)tt * TOPK + k) * E + rbase + 64 * wf + 8 * (q >> 1) + g;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[16 * i] = __float2half_rn(pf_sat16(acc[i][n][q]));
          }
        }
      }
    }
  }
}
inline int t8_nsm() {
  static int v = 0;
  if (!v) { int d; cudaGetDevice(&d); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); }
  return v;
}
// 実機（Qwen3.8 の偏ったルーティング、B = 4096）の 2 つ目の塊で計り分けた（M9）: gate/up は旧版 k_t8_moe（TR 64）が速く
// （IQ3_XXS 7.24 vs 7.84 ms、IQ4_XS 8.12 vs 9.79 ms）、down は k_t8w（TR 128）が速い（Q4F 4.22〜4.32 vs 4.54〜4.73 ms）
inline bool g_t8w_gu = false, g_t8w_dn = true;
template <int F, bool GU, int WW>
inline void t8_launch_one(const MoeW& w, const int* ecnt, const int* eoff, const int* elist, const int* items, int items_max, const uint8_t* act,
                          uint8_t* hq, __half* part, cudaStream_t st) {
  if (GU ? g_t8w_gu : g_t8w_dn) {
    constexpr int TR = t8_tr(WW), smem = t8w_smem<F, TR>();
    smem_prepare((const void*)k_t8w<F, GU, TR>, smem, "k_t8w");
    (void)items_max;
    k_t8w<F, GU, TR><<<t8_nsm(), T8_THREADS, smem, st>>>(w, ecnt, eoff, elist, items, act, hq, part);
    return;
  }
  constexpr int smem = t8_smem<F, WW>();
  smem_prepare((const void*)k_t8_moe<F, GU, WW>, smem, "k_t8_moe");
  const dim3 g((GU ? 2 * FF : E) / t8_wr(WW), items_max);
  k_t8_moe<F, GU, WW><<<g, T8_THREADS, smem, st>>>(w, ecnt, eoff, elist, items, act, hq, part);
}
// ww: 2（トークン 128 行 × 重み 128 行）か 4（64 × 256）。表（items）は k_t8_scan<t8_tr(ww)> で作ったもの
inline void launch_t8_gu(const MoeW& w, const int* ecnt, const int* eoff, const int* elist, const int* items, int items_max, const uint8_t* xa,
                         uint8_t* hq, int ww, cudaStream_t st) {
#define SENKOU_T8G(FF_)                                                                                             \
  case FF_:                                                                                                      \
    if (ww == 2) t8_launch_one<FF_, true, 2>(w, ecnt, eoff, elist, items, items_max, xa, hq, nullptr, st);       \
    else t8_launch_one<FF_, true, 4>(w, ecnt, eoff, elist, items, items_max, xa, hq, nullptr, st);               \
    return;
  switch (w.gate.fmt) {
    SENKOU_T8G(FMT_IQ3_XXS) SENKOU_T8G(FMT_IQ4_XS) SENKOU_T8G(FMT_IQ2_S) SENKOU_T8G(FMT_Q8_0) SENKOU_T8G(FMT_Q4F) SENKOU_T8G(FMT_Q3F)
#ifdef SENKOU_ARCH_35B
    SENKOU_T8G(FMT_Q5_K) SENKOU_T8G(FMT_NVFP4) SENKOU_T8G(FMT_BF16)  // 0060
    SENKOU_T8G(FMT_Q4_K) SENKOU_T8G(FMT_Q6_K) SENKOU_T8G(FMT_FP8_B128)  // 0069: Unsloth の Q4_K / Q6_K、公式 FP8
#endif

    default: fprintf(stderr, "senkou: t8 moe: gate/up format %s\n", fmt_name(w.gate.fmt)); exit(1);
  }
#undef SENKOU_T8G
}
inline void launch_t8_dn(const MoeW& w, const int* ecnt, const int* eoff, const int* elist, const int* items, int items_max, const uint8_t* hq,
                         __half* part, int ww, cudaStream_t st) {
#define SENKOU_T8D(FF_)                                                                                             \
  case FF_:                                                                                                      \
    if (ww == 2) t8_launch_one<FF_, false, 2>(w, ecnt, eoff, elist, items, items_max, hq, nullptr, part, st);    \
    else t8_launch_one<FF_, false, 4>(w, ecnt, eoff, elist, items, items_max, hq, nullptr, part, st);            \
    return;
  switch (w.down.fmt) {
    SENKOU_T8D(FMT_Q5_0) SENKOU_T8D(FMT_IQ4_NL) SENKOU_T8D(FMT_Q2_0) SENKOU_T8D(FMT_Q8_0) SENKOU_T8D(FMT_Q4F) SENKOU_T8D(FMT_Q3F)
#ifdef SENKOU_ARCH_35B
    SENKOU_T8D(FMT_Q4_K) SENKOU_T8D(FMT_Q5_K) SENKOU_T8D(FMT_NVFP4) SENKOU_T8D(FMT_BF16)  // 0060
    SENKOU_T8D(FMT_Q6_K) SENKOU_T8D(FMT_IQ4_XS) SENKOU_T8D(FMT_FP8_B128)  // 0069
#endif

    default: fprintf(stderr, "senkou: t8 moe: down format %s\n", fmt_name(w.down.fmt)); exit(1);
  }
#undef SENKOU_T8D
}
inline void launch_t8_scan(int ww, const int* ecnt, int* eoff, int* ecur, int* items, cudaStream_t st) {
  if (ww == 2) k_t8_scan<t8_tr(2)><<<1, NEXP, 0, st>>>(ecnt, eoff, ecur, items);
  else k_t8_scan<t8_tr(4)><<<1, NEXP, 0, st>>>(ecnt, eoff, ecur, items);
}
inline void t8_tables(int ww, const int* ecnt, const int* sel_e, int n, int* eoff, int* ecur, int* items, int* eoff2, int* ecur2, int* items2,
                      int* elist, cudaStream_t st) {
  launch_t8_scan(ww, ecnt, eoff, ecur, items, st);
  k_pf_fill<<<(n * TOPK + 255) / 256, 256, 0, st>>>(sel_e, n * TOPK, ecur, elist);
  launch_t8_scan(2, ecnt, eoff2, ecur2, items2, st);
}
// 高速モードの MoE の表（エンジンと試験で同じ手順）: gate/up は TR = t8_tr(ww) の表（eoff / items）、down は TR 128 の表を別に（eoff2 / items2）。
// eoff[NEXP] / eoff2[NEXP] は仕事の数で TR ごとに違うので、同じ配列に書かない（M9 で 1 度、down の表が gate/up の仕事の数を上書きした）
inline void t8_tables(int ww, const int* ecnt, const int* sel_e, int n, int* eoff, int* ecur, int* items, int* eoff2, int* ecur2, int* items2,
                      int* elist, cudaStream_t st);
// 平均のトークン数（n·TOPK / NEXP）が 96 以上なら 128 行のタイル
inline int t8_pick_ww(int n) {
  static const int force = getenv("SENKOU_T8_WW") ? atoi(getenv("SENKOU_T8_WW")) : 0;  // 調べる用
  if (force == 2 || force == 4) return force;
  return (long)n * TOPK / NEXP >= 96 ? 2 : 4;
}


// ---------------------------------------------------------------- FP16 テンソルコアの flash attention（高速モード）
// ブロック = (q ヘッド h, クエリ 64 行)、8 warp。warp w: 行 16·(w & 3)..、次元の半分 128·(w >> 2)..（Q·K は半分ずつ部分和を共有メモリで足す）。
// キーは 32 個ずつ（= QSA の 8 塊）。どの行も見ないタイルは飛ばす（k_pf_attn と同じ判定）。K / V は fp32 の KV キャッシュから fp16 にして共有メモリへ。
// 出力 = softmax(q·k / √HD)·v · sigmoid(gate)
constexpr int F16_QT = 64, F16_KT = 32, F16_LD = HD + 8, F16_SLD = 36;
// 共有メモリ: K / V のタイル 2 段（[段][K, V][KT][LD]、始めの段 0 は Q の置き場も兼ねる）+ S の部分和 + 見るタイルのビット表と一覧
constexpr int F16_STAGE = 2 * F16_KT * F16_LD;  // half の数
constexpr int F16_SMEM0 = 2 * F16_STAGE * 2 + F16_QT * F16_SLD * 4 + 64 * 4;
static_assert(F16_QT * F16_LD <= F16_STAGE, "Q staging fits in stage 0");
constexpr int F16_MAXPOS = 64 * 32 * F16_KT;  // s_bm は 64 語 × 32 タイル × KT 位置まで（65536）。これを超える prefill は k_pf_attn に戻す（pf_run）
__host__ __device__ constexpr int f16_smem(int ctx) { return F16_SMEM0 + ((ctx / F16_KT + 2) * 2 + 15) / 16 * 16; }
__device__ __forceinline__ void f16_ldsm4t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ uint32_t pf_h2s(float a, float b) {  // pf_h2 の飽和版（pf_h2sat を mma の 32 bit に）
  const __half2 h = pf_h2sat(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void f16_st4(__half* d, float4 v) {
  const __half2 a = pf_h2sat(v.x, v.y), b = pf_h2sat(v.z, v.w);
  uint2 u; u.x = *(const uint32_t*)&a; u.y = *(const uint32_t*)&b;
  *(uint2*)d = u;
}
// K / V は fp16 の写し Kh / Vh [位置][NKV][HD]（prefill の作業域。k_kv_to16 で塊ごとに足す）。
// 1) 64 行の誰かが見るタイル（KT = 32 位置）の一覧を先に作り（行ごとの QSA のビット / 因果 / 末尾の塊）、2) 一覧の順に cp.async の 2 段で読む
__global__ void __launch_bounds__(256, 1) k_fa16(const float* __restrict__ qbuf, const float* __restrict__ qf, const __half* __restrict__ Kh,
                                                 const __half* __restrict__ Vh, const int* __restrict__ cnt, const uint32_t* __restrict__ selm, int mw,
                                                 float* __restrict__ out, const Round* __restrict__ R, int n) {
  extern __shared__ __align__(16) uint8_t f16sm[];
  __half* KVb = (__half*)f16sm;                                  // [2][2][KT][LD]
  float* Sp = (float*)(f16sm + 2 * F16_STAGE * 2);               // [QT][SLD]
  uint32_t* s_bm = (uint32_t*)(Sp + F16_QT * F16_SLD);           // [64] タイルのビット表（2048 タイル = 65536 位置まで）
  uint16_t* s_list = (uint16_t*)(s_bm + 64);                     // 見るタイルの一覧
  __shared__ uint32_t s_selb[2][F16_QT];  // タイルの偶奇で 2 枚
  __shared__ int s_nlist;
  const int h = blockIdx.x, j = h / GQA, t0 = blockIdx.y * F16_QT, tid = threadIdx.x;
  const int lane = tid & 31, w = tid >> 5, rg = w & 3, dh = w >> 2, g = lane >> 2, c = lane & 3;
  const int p0 = R->p0;
  const int nq = min(F16_QT, n - t0);
  const int qlast = p0 + t0 + nq - 1;
  const int ntile = qlast / F16_KT + 1;
  __half* KV0 = KVb;
  for (int i = tid; i < F16_QT * HD / 4; i += blockDim.x) {
    const int r = i / (HD / 4), c4 = i - r * (HD / 4);
    const float4 v = r < nq ? *(const float4*)(qbuf + ((size_t)(t0 + r) * NH + h) * HD + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    f16_st4(KV0 + r * F16_LD + c4 * 4, v);
  }
  if (tid < 64) s_bm[tid] = 0u;
  int my_full = 1, my_nb = 0, my_q = 0;
  if (tid < F16_QT) {
    my_q = p0 + t0 + tid;
    my_full = tid >= nq ? 1 : (cnt == nullptr || cnt[t0 + tid] < 0);
    my_nb = (my_q + 1) / IDX_CR;
  }
  __syncthreads();
  // 1) 行 tid の見るタイル → s_bm（タイル t = 塊 8t..8t+7。全部見る行は 0..my_q/KT、QSA の行は選んだ塊のあるタイルと末尾の塊 my_nb.. のタイル）
  if (tid < nq) {
    const int tl = my_q / F16_KT;
    auto set_range = [&](int a0, int a1) {  // タイル a0..a1
      for (int wd = a0 >> 5; wd <= (a1 >> 5); wd++) {
        const int lo = max(a0, 32 * wd) - 32 * wd, hi = min(a1, 32 * wd + 31) - 32 * wd;
        const uint32_t m = (hi == 31 ? 0xFFFFFFFFu : ((1u << (hi + 1)) - 1u)) & ~((1u << lo) - 1u);
        atomicOr(&s_bm[wd], m);
      }
    };
    if (my_full) set_range(0, tl);
    else {
      const int tt = min(my_nb / 8, tl);  // 末尾の塊（my_nb..）を含むタイルから最後まで
      set_range(tt, tl);
      const uint32_t* sm = selm + (size_t)(t0 + tid) * mw;
      for (int wi = 0; 4 * wi < tt; wi++) {  // selm の 1 語 = 塊 32 個 = タイル 4 個
        const uint32_t v = sm[wi];
        if (!v) continue;
        uint32_t m = 0u;
#pragma unroll
        for (int q = 0; q < 4; q++) if ((v >> (8 * q)) & 0xFFu) m |= 1u << q;
        const int tb = 4 * wi;
        m &= (tt - tb >= 4) ? 0xFu : ((1u << (tt - tb)) - 1u);
        if (m) atomicOr(&s_bm[tb >> 5], m << (tb & 31));
      }
    }
  }
  __syncthreads();
  if (w == 0) {  // 一覧（warp 0: 32 語ずつ、語の popc の前置和）
    int base = 0;
    for (int w0 = 0; w0 * 32 < ntile; w0 += 32) {
      const int wd = w0 + lane;
      const uint32_t v = (wd * 32 < ntile && wd < 64) ? s_bm[wd] : 0u;
      const int pc = __popc(v);
      int inc = pc;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += u; }
      int pos = base + inc - pc;
      uint32_t x = v;
      while (x) { const int b = __ffs(x) - 1; x &= x - 1u; s_list[pos++] = (uint16_t)(wd * 32 + b); }
      base += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) s_nlist = base;
  }
  uint32_t qa[8][4];  // Q の断片（一覧を作った後に読む: 一覧の処理の間レジスタを空けておく）
#pragma unroll
  for (int ks = 0; ks < 8; ks++) {
    const __half* b = KV0 + (16 * rg + g) * F16_LD + 128 * dh + 16 * ks + 2 * c;
    qa[ks][0] = *(const uint32_t*)b; qa[ks][1] = *(const uint32_t*)(b + 8 * F16_LD);
    qa[ks][2] = *(const uint32_t*)(b + 8); qa[ks][3] = *(const uint32_t*)(b + 8 * F16_LD + 8);
  }
  __syncthreads();  // 一覧・Q の断片の読みが終わった（段 0 を K / V に使ってよい）
  const int nlist = s_nlist;
  auto issue = [&](int li) {
    const int kb = (int)s_list[li] * F16_KT;
    __half* dst = KVb + (li & 1) * F16_STAGE;
    for (int i = tid; i < 2 * F16_KT * (HD / 8); i += blockDim.x) {  // 16 B = 8 half
      const int wv = i / (F16_KT * HD / 8), rem = i - wv * (F16_KT * HD / 8);
      const int r = rem / (HD / 8), c8 = rem - r * (HD / 8), p = kb + r;
      const __half* src = (wv ? Vh : Kh) + ((size_t)(p <= qlast ? p : 0) * NKV + j) * HD + c8 * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(dst + (wv * F16_KT + r) * F16_LD + c8 * 8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(p <= qlast ? 16 : 0));  // 範囲の外は 0
    }
    t8_commit();
  };
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float o[16][4];
#pragma unroll
  for (int a = 0; a < 16; a++)
#pragma unroll
    for (int b = 0; b < 4; b++) o[a][b] = 0.f;
  const float scale = 1.0f / sqrtf((float)HD);
  const int r0 = 16 * rg + g;
  if (nlist > 0) issue(0);
  for (int li = 0; li < nlist; li++) {
    const int kb = (int)s_list[li] * F16_KT;
    uint32_t* s_sel = s_selb[li & 1];
    if (tid < F16_QT) {
      uint32_t sel = 0u;
      if (tid < nq) {
        if (my_full) sel = 0xFFu;
        else {
          const int b0 = kb / IDX_CR;
          sel = (selm[(size_t)(t0 + tid) * mw + (b0 >> 5)] >> (b0 & 31)) & 0xFFu;
#pragma unroll
          for (int e = 0; e < 8; e++) if (b0 + e >= my_nb) sel |= 1u << e;
        }
        if (kb > my_q) sel = 0u;
      }
      s_sel[tid] = sel;
    }
    t8_wait<0>();
    __syncthreads();  // タイル li が見える・前のタイルの読みが全部終わった（もう片方の段に次を書いてよい）
    if (li + 1 < nlist) issue(li + 1);
    const __half* KV = KVb + (li & 1) * F16_STAGE;
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ks++)
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const __half* kp = KV + (8 * nt + g) * F16_LD + 128 * dh + 16 * ks + 2 * c;
        pf_mma(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], *(const uint32_t*)kp, *(const uint32_t*)(kp + 8));
      }
    // 次元の半分の部分和を足す: dh 1 が書き、dh 0 が足して全体を書き戻し、dh 1 が読む
    float* sp0 = Sp + r0 * F16_SLD + 2 * c;
    float* sp1 = sp0 + 8 * F16_SLD;
    if (dh == 1) {
#pragma unroll
      for (int nt = 0; nt < 4; nt++) { *(float2*)(sp0 + 8 * nt) = make_float2(s[nt][0], s[nt][1]); *(float2*)(sp1 + 8 * nt) = make_float2(s[nt][2], s[nt][3]); }
    }
    __syncthreads();
    if (dh == 0) {
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const float2 a = *(const float2*)(sp0 + 8 * nt), b = *(const float2*)(sp1 + 8 * nt);
        s[nt][0] += a.x; s[nt][1] += a.y; s[nt][2] += b.x; s[nt][3] += b.y;
        *(float2*)(sp0 + 8 * nt) = make_float2(s[nt][0], s[nt][1]); *(float2*)(sp1 + 8 * nt) = make_float2(s[nt][2], s[nt][3]);
      }
    }
    __syncthreads();
    if (dh == 1) {
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const float2 a = *(const float2*)(sp0 + 8 * nt), b = *(const float2*)(sp1 + 8 * nt);
        s[nt][0] = a.x; s[nt][1] = a.y; s[nt][2] = b.x; s[nt][3] = b.y;
      }
    }
    // マスク・オンラインの softmax（行 r0 と r0 + 8。行の 4 レーンで最大と和）
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int row = r0 + 8 * hr;
      const uint32_t rs = s_sel[row];
      const int qp = p0 + t0 + row;
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int kc = 8 * nt + 2 * c + e, p = kb + kc;
          const bool vis = row < nq && p <= qp && ((rs >> (kc / IDX_CR)) & 1u);
          const float v = vis ? s[nt][2 * hr + e] * scale : -INFINITY;
          s[nt][2 * hr + e] = v;
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[hr], mx);
      const float cf = m[hr] == -INFINITY ? 0.f : __expf(m[hr] - mnew);
      float rsum = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const float v = s[nt][2 * hr + e];
          const float pv = v == -INFINITY ? 0.f : __expf(v - mnew);
          s[nt][2 * hr + e] = pv;
          rsum += pv;
        }
      rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
      rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
      l[hr] = l[hr] * cf + rsum;
      m[hr] = mnew;
#pragma unroll
      for (int dt = 0; dt < 16; dt++) { o[dt][2 * hr] *= cf; o[dt][2 * hr + 1] *= cf; }
    }
    // O += P·V（P は fp16 の A の断片、V は ldmatrix.trans）
    const __half* Vs = KV + F16_KT * F16_LD;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const uint32_t a0 = pf_h2(s[2 * kk][0], s[2 * kk][1]), a1 = pf_h2(s[2 * kk][2], s[2 * kk][3]);
      const uint32_t a2 = pf_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pf_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int dt = 0; dt < 16; dt += 2) {
        uint32_t r[4];
        f16_ldsm4t(r, Vs + (16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1)) * F16_LD + 128 * dh + 8 * dt + 8 * (lane >> 4));
        pf_mma(o[dt], a0, a1, a2, a3, r[0], r[1]);
        pf_mma(o[dt + 1], a0, a1, a2, a3, r[2], r[3]);
      }
    }
  }
#pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    const int row = r0 + 8 * hr;
    if (row >= nq) continue;
    const int t = t0 + row;
    const float inv = l[hr] > 0.f ? 1.0f / l[hr] : 0.f;
    const float* gt = qf + (size_t)t * NH * 2 * HD + h * 2 * HD + HD;
    float* op = out + ((size_t)t * NH + h) * HD;
#pragma unroll
    for (int dt = 0; dt < 16; dt++) {
      const int d = 128 * dh + 8 * dt + 2 * c;
      const float2 gg = *(const float2*)(gt + d);
      *(float2*)(op + d) = make_float2((o[dt][2 * hr] * inv) * sigmoidf_(gg.x), (o[dt][2 * hr + 1] * inv) * sigmoidf_(gg.y));
    }
  }
}

// KV キャッシュ（fp32）の位置 [a, b) を fp16 の写しへ（飽和。k_fa16 が前に共有メモリで変換していたのと同じ値）
__global__ void k_kv_to16(const float* __restrict__ K, const float* __restrict__ V, int a, int b, __half* __restrict__ Kh, __half* __restrict__ Vh) {
  const size_t n4 = (size_t)(b - a) * NKV * HD / 4, o = (size_t)a * NKV * HD;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    f16_st4(Kh + o + 4 * i, *(const float4*)(K + o + 4 * i));
    f16_st4(Vh + o + 4 * i, *(const float4*)(V + o + 4 * i));
  }
}
inline void launch_fa16(const float* qbuf, const float* qf, const __half* Kh, const __half* Vh, const int* cnt, const uint32_t* selm, int mw, float* out,
                        const Round* R, int n, int ctx, cudaStream_t st) {
  if (ctx > F16_MAXPOS) { fprintf(stderr, "senkou: k_fa16 supports up to %d positions (ctx %d)\n", F16_MAXPOS, ctx); exit(1); }
  const int sm = f16_smem(ctx);
  smem_prepare((const void*)k_fa16, sm, "k_fa16");
  k_fa16<<<dim3(NH, (n + F16_QT - 1) / F16_QT), 256, sm, st>>>(qbuf, qf, Kh, Vh, cnt, selm, mw, out, R, n);
}

// ---------------------------------------------------------------- QSA の indexer のスコア（64 クエリで圧縮鍵の読みを共有）
// ブロック = クエリ 64 個、8 warp。warp = クエリ 8 個 × indexer の 4 ヘッド（m16 のタイル 2 個: 行 g がヘッド 2·mt、行 g + 8 が 2·mt + 1）。
// 圧縮鍵 IP を 64 塊ずつ fp16 で共有メモリへ。sc[t][b] = Σ_h relu(q_h · k_b)（b < (q+1)/4 だけ書く。塊の数が 512 以下のクエリは書かない）
constexpr int IX_QT = 64, IX_KT = 64, IX_LD = IDX_D + 8;
// 0065: r0 = 行の起点（行 r0..r0+n−1 を処理し、sc には起点からの行で書く。長い文脈で sc を小分けに使い回す）
__global__ void __launch_bounds__(256) k_idx_score16(const float* __restrict__ iq, const float* __restrict__ IP, float* __restrict__ sc, int ldsc,
                                                     const Round* __restrict__ R, int n, int r0 = 0, int kr = 0) {
  // 0066: kr > 0 なら blockIdx.y が圧縮鍵の範囲 [y·kr, y·kr + kr) を受け持つ（kr は IX_KT の倍数。行が少ないときの並列度）
  __shared__ __align__(16) __half ks[IX_KT * IX_LD];
  const int t0 = r0 + blockIdx.x * IX_QT, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int p0 = R->p0;
  const int nq = min(IX_QT, r0 + n - t0);
  const int nbmax = (p0 + t0 + nq) / IDX_CR;  // 最後のクエリの塊の数
  if (nbmax <= IDX_NB) return;
  const int bb = kr ? blockIdx.y * kr : 0, be = kr ? min(nbmax, bb + kr) : nbmax;
  if (bb >= nbmax) return;
  const int tq = t0 + 8 * w + g;          // このレーンのクエリ
  const bool qv = 8 * w + g < nq;
  const int nbq = qv ? (p0 + tq + 1) / IDX_CR : 0;
  uint32_t qa[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const float* q0 = iq + ((size_t)(qv ? tq : t0) * IDX_H + 2 * mt) * IDX_D + 16 * kk + 2 * c;
      const float* q1 = q0 + IDX_D;
      const float2 x0 = *(const float2*)q0, x1 = *(const float2*)q1, x2 = *(const float2*)(q0 + 8), x3 = *(const float2*)(q1 + 8);
      // M9 修正 #3: クエリも ±65504 に飽和（素の変換だと |q| > 65504 が Inf になり、Inf·0 が NaN）
      qa[mt][kk][0] = pf_h2s(x0.x, x0.y); qa[mt][kk][1] = pf_h2s(x1.x, x1.y); qa[mt][kk][2] = pf_h2s(x2.x, x2.y); qa[mt][kk][3] = pf_h2s(x3.x, x3.y);
    }
  for (int b0 = bb; b0 < be; b0 += IX_KT) {
    __syncthreads();
    for (int i = tid; i < IX_KT * IDX_D / 4; i += blockDim.x) {
      const int r = i / (IDX_D / 4), c4 = i - r * (IDX_D / 4), b = b0 + r;
      const float4 v = b < nbmax ? *(const float4*)(IP + (size_t)b * IDX_D + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
      f16_st4(ks + r * IX_LD + c4 * 4, v);
    }
    __syncthreads();
    if (!__any_sync(0xffffffffu, nbq > IDX_NB)) continue;  // warp の全レーンで呼ぶ（短絡で一部だけ呼ぶと止まる）
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
      for (int nt = 0; nt < 8; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; kk++)
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        const __half* kp = ks + (8 * nt + g) * IX_LD + 16 * kk + 2 * c;
        const uint32_t b0r = *(const uint32_t*)kp, b1r = *(const uint32_t*)(kp + 8);
        pf_mma(acc[0][nt], qa[0][kk][0], qa[0][kk][1], qa[0][kk][2], qa[0][kk][3], b0r, b1r);
        pf_mma(acc[1][nt], qa[1][kk][0], qa[1][kk][1], qa[1][kk][2], qa[1][kk][3], b0r, b1r);
      }
    if (nbq > IDX_NB) {
      float* o = sc + (size_t)(tq - r0) * ldsc;
#pragma unroll
      for (int nt = 0; nt < 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int b = b0 + 8 * nt + 2 * c + e;
          // ヘッドの順: h0 = acc[0][..][e]、h1 = acc[0][..][2 + e]、h2 = acc[1][..][e]、h3 = acc[1][..][2 + e]
          const float v = ((fmaxf(acc[0][nt][e], 0.f) + fmaxf(acc[0][nt][2 + e], 0.f)) + fmaxf(acc[1][nt][e], 0.f)) + fmaxf(acc[1][nt][2 + e], 0.f);
          if (b < nbq) o[b] = v;
        }
    }
  }
}
// ---- 0066: k_idx_score16h（k_idx_score16 と同じ値）。圧縮鍵を先に k_ip_to16 で fp16（f16_st4 と同じ変換）にしておき、cp.async の 2 段で読む。
// k_idx_score16 は 128 ブロックがそれぞれ全部の圧縮鍵を fp32 で読んで変換していた（120K で 1 回 L2 から約 1.9 GB）
__global__ void k_ip_to16(const float* __restrict__ IP, int nb, __half* __restrict__ IPh) {
  const size_t n4 = (size_t)nb * IDX_D / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
    f16_st4(IPh + 4 * i, *(const float4*)(IP + 4 * i));
}
__global__ void __launch_bounds__(256) k_idx_score16h(const float* __restrict__ iq, const __half* __restrict__ IPh, float* __restrict__ sc, int ldsc,
                                                      const Round* __restrict__ R, int n, int r0 = 0) {
  __shared__ __align__(16) __half ks[2][IX_KT * IX_LD];
  const int t0 = r0 + blockIdx.x * IX_QT, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int p0 = R->p0;
  const int nq = min(IX_QT, r0 + n - t0);
  const int nbmax = (p0 + t0 + nq) / IDX_CR;
  if (nbmax <= IDX_NB) return;
  const int tq = t0 + 8 * w + g;
  const bool qv = 8 * w + g < nq;
  const int nbq = qv ? (p0 + tq + 1) / IDX_CR : 0;
  uint32_t qa[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const float* q0 = iq + ((size_t)(qv ? tq : t0) * IDX_H + 2 * mt) * IDX_D + 16 * kk + 2 * c;
      const float* q1 = q0 + IDX_D;
      const float2 x0 = *(const float2*)q0, x1 = *(const float2*)q1, x2 = *(const float2*)(q0 + 8), x3 = *(const float2*)(q1 + 8);
      qa[mt][kk][0] = pf_h2s(x0.x, x0.y); qa[mt][kk][1] = pf_h2s(x1.x, x1.y); qa[mt][kk][2] = pf_h2s(x2.x, x2.y); qa[mt][kk][3] = pf_h2s(x3.x, x3.y);
    }
  // タイル = 64 塊 × 128 次元（fp16 16 KB = 16 B × 1024、1 スレッド 4 個）。範囲外の塊は 0
  auto ld = [&](int b0, int buf) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int i = tid + e * 256, r = i >> 4, ch = i & 15, b = b0 + r;
      const bool ok = b < nbmax;
      const __half* src = IPh + (size_t)(ok ? b : 0) * IDX_D + ch * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(&ks[buf][r * IX_LD + ch * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    t8_commit();
  };
  ld(0, 0);
  int buf = 0;
  for (int b0 = 0; b0 < nbmax; b0 += IX_KT, buf ^= 1) {
    t8_wait<0>();
    __syncthreads();  // タイル b0 が見える。前のタイルの計算は終わった
    if (b0 + IX_KT < nbmax) ld(b0 + IX_KT, buf ^ 1);
    if (!__any_sync(0xffffffffu, nbq > IDX_NB)) continue;
    const __half* kt = ks[buf];
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
      for (int nt = 0; nt < 8; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; kk++)
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        const __half* kp = kt + (8 * nt + g) * IX_LD + 16 * kk + 2 * c;
        const uint32_t b0r = *(const uint32_t*)kp, b1r = *(const uint32_t*)(kp + 8);
        pf_mma(acc[0][nt], qa[0][kk][0], qa[0][kk][1], qa[0][kk][2], qa[0][kk][3], b0r, b1r);
        pf_mma(acc[1][nt], qa[1][kk][0], qa[1][kk][1], qa[1][kk][2], qa[1][kk][3], b0r, b1r);
      }
    if (nbq > IDX_NB) {
      float* o = sc + (size_t)(tq - r0) * ldsc;
#pragma unroll
      for (int nt = 0; nt < 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int b = b0 + 8 * nt + 2 * c + e;
          const float v = ((fmaxf(acc[0][nt][e], 0.f) + fmaxf(acc[0][nt][2 + e], 0.f)) + fmaxf(acc[1][nt][e], 0.f)) + fmaxf(acc[1][nt][2 + e], 0.f);
          if (b < nbq) o[b] = v;
        }
    }
  }
  t8_wait<0>();
}
// 選択（k_idx_select の後半と同じ式: 上位 512 塊、同点は番号の小さい方）。点数は sc から。動的共有メモリ (ctx / 4 + 1) × float
__global__ void __launch_bounds__(1024) k_idx_sel16(const float* __restrict__ sc, int ldsc, int* __restrict__ lst_out, int* __restrict__ cnt_out,
                                                    const Round* __restrict__ R) {
  extern __shared__ float scs[];
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int q = R->p0 + t;
  const int nb = (q + 1) / IDX_CR;
  if (nb <= IDX_NB) { if (tid == 0) cnt_out[t] = -1; return; }
  for (int b = tid; b < nb; b += blockDim.x) scs[b] = sc[(size_t)t * ldsc + b];
  if (tid == 0) { s_prefix = 0u; s_need = IDX_NB; }
  __syncthreads();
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
  for (int b = tid; b < nb; b += blockDim.x) if (__float_as_uint(scs[b]) > thr) scs[b] = -1.f;
  __syncthreads();
  if (tid == 0) {
    int left = s_need;
    for (int b = 0; b < nb && left > 0; b++) if (scs[b] >= 0.f && __float_as_uint(scs[b]) == thr) { scs[b] = -1.f; left--; }
  }
  __syncthreads();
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

// ---------------------------------------------------------------- GDN の逐次更新（高速モード）: スレッド = S の行 j の 32 列。
// 4 スレッドで 1 行（shfl 2 回で和）。次のトークンの q / k / v / g / β は cp.async で共有メモリの 2 枚目へ先に。
// 出力は gated norm の前の o（k_gdn_norm16 で別に）。式は k_pf_gdn_rec と同じ（足す順は違う）
constexpr int GDN16_PF = 8;
// 状態 S の行 j は互いに独立（d_j = (v_j − eg·S_j·k)·β、o_j = S_j·q）。行を RB ずつのブロックに分け、1 スレッドが RPT 行 × 32 列を持つ。
// 列は float4 単位で 4 スレッドに交互に割る（4·i + qq）: 共有メモリの 128 bit 読みが同じバンクに重ならず、k / q の読みを RPT 行で使い回す
// 0067 wave3: TPB = 1 回の __syncthreads で進めるトークン数。TPB 2 で 8K の塊 1 回 4.58 → 4.25 ms（35B、80B の形でも −7%。値はビット一致）。
// 行を 2〜8 ブロックに分けて 48 SM を使う形（RB 64 / 32 / 16）は 4.44〜4.98 ms で、律速は SM の数ではなくトークンごとの逐次の待ち
// （0067 の計測）。SENKOU_GDN_TPB=1 で前の形
constexpr int GDN16_RB = 128, GDN16_RPT = 2;
template <int RB, int RPT, int TPB = 1>
__global__ void __launch_bounds__(RB / RPT * 4) k_gdn_rec16(float* __restrict__ S, const float* __restrict__ cb, const float* __restrict__ gb, int n,
                                                           float* __restrict__ oraw) {
  constexpr int NT = RB / RPT * 4, NLD = 64 + RB / 4 + 1;  // q 32 + k 32 + v RB/4 個の 16 B と g, β
  __shared__ __align__(16) float sb[GDN16_PF][2 * DS + RB + 4];  // q 128 | k 128 | v RB | g, β
  const int h = blockIdx.x, kh = h % NKH, tid = threadIdx.x, jl0 = (tid >> 2) * RPT, qq = tid & 3;
  float* Sh = S + (size_t)h * DS * DS + (size_t)(blockIdx.y * RB + jl0) * DS + 4 * qq;
  float4 s[RPT][8];
#pragma unroll
  for (int r = 0; r < RPT; r++)
#pragma unroll
    for (int i = 0; i < 8; i++) s[r][i] = *(const float4*)(Sh + (size_t)r * DS + 16 * i);
  auto issue = [&](int t) {  // 全スレッドが commit（空のグループも数える）
    if (t < n) {
      const int buf = t % GDN16_PF;
      const float* row = cb + (size_t)t * QKV;
      for (int i = tid; i < NLD; i += NT) {
        if (i < 32) t8_cp16(&sb[buf][4 * i], row + kh * DS + 4 * i);
        else if (i < 64) t8_cp16(&sb[buf][4 * i], row + NKH * DS + kh * DS + 4 * (i - 32));
        else if (i < 64 + RB / 4) t8_cp16(&sb[buf][2 * DS + 4 * (i - 64)], row + 2 * NKH * DS + h * DS + blockIdx.y * RB + 4 * (i - 64));
        else
          asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned)__cvta_generic_to_shared(&sb[buf][2 * DS + RB])),
                       "l"(gb + ((size_t)t * NVH + h) * 2));
      }
    }
    t8_commit();
  };
  static_assert(GDN16_PF >= 2 * TPB, "輪の枠");
#pragma unroll
  for (int t = 0; t < GDN16_PF - TPB; t++) issue(t);
  const float qscale = 1.0f / sqrtf((float)DS);
  for (int t = 0; t < n; t++) {
    const int buf = t % GDN16_PF;
    if (t % TPB == 0) {
      t8_wait<GDN16_PF - 2 * TPB>();
      __syncthreads();  // トークン t..t+TPB−1 の値が見える・トークン t − TPB..t − 1 の読み（輪の同じ枠を次に書く）が終わった
#pragma unroll
      for (int u = 0; u < TPB; u++) issue(t + GDN16_PF - TPB + u);
    }
    const float* q = sb[buf];
    const float* k = q + DS;
    const float eg = __expf(sb[buf][2 * DS + RB]), beta = sb[buf][2 * DS + RB + 1];
    float kv[RPT][4];
#pragma unroll
    for (int r = 0; r < RPT; r++) kv[r][0] = kv[r][1] = kv[r][2] = kv[r][3] = 0.f;
    // M9 修正 #4: 減衰 eg を先に S へ掛けてから S·k（前は (S·k)·eg で、S·k が Inf・eg = 0 のとき Inf·0 = NaN）
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 kk = *(const float4*)(k + 16 * i + 4 * qq);
#pragma unroll
      for (int r = 0; r < RPT; r++) {
        s[r][i].x *= eg; s[r][i].y *= eg; s[r][i].z *= eg; s[r][i].w *= eg;
        kv[r][0] = fmaf(s[r][i].x, kk.x, kv[r][0]); kv[r][1] = fmaf(s[r][i].y, kk.y, kv[r][1]);
        kv[r][2] = fmaf(s[r][i].z, kk.z, kv[r][2]); kv[r][3] = fmaf(s[r][i].w, kk.w, kv[r][3]);
      }
    }
    float d[RPT], o[RPT][4];
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      float skv = (kv[r][0] + kv[r][1]) + (kv[r][2] + kv[r][3]);
      skv += __shfl_xor_sync(0xffffffffu, skv, 1);
      skv += __shfl_xor_sync(0xffffffffu, skv, 2);
      d[r] = (sb[buf][2 * DS + jl0 + r] - skv) * beta;  // (v − (eg·S)·k)·β（S は減衰済み）
      o[r][0] = o[r][1] = o[r][2] = o[r][3] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 kk = *(const float4*)(k + 16 * i + 4 * qq);
      const float4 qv = *(const float4*)(q + 16 * i + 4 * qq);
#pragma unroll
      for (int r = 0; r < RPT; r++) {
        float4& x = s[r][i];
        x.x = fmaf(kk.x, d[r], x.x); x.y = fmaf(kk.y, d[r], x.y);
        x.z = fmaf(kk.z, d[r], x.z); x.w = fmaf(kk.w, d[r], x.w);
        o[r][0] = fmaf(x.x, qv.x, o[r][0]); o[r][1] = fmaf(x.y, qv.y, o[r][1]);
        o[r][2] = fmaf(x.z, qv.z, o[r][2]); o[r][3] = fmaf(x.w, qv.w, o[r][3]);
      }
    }
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      float ov = (o[r][0] + o[r][1]) + (o[r][2] + o[r][3]);
      ov += __shfl_xor_sync(0xffffffffu, ov, 1);
      ov += __shfl_xor_sync(0xffffffffu, ov, 2);
      if (qq == 0) oraw[(size_t)t * VD + h * DS + blockIdx.y * RB + jl0 + r] = ov * qscale;
    }
  }
#pragma unroll
  for (int r = 0; r < RPT; r++)
#pragma unroll
    for (int i = 0; i < 8; i++) *(float4*)(Sh + (size_t)r * DS + 16 * i) = s[r][i];
}
inline void launch_gdn_rec16(float* S, const float* cb, const float* gb, int n, float* oraw, cudaStream_t st) {
  static const int tpb = getenv("SENKOU_GDN_TPB") ? atoi(getenv("SENKOU_GDN_TPB")) : 2;
  if (tpb == 2) k_gdn_rec16<GDN16_RB, GDN16_RPT, 2><<<dim3(NVH, DS / GDN16_RB), GDN16_RB / GDN16_RPT * 4, 0, st>>>(S, cb, gb, n, oraw);
  else k_gdn_rec16<GDN16_RB, GDN16_RPT><<<dim3(NVH, DS / GDN16_RB), GDN16_RB / GDN16_RPT * 4, 0, st>>>(S, cb, gb, n, oraw);
}
// gated norm: out[t][h·DS + j] = (o·rs)·norm_w[j]·sigmoid(z)。1 warp = (t, h)
__global__ void k_gdn_norm16(const float* __restrict__ oraw, const float* __restrict__ z, const float* __restrict__ norm_w, int n, float* __restrict__ out) {
  const long wi = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wi >= (long)n * NVH) return;
  const int t = (int)(wi / NVH), h = (int)(wi - (long)t * NVH);
  const float* o = oraw + (size_t)t * VD + h * DS;
  const float4 v = *(const float4*)(o + 4 * lane);
  const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  const float scale = 1.0f / sqrtf(ss / (float)DS + EPS);
  const float4 nw = *(const float4*)(norm_w + 4 * lane);
  const float4 zz = *(const float4*)(z + (size_t)t * VD + h * DS + 4 * lane);
  *(float4*)(out + (size_t)t * VD + h * DS + 4 * lane) = make_float4((v.x * scale) * nw.x * sigmoidf_(zz.x), (v.y * scale) * nw.y * sigmoidf_(zz.y),
                                                                     (v.z * scale) * nw.z * sigmoidf_(zz.z), (v.w * scale) * nw.w * sigmoidf_(zz.w));
}
// 0067 wave3: k_gdn_norm16h = k_gdn_norm16 の値を fp16（pf_h2sat = k_pf_to16 と同じ飽和と丸め）で書く（out の fp32 と k_pf_to16 を省く。ビット一致）
// gated norm: out[t][h·DS + j] = (o·rs)·norm_w[j]·sigmoid(z)。1 warp = (t, h)
__global__ void k_gdn_norm16h(const float* __restrict__ oraw, const float* __restrict__ z, const float* __restrict__ norm_w, int n, __half* __restrict__ out16) {
  const long wi = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wi >= (long)n * NVH) return;
  const int t = (int)(wi / NVH), h = (int)(wi - (long)t * NVH);
  const float* o = oraw + (size_t)t * VD + h * DS;
  const float4 v = *(const float4*)(o + 4 * lane);
  const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  const float scale = 1.0f / sqrtf(ss / (float)DS + EPS);
  const float4 nw = *(const float4*)(norm_w + 4 * lane);
  const float4 zz = *(const float4*)(z + (size_t)t * VD + h * DS + 4 * lane);
  const float y0 = (v.x * scale) * nw.x * sigmoidf_(zz.x), y1 = (v.y * scale) * nw.y * sigmoidf_(zz.y);
  const float y2 = (v.z * scale) * nw.z * sigmoidf_(zz.z), y3 = (v.w * scale) * nw.w * sigmoidf_(zz.w);
  __half2 hh[2] = {pf_h2sat(y0, y1), pf_h2sat(y2, y3)};
  *(uint2*)(out16 + (size_t)t * VD + h * DS + 4 * lane) = *(const uint2*)hh;
}

// ---------------------------------------------------------------- HC と合わせ（高速モード。活性化の往復を減らす）
// 1) rs[t][c] = 1/√(Σ res² / E + eps)、xh[t][c·E + i] = fp16((res·rs)·wn)。ブロック = (c, t)
__global__ void __launch_bounds__(256) k_hc_norm16(const float* __restrict__ res, const float* __restrict__ wn, float* __restrict__ rs, __half* __restrict__ xh) {
  __shared__ float red[8];
  const int c = blockIdx.x, t = blockIdx.y;
  const float* r = res + ((size_t)t * HC + c) * E;
  float ss = 0.f;
  for (int i = threadIdx.x; i < E / 4; i += blockDim.x) { const float4 v = *(const float4*)(r + i * 4); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
  const float sc = 1.0f / sqrtf(block_sum(ss, red) / (float)E + EPS);
  if (threadIdx.x == 0) rs[t * HC + c] = sc;
  __half* o = xh + (size_t)t * HCD + c * E;
  for (int i = threadIdx.x; i < E / 4; i += blockDim.x) {
    const float4 v = *(const float4*)(r + i * 4), w = ldg4f(wn + c * E + i * 4);
    f16_st4(o + i * 4, make_float4((v.x * sc) * w.x, (v.y * sc) * w.y, (v.z * sc) * w.z, (v.w * sc) * w.w));
  }
}
// 2) hcp [t][LR + HC] → lo16 = fp16(silu(v / HC))、inj
__global__ void k_hc_act16(const float* __restrict__ hcp, int n, __half* __restrict__ lo, float* __restrict__ inj) {
  constexpr int W = LR + HC;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * W; i += gridDim.x * blockDim.x) {
    const int t = i / W, r = i - t * W;
    const float v = hcp[i];
    if (r < LR) lo[(size_t)t * LR + r] = __float2half_rn(pf_sat16(siluf_(v * (1.0f / HC))));
    else inj[t * HC + (r - LR)] = v;
  }
}
// 3) mixed[t][k] = mean_c(xh16·sigmoid(gate16))、mixed16 も。xh16 = fp16((res·rs)·wn) を使い回す（res の 40 KB/トークンを読み直さない）
__global__ void k_hc_mix16(const __half* __restrict__ xh, const __half* __restrict__ gate, int n, float* __restrict__ mixed, __half* __restrict__ mixed16) {
  const size_t tot = (size_t)n * E / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i / (E / 4)), k = (int)(i - (size_t)t * (E / 4)) * 4;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const uint2 xu = *(const uint2*)(xh + (size_t)t * HCD + c * E + k);
      const uint2 gu = *(const uint2*)(gate + (size_t)t * HCD + c * E + k);
      const float2 x0 = __half22float2(*(const __half2*)&xu.x), x1 = __half22float2(*(const __half2*)&xu.y);
      const float2 g0 = __half22float2(*(const __half2*)&gu.x), g1 = __half22float2(*(const __half2*)&gu.y);
      a[0] += x0.x * sigmoidf_(g0.x); a[1] += x0.y * sigmoidf_(g0.y);
      a[2] += x1.x * sigmoidf_(g1.x); a[3] += x1.y * sigmoidf_(g1.y);
    }
    const float4 m = make_float4(a[0] * (1.0f / HC), a[1] * (1.0f / HC), a[2] * (1.0f / HC), a[3] * (1.0f / HC));
    *(float4*)(mixed + (size_t)t * E + k) = m;
    f16_st4(mixed16 + (size_t)t * E + k, m);
  }
}
// x [n][K] fp32 → fp16（k_pf_to16 と同じ、ld = K）
// 合わせ: res[t][c] += (Σ_k part16[t][k]·w[t][k] + ysh[t]·sigmoid(shg[t]))·(2·sigmoid(inj[t][c] / HC))
__global__ void k_moe_comb16(const float* __restrict__ sel_w, const __half* __restrict__ part, const float* __restrict__ ysh, const float* __restrict__ shg,
                             const float* __restrict__ inj, float* __restrict__ res, int n) {
  const size_t tot = (size_t)n * E / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i / (E / 4)), k0 = (int)(i - (size_t)t * (E / 4)) * 4;
    float4 moe = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      const uint2 pu = *(const uint2*)(part + ((size_t)t * TOPK + k) * E + k0);
      const float2 p01 = __half22float2(*(const __half2*)&pu.x), p23 = __half22float2(*(const __half2*)&pu.y);
      const float4 p = make_float4(p01.x, p01.y, p23.x, p23.y);
      const float wk = sel_w[t * TOPK + k];
      moe.x = fmaf(p.x, wk, moe.x); moe.y = fmaf(p.y, wk, moe.y); moe.z = fmaf(p.z, wk, moe.z); moe.w = fmaf(p.w, wk, moe.w);
    }
    const float sg = sigmoidf_(shg[t]);
    const float4 sh = *(const float4*)(ysh + (size_t)t * E + k0);
    const float4 o = make_float4(moe.x + sh.x * sg, moe.y + sh.y * sg, moe.z + sh.z * sg, moe.w + sh.w * sg);
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const float wc = sigmoidf_(inj[t * HC + c] * 0.25f) * 2.0f;
      float4* y = (float4*)(res + ((size_t)t * HC + c) * E + k0);
      float4 v = *y;
      v.x = fmaf(o.x, wc, v.x); v.y = fmaf(o.y, wc, v.y); v.z = fmaf(o.z, wc, v.z); v.w = fmaf(o.w, wc, v.w);
      *y = v;
    }
  }
}
// silu(g)·u → fp16（共有エキスパートの h）
__global__ void k_silu_mul16(const float* __restrict__ g, const float* __restrict__ u, int n, __half* __restrict__ h) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) h[i] = __float2half_rn(pf_sat16(siluf_(g[i]) * u[i]));
}
__global__ void k_to16(const float* __restrict__ x, size_t n4, __half* __restrict__ y) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) f16_st4(y + 4 * i, *(const float4*)(x + 4 * i));
}

}  // namespace senkou
