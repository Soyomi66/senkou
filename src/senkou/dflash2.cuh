// senkou 0068 Phase 2: DFlash2（RadixArk/Qwen4-35B-A3B-Dflash2）のドラフトを senkou_35b に。
// 計算グラフは SGLang の DFlash2DraftModel と同じ（fp64 の別実装の参照で照合済み）:
//   ctx:   tap = 本体の層 20/24/28/32/36 の入口の HC 混合 mixed（5 × 2048）→ fc → RMSNorm(hidden_norm) = c_j
//          各層 l: K_l[j] = RoPE(k_norm(W_k c_j), j)、V_l[j] = W_v c_j（ドラフトの KV。環 2048 位置、位置 j の欄は j & 2047）
//   block: embed([anchor, MASK × (n − 1)])（本体の embed_tokens）、位置 s..s+n−1（s = anchor の位置、ctx は j < s かつ (s+i) − j < 2048）
//          各層: x = RMSNorm(h); co = kernel_projection(x); x' = conv(x, co 側 0); attn（q/k norm、neox RoPE θ 1e7、GQA 16/2、hd 128、
//          ブロック内は causal）; h += conv(o_proj(attn), co 側 1); 同じ形で MLP（silu(gate)·up → down）
//          out = RMSNorm(norm)(h)、行 1..n−1 → 本体の出力層（1 bit + 上位 128 行の厳密）で top-16 → 格子の点数 → greedy
//   conv:  y[i] = (b0 + d0[i]) ⊙ x[i] + (b1 + d1[i]) ⊙ x[i−1]（i ≥ 1 だけ）、d = co[側][タップ][群 128]、群 = 16 要素
//   選択:  点数[e][c] = unary[e][c] + Σ_r A[prev][r]·hp[e][r]·B[cand[e][c]][r]（prev = 前の段で選んだトークン、段 0 は anchor）
//          ハイブリッド A（Step 1 で最良）: 段 0 = MTP の d1（conf も MTP の値）、段 1.. の遷移元を A[d1] にして greedy
#pragma once
#include <climits>
#include "model.hpp"

namespace senkou {
namespace df {
constexpr int L = 5, H = 2048, NH = 16, NKV = 2, HD = 128, FF = 6144, BS = 8, WIN = 2048, G = 128, KS = 2, RK = 256, TOPK = 16;
constexpr int NTAP = 5, IN = NTAP * H, KVW = 2 * NKV * HD;  // ctx の k / v（1 層 512）
constexpr int MASK_ID = 248077, HEAD_K = 128;
constexpr float EPS = 1e-6f;
constexpr double THETA = 1e7;
}  // namespace df

// ---------------------------------------------------------------- カーネル
// 行ごとの RMSNorm（n = df::H、256 スレッド）
__global__ void __launch_bounds__(256) k_df_rms(const float* __restrict__ x, int ldx, const float* __restrict__ w, float* __restrict__ y, int ldy) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  const float* xr = x + (size_t)t * ldx;
  float v[df::H / 256];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < df::H / 256; k++) { v[k] = xr[threadIdx.x + k * 256]; ss += v[k] * v[k]; }
  ss = block_sum(ss, red);
  const float sc = rsqrtf(ss / (float)df::H + df::EPS);
#pragma unroll
  for (int k = 0; k < df::H / 256; k++) { const int c = threadIdx.x + k * 256; y[(size_t)t * ldy + c] = v[k] * sc * w[c]; }
}
// conv（2 タップ、群 16）。coef [n][512]（側 s のタップ o の群 g = coef[i][s·256 + o·128 + g]）、base = base_kernel[側] [2][H]。
// add なら y += 結果（y = h、x と別の領域）
__global__ void __launch_bounds__(256) k_df_conv(const float* __restrict__ x, const float* __restrict__ coef, int side, const float* __restrict__ base,
                                                 float* __restrict__ y, int add) {
  const int i = blockIdx.x;
  const float* c0 = coef + (size_t)i * 512 + side * 256;
  const float* c1 = i > 0 ? coef + (size_t)i * 512 + side * 256 + 128 : nullptr;
  for (int c = threadIdx.x; c < df::H; c += 256) {
    const int g = c >> 4;
    float v = (base[c] + c0[g]) * x[(size_t)i * df::H + c];
    if (i > 0) v += (base[df::H + c] + c1[g]) * x[(size_t)(i - 1) * df::H + c];
    float* o = y + (size_t)i * df::H + c;
    *o = add ? *o + v : v;
  }
}
// 0068 Phase 3A: side 0（add なし）の conv を 1 要素 1 スレッドで（grid (n, H / 256)。前は n ブロック × 256 スレッドで 8 要素ずつ、
// n = 4 で 4 ブロックしか動かなかった）。式は k_df_conv と同じ
__global__ void __launch_bounds__(256) k_df_conv0(const float* __restrict__ x, const float* __restrict__ coef, const float* __restrict__ base,
                                                  float* __restrict__ y) {
  const int i = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x, g = c >> 4;
  const float* c0 = coef + (size_t)i * 512;
  float v = (base[c] + c0[g]) * x[(size_t)i * df::H + c];
  if (i > 0) v += (base[df::H + c] + c0[128 + g]) * x[(size_t)(i - 1) * df::H + c];
  y[(size_t)i * df::H + c] = v;
}
// 0068 Phase 3A: side 1 の conv（h += 結果）と、続く RMSNorm（h → y、重み w）を 1 起動で。要素の受け持ち（c = threadIdx.x + 256 k）と
// 足す順は k_df_conv + k_df_rms と同じ（値はビット単位で同じ）
__global__ void __launch_bounds__(256) k_df_conv_rms(const float* __restrict__ x, const float* __restrict__ coef, const float* __restrict__ base,
                                                     float* __restrict__ h, const float* __restrict__ w, float* __restrict__ y) {
  __shared__ float red[32];
  const int i = blockIdx.x;
  const float* c0 = coef + (size_t)i * 512 + 256;
  float v[df::H / 256];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < df::H / 256; k++) {
    const int c = threadIdx.x + k * 256, g = c >> 4;
    float u = (base[c] + c0[g]) * x[(size_t)i * df::H + c];
    if (i > 0) u += (base[df::H + c] + c0[128 + g]) * x[(size_t)(i - 1) * df::H + c];
    float* o = h + (size_t)i * df::H + c;
    const float hv = *o + u;
    *o = hv;
    v[k] = hv;
    ss += v[k] * v[k];
  }
  ss = block_sum(ss, red);
  const float sc = rsqrtf(ss / (float)df::H + df::EPS);
#pragma unroll
  for (int k = 0; k < df::H / 256; k++) { const int c = threadIdx.x + k * 256; y[(size_t)i * df::H + c] = v[k] * sc * w[c]; }
}
__global__ void k_df_silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { const float a = g[i]; g[i] = a / (1.f + expf(-a)) * u[i]; }
}
// neox RoPE の角（位置 × θ^(−2j/hd) を double で。1M 位置でも fp32 の角の誤差を出さない）
__device__ __forceinline__ void df_rope_cs(int pos, int j, float& c, float& s) {
  const double f = exp(-2.0 * (double)j / (double)df::HD * log(df::THETA));
  double sd, cd;
  sincos((double)pos * f, &sd, &cd);
  c = (float)cd; s = (float)sd;
}
// ヘッド 1 本（128 次元、128 スレッド）の RMSNorm(w) + neox RoPE（位置 pos）。v はこのスレッドの次元の値。sh は 128 + 32 個の共有メモリ
__device__ __forceinline__ float df_norm_rope(float v, const float* __restrict__ w, int pos, float* sh) {
  const int d = threadIdx.x;
  float ss = warp_sum(v * v);
  if ((d & 31) == 0) sh[128 + (d >> 5)] = ss;
  __syncthreads();
  ss = sh[128] + sh[129] + sh[130] + sh[131];
  v = v * rsqrtf(ss / (float)df::HD + df::EPS) * w[d];
  sh[d] = v;
  __syncthreads();
  const int j = d & 63;
  float c, s;
  df_rope_cs(pos, j, c, s);
  const float o = d < 64 ? v * c - sh[d + 64] * s : v * c + sh[d - 64] * s;
  __syncthreads();
  return o;
}
// ブロックの q / k: grid (NH + NKV, n)、128 スレッド。位置 = R->p0 + 行（in place）
__global__ void __launch_bounds__(128) k_df_qk(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qn, const float* __restrict__ kn,
                                               const Round* __restrict__ R) {
  __shared__ float sh[160];
  const int hh = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
  float* p = hh < df::NH ? q + (size_t)i * df::H + hh * df::HD : k + (size_t)i * (df::NKV * df::HD) + (hh - df::NH) * df::HD;
  const float v = df_norm_rope(p[d], hh < df::NH ? qn : kn, R->p0 + i, sh);
  p[d] = v;
}
// ctx の K / V を環へ: kvt [n][L][512]（k 256 | v 256）。grid (L·NKV, n)、128 スレッド。
// ctl があれば行 t ≤ ctl->a だけ（位置 = R->p0 − (a + 1) + t。k_accept の後）、無ければ全行（位置 = p0 + t）
struct DfKnorm { const float* w[df::L]; };
__global__ void __launch_bounds__(128) k_df_commit(const float* __restrict__ kvt, DfKnorm kn, float* __restrict__ Kr, float* __restrict__ Vr,
                                                   const Ctl* __restrict__ ctl, const Round* __restrict__ R, int p0) {
  __shared__ float sh[160];
  const int l = blockIdx.x >> 1, h = blockIdx.x & 1, t = blockIdx.y, d = threadIdx.x;
  int pos = p0 + t;
  if (ctl) {
    const int a = ctl->a;
    if (t > a) return;
    pos = R->p0 - (a + 1) + t;
  }
  const float* src = kvt + ((size_t)t * df::L + l) * 512;
  const float v = df_norm_rope(src[h * df::HD + d], kn.w[l], pos, sh);
  const size_t o = (((size_t)l * df::WIN + (pos & (df::WIN - 1))) * df::NKV + h) * df::HD + d;
  Kr[o] = v;
  Vr[o] = src[256 + h * df::HD + d];
}
// attention: grid (NH, n)、256 スレッド（8 warp）。行 i（位置 s + i、s = R->p0）は ctx j ∈ [max(0, s+i−2047), s) とブロックの行 ≤ i を見る。
// warp ごとにキーを 8 本おきに持ち、online softmax。最後に warp を合わせる
__global__ void __launch_bounds__(256) k_df_attn(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                                 const float* __restrict__ Kr, const float* __restrict__ Vr, const Round* __restrict__ R,
                                                 const int* __restrict__ lo, float* __restrict__ out) {
  __shared__ float sm[8], sl[8], sacc[8][df::HD];
  const int h = blockIdx.x, i = blockIdx.y, kvh = h / (df::NH / df::NKV);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int s = R->p0, pos = s + i;
  const int j0 = min(s, max(*lo, pos - (df::WIN - 1)));  // lo: ctx の有効な最初の位置（serve で tap が欠けた位置を除く）
  const float4 qv = *(const float4*)(q + (size_t)i * df::H + h * df::HD + lane * 4);
  const float scale = rsqrtf((float)df::HD);
  float m = -INFINITY, lsum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const int nc = s - j0;  // ctx のキーの数
  for (int e = w; e < nc + i + 1; e += 8) {
    const float* kp; const float* vp;
    if (e < nc) {
      const int j = j0 + e;
      const size_t o = ((size_t)(j & (df::WIN - 1)) * df::NKV + kvh) * df::HD + lane * 4;
      kp = Kr + o; vp = Vr + o;
    } else {
      const int ib = e - nc;
      kp = kb + (size_t)ib * (df::NKV * df::HD) + kvh * df::HD + lane * 4;
      vp = vb + (size_t)ib * (df::NKV * df::HD) + kvh * df::HD + lane * 4;
    }
    const float4 kv = *(const float4*)kp;
    const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * scale;
    const float mn = fmaxf(m, sc);
    const float a = expf(m - mn), b = expf(sc - mn);
    const float4 vv = *(const float4*)vp;
    acc.x = acc.x * a + b * vv.x; acc.y = acc.y * a + b * vv.y; acc.z = acc.z * a + b * vv.z; acc.w = acc.w * a + b * vv.w;
    lsum = lsum * a + b; m = mn;
  }
  if (lane == 0) { sm[w] = m; sl[w] = lsum; }
  sacc[w][lane * 4] = acc.x; sacc[w][lane * 4 + 1] = acc.y; sacc[w][lane * 4 + 2] = acc.z; sacc[w][lane * 4 + 3] = acc.w;
  __syncthreads();
  if (threadIdx.x < df::HD) {
    float M = -INFINITY;
    for (int k = 0; k < 8; k++) M = fmaxf(M, sm[k]);
    float num = 0.f, den = 0.f;
    for (int k = 0; k < 8; k++) {
      if (sm[k] == -INFINITY) continue;
      const float f = expf(sm[k] - M);
      num += sacc[k][threadIdx.x] * f; den += sl[k] * f;
    }
    out[(size_t)i * df::H + h * df::HD + threadIdx.x] = num / den;
  }
}
// ブロックのトークン: [tok[0], MASK × (n − 1)]（row1 が非 null なら行 1 = *row1。ハイブリッド B 用、既定では使わない）
__global__ void k_df_settok(const int* __restrict__ tok, int* __restrict__ bt, int n) {
  const int i = threadIdx.x;
  if (i < n) bt[i] = i == 0 ? tok[0] : df::MASK_ID;
}
// 0068 Phase 3A: x の行（xrow があれば *xrow 行目、[*, H]）を y の行 0 へ
__global__ void __launch_bounds__(256) k_df_row0(const float* __restrict__ x, const int* __restrict__ xrow, float* __restrict__ y) {
  const float* xr = x + (xrow ? (size_t)(*xrow) * df::H : (size_t)0);
  for (int i = threadIdx.x; i < df::H / 4; i += 256) ((float4*)y)[i] = ((const float4*)xr)[i];
}
// 候補 nc 個（厳密な logit）から上位 16（値の降順、同点は番号の小さい方）。1 warp で 1 行
__global__ void __launch_bounds__(32) k_df_top16(const float* __restrict__ vals, const int* __restrict__ cand, int nc, int* __restrict__ oc,
                                                 float* __restrict__ ov) {
  const int t = blockIdx.x, lane = threadIdx.x;
  const float* v = vals + (size_t)t * nc;
  const int* c = cand + (size_t)t * nc;
  uint32_t picked = 0u;  // nc ≤ 32·32 = 1024 を前提に、欄 j = lane + 32·ii の印は bit ii
  for (int k = 0; k < df::TOPK; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff, bj = -1;
    for (int j = lane, ii = 0; j < nc; j += 32, ii++) {
      if ((picked >> ii) & 1u) continue;
      const float x = v[j]; const int r = c[j];
      if (x > bv || (x == bv && r < bi)) { bv = x; bi = r; bj = j; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float xv = __shfl_xor_sync(0xffffffffu, bv, o); const int xi = __shfl_xor_sync(0xffffffffu, bi, o), xj = __shfl_xor_sync(0xffffffffu, bj, o);
      if (xv > bv || (xv == bv && xi < bi)) { bv = xv; bi = xi; bj = xj; }
    }
    if (bj >= 0 && (bj & 31) == lane) picked |= 1u << (bj >> 5);
    if (lane == 0) { oc[(size_t)t * df::TOPK + k] = bi; ov[(size_t)t * df::TOPK + k] = bv; }
  }
}
// 格子の greedy（1 ブロック、16 warp = 候補 16 個）。段 e = 0..E−1 のトークンを tok[1 + e] に、conf / 累積を ctl->conf[e] / cum[e] に。
// forced なら段 0 は tok[1]（MTP の k_select が書いた d1、conf も ctl->conf[0] のまま）
__global__ void __launch_bounds__(512) k_df_select(const int* __restrict__ cand, const float* __restrict__ unary, const float* __restrict__ hp,
                                                   const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, int E, int forced,
                                                   int* __restrict__ tok, Ctl* __restrict__ ctl) {
  __shared__ float sc[df::TOPK];
  __shared__ int s_prev;
  __shared__ float s_cum;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (threadIdx.x == 0) { s_prev = forced ? tok[1] : tok[0]; s_cum = forced ? ctl->cum[0] : 1.f; }
  __syncthreads();
  for (int e = forced ? 1 : 0; e < E; e++) {
    const int prev = s_prev;
    const int cw = cand[e * df::TOPK + w];
    const __nv_bfloat16* ar = A + (size_t)prev * df::RK;
    const __nv_bfloat16* br = B + (size_t)cw * df::RK;
    const float* h = hp + (size_t)e * df::RK;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < df::RK / 32; k++) {
      const int r = lane + 32 * k;
      acc += __bfloat162float(ar[r]) * h[r] * __bfloat162float(br[r]);
    }
    acc = warp_sum(acc);
    if (lane == 0) sc[w] = unary[e * df::TOPK + w] + acc;
    __syncthreads();
    if (threadIdx.x == 0) {
      int bi = 0; float bv = sc[0];
      for (int c = 1; c < df::TOPK; c++) if (sc[c] > bv) { bv = sc[c]; bi = c; }
      float z = 0.f;
      for (int c = 0; c < df::TOPK; c++) z += expf(sc[c] - bv);
      const float cf = 1.f / z;
      const int tk = cand[e * df::TOPK + bi];
      tok[1 + e] = tk;
      s_cum *= cf;
      ctl->conf[e] = cf; ctl->cum[e] = s_cum;
      s_prev = tk;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- 重みと作業域
struct DfLayerW {
  QW q, k, v, o, gate, up, down, kpa, kpm;
  const float *in_norm, *post_norm, *q_norm, *k_norm, *base_a, *base_m;  // base: [2 側][2 タップ][H]
  SegList s_qkv, s_o, s_gu, s_down, s_kpa, s_kpm;
};
struct DFlash2 {
  bool on = false, bf16 = false;
  int K = 5;           // ドラフトの最大の数（ブロックの行 = K + 1）。Phase 2 は T ≥ 5 の検証が +4.5 ms で既定 3。Phase 3A で hc の速いカーネルを T ≤ 8 に広げ、掃引で 5
  float tau = 0.45f;   // Π conf の打ち切り（Phase 3A の掃引。Phase 2 は 0.35）
  bool hybrid = true;  // ハイブリッド A（MTP の d1 を段 0 に）
  bool gate = true;    // --dflash-gate（DfGate。ハイブリッドのときだけ）
  QW fc{}, hpw{};
  const float *hidden_norm = nullptr, *norm = nullptr;
  const __nv_bfloat16 *cbA = nullptr, *cbB = nullptr;
  DfLayerW Lw[df::L];
  SegList s_fc, s_kvc, s_hp;
  DfKnorm kn{};
  size_t wbytes = 0;
  // 作業域（GPU）
  float* tap = nullptr;       // [TMAX][NTAP][H]（decode の検証の行）
  float* tap_ring = nullptr;  // [WIN][NTAP][H]（prefill。位置 p の欄は p & (WIN − 1)）
  int cap_from = INT_MAX;     // prefill で環へ写す最初の位置
  float *Kr = nullptr, *Vr = nullptr;  // [L][WIN][NKV][HD]
  int* d_lo = nullptr;        // ctx の有効な最初の位置（GPU）
  float *cfc, *cn, *kvt;      // ctx: [TMAX][H]、[TMAX][H]、[TMAX][L][512]
  float *h, *xn, *xc, *coef, *qb, *kb, *vb, *att, *ob, *gb, *ub, *mb, *out, *hp;
  int *bt, *c16; float* u16;
  int tap_slot[64];           // 本体の層 → tap の番号（−1 = なし）

  template <class T> static T* dal(size_t n) { T* p; SENKOU_CK(cudaMalloc((void**)&p, std::max<size_t>(n, 1) * sizeof(T))); SENKOU_CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T))); return p; }
  QW put(const Packed& P) {
    QW w{}; w.fmt = P.fmt; w.K = P.K; w.rows = (int)P.rows; w.q_rs = P.q_rs; w.aux_rs = P.aux_rs; w.d_rs = P.d_rs;
    uint8_t* q = dal<uint8_t>(P.q.size()); SENKOU_CK(cudaMemcpy(q, P.q.data(), P.q.size(), cudaMemcpyHostToDevice)); w.q = q;
    if (!P.aux.empty()) { uint8_t* a = dal<uint8_t>(P.aux.size()); SENKOU_CK(cudaMemcpy(a, P.aux.data(), P.aux.size(), cudaMemcpyHostToDevice)); w.aux = a; }
    if (!P.d.empty()) { __half* d = dal<__half>(P.d.size()); SENKOU_CK(cudaMemcpy(d, P.d.data(), P.d.size() * 2, cudaMemcpyHostToDevice)); w.d = d; }
    wbytes += P.bytes();
    return w;
  }
  static const hf::sts::Tensor& need(const hf::sts::File& S, const std::string& n, std::initializer_list<int64_t> shape) { return hf::need(S, n, "BF16", shape); }
  // 行列（BF16 [rows][K]）を fmt（FMT_BF16 / FMT_Q8_0 / FMT_Q4F）で
  QW mat(const hf::sts::File& S, const std::string& n, int64_t rows, int K, int fmt) {
    const hf::sts::Tensor& t = need(S, n, {rows, K});
    if (fmt == FMT_BF16) return put(repack(GT_BF16, t.data, rows, K));
    std::vector<float> x((size_t)rows * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = hf::bf(t.data, (int64_t)i);
    if (fmt == FMT_Q4F) return put(quantize_q4f(x.data(), rows, K));
    bool ok = true;
    const std::vector<uint8_t> q8 = quantize_q8_0_ggml(x.data(), rows, K, &ok);
    if (!ok) { fprintf(stderr, "senkou: --dflash2 %s: Q8_0 scale overflow\n", n.c_str()); exit(1); }
    return put(repack(GT_Q8_0, q8.data(), rows, K));
  }
  const float* vecf(const hf::sts::File& S, const std::string& n, std::initializer_list<int64_t> shape) {
    const hf::sts::Tensor& t = need(S, n, shape);
    std::vector<float> x(t.elems());
    for (size_t i = 0; i < x.size(); i++) x[i] = hf::bf(t.data, (int64_t)i);
    float* p = dal<float>(x.size()); SENKOU_CK(cudaMemcpy(p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    wbytes += x.size() * 4;
    return p;
  }
  const __nv_bfloat16* raw16(const hf::sts::File& S, const std::string& n, std::initializer_list<int64_t> shape) {
    const hf::sts::Tensor& t = need(S, n, shape);
    __nv_bfloat16* p = dal<__nv_bfloat16>(t.elems()); SENKOU_CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));
    wbytes += t.bytes;
    return p;
  }
  static Seg sg(QW w, float* y, int ldy) { Seg s{}; s.w = w; s.y = y; s.ldy = ldy; s.op = OP_STORE; return s; }
  static SegList seglist(std::vector<Seg> v) {
    SegList Ls = make_seglist(std::move(v));
    if (!gemv_pair_supported(Ls.f1, Ls.f2)) { fprintf(stderr, "senkou: --dflash2: gemv format pair %s/%s\n", fmt_name(Ls.f1), fmt_name(Ls.f2)); exit(1); }
    return Ls;
  }
  void load(const std::string& dir, const std::vector<int>& taps, int n_main_layers) {
    if (E != df::H) { fprintf(stderr, "senkou: --dflash2 needs the 35B geometry (hidden 2048); this build has %d\n", E); exit(1); }
    auto t0 = std::chrono::steady_clock::now();
    hf::sts::File S;
    S.add(dir + "/model.safetensors");
    const int fq4 = bf16 ? FMT_BF16 : FMT_Q4F, fq8 = bf16 ? FMT_BF16 : FMT_Q8_0;
    fc = mat(S, "fc.weight", df::H, df::IN, fq4);
    hidden_norm = vecf(S, "hidden_norm.weight", {df::H});
    norm = vecf(S, "norm.weight", {df::H});
    hpw = mat(S, "candidate_selector.hidden_projection.weight", df::RK, df::H, FMT_BF16);
    cbA = raw16(S, "candidate_selector.predecessor_codebook", {248320, df::RK});
    cbB = raw16(S, "candidate_selector.successor_codebook", {248320, df::RK});
    for (int l = 0; l < df::L; l++) {
      DfLayerW& w = Lw[l];
      const std::string p = "layers." + std::to_string(l) + ".";
      w.q = mat(S, p + "self_attn.q_proj.weight", df::NH * df::HD, df::H, fq8);
      w.k = mat(S, p + "self_attn.k_proj.weight", df::NKV * df::HD, df::H, fq8);
      w.v = mat(S, p + "self_attn.v_proj.weight", df::NKV * df::HD, df::H, fq8);
      w.o = mat(S, p + "self_attn.o_proj.weight", df::H, df::NH * df::HD, fq8);
      w.gate = mat(S, p + "mlp.gate_proj.weight", df::FF, df::H, fq4);
      w.up = mat(S, p + "mlp.up_proj.weight", df::FF, df::H, fq4);
      w.down = mat(S, p + "mlp.down_proj.weight", df::H, df::FF, fq4);
      w.kpa = mat(S, p + "attention_conv.kernel_projection.weight", 2 * df::KS * df::G, df::H, fq8);
      w.kpm = mat(S, p + "mlp_conv.kernel_projection.weight", 2 * df::KS * df::G, df::H, fq8);
      w.in_norm = vecf(S, p + "input_layernorm.weight", {df::H});
      w.post_norm = vecf(S, p + "post_attention_layernorm.weight", {df::H});
      w.q_norm = vecf(S, p + "self_attn.q_norm.weight", {df::HD});
      w.k_norm = vecf(S, p + "self_attn.k_norm.weight", {df::HD});
      w.base_a = vecf(S, p + "attention_conv.base_kernel", {2, df::KS, df::H});
      w.base_m = vecf(S, p + "mlp_conv.base_kernel", {2, df::KS, df::H});
      kn.w[l] = w.k_norm;
    }
    // 作業域
    tap = dal<float>((size_t)TMAX * df::IN);
    tap_ring = dal<float>((size_t)df::WIN * df::IN);
    Kr = dal<float>((size_t)df::L * df::WIN * df::NKV * df::HD); Vr = dal<float>((size_t)df::L * df::WIN * df::NKV * df::HD);
    d_lo = dal<int>(1);
    cfc = dal<float>((size_t)TMAX * df::H); cn = dal<float>((size_t)TMAX * df::H); kvt = dal<float>((size_t)TMAX * df::L * 512);
    h = dal<float>(df::BS * df::H); xn = dal<float>(df::BS * df::H); xc = dal<float>(df::BS * df::H); coef = dal<float>(df::BS * 512);
    qb = dal<float>(df::BS * df::H); kb = dal<float>(df::BS * df::NKV * df::HD); vb = dal<float>(df::BS * df::NKV * df::HD);
    att = dal<float>(df::BS * df::H); ob = dal<float>(df::BS * df::H); gb = dal<float>((size_t)df::BS * df::FF); ub = dal<float>((size_t)df::BS * df::FF);
    mb = dal<float>(df::BS * df::H); out = dal<float>(df::BS * df::H); hp = dal<float>(df::BS * df::RK);
    bt = dal<int>(df::BS); c16 = dal<int>(df::BS * df::TOPK); u16 = dal<float>(df::BS * df::TOPK);
    // 起動の記述子
    s_fc = seglist({sg(fc, cfc, df::H)});
    s_hp = seglist({sg(hpw, hp, df::RK)});
    std::vector<Seg> kvs;
    for (int l = 0; l < df::L; l++) { kvs.push_back(sg(Lw[l].k, kvt + l * 512, df::L * 512)); kvs.push_back(sg(Lw[l].v, kvt + l * 512 + 256, df::L * 512)); }
    s_kvc = seglist(kvs);
    for (int l = 0; l < df::L; l++) {
      DfLayerW& w = Lw[l];
      w.s_qkv = seglist({sg(w.q, qb, df::H), sg(w.k, kb, df::NKV * df::HD), sg(w.v, vb, df::NKV * df::HD)});
      w.s_o = seglist({sg(w.o, ob, df::H)});
      w.s_gu = seglist({sg(w.gate, gb, df::FF), sg(w.up, ub, df::FF)});
      w.s_down = seglist({sg(w.down, mb, df::H)});
      w.s_kpa = seglist({sg(w.kpa, coef, 512)});
      w.s_kpm = seglist({sg(w.kpm, coef, 512)});
    }
    for (int& x : tap_slot) x = -1;
    if ((int)taps.size() != df::NTAP) { fprintf(stderr, "senkou: --dflash2 needs 5 tap layers\n"); exit(1); }
    for (int i = 0; i < df::NTAP; i++) {
      if (taps[i] < 0 || taps[i] >= n_main_layers || taps[i] >= 64) { fprintf(stderr, "senkou: --dflash2 tap layer %d out of range\n", taps[i]); exit(1); }
      tap_slot[taps[i]] = i;
    }
    SENKOU_CK(cudaDeviceSynchronize());
    on = true;
    fprintf(stderr, "senkou: dflash2 %s: %s weights %.1f MB (fc/mlp %s, attn/conv %s), K %d, tau %g, %s, loaded in %.1f s\n", dir.c_str(), bf16 ? "BF16" : "quantized",
            wbytes / 1e6, fmt_name(fq4), fmt_name(fq8), K, tau, hybrid ? "hybrid A (MTP d1)" : "DFlash2 only",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }

  // ---- tap: 本体の層 il の入口の mixed [T][H] を tap[t][slot] へ（decode の検証の行）
  void cap_rows(int il, const float* mixed, int T, cudaStream_t st) {
    const int s = il >= 0 && il < 64 ? tap_slot[il] : -1;
    if (s < 0) return;
    SENKOU_CK(cudaMemcpy2DAsync(tap + (size_t)s * df::H, (size_t)df::IN * 4, mixed, (size_t)df::H * 4, (size_t)df::H * 4, T, cudaMemcpyDeviceToDevice, st));
  }
  // prefill: 位置 p0..p0+n−1 の mixed [n][ldm]（fp32）のうち cap_from 以上を環へ
  void cap_ring(int il, const float* mixed, int ldm, int p0, int n, cudaStream_t st) {
    const int s = il >= 0 && il < 64 ? tap_slot[il] : -1;
    if (s < 0) return;
    int a = std::max(p0, cap_from);
    const int b = p0 + n;
    while (a < b) {
      const int slot = a & (df::WIN - 1), m = std::min(b - a, df::WIN - slot);
      SENKOU_CK(cudaMemcpy2DAsync(tap_ring + (size_t)slot * df::IN + (size_t)s * df::H, (size_t)df::IN * 4, mixed + (size_t)(a - p0) * ldm, (size_t)ldm * 4,
                               (size_t)df::H * 4, m, cudaMemcpyDeviceToDevice, st));
      a += m;
    }
  }
  // prefill の T ≤ 8 の通し（tap の行 0..T−1 = 位置 p0..）を環へ
  void tap_to_ring(int p0, int T, cudaStream_t st) {
    for (int t = 0; t < T; t++) {
      const int p = p0 + t;
      if (p < cap_from) continue;
      SENKOU_CK(cudaMemcpyAsync(tap_ring + (size_t)(p & (df::WIN - 1)) * df::IN, tap + (size_t)t * df::IN, (size_t)df::IN * 4, cudaMemcpyDeviceToDevice, st));
    }
  }
  // ctx の行 x [n][IN] → fc → hidden_norm → k / v（5 層）→ 環（ctl があれば採用した行だけ）
  void ctx_rows(const float* x, int n, const Ctl* ctl, const Round* R, int p0, cudaStream_t st) {
    launch_gemv(n, s_fc, x, df::IN, df::IN, nullptr, st);
    k_df_rms<<<n, 256, 0, st>>>(cfc, df::H, hidden_norm, cn, df::H);
    launch_gemv(n, s_kvc, cn, df::H, df::H, nullptr, st);
    k_df_commit<<<dim3(df::L * df::NKV, n), 128, 0, st>>>(kvt, kn, Kr, Vr, ctl, R, p0);
  }
  void set_lo(int lo, cudaStream_t st) {
    static int h_lo[1];
    h_lo[0] = lo;
    SENKOU_CK(cudaMemcpyAsync(d_lo, h_lo, 4, cudaMemcpyHostToDevice, st));
    SENKOU_CK(cudaStreamSynchronize(st));
  }
  // prefill の後: 位置 [max(lo, N − WIN), N) の ctx を環の tap から（lo より前は tap がない: serve の prefix cache の再開）
  void build_ctx(int N, cudaStream_t st, int lo = 0) {
    set_lo(lo, st);
    for (int p = std::max(lo, N - df::WIN); p < N;) {
      const int slot = p & (df::WIN - 1), n = std::min({TMAX, N - p, df::WIN - slot});
      ctx_rows(tap_ring + (size_t)slot * df::IN, n, nullptr, nullptr, p, st);
      p += n;
    }
  }
  // ブロックの通し（行 n = K + 1、位置 R->p0..）→ out [n][H]
  void forward(const int* tok, const Round* R, const QW& emb, cudaStream_t st, std::vector<float>* trace = nullptr) {
    const int n = K + 1;
    k_df_settok<<<1, 32, 0, st>>>(tok, bt, n);
    k_embed<<<n, 256, 0, st>>>(emb, bt, h, nullptr);
    static const bool fuse = !getenv("SENKOU_DF_FUSE") || atoi(getenv("SENKOU_DF_FUSE")) != 0;  // 0068 Phase 3A（0 で前の起動の並び）
    if (fuse) k_df_rms<<<n, 256, 0, st>>>(h, df::H, Lw[0].in_norm, xn, df::H);
    for (int l = 0; l < df::L; l++) {
      DfLayerW& w = Lw[l];
      const float* Kl = Kr + (size_t)l * df::WIN * df::NKV * df::HD;
      const float* Vl = Vr + (size_t)l * df::WIN * df::NKV * df::HD;
      if (!fuse) k_df_rms<<<n, 256, 0, st>>>(h, df::H, w.in_norm, xn, df::H);
      launch_gemv(n, w.s_kpa, xn, df::H, df::H, nullptr, st);
      if (fuse) k_df_conv0<<<dim3(n, df::H / 256), 256, 0, st>>>(xn, coef, w.base_a, xc);
      else k_df_conv<<<n, 256, 0, st>>>(xn, coef, 0, w.base_a, xc, 0);
      launch_gemv(n, w.s_qkv, xc, df::H, df::H, nullptr, st);
      k_df_qk<<<dim3(df::NH + df::NKV, n), 128, 0, st>>>(qb, kb, w.q_norm, w.k_norm, R);
      k_df_attn<<<dim3(df::NH, n), 256, 0, st>>>(qb, kb, vb, Kl, Vl, R, d_lo, att);
      launch_gemv(n, w.s_o, att, df::H, df::H, nullptr, st);
      if (fuse) k_df_conv_rms<<<n, 256, 0, st>>>(ob, coef, w.base_a + 2 * df::H, h, w.post_norm, xn);
      else {
        k_df_conv<<<n, 256, 0, st>>>(ob, coef, 1, w.base_a + 2 * df::H, h, 1);
        k_df_rms<<<n, 256, 0, st>>>(h, df::H, w.post_norm, xn, df::H);
      }
      launch_gemv(n, w.s_kpm, xn, df::H, df::H, nullptr, st);
      if (fuse) k_df_conv0<<<dim3(n, df::H / 256), 256, 0, st>>>(xn, coef, w.base_m, xc);
      else k_df_conv<<<n, 256, 0, st>>>(xn, coef, 0, w.base_m, xc, 0);
      launch_gemv(n, w.s_gu, xc, df::H, df::H, nullptr, st);
      k_df_silu_mul<<<(n * df::FF + 255) / 256, 256, 0, st>>>(gb, ub, n * df::FF);
      launch_gemv(n, w.s_down, gb, df::FF, df::FF, nullptr, st);
      // 次の層の input_layernorm（最後の層は norm → out）まで 1 起動で
      if (fuse) k_df_conv_rms<<<n, 256, 0, st>>>(mb, coef, w.base_m + 2 * df::H, h, l + 1 < df::L ? Lw[l + 1].in_norm : norm, l + 1 < df::L ? xn : out);
      else k_df_conv<<<n, 256, 0, st>>>(mb, coef, 1, w.base_m + 2 * df::H, h, 1);
      if (trace) {  // 照合用: 層 l の後の h [n][H]
        const size_t o = trace->size(); trace->resize(o + (size_t)n * df::H);
        SENKOU_CK(cudaMemcpyAsync(trace->data() + o, h, (size_t)n * df::H * 4, cudaMemcpyDeviceToHost, st));
        SENKOU_CK(cudaStreamSynchronize(st));
      }
    }
    if (!fuse) k_df_rms<<<n, 256, 0, st>>>(h, df::H, norm, out, df::H);
  }
  // 行 1..K の候補（本体の出力層: 1 bit の点数 → 上位 128 行 → 厳密）→ top-16、hp、格子の greedy → tok[1..K]、ctl->conf / cum
  void select(const Weights& W, float* score, uint32_t* tkk, int* tki, int* cand, float* cvals, int* tok, Ctl* ctl, bool forced, cudaStream_t st) {
    const int E = K;
    const float* x = out + df::H;
    const int k = std::min(df::HEAD_K, W.head1.rows);
    launch_head1_score(E, W.head1, x, df::H, nullptr, score, st);
    launch_topk(score, W.head1.rows, k, k, nullptr, E, tkk, tki, cand, st);
    k_head_exact_rows<<<dim3((k + 7) / 8, E), 256, 0, st>>>(W.output, cand, k, x, df::H, nullptr, cvals);
    k_df_top16<<<E, 32, 0, st>>>(cvals, cand, k, c16, u16);
    launch_gemv(E, s_hp, x, df::H, df::H, nullptr, st);
    k_df_select<<<1, 512, 0, st>>>(c16, u16, hp, cbA, cbB, E, forced ? 1 : 0, tok, ctl);
  }
  // 0068 Phase 3A: MTP の d1 の出力層（1 行）と行 1..K の出力層を、1 bit 表（64 MB）の 1 回の読みで（前は MTP で 1 回、DFlash2 で 1 回）。
  // x0 の行（xrow があれば *xrow 行目）を out の行 0 へ写し、行 0..K の点数 → 上位 k → 厳密な値。行 0 は k_cand_finish で MTP の (zi, zv, lse)
  // （mtp_pass の head と同じ）。点数・上位 k・厳密な値は行ごとに独立（整数の和、行ごとの量子化）なので、別々に回したときとビット単位で同じ。
  // この後に呼ぶ側が MTP の k_select、続けて select_tail
  void head_joint(const Weights& W, const float* x0, const int* xrow, float* score, uint32_t* tkk, int* tki, int* cand, float* cvals,
                  int* zi, float* zv, float* lse, int8_t* xq, float* sct, int* sqt, cudaStream_t st) {
    const int n = K + 1, k = std::min(df::HEAD_K, W.head1.rows);
    k_df_row0<<<1, 256, 0, st>>>(x0, xrow, out);
    if (xq && h1mma_ok(W.head1, n, nullptr)) launch_head1_mma(W.head1, out, df::H, n, xq, sct, sqt, score, st);  // ビット単位で同じ点数
    else launch_head1_score(n, W.head1, out, df::H, nullptr, score, st);
    launch_topk(score, W.head1.rows, k, k, nullptr, n, tkk, tki, cand, st);
    k_head_exact_rows<<<dim3((k + 7) / 8, n), 256, 0, st>>>(W.output, cand, k, out, df::H, nullptr, cvals);
    k_cand_finish<<<1, 32, 0, st>>>(cvals, cand, k, k, zi, zv, lse, nullptr, nullptr);
  }
  void select_tail(const Weights& W, const int* cand, const float* cvals, int* tok, Ctl* ctl, bool forced, cudaStream_t st) {
    const int k = std::min(df::HEAD_K, W.head1.rows);
    k_df_top16<<<K, 32, 0, st>>>(cvals + k, cand + k, k, c16, u16);
    launch_gemv(K, s_hp, out + df::H, df::H, df::H, nullptr, st);
    k_df_select<<<1, 512, 0, st>>>(c16, u16, hp, cbA, cbB, K, forced ? 1 : 0, tok, ctl);
  }
  // 次のラウンドのドラフト数: 累積 conf が tau 以上の段の数（先頭から）
  int pick(const Ctl& c) const {
    int nd = 0;
    while (nd < K && c.cum[nd] >= tau) nd++;
    return nd;
  }
};

// ---------------------------------------------------------------- 0068 ゲート（--dflash-gate、既定 1。ハイブリッドのときだけ）
// 要求ごとに、DF 段（DFlash2 の forward と選択を回す）と skip 段（MTP の d1 だけ。ドラフトの ctx への追記は続ける）のどちらが速いかを選ぶ。
// ハイブリッド A の段 0 は MTP の d1 なので、DF 段のラウンドを見れば「skip 段だったら出たトークン数」= 1 + [d1 を採用] がわかる
// （d1 を検証しなかったラウンド（nd = 0）は 1 + Q0）。同じラウンドどうしで比べるので、題の場所によるばらつきが消える。
// skip 段の 1 ラウンドの時間（T = 2 でほぼ一定）だけは skip 段で測る。
//   DF 段 GW ラウンド → skip 段 SW ラウンド（時間を測る）→ 選ぶ。DF 段にいるあいだは GW ラウンドごとに選び直す（統計は半分に減衰）。
//   skip 段にいるあいだは比べる材料が増えないので、GP ラウンドごとに DF 段を GW ラウンド試す。
// 段を替えた直後の 1 ラウンドは前の段のドラフトを検証するので数えない。採用は厳密な検証のままなので、ゲートは出力の列を変えない（速さだけ）
struct DfGate {
  static constexpr int GW = 8, SW = 5, GP = 48;
  static constexpr double Q0 = 0.35;
  bool on = false, ign = false;
  int mode = 0, left = 0, stage = 0;  // mode 0 = DF、1 = skip。stage 0: 最初の DF 段、1: skip 段の時間を測る、2: 選んだ後
  double df_tok = 0, df_ms = 0, cf_tok = 0, sk_ms = 0; int sk_n = 0;
  long rounds = 0, skip_rounds = 0;
  void reset(bool en) { *this = DfGate{}; on = en; left = GW; }
  bool skip() const { return on && mode == 1; }
  double rate_df() const { return df_ms > 0 ? df_tok / df_ms : 0.0; }
  double n_df_ = 0;  // DF 段のラウンド数（減衰つき）
  // skip 段の速さ: DF 段のラウンドで skip 段なら出たトークン ÷（同じラウンド数 × skip 段の 1 ラウンドの時間）
  double rate_skip() const { return n_df_ > 0 && sk_n > 0 ? cf_tok / (n_df_ * (sk_ms / sk_n)) : 0.0; }
  void to(int m) { if (m != mode) ign = true; mode = m; }
  void decide() { to(rate_df() >= rate_skip() ? 0 : 1); }
  // ntok: このラウンドで出たトークン、ms: このラウンドの時間、nd: 検証したドラフトの数、a: 採用したドラフトの数
  void observe(int ntok, double ms, int nd, int a) {
    if (!on) return;
    rounds++; if (mode == 1) skip_rounds++;
    if (ign) ign = false;
    else if (mode == 0) { df_tok += ntok; df_ms += ms; cf_tok += 1.0 + (nd >= 1 ? (a >= 1 ? 1.0 : 0.0) : Q0); n_df_ += 1; }
    else { sk_ms += ms; sk_n++; }
    if (--left > 0) return;
    if (stage == 0) { to(1); stage = 1; left = SW; return; }
    if (stage == 1) { stage = 2; decide(); left = mode == 0 ? GW : GP; return; }
    if (mode == 0) {  // DF 段: 減衰して選び直す
      df_tok *= 0.5; df_ms *= 0.5; cf_tok *= 0.5; n_df_ *= 0.5;
      decide(); left = mode == 0 ? GW : GP;
    } else { to(0); left = GW; }  // skip 段: DF 段を試す（その後は上の DF 段の分岐で選ぶ）
  }
};

// ---------------------------------------------------------------- 照合用（--dflash2-check DIR）: numpy の .npy（little endian の f4 / i4 / i8、C 順）
struct Npy {
  std::vector<int64_t> shape; std::string dt; std::vector<uint8_t> raw;
  int64_t n() const { int64_t k = 1; for (auto d : shape) k *= d; return k; }
  float f(int64_t i) const { float v; memcpy(&v, raw.data() + 4 * i, 4); return v; }
  int64_t i(int64_t k) const {
    if (dt == "<i8") { int64_t v; memcpy(&v, raw.data() + 8 * k, 8); return v; }
    int32_t v; memcpy(&v, raw.data() + 4 * k, 4); return v;
  }
};
inline Npy npy_load(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { perror(path.c_str()); exit(1); }
  char mg[10];
  if (fread(mg, 1, 10, f) != 10 || memcmp(mg, "\x93NUMPY", 6) != 0) { fprintf(stderr, "npy %s: bad magic\n", path.c_str()); exit(1); }
  uint32_t hl = (uint8_t)mg[8] | ((uint8_t)mg[9] << 8);
  if (mg[6] >= 2) { uint8_t b[2]; if (fread(b, 1, 2, f) != 2) exit(1); hl = hl | ((uint32_t)b[0] << 16) | ((uint32_t)b[1] << 24); }
  std::string hd(hl, '\0');
  if (fread(hd.data(), 1, hl, f) != hl) { fprintf(stderr, "npy %s: short header\n", path.c_str()); exit(1); }
  Npy N;
  const size_t d0 = hd.find("'descr': '") + 10; N.dt = hd.substr(d0, hd.find('\'', d0) - d0);
  if (hd.find("'fortran_order': False") == std::string::npos) { fprintf(stderr, "npy %s: fortran order\n", path.c_str()); exit(1); }
  const size_t s0 = hd.find('(', hd.find("'shape'")) + 1, s1 = hd.find(')', s0);
  std::string sh = hd.substr(s0, s1 - s0);
  for (size_t p = 0; p < sh.size();) {
    while (p < sh.size() && (sh[p] == ' ' || sh[p] == ',')) p++;
    if (p >= sh.size()) break;
    N.shape.push_back(strtoll(sh.c_str() + p, nullptr, 10));
    while (p < sh.size() && sh[p] != ',') p++;
  }
  const int es = N.dt == "<i8" ? 8 : 4;
  if (N.dt != "<f4" && N.dt != "<i4" && N.dt != "<i8") { fprintf(stderr, "npy %s: dtype %s\n", path.c_str(), N.dt.c_str()); exit(1); }
  N.raw.resize((size_t)N.n() * es);
  if (fread(N.raw.data(), 1, N.raw.size(), f) != N.raw.size()) { fprintf(stderr, "npy %s: short data\n", path.c_str()); exit(1); }
  fclose(f);
  return N;
}
}  // namespace senkou
