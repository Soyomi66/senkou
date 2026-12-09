// テスト専用: 最適化前（2026-12-02）の kernels.cuh の写し（namespace senkou_legacy）
// senkou: qwen4exp（Qwen3.8 Flash Next）の層のカーネル。
// 式と演算順は llama.cpp の src/models/qwen4exp.cpp（と delta-net-base.cpp、llama-graph.cpp の
// build_moe_ffn、ggml-cpu の rope / rms_norm / ssm_conv / unary）に合わせる。各カーネルの頭に対応する箇所を書く。
#pragma once
#include "legacy_quants.cuh"

namespace senkou_legacy {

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
// k_hc_pre: xn = rms_norm(x)·w_norm（ストリームごと）、lo = silu(W_down·xn / hc)、inject = W_inject·xn を 1 回の起動で。
// segs[0] = down（OP_SILU_SCALE、alpha = 1/hc）、segs[1] = inject（OP_STORE、無いこともある）。rs_out[t][c] に正規化の倍率を残す
template <int T>
__global__ void __launch_bounds__(256) k_hc_pre(const Seg* __restrict__ segs, int nseg, int rows_total, const float* __restrict__ res,
                                                const float* __restrict__ wn, float* __restrict__ rs_out) {
  __shared__ float rs[TMAX * HC];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  for (int p = wid; p < T * HC; p += blockDim.x >> 5) {
    const float* xr = res + (size_t)p * E;
    float ss = 0.f;
    for (int i = lane * 4; i < E; i += 128) { const float4 v = *(const float4*)(xr + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    ss = warp_sum(ss);
    if (lane == 0) rs[p] = 1.0f / sqrtf(ss / (float)E + EPS);
  }
  __syncthreads();
  if (blockIdx.x == 0) for (int p = threadIdx.x; p < T * HC; p += blockDim.x) rs_out[p] = rs[p];
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  const XHc xl{res, rs, wn, E, HCD};
  for (int gr = warp; gr < rows_total; gr += nwarps) {
    const int si = (nseg > 1 && gr >= segs[1].row_begin) ? 1 : 0;
    const Seg& s = segs[si];
    const int r = gr - s.row_begin;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    SENKOU_FMT_DISPATCH(s.w.fmt, F, row_dot_lane<F, T>(s.w, (size_t)r, xl, acc, lane));
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = warp_sum(acc[t]);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < T; t++) seg_store<T>(s, r, t, acc[t], 0);
    }
  }
}
// k_hc_mix: gate = W_up·lo、mixed = mean_c(xn_c · sigmoid(gate_c))。warp で出力 1 要素 n、lane 8 本で 1 本のストリーム
template <int T>
__global__ void __launch_bounds__(256) k_hc_mix(QW up, const float* __restrict__ lo, const float* __restrict__ res,
                                                const float* __restrict__ rs, const float* __restrict__ wn, float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (n >= E) return;
  const int c = lane >> 3, sub = lane & 7;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
  const XPlain xl{lo, LR};
  SENKOU_FMT_DISPATCH(up.fmt, F, row_dot_lane<F, T>(up, (size_t)(c * E + n), xl, acc, sub, 8));
#pragma unroll
  for (int t = 0; t < T; t++) {
    float v = acc[t];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    // lane c·8 にストリーム c の gate
    const float xn = (res[((size_t)t * HC + c) * E + n] * rs[t * HC + c]) * wn[c * E + n];
    const float g = xn * sigmoidf_(v);
    const float g1 = __shfl_sync(0xffffffffu, g, 8), g2 = __shfl_sync(0xffffffffu, g, 16), g3 = __shfl_sync(0xffffffffu, g, 24);
    if (lane == 0) out[(size_t)t * E + n] = (((g + g1) + g2) + g3) * (1.0f / HC);
  }
}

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
  float* K;   // [ctx][NKV][HD]
  float* V;   // [ctx][NKV][HD]
  float* IK;  // [ctx][IDX_D]（indexer の生の k）
  float* IP;  // [ctx/4][IDX_D]（塊の k: RMSNorm + RoPE 済み）
  int ctx;
};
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
      C.K[((size_t)pos * NKV + j) * HD + d] = y;
      C.V[((size_t)pos * NKV + j) * HD + d] = kv[(size_t)t * 2 * NKV * HD + NKV * HD + j * HD + d];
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
__global__ void __launch_bounds__(256) k_attn(const float* __restrict__ qbuf, const float* __restrict__ qf, AttnCache C,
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
// 1 ブロック 512 スレッド。logits[t][512]
__global__ void __launch_bounds__(NEXP) k_moe_sched(const float* __restrict__ logits, MoeSched* __restrict__ S, int T) {
  __shared__ float pr[NEXP];
  __shared__ float red[16];
  __shared__ int sidx[16];
  __shared__ int selE[TMAX * TOPK];
  __shared__ float selW[TMAX * TOPK];
  __shared__ int used[NEXP];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  used[tid] = 0;
  for (int t = 0; t < T; t++) {
    const float x = logits[(size_t)t * NEXP + tid];
    // softmax（ggml_soft_max: max を引いて exp、和で割る）
    float mx = warp_max(x);
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 16; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float ex = expf(x - mx);
    const float sum = block_sum(ex, red);
    pr[tid] = ex * (1.0f / sum);
    __syncthreads();
    // top-10（同点は番号の小さい方）
    float v = pr[tid];
    for (int k = 0; k < TOPK; k++) {
      float bv = v; int bi = tid;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) { red[wid] = bv; sidx[wid] = bi; }
      __syncthreads();
      if (tid == 0) {
        float b = red[0]; int bi2 = sidx[0];
        for (int i = 1; i < 16; i++) if (red[i] > b || (red[i] == b && sidx[i] < bi2)) { b = red[i]; bi2 = sidx[i]; }
        selE[t * TOPK + k] = bi2; selW[t * TOPK + k] = b;
      }
      __syncthreads();
      if (tid == selE[t * TOPK + k]) { v = -INFINITY; used[tid] |= 1 << t; }
      __syncthreads();
    }
    if (tid == 0) {
      // weights / clamp(Σ weights, 6.103515625e-5)
      float ws = 0.f;
      for (int k = 0; k < TOPK; k++) ws += selW[t * TOPK + k];
      ws = fmaxf(ws, 6.103515625e-5f);
      for (int k = 0; k < TOPK; k++) selW[t * TOPK + k] = selW[t * TOPK + k] / ws;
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
  if (tid < T * TOPK) { S->sel_u[tid] = uidx[selE[tid]]; S->sel_w[tid] = selW[tid]; }
}

// gate/up + SiLU: 仕事 = (和集合 u, 行 r)。u == n_u は共有エキスパート。h[u][t][r] = silu(gate)·up（ggml_swiglu_split と同じ）
struct MoeW {
  QW gate, up, down;          // ルーティングされるエキスパート（rows = 512 × FF または 512 × E）
  QW sgate, sup, sdown;       // 共有エキスパート
};
template <int T>
__global__ void __launch_bounds__(256) k_moe_gateup(MoeW w, const MoeSched* __restrict__ S, const float* __restrict__ x, float* __restrict__ hbuf) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  const int n_u = S->n_u;
  const int total = (n_u + 1) * FF;
  const XPlain xl{x, E};
  for (int wi = warp; wi < total; wi += nwarps) {
    const int u = wi / FF, r = wi % FF;
    const bool sh = u == n_u;
    const QW& wg = sh ? w.sgate : w.gate;
    const QW& wu = sh ? w.sup : w.up;
    const size_t row = sh ? (size_t)r : (size_t)S->ue[u] * FF + r;
    float ag[T], au[T];
#pragma unroll
    for (int t = 0; t < T; t++) { ag[t] = 0.f; au[t] = 0.f; }
    if (wg.fmt == wu.fmt) {
      SENKOU_FMT_DISPATCH(wg.fmt, F, row_dot2_lane<F, T>(wg, wu, row, xl, ag, au, lane));
    } else {
      row_dot_any<T>(wg, row, xl, ag, lane);
      row_dot_any<T>(wu, row, xl, au, lane);
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float g = warp_sum(ag[t]), v = warp_sum(au[t]);
      if (lane == 0) hbuf[((size_t)u * T + t) * FF + r] = siluf_(g) * v;
    }
  }
}
// down + 重み付きの和 + 共有エキスパート·sigmoid(shgate) + hc_combine。warp で出力 1 要素 n
template <int T>
__global__ void __launch_bounds__(256, (T == 1 ? 1 : 0)) k_moe_down(MoeW w, const MoeSched* __restrict__ S, const float* __restrict__ hbuf,
                                                  const float* __restrict__ shgate, const float* __restrict__ inject, float* __restrict__ res) {
  constexpr int MAXU = (T * TOPK < NEXP ? T * TOPK : NEXP) + 1;
  __shared__ float dots[8][MAXU * T];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (n >= E) return;
  const int n_u = S->n_u;
  for (int u = 0; u <= n_u; u++) {
    const bool sh = u == n_u;
    const QW& wd = sh ? w.sdown : w.down;
    const size_t row = sh ? (size_t)n : (size_t)S->ue[u] * E + n;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    const XPlain xl{hbuf + (size_t)u * T * FF, FF};
    row_dot_any<T>(wd, row, xl, acc, lane);
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float v = warp_sum(acc[t]);
      if (lane == 0) dots[wid][u * T + t] = v;
    }
  }
  __syncwarp();
  if (lane < T) {
    const int t = lane;
    float moe = 0.f;
    for (int k = 0; k < TOPK; k++) {
      const float ev = dots[wid][S->sel_u[t * TOPK + k] * T + t] * S->sel_w[t * TOPK + k];
      moe = k == 0 ? ev : moe + ev;
    }
    const float shv = dots[wid][n_u * T + t] * sigmoidf_(shgate[t]);
    const float out = moe + shv;
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const float wc = sigmoidf_(inject[t * HC + c] * 0.25f) * 2.0f;
      float* y = res + ((size_t)t * HC + c) * E + n;
      *y = *y + out * wc;
    }
  }
}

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
// 候補の上位 NC 個（--ban-ngram 用）。1 ブロックで 1 行、NC 回の最大探し
constexpr int NCAND = 8;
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
// 2 段の出力層の結果（候補の中の最大）を、元の行番号に戻す
__global__ void k_cand_argmax(const float* __restrict__ vals, const int* __restrict__ cand, int ktop, int* __restrict__ out_idx, float* __restrict__ out_val) {
  const int t = blockIdx.x;
  if (threadIdx.x) return;
  float B = -INFINITY; int BI = 0x7fffffff;
  for (int j = 0; j < ktop; j++) {
    const float v = vals[(size_t)t * ktop + j]; const int r = cand[(size_t)t * ktop + j];
    if (v > B || (v == B && r < BI)) { B = v; BI = r; }
  }
  out_idx[t] = BI; if (out_val) out_val[t] = B;
}

}  // namespace senkou_legacy
