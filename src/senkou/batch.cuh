// 0062: まとめた decode（別々の要求の 1 トークンずつを T = S 行にまとめる）のための、行ごとに状態の場所が違うカーネル。
// 重みを読むカーネル（gemv / hc / moe / head）は既存の T 行のものをそのまま使い、状態を読むものだけをここに置く。
// 行 t のスロット b_slot[t]、位置 b_pos[t]。スロット s の状態 = 基底 + s·stride（senkou.cu の Engine が連続に確保する）。
// 各行の計算は S=1 のカーネル（kernels.cuh の k_ple / k_gdn / k_attn_prep / k_idx_select / k_attn）の T = 1 と同じ式・同じ順にしてあり、
// 値はビット単位で同じ（senkou_test の b62 で確かめる）。式を変えるときは両方を変える。
#pragma once
#include "kernels.cuh"
#include "accept.cuh"

namespace senkou {

struct BRows {
  const int* slot;  // [T]
  const int* pos;   // [T]
};
// スロットごとの full attention のキャッシュ（基底 = スロット 0、stride は要素数）
struct AttnCacheB {
  float* K; float* V; float* IK; float* IP;
  size_t sK, sIK, sIP;  // K と V は同じ stride（要素の数。kv16 なら half の要素）
  int ctx;
  int kv16;  // 0067 wave4
  __host__ __device__ __forceinline__ AttnCache at(int s) const {
    AttnCache c; c.K = kv_at(K, (size_t)s * sK, kv16); c.V = kv_at(V, (size_t)s * sK, kv16); c.IK = IK + (size_t)s * sIK; c.IP = IP + (size_t)s * sIP; c.ctx = ctx;
    c.kv16 = kv16; return c;
  }
};

// ---------------------------------------------------------------- PLE（k_ple の 1 トークンぶん）。ブロック = (ストリーム c, 行 t)
__global__ void __launch_bounds__(1024) k_ple_b(PleArgs a, size_t ring_stride, BRows B) {
  __shared__ float red[32];
  constexpr int PER = (E + 1023) / 1024;
  const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const int pos = B.pos[t];
  float* ring = a.ring + (size_t)B.slot[t] * ring_stride;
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
    if (n < E) ring[(size_t)(pos & (PLE_RING - 1)) * HCD + c * E + n] = (gv[i] * rg) * a.nc[c * E + n];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 1024;
    if (n >= E) continue;
    const int ch = c * E + n;
    float co = 0.f;
#pragma unroll
    for (int k = 0; k < PLE_K; k++) {
      const int pp = pos - (PLE_K - 1 - k) * PLE_DIL;
      const float xv = pp >= 0 ? ring[(size_t)(pp & (PLE_RING - 1)) * HCD + ch] : 0.f;
      const float term = xv * a.conv_w[(size_t)ch * 4 + k];
      co = k == 0 ? term : co + term;
    }
    co = siluf_(co);
    float* y = a.res + ((size_t)t * HC + c) * E + n;
    *y = qv[i] + (gv[i] + co);
  }
}

// ---------------------------------------------------------------- GDN（k_gdn の「前の通しの確定」+ 1 トークン）。ブロック = (v ヘッド h, 行 t)
// W_qkv の出力は qkv [T][QKV]（S=1 は gemv が ring へ直接書く）。今の位置の conv の入力は qkv から、前の 3 位置は ring から読み、
// 今の位置の値を ring へ写す（Codex 0062 #11: q / k の列は同じ k ヘッドを使う v ヘッドのブロックが共有するので、最初の v ヘッド h < NKH の
// ブロックだけが書く（前は全部が同じ値を同じ場所へ書くデータ競合だった）。v の列はヘッドごと。読むのは前の位置だけなので書き込みと重ならない）。
// S=1 と違い、状態は通しの終わりに書き戻す（まとめた decode では全部採用）。スロットの R.n_pend 件の記録（S=1 の最後のラウンドや prefill の残り）を先に当てる
struct GdnArgsB {
  float* S; size_t sS;        // [slot][NVH][DS][DS]
  float* ring; size_t sRing;  // [slot][16][QKV]
  float* log; size_t sLog;    // [slot][TMAX][NVH][LOGW]
  const Round* R;             // [slot]（n_pend）
  const float* qkv;           // [T][QKV]
  const float* z; const float* ab;
  const float* conv_w; const float* dt; const float* ssm_a; const float* norm_w;
  float* out;                 // [T][VD]
};
__global__ void __launch_bounds__(512) k_gdn_b(GdnArgsB a, BRows B) {
  __shared__ float sq[DS], sk[DS], sv[DS], so[DS], red[16];
  __shared__ float sgb[2];
  const int h = blockIdx.x, t = blockIdx.y, kh = h % NKH;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int slot = B.slot[t], pos = B.pos[t];
  const int n_pend = a.R[slot].n_pend;
  float* Sh = a.S + (size_t)slot * a.sS + (size_t)h * DS * DS;
  float* ring = a.ring + (size_t)slot * a.sRing;
  const float* lg = a.log + (size_t)slot * a.sLog;
  float4 s[8];
#pragma unroll
  for (int jj = 0; jj < 8; jj++) s[jj] = *(const float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4);
  for (int i = 0; i < n_pend; i++) {
    const float* L = lg + ((size_t)i * NVH + h) * LOGW;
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
  const float qscale = 1.0f / sqrtf((float)DS);
  if (threadIdx.x < 3 * DS) {
    const int part = threadIdx.x / DS, d = threadIdx.x % DS;
    const int ch = part == 0 ? kh * DS + d : part == 1 ? NKH * DS + kh * DS + d : 2 * NKH * DS + h * DS + d;
    const float cur = a.qkv[(size_t)t * QKV + ch];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int pp = pos - 3 + k;
      const float xv = k == 3 ? cur : (pp >= 0 ? ring[(size_t)(pp & (GDN_RING - 1)) * QKV + ch] : 0.f);
      acc += xv * a.conv_w[(size_t)ch * 4 + k];
    }
    if (part == 2 || h < NKH) ring[(size_t)(pos & (GDN_RING - 1)) * QKV + ch] = cur;
    const float y = siluf_(acc);
    (part == 0 ? sq : part == 1 ? sk : sv)[d] = y;
  }
  if (threadIdx.x == 0) {
    const float al = a.ab[(size_t)t * 2 * NVH + h] + a.dt[h];
    const float sp = al > 20.0f ? al : logf(1.0f + expf(al));
    sgb[0] = sp * a.ssm_a[h];
    sgb[1] = sigmoidf_(a.ab[(size_t)t * 2 * NVH + NVH + h]);
  }
  __syncthreads();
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
#pragma unroll
  for (int jj = 0; jj < 8; jj++) *(float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4) = s[jj];
  __syncthreads();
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
}

// ---------------------------------------------------------------- full attention の前処理（k_attn_prep の行ごと版）
__global__ void __launch_bounds__(256) k_attn_prep_b(const float* __restrict__ qf, const float* __restrict__ kv, const float* __restrict__ ix,
                                                     AttnW w, AttnCacheB CB, float* __restrict__ qbuf, float* __restrict__ iqbuf,
                                                     BRows B, RopeP rp, int use_idx) {
  __shared__ float buf[HD], red[8];
  const int hh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const int pos = B.pos[t];
  const AttnCache C = CB.at(B.slot[t]);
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
  const float* kraw = ix + (size_t)t * (IDX_H + 1) * IDX_D + IDX_H * IDX_D;
  if (d < IDX_D) C.IK[(size_t)pos * IDX_D + d] = kraw[d];
  if ((pos + 1) % IDX_CR) return;
  const int b = (pos + 1) / IDX_CR - 1;
  float m[IDX_CR];
#pragma unroll
  for (int e = 0; e < IDX_CR; e++) {
    const int pe = b * IDX_CR + e;  // 今の位置は ix から（同じ値を IK にも書いたが、他のスレッドの書き込みを待たない）
    m[e] = d < IDX_D ? (pe == pos ? kraw[d] : C.IK[(size_t)pe * IDX_D + d]) : 0.f;
  }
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

// ---------------------------------------------------------------- QSA の選択（k_idx_select の行ごと版）。動的共有メモリ (ctx/4 + 1)·4 B
__global__ void __launch_bounds__(1024) k_idx_select_b(const float* __restrict__ iq, AttnCacheB CB, int* __restrict__ lst_out,
                                                       int* __restrict__ cnt_out, BRows B) {
  extern __shared__ float scs[];
  __shared__ float qs[IDX_H * IDX_D];
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int q = B.pos[t];
  const float* IP = CB.IP + (size_t)B.slot[t] * CB.sIP;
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

// ---------------------------------------------------------------- attention 本体（k_attn の行ごと版）
template <bool KV16>
__global__ void __launch_bounds__(256) k_attn_b_t(const float* __restrict__ qbuf, const float* __restrict__ qf, AttnCacheB CB,
                                                const int* __restrict__ lst, const int* __restrict__ cnt, float* __restrict__ out, BRows B) {
  __shared__ float sm[8], sl[8], so[8][HD];
  const int h = blockIdx.x, t = blockIdx.y;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int q = B.pos[t], j = h / GQA;
  const AttnCache C = CB.at(B.slot[t]);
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
    kv_ld8(C.V, ko, 1, vv);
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

// ---------------------------------------------------------------- 通しの前後の小さな処理
// 入力トークンを各スロットの履歴の位置へ（--ban-ngram の判定が読む）
__global__ void k_b_setup(int* __restrict__ hist, size_t hist_stride, const int* __restrict__ tok, BRows B, int T) {
  const int t = threadIdx.x;
  if (t < T) hist[(size_t)B.slot[t] * hist_stride + B.pos[t]] = tok[t];
}
// 行ごとの greedy（--ban-ngram なら候補 NCAND から禁止でない最初のもの。k_accept の厳密な採用の行と同じ判定）。ブロック = 行
__global__ void __launch_bounds__(256) k_b_pick(const int* __restrict__ zi, const int* __restrict__ cand, int ban_n, const int* __restrict__ hist,
                                                size_t hist_stride, const uint8_t* __restrict__ ctrl, BRows B, int* __restrict__ out) {
  __shared__ unsigned s_ban;
  __shared__ int s_tok[NCAND];
  const int t = blockIdx.x;
  if (ban_n > 1 && cand) {
    if (threadIdx.x < NCAND) s_tok[threadIdx.x] = cand[(size_t)t * NCAND + threadIdx.x];
    __syncthreads();
    const unsigned m = ban_mask_block(hist + (size_t)B.slot[t] * hist_stride, B.pos[t], ban_n, s_tok, NCAND, &s_ban);
    if (threadIdx.x == 0) { int fb = 0; out[t] = ban_pick(s_tok, m, ctrl, &fb); }
  } else if (threadIdx.x == 0) out[t] = zi[t];
}
// MTP の入力 h（スロットの hcarry = 前の位置の本体の出力）を集め、通しの後に今の行の本体の出力を配る
__global__ void k_b_gather(const float* __restrict__ base, BRows B, float* __restrict__ dst) {
  const int t = blockIdx.x;
  const float* src = base + (size_t)B.slot[t] * HCD;
  for (int i = threadIdx.x; i < HCD; i += blockDim.x) dst[(size_t)t * HCD + i] = src[i];
}
__global__ void k_b_scatter(const float* __restrict__ src, BRows B, float* __restrict__ base) {
  const int t = blockIdx.x;
  float* dst = base + (size_t)B.slot[t] * HCD;
  for (int i = threadIdx.x; i < HCD; i += blockDim.x) dst[i] = src[(size_t)t * HCD + i];
}
// スロットの Round を次の位置へ（GDN の記録は当て終えたので n_pend = 0）
__global__ void k_b_finish(Round* __restrict__ R, BRows B, int T) {
  const int t = threadIdx.x;
  if (t < T) { Round& r = R[B.slot[t]]; r.p0 = B.pos[t] + 1; r.n_pend = 0; }
}
// 候補の値を集める（出力層が厳密なとき、logits [T][V] の上位 nc 行の値）
__global__ void k_b_cand_vals(const float* __restrict__ logits, int V, const int* __restrict__ cand, int nc, float* __restrict__ vals) {
  const int t = blockIdx.x;
  for (int i = threadIdx.x; i < nc; i += blockDim.x) vals[(size_t)t * nc + i] = logits[(size_t)t * V + cand[(size_t)t * nc + i]];
}
// S=1 のラウンドの後、採用した行 a（sel_row）の本体の出力をスロットの hcarry へ（まとめた decode の MTP の入力 = 前の位置の h）
__global__ void k_save_hcarry(const float* __restrict__ res, const int* __restrict__ sel_row, float* __restrict__ hcarry) {
  const int row = *sel_row;
  for (int i = threadIdx.x; i < HCD; i += blockDim.x) hcarry[i] = res[(size_t)row * HCD + i];
}

// ================================================================ 0064: まとめた decode の投機（ストリーム = スロット 1 個の連続した nr 行）
// 行 r0 = 最後のトークン（位置 p）、r0 + 1 = MTP のドラフト（p + 1）。採用は厳密（行 r0 の pick がドラフトと同じなら 2 個）。
// GDN は k_gdn と同じく遅延確定: 今の行は状態の写しで進めて記録だけ書き、採用した a 件を次の通しの頭で当てる（R[slot].n_pend = a）
struct BStreams {
  const int* slot; const int* r0; const int* nr; const int* m0;  // [nS]: スロット、最初の本体の行、行の数、最初の MTP の行
};
// GDN（k_gdn_b の nr 行版）。ブロック = (v ヘッド h, ストリーム s)
__global__ void __launch_bounds__(512) k_gdn_bs(GdnArgsB a, BRows B, BStreams SS) {
  __shared__ float sq[DS], sk[DS], sv[DS], so[DS], red[16];
  __shared__ float sgb[2];
  const int h = blockIdx.x, st = blockIdx.y, kh = h % NKH;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int slot = SS.slot[st], r0 = SS.r0[st], nr = SS.nr[st];
  const int pos0 = B.pos[r0];
  const int n_pend = a.R[slot].n_pend;
  float* Sh = a.S + (size_t)slot * a.sS + (size_t)h * DS * DS;
  float* ring = a.ring + (size_t)slot * a.sRing;
  float* lg = a.log + (size_t)slot * a.sLog;
  float4 s[8];
#pragma unroll
  for (int jj = 0; jj < 8; jj++) s[jj] = *(const float4*)(Sh + (size_t)(wid * 8 + jj) * DS + lane * 4);
  for (int i = 0; i < n_pend; i++) {
    const float* L = lg + ((size_t)i * NVH + h) * LOGW;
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
  const float qscale = 1.0f / sqrtf((float)DS);
  for (int i = 0; i < nr; i++) {
    const int t = r0 + i, pos = pos0 + i;
    if (threadIdx.x < 3 * DS) {
      const int part = threadIdx.x / DS, d = threadIdx.x % DS;
      const int ch = part == 0 ? kh * DS + d : part == 1 ? NKH * DS + kh * DS + d : 2 * NKH * DS + h * DS + d;
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int pp = pos - 3 + k;
        // 今の通しの行（位置 ≥ pos0）は qkv から、それより前は ring から（ring の今の位置は最後に書く。他のブロックは位置 < pos0 だけを読む）
        const float xv = pp >= pos0 ? a.qkv[(size_t)(r0 + (pp - pos0)) * QKV + ch] : (pp >= 0 ? ring[(size_t)(pp & (GDN_RING - 1)) * QKV + ch] : 0.f);
        acc += xv * a.conv_w[(size_t)ch * 4 + k];
      }
      const float y = siluf_(acc);
      (part == 0 ? sq : part == 1 ? sk : sv)[d] = y;
    }
    if (threadIdx.x == 0) {
      const float al = a.ab[(size_t)t * 2 * NVH + h] + a.dt[h];
      const float sp = al > 20.0f ? al : logf(1.0f + expf(al));
      sgb[0] = sp * a.ssm_a[h];
      sgb[1] = sigmoidf_(a.ab[(size_t)t * 2 * NVH + NVH + h]);
    }
    __syncthreads();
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
    float* L = lg + ((size_t)i * NVH + h) * LOGW;  // 記録（次の通しで採用した数だけ当てる）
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
  // ring に今の行の qkv（q / k の列は k ヘッドを共有するので h < NKH のブロックだけ。v はヘッドごと）
  if (threadIdx.x < 3 * DS) {
    const int part = threadIdx.x / DS, d = threadIdx.x % DS;
    const int ch = part == 0 ? kh * DS + d : part == 1 ? NKH * DS + kh * DS + d : 2 * NKH * DS + h * DS + d;
    if (part == 2 || h < NKH)
      for (int i = 0; i < nr; i++) ring[(size_t)((pos0 + i) & (GDN_RING - 1)) * QKV + ch] = a.qkv[(size_t)(r0 + i) * QKV + ch];
  }
}
// 採用（1 ブロック、スレッド = ストリーム）。tok: 本体の入力、out: 行ごとの pick。
// a = 1 + (nr ≥ 2 かつ out[r0] == tok[r0 + 1])。MTP の行 m0 + j（j = 0: (hcarry, tok[r0]) を位置 p、j = 1..nr: (h_{r0+j−1}, 次) を p + j）の
// トークン mtok と、ドラフトを作る MTP の行 sel = m0 + a、hcarry に置く本体の行 hsel = r0 + a − 1。スロットの Round = (p + a, n_pend = a)
__global__ void k_bs_accept(int nS, BStreams SS, const int* __restrict__ pos, const int* __restrict__ tok, const int* __restrict__ out,
                            int* __restrict__ mtok, int* __restrict__ acc, int* __restrict__ sel, int* __restrict__ hsel, Round* __restrict__ R) {
  const int s = threadIdx.x;
  if (s >= nS) return;
  const int r0 = SS.r0[s], nr = SS.nr[s], m0 = SS.m0[s];
  int a = 1;
  while (a < nr && out[r0 + a - 1] == tok[r0 + a]) a++;
  acc[s] = a;
  mtok[m0] = tok[r0];
  for (int i = 0; i < nr; i++) mtok[m0 + 1 + i] = i + 1 < a ? tok[r0 + i + 1] : out[r0 + i];
  sel[s] = m0 + a;
  hsel[s] = r0 + a - 1;
  Round& r = R[SS.slot[s]];
  r.p0 = pos[r0] + a; r.n_pend = a;
}
// MTP の入力 h: 行 j の元 hsrc[j]（≥ 0 は本体の res の行、< 0 はスロットの hcarry）
__global__ void k_bs_gather_h(const float* __restrict__ res, const float* __restrict__ hcarry, const int* __restrict__ hsrc, const int* __restrict__ mslot,
                              float* __restrict__ dst) {
  const int j = blockIdx.x, r = hsrc[j];
  const float* src = r >= 0 ? res + (size_t)r * HCD : hcarry + (size_t)mslot[j] * HCD;
  for (int i = threadIdx.x; i < HCD; i += blockDim.x) dst[(size_t)j * HCD + i] = src[i];
}
// 行 idx[s] を dst[s] へ（hcarry: dst = スロットの場所、それ以外は詰めて）
__global__ void k_bs_rows(const float* __restrict__ src, const int* __restrict__ idx, const int* __restrict__ dslot, float* __restrict__ dst) {
  const int s = blockIdx.x;
  const float* a = src + (size_t)idx[s] * HCD;
  float* b = dst + (size_t)(dslot ? dslot[s] : s) * HCD;
  for (int i = threadIdx.x; i < HCD; i += blockDim.x) b[i] = a[i];
}
// 入力トークンを各スロットの履歴へ（k_b_setup の 64 行版）
__global__ void k_bs_setup(int* __restrict__ hist, size_t hist_stride, const int* __restrict__ tok, BRows B, int T) {
  for (int t = threadIdx.x; t < T; t += blockDim.x) hist[(size_t)B.slot[t] * hist_stride + B.pos[t]] = tok[t];
}

// 調べる用（SENKOU_ECNT_STAT）: 1 層で使ったエキスパートの数を行数 n ごとに足す（st[2n] = 和、st[2n + 1] = 回数）
__global__ void k_ecnt_stat(const int* __restrict__ ecnt, int n, int* st) {
  const int used = __syncthreads_count(ecnt[threadIdx.x] > 0);
  if (threadIdx.x == 0) { const int b = min(n, 63); atomicAdd(st + 2 * b, used); atomicAdd(st + 2 * b + 1, 1); }
}

}  // namespace senkou
