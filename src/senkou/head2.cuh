// senkou の HEAD_2BIT（出力層の 2 段の 1 段目を 2 bit に。M8A）。kernels.cuh の HEAD_1BIT の後から読む。
// 一次情報: Hibana の docs/flashnext.md「Draft-only head」（4 水準 / 32 要素、群ごとのスケールを合わせる、2.25 bit、上位 16 を厳密に再計算）。
// senkou の形: 64 要素の塊ごとに 4 水準 {−3, −1, +1, +3}·d（対称・一様）。q ∈ {0..3}（水準 = 2q − 3）を 2 bit で 16 B（uint4）、d は fp16。
// 18 B / 64 要素 = 2.25 bit / 重み、248,320 × 2,560 で 178.8 MB（qs 159.0 MB + d 19.9 MB）。
//   塊 b の uint4 の語 u（0..3）のバイト y（0..3）のビット 2j..2j+1 = 要素 e = 16u + 4j + y の q。
//   こうすると (語 >> 2j) & 0x03030303 の 4 バイトが要素 16u + 4j .. +3 の q（0..3）になり、x の int8 の自然な並び 4 個と __dp4a でそのまま掛けられる
//   （表引き LUT なしで 1 uint4 = 64 重みに __dp4a 16 回 + ビット演算 16 回。ビット演算はトークンで共有）。
// 点数 = s_t · Σ_b d_b · (2·Σ q·xq − 3·Σ xq)（xq = x の対称 int8、s_t = max|x| / 127）。順位だけに使い、上位 K 行は元の Q6_K で厳密に計算し直す
#pragma once

namespace senkou {

struct Head2 {
  int rows, K, nb;        // nb = K / 64
  const uint4* qs;        // [rows][nb]
  const __half* d;        // [rows][nb]
};
constexpr int H2_BLK = 64;
constexpr int H2_NCAND = 36;  // スケールの候補: d = amax · (0.30 + 0.02 c) / 3（c = 0..35、0.30..1.00）
__host__ __device__ __forceinline__ int h2_level_q(float r) { return (r >= -2.f) + (r >= 0.f) + (r >= 2.f); }  // r = w / d に最も近い水準の番号
// 8B 修正 #10: d は fp16 で持つので有限の範囲（≤ 65504）に収める。超えると fp16 の Inf になり、点数が Inf / NaN になる。
// 非有限（NaN / Inf）の d は 0（塊を全部 0 の扱い = 水準 1 の行で点数に寄与しない）。収まらない塊は丸めた d で割り当て直すので、
// 大きい値の側が飽和するだけで、表の値は有限のまま
constexpr float H2_D_MAX = 65504.f;
__host__ __device__ __forceinline__ float h2_clamp_d(float d) {
  if (!(d == d) || d < 0.f) return 0.f;  // NaN / 負
  return d > H2_D_MAX ? H2_D_MAX : d;    // +Inf も上限へ
}

// ---- 表を作る（GPU）。w: [rows][K] の fp32（Q6_K を参照の式で値にしたもの）。1 warp = 1 塊（64 要素）
// 候補のスケールごとに水準を割り当て、その割り当てで最小二乗の d* = Σ w·L / Σ L² と誤差 Σw² − (Σ w·L)² / Σ L² を出し、最小の候補を選ぶ。
// その d* で割り当て直してもう一度 d* を出し（Lloyd 1 回）、fp16 に丸めた d で最後の割り当てをする
__global__ void __launch_bounds__(256) k_head2_build(const float* __restrict__ w, int rows, int K, uint4* __restrict__ qs, __half* __restrict__ dout) {
  __shared__ uint8_t sq[8][H2_BLK];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int nb = K / H2_BLK;
  const long long ntask = (long long)rows * nb;
  const long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = ((long long)gridDim.x * blockDim.x) >> 5;
  for (long long i = gw; i < ntask; i += nw) {
    const float* p = w + (size_t)(i / nb) * K + (size_t)(i % nb) * H2_BLK;
    const float w0 = p[lane], w1 = p[lane + 32];
    const float amax = warp_max(fmaxf(fabsf(w0), fabsf(w1)));
    float d = 0.f;
    if (amax > 0.f) {
      float best = INFINITY;
      for (int c = 0; c < H2_NCAND; c++) {
        const float dc = amax * (0.30f + 0.02f * c) / 3.f;
        const float L0 = 2.f * h2_level_q(w0 / dc) - 3.f, L1 = 2.f * h2_level_q(w1 / dc) - 3.f;
        const float swl = warp_sum(w0 * L0 + w1 * L1), sll = warp_sum(L0 * L0 + L1 * L1);
        const float err = -swl * swl / sll;
        if (err < best) { best = err; d = swl / sll; }
      }
      if (d > 0.f) {
        const float L0 = 2.f * h2_level_q(w0 / d) - 3.f, L1 = 2.f * h2_level_q(w1 / d) - 3.f;
        const float swl = warp_sum(w0 * L0 + w1 * L1), sll = warp_sum(L0 * L0 + L1 * L1);
        if (swl > 0.f) d = swl / sll;
      }
    }
    const __half dh = __float2half_rn(h2_clamp_d(d));
    const float df = __half2float(dh);
    sq[wid][lane] = df > 0.f ? (uint8_t)h2_level_q(w0 / df) : 1;
    sq[wid][lane + 32] = df > 0.f ? (uint8_t)h2_level_q(w1 / df) : 1;
    __syncwarp();
    if (lane < 4) {
      uint32_t wd = 0;
      for (int j = 0; j < 4; j++)
        for (int y = 0; y < 4; y++) wd |= (uint32_t)sq[wid][16 * lane + 4 * j + y] << (8 * y + 2 * j);
      ((uint32_t*)(qs + i))[lane] = wd;
    }
    if (lane == 0) dout[i] = dh;
    __syncwarp();
  }
}
// CPU の参照（senkou_test）: 塊 1 個の q（64 個、0..3）と d を k_head2_build と同じ手順で（和は double）
inline void head2_quant_block_host(const float* w, uint8_t* q, float& d_out) {
  float amax = 0.f;
  for (int i = 0; i < H2_BLK; i++) amax = std::max(amax, fabsf(w[i]));
  float d = 0.f;
  if (amax > 0.f) {
    double best = INFINITY;
    for (int c = 0; c < H2_NCAND; c++) {
      const float dc = amax * (0.30f + 0.02f * c) / 3.f;
      double swl = 0, sll = 0;
      for (int i = 0; i < H2_BLK; i++) { const double L = 2.0 * h2_level_q(w[i] / dc) - 3.0; swl += w[i] * L; sll += L * L; }
      const double err = -swl * swl / sll;
      if (err < best) { best = err; d = (float)(swl / sll); }
    }
    if (d > 0.f) {
      double swl = 0, sll = 0;
      for (int i = 0; i < H2_BLK; i++) { const double L = 2.0 * h2_level_q(w[i] / d) - 3.0; swl += w[i] * L; sll += L * L; }
      if (swl > 0) d = (float)(swl / sll);
    }
  }
  const float df = __half2float(__float2half_rn(h2_clamp_d(d)));
  for (int i = 0; i < H2_BLK; i++) q[i] = df > 0.f ? (uint8_t)h2_level_q(w[i] / df) : 1;
  d_out = df;
}
// 表の 1 塊から要素 e（0..63）の q を取り出す（CPU）
inline int head2_q_host(const uint4& v, int e) {
  const int u = e / 16, j = (e % 16) / 4, y = e % 4;
  const uint32_t wd = u == 0 ? v.x : u == 1 ? v.y : u == 2 ? v.z : v.w;
  return (wd >> (8 * y + 2 * j)) & 3;
}

// ---- 1 段目の点数。1 行 = 8 レーン（レーン sub が塊 sub + 8k、k = 0..4 の uint4 を読む）、warp で 4 行ずつ
// xs の位置: トークン t の塊 b の語 u（要素 64b + 16u .. +15 の int8 16 個 = uint4）を b·4 + (u ^ ((b >> 1) & 3)) に置く。
// 同じ u を読む 8 レーン（塊 b = sub + 8k）の 16 B が 32 バンクにちょうど並ぶ（b の偶奇で 16 バンク、(b >> 1) & 3 で 4 バンクずつずらす）
__device__ __forceinline__ int h2_xpos(int b, int u) { return b * 4 + (u ^ ((b >> 1) & 3)); }
template <int T>
__global__ void __launch_bounds__(256) k_head2_score(Head2 h, const float* __restrict__ x, int ldx, const int* __restrict__ xrow, float* __restrict__ score) {
  constexpr int K = E, NB = K / H2_BLK;      // 40 塊
  constexpr int NK = NB / 8;                 // 1 レーンが読む uint4 の数（5）
  static_assert(NB % 8 == 0, "head2: K / 64 must be a multiple of 8");
  __shared__ uint4 xs[T * NB * 4];
  __shared__ int s_sx[T * NB];
  __shared__ float s_amax[T][8], s_sc[T];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* xb = x + (xrow ? (size_t)(*xrow) * ldx : (size_t)0);
  // 1) トークンごとの max|x|
#pragma unroll
  for (int t = 0; t < T; t++) {
    constexpr int NQ = (K / 4 + 255) / 256;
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
  // 2) int8 にして詰める: 1 スレッド = 連続した 4 要素（int32 1 個）。塊の 16 個（16 スレッド）の Σ xq を s_sx に
  for (int i = tid; i < T * (K / 4); i += 256) {
    const int t = i / (K / 4), c = i - t * (K / 4), b = c >> 4, u = (c >> 2) & 3, j = c & 3;
    const float inv = 1.0f / s_sc[t];
    const float4 v = ldg4f(xb + (size_t)t * ldx + 4 * c);
    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    ((int*)&xs[t * NB * 4 + h2_xpos(b, u)])[j] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xffffffffu, sq, 1); sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4); sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    if ((c & 15) == 0) s_sx[t * NB + b] = sq;  // T·K/4 は 32 の倍数で、16 個の組は warp の中に収まる
  }
  __syncthreads();
  const int sub = lane & 7, rw = lane >> 3;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  for (int r0 = warp * 4; r0 < h.rows; r0 += nwarps * 4) {
    const int r = r0 + rw;
    const bool ok = r < h.rows;
    const uint4* rowp = h.qs + (size_t)(ok ? r : 0) * NB;
    const __half* dp = h.d + (size_t)(ok ? r : 0) * NB;
    uint4 vv[NK]; float dd[NK];
#pragma unroll
    for (int k = 0; k < NK; k++) vv[k] = ldg16(rowp + sub + 8 * k);
#pragma unroll
    for (int k = 0; k < NK; k++) dd[k] = __half2float(dp[sub + 8 * k]);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
#pragma unroll
    for (int k = 0; k < NK; k++) {
      const int b = sub + 8 * k;
      uint32_t m[16];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const uint32_t wd = u4w(vv[k], u);
#pragma unroll
        for (int j = 0; j < 4; j++) m[4 * u + j] = (wd >> (2 * j)) & 0x03030303u;
      }
#pragma unroll
      for (int t = 0; t < T; t++) {
        int s = 0;
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const uint4 xv = xs[t * NB * 4 + h2_xpos(b, u)];
          s = __dp4a((int)m[4 * u + 0], (int)xv.x, s); s = __dp4a((int)m[4 * u + 1], (int)xv.y, s);
          s = __dp4a((int)m[4 * u + 2], (int)xv.z, s); s = __dp4a((int)m[4 * u + 3], (int)xv.w, s);
        }
        acc[t] = fmaf(dd[k], (float)(2 * s - 3 * s_sx[t * NB + b]), acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      if (ok && sub == 0) score[(size_t)t * h.rows + r] = v * s_sc[t];
    }
  }
}
template <int T>
inline void head2_score_go(const Head2& h, const float* x, int ldx, const int* xrow, float* score, cudaStream_t st) {
  if (h.K != E || h.nb != E / H2_BLK) { fprintf(stderr, "senkou: head2: K %d nb %d (want %d / %d)\n", h.K, h.nb, E, E / H2_BLK); exit(1); }
  const int bps = occ_blocks((const void*)k_head2_score<T>, 256, 0);
  k_head2_score<T><<<bps * n_sm(), 256, 0, st>>>(h, x, ldx, xrow, score);
}
#ifndef SENKOU_LITE
inline void launch_head2_score(int T, const Head2& h, const float* x, int ldx, const int* xrow, float* score, cudaStream_t st) {
  switch (T) {
    case 1: head2_score_go<1>(h, x, ldx, xrow, score, st); break; case 2: head2_score_go<2>(h, x, ldx, xrow, score, st); break;
    case 3: head2_score_go<3>(h, x, ldx, xrow, score, st); break; case 4: head2_score_go<4>(h, x, ldx, xrow, score, st); break;
    case 5: head2_score_go<5>(h, x, ldx, xrow, score, st); break; case 6: head2_score_go<6>(h, x, ldx, xrow, score, st); break;
    case 7: head2_score_go<7>(h, x, ldx, xrow, score, st); break; case 8: head2_score_go<8>(h, x, ldx, xrow, score, st); break;
  }
}
#endif  // SENKOU_LITE

}  // namespace senkou
