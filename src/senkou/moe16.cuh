// 0064: 高速モードの prefill の MoE（NVFP4 のエキスパート）を fp16 のテンソルコアで（k_moe16<GU>）。
// 前の k_t8_moe / k_t8w は NVFP4 を int8（2e）に直し、16 要素ごとの倍率のために m16n8k16 の int8 mma を 2 回打って、
// 出力ごとに fp32 で倍率を掛け直していた（mma より CUDA コアの掛け算が多い。実機で計算量と重みの読みの下限の約 4 倍）。
// ここでは Marlin と同じく重みを fp16 に展開して共有メモリに置き、活性化も fp16 のまま m16n8k16（fp32 で足す）。
//  - E2M1 の 2 値（1 バイト）→ half2 = 2^-14·値（符号と 3 bit を fp16 の位置へ置くだけ）、× fp16(FP8 の倍率)（e2m1 × e4m3 は 7 bit なので厳密。
//    2^-14 倍のまま fp16 の非正規数に落ちるのは倍率 < 2^-3 の塊だけ）。行の scale2·2^14 は出力で fp32 で掛ける
//  - 活性化: gate/up は mixed16（[t][E] fp16）、down は gate/up の出力 H（[slot][FF] fp16。前は 32 要素ごとの int8）
//  - 1 ブロック = (エキスパート e の 128 トークン, 重み 128 行)、8 warp = 重み 64 行 × トークン 32 行。表（items / eoff / elist）は t8 と同じ TR 128 のもの
#pragma once
#include "hc_fused.cuh"

namespace senkou {

constexpr int M16_WR = 128, M16_TR = 128, M16_KS = 64;
constexpr int M16_SMEM = 2 * (M16_WR + M16_TR) * M16_KS * 2;  // 64 KB
static_assert(t8_tr(2) == M16_TR, "表は t8 の TR 128（ww 2）");
__device__ __forceinline__ int m16_sw(int r, int ch) { return r * M16_KS + ((ch ^ (r & 7)) << 3); }  // 行 128 B
// 1 バイト（下位ニブル = 要素 2j、上位 = 2j+1）→ half2（2^-14·E2M1 の値）
__device__ __forceinline__ uint32_t e2m1x2_h2(uint32_t b) {
  return ((b << 12) & 0x8000u) | ((b << 9) & 0x0E00u) | ((b << 24) & 0x80000000u) | ((b << 21) & 0x0E000000u);
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, __half2 s) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), s);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// 0065: WR = 1 ブロックの重みの行（128 または 256）。256 にすると活性化の読み直しが半分（gate/up 8 → 4 回、down 16 → 8 回）。
// 32K の prefill で、活性化を読まない調査版（SENKOU_M16_MODE=1）が gate/up 5.75 → 3.89 ms で、律速は活性化の読みだった
template <bool GU, int MODE = 0, int WR = M16_WR>
__global__ void __launch_bounds__(256, 1) k_moe16(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                  const int* __restrict__ items, const __half* __restrict__ x16, __half* __restrict__ out) {
  extern __shared__ __align__(16) uint8_t m16sm[];
  constexpr int WM = WR / 64, WT = 8 / WM, TPW = M16_TR / WT, NT = TPW / 8, UR = WR / 128;  // warp の並び（重み WM × トークン WT）
  __half* Ws = (__half*)m16sm;                 // [2][WR][KS]
  __half* Xs = Ws + 2 * WR * M16_KS;           // [2][TR][KS]
  __shared__ int srow[M16_TR];                 // 活性化の行（GU: トークン、!GU: slot）
  __shared__ int sslot[M16_TR];
  __shared__ float s2s[WR];                    // 行の scale2·2^14
  constexpr int K = GU ? E : FF, NKS = K / M16_KS;
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, j = it & 0xffff;
  const int r0 = j * M16_TR, nrows = min(M16_TR, ecnt[e] - r0), off = eoff[e] + r0;
  const int fb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  // 重みの行 r（0..WR−1）: GU は特徴 fb·WR/2 + 8·(r >> 4) + (r & 7)、(r & 8) なら up。!GU は down の行 fb·WR + r
  auto wrow = [&](int r, const QW*& W) -> size_t {
    if constexpr (GU) { W = (r & 8) ? &w.up : &w.gate; return (size_t)e * FF + fb * (WR / 2) + 8 * (r >> 4) + (r & 7); }
    else { W = &w.down; return (size_t)e * E + fb * WR + r; }
  };
  if (tid < M16_TR) {
    const int slot = tid < nrows ? elist[off + tid] : -1;
    sslot[tid] = slot;
    srow[tid] = slot < 0 ? -1 : (GU ? slot / TOPK : slot);
  }
  for (int r = tid; r < WR; r += 256) {
    const QW* W; const size_t gr = wrow(r, W);
    s2s[r] = __ldg((const float*)W->d + gr) * 0x1p14f;
  }
  // 展開の受け持ち: 行 ur + 128·u（u < UR）、32 要素の半分 uh = tid & 1
  const int ur = tid >> 1, uh = tid & 1;
  const uint8_t* rowp[UR];
#pragma unroll
  for (int u = 0; u < UR; u++) { const QW* Wm; const size_t grow = wrow(ur + 128 * u, Wm); rowp[u] = Wm->q + grow * (size_t)Wm->q_rs; }
  uint4 cq[UR]; uint32_t csc[UR];
  auto ldw = [&](int ks) {
#pragma unroll
    for (int u = 0; u < UR; u++) {
      if (MODE == 2) { cq[u] = make_uint4(ks, 1, 2, 3); csc[u] = 0x3838; continue; }
      const int cidx = (ks * M16_KS + 32 * uh) >> 5;  // 32 要素のチャンク
      const uint8_t* B = rowp[u] + (size_t)(cidx >> 3) * 144;
      const int s = cidx & 7;
      cq[u] = ldg16(B + s * 16);
      csc[u] = __ldg((const unsigned short*)(B + 128 + 2 * s));
    }
  };
  auto stw = [&](int buf) {
    __half* d = Ws + buf * WR * M16_KS;
#pragma unroll
    for (int u = 0; u < UR; u++) {
      const __half2 s0 = __half2half2(__float2half_rn(fp8e4m3_dev(csc[u] & 0xFFu))), s1 = __half2half2(__float2half_rn(fp8e4m3_dev(csc[u] >> 8)));
      uint32_t h[16];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint32_t x = u4w(cq[u], q);
#pragma unroll
        for (int k = 0; k < 4; k++) h[4 * q + k] = hmul2u(e2m1x2_h2(x >> (8 * k)), q < 2 ? s0 : s1);
      }
#pragma unroll
      for (int q = 0; q < 4; q++) *(uint4*)(d + m16_sw(ur + 128 * u, 4 * uh + q)) = make_uint4(h[4 * q], h[4 * q + 1], h[4 * q + 2], h[4 * q + 3]);
    }
  };
  auto ldx = [&](int ks, int buf) {
    __half* d = Xs + buf * M16_TR * M16_KS;
    for (int i = tid; i < M16_TR * 8; i += 256) {
      if (MODE == 1) break;
      const int r = i >> 3, ch = i & 7;
      const int src = srow[r];
      const __half* p = x16 + (size_t)(src < 0 ? 0 : src) * K + ks * M16_KS + ch * 8;
      const unsigned dd = (unsigned)__cvta_generic_to_shared(d + m16_sw(r, ch));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dd), "l"(p), "r"(src < 0 ? 0 : 16));
    }
    t8_commit();
  };
  __syncthreads();  // srow, s2s
  const int wm = w8 % WM, wt = w8 / WM;
  const bool act = TPW * wt < nrows;
  float acc[4][NT][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int b = 0; b < NT; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  ldw(0); ldx(0, 0); stw(0);
  if (NKS > 1) ldw(1);
  for (int ks = 0; ks < NKS; ks++) {
    const int buf = ks & 1;
    t8_wait<0>();
    __syncthreads();  // かたまり ks が見える。前のかたまりの計算は終わった
    if (ks + 1 < NKS) ldx(ks + 1, buf ^ 1);
    if (act && MODE != 3) {
      const __half* Wb = Ws + buf * WR * M16_KS;
      const __half* Xb = Xs + buf * M16_TR * M16_KS;
#pragma unroll
      for (int kk = 0; kk < M16_KS / 16; kk++) {
        uint32_t b[NT / 2][4];
#pragma unroll
        for (int p = 0; p < NT / 2; p++) fg_ldsm4(b[p], Xb + m16_sw(TPW * wt + 16 * p + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1)));
#pragma unroll
        for (int i = 0; i < 4; i++) {
          uint32_t a[4];
          fg_ldsm4(a, Wb + m16_sw(64 * wm + 16 * i + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
          for (int p = 0; p < NT / 2; p++) {
            pf_mma(acc[i][2 * p], a[0], a[1], a[2], a[3], b[p][0], b[p][1]);
            pf_mma(acc[i][2 * p + 1], a[0], a[1], a[2], a[3], b[p][2], b[p][3]);
          }
        }
      }
    }
    if (ks + 1 < NKS) {
      stw(buf ^ 1);
      if (ks + 2 < NKS) ldw(ks + 2);
    }
  }
  if (!act) return;
  // 出力。acc[i][nt][q]: 重みの行 64wm + 16i + g（q < 2）/ + 8（q ≥ 2）、トークン行 TPW·wt + 8nt + 2c + (q & 1)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int ra = 64 * wm + 16 * i + g, rb = ra + 8;
    const float sa = s2s[ra], sb = s2s[rb];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const int tr = TPW * wt + 8 * nt + 2 * c + e2;
        if (tr >= nrows) continue;
        const int slot = sslot[tr];
        if constexpr (GU) {
          const float gt = acc[i][nt][e2] * sa, up = acc[i][nt][2 + e2] * sb;
          const int f = fb * (WR / 2) + 8 * (4 * wm + i) + g;
          out[(size_t)slot * FF + f] = __float2half_rn(pf_sat16(siluf_(gt) * up));
        } else {
          const int tt = slot / TOPK, k = slot - tt * TOPK;
          __half* o = out + ((size_t)tt * TOPK + k) * E + fb * WR;
          o[ra] = __float2half_rn(pf_sat16(acc[i][nt][e2] * sa));
          o[rb] = __float2half_rn(pf_sat16(acc[i][nt][2 + e2] * sb));
        }
      }
  }
}

// 0067 wave3: k_moe16r = k_moe16<GU = true, WR = 256> の重みの読みだけを変えたもの。k_moe16 は 2 スレッドが 1 行の 32 B ずつを反復ごとに読み
// （行の間隔 1152 B の 32 B ずつ。読みだけのベンチで 157 GB/s、64 B ずつなら 221 GB/s。wave3/bench/rowread.cu）、ここでは 1 スレッドが 1 行の
// 2 反復ぶん（K 128 = ニブル 64 B + FP8 の倍率 8 B）を 1 度に読み、レジスタの組 A / B を交互に使う（先読み 2〜3 反復）。展開・mma・出力は
// k_moe16 と同じで値はビット一致（wave3/bench/moebench.cu、senkou_35b_test の w3）。8K の塊の gate/up 1 回 5.28 → 4.97 ms。down（K 512）は
// 3.51 → 3.69 ms と遅くなったので k_moe16 のまま。SENKOU_M16R=0 で k_moe16
__global__ void __launch_bounds__(256, 1) k_moe16r(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                   const int* __restrict__ items, const __half* __restrict__ x16, __half* __restrict__ out) {
  extern __shared__ __align__(16) uint8_t m16sm[];
  constexpr int WR = 256, WM = WR / 64, WT = 8 / WM, TPW = M16_TR / WT, NT = TPW / 8;
  __half* Ws = (__half*)m16sm;                 // [2][WR][KS]
  __half* Xs = Ws + 2 * WR * M16_KS;           // [2][TR][KS]
  __shared__ int srow[M16_TR];
  __shared__ int sslot[M16_TR];
  __shared__ float s2s[WR];
  constexpr int K = E, NKS = K / M16_KS;
  static_assert(NKS % 4 == 0, "4 反復で 1 周");
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, j = it & 0xffff;
  const int r0 = j * M16_TR, nrows = min(M16_TR, ecnt[e] - r0), off = eoff[e] + r0;
  const int fb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  // 重みの行 r: 特徴 fb·WR/2 + 8·(r >> 4) + (r & 7)、(r & 8) なら up（k_moe16 の GU と同じ）
  auto wrow = [&](int r, const QW*& W) -> size_t { W = (r & 8) ? &w.up : &w.gate; return (size_t)e * FF + fb * (WR / 2) + 8 * (r >> 4) + (r & 7); };
  if (tid < M16_TR) {
    const int slot = tid < nrows ? elist[off + tid] : -1;
    sslot[tid] = slot;
    srow[tid] = slot < 0 ? -1 : slot / TOPK;
  }
  const QW* Wm; const size_t grow = wrow(tid, Wm);
  s2s[tid] = __ldg((const float*)Wm->d + grow) * 0x1p14f;
  const uint8_t* rp = Wm->q + grow * (size_t)Wm->q_rs;
  uint4 qA[4], qB[4]; uint2 sA, sB;
  auto ldp = [&](int ks, uint4 (&q)[4], uint2& sc) {  // ks は偶数: 反復 ks, ks + 1 のニブル 64 B と倍率 8 B
    const uint8_t* B = rp + (size_t)(ks >> 2) * 144;
    const int o = (ks & 3) * 32;
#pragma unroll
    for (int i = 0; i < 4; i++) q[i] = ldg16(B + o + 16 * i);
    sc = __ldg((const uint2*)(B + 128 + (ks & 3) * 4));
  };
  auto st1 = [&](int buf, const uint4& q0, const uint4& q1, uint32_t sc4) {  // 行 tid の 64 要素（k_moe16 の uh = 0 / 1 の 2 つぶん）
    __half* d = Ws + buf * WR * M16_KS;
#pragma unroll
    for (int hl = 0; hl < 2; hl++) {
      const uint4 cq = hl ? q1 : q0;
      const uint32_t cs = sc4 >> (16 * hl);
      const __half2 s0 = __half2half2(__float2half_rn(fp8e4m3_dev(cs & 0xFFu))), s1 = __half2half2(__float2half_rn(fp8e4m3_dev((cs >> 8) & 0xFFu)));
      uint32_t h[16];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint32_t x = u4w(cq, q);
#pragma unroll
        for (int k = 0; k < 4; k++) h[4 * q + k] = hmul2u(e2m1x2_h2(x >> (8 * k)), q < 2 ? s0 : s1);
      }
#pragma unroll
      for (int q = 0; q < 4; q++) *(uint4*)(d + m16_sw(tid, 4 * hl + q)) = make_uint4(h[4 * q], h[4 * q + 1], h[4 * q + 2], h[4 * q + 3]);
    }
  };
  auto ldx = [&](int ks, int buf) {
    __half* d = Xs + buf * M16_TR * M16_KS;
    for (int i = tid; i < M16_TR * 8; i += 256) {
      const int r = i >> 3, ch = i & 7;
      const int src = srow[r];
      const __half* p = x16 + (size_t)(src < 0 ? 0 : src) * K + ks * M16_KS + ch * 8;
      const unsigned dd = (unsigned)__cvta_generic_to_shared(d + m16_sw(r, ch));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dd), "l"(p), "r"(src < 0 ? 0 : 16));
    }
    t8_commit();
  };
  __syncthreads();  // srow, s2s
  const int wm = w8 % WM, wt = w8 / WM;
  const bool act = TPW * wt < nrows;
  float acc[4][NT][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int b = 0; b < NT; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  auto mma_step = [&](int buf) {
    if (!act) return;
    const __half* Wb = Ws + buf * WR * M16_KS;
    const __half* Xb = Xs + buf * M16_TR * M16_KS;
#pragma unroll
    for (int kk = 0; kk < M16_KS / 16; kk++) {
      uint32_t b[NT / 2][4];
#pragma unroll
      for (int p = 0; p < NT / 2; p++) fg_ldsm4(b[p], Xb + m16_sw(TPW * wt + 16 * p + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1)));
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t a[4];
        fg_ldsm4(a, Wb + m16_sw(64 * wm + 16 * i + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
        for (int p = 0; p < NT / 2; p++) {
          pf_mma(acc[i][2 * p], a[0], a[1], a[2], a[3], b[p][0], b[p][1]);
          pf_mma(acc[i][2 * p + 1], a[0], a[1], a[2], a[3], b[p][2], b[p][3]);
        }
      }
    }
  };
  ldp(0, qA, sA);
  ldx(0, 0);
  st1(0, qA[0], qA[1], sA.x);
  ldp(2, qB, sB);
  for (int k4 = 0; k4 < NKS; k4 += 4) {
#pragma unroll
    for (int p = 0; p < 4; p++) {
      const int ks = k4 + p, buf = p & 1;
      t8_wait<0>();
      __syncthreads();  // かたまり ks が見える。前のかたまりの計算は終わった
      if (ks + 1 < NKS) ldx(ks + 1, buf ^ 1);
      mma_step(buf);
      if (ks + 1 < NKS) {
        if (p == 0) { st1(1, qA[2], qA[3], sA.y); if (ks + 4 < NKS) ldp(ks + 4, qA, sA); }
        else if (p == 1) st1(0, qB[0], qB[1], sB.x);
        else if (p == 2) { st1(1, qB[2], qB[3], sB.y); if (ks + 4 < NKS) ldp(ks + 4, qB, sB); }
        else st1(0, qA[0], qA[1], sA.x);
      }
    }
  }
  if (!act) return;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int ra = 64 * wm + 16 * i + g, rb = ra + 8;
    const float sa = s2s[ra], sb = s2s[rb];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const int tr = TPW * wt + 8 * nt + 2 * c + e2;
        if (tr >= nrows) continue;
        const int slot = sslot[tr];
        const float gt = acc[i][nt][e2] * sa, up = acc[i][nt][2 + e2] * sb;
        const int f = fb * (WR / 2) + 8 * (4 * wm + i) + g;
        out[(size_t)slot * FF + f] = __float2half_rn(pf_sat16(siluf_(gt) * up));
      }
  }
}

// 0065: k_moe16p（長い prefill の MoE）。k_moe16 は 1 SM 1 ブロックで先読みが 1 段だけで、mma を外しても gate/up 4.4 ms かかる（読みの待ちが律速。
// SENKOU_M16_MODE=3）。ここでは k_moe16s と同じく生の NVFP4（行あたり K 64 = 32 B + FP8 の倍率 4 B）と活性化を cp.async の 4 段で共有メモリへ置き、
// mma の A 断片を生のバイトから直接作る（値は k_moe16 の展開と同じ）。タイル・warp の並び・表・出力は k_moe16（WR 128）と同じで、
// 各出力の足す順も同じ（k の昇順）なので結果はビット単位で同じ
constexpr int MP_WR = 128, MP_TR = 128, MP_KS = 64, MP_ST = 4, MP_RB = 48;
constexpr int MP_WSTAGE = MP_WR * MP_RB, MP_XSTAGE = MP_TR * MP_KS * 2;
constexpr int MP_SMEM = MP_ST * (MP_WSTAGE + MP_XSTAGE);  // 88 KB
// WMV = 重みの方向の warp の数（2 / 4 / 8）。A 断片の展開の重複は 8 / WMV 回、B 断片（活性化）の ldmatrix は WMV / 2 倍
template <bool GU, int WMV>
__global__ void __launch_bounds__(256, 1) k_moe16p(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                   const int* __restrict__ items, const __half* __restrict__ x16, __half* __restrict__ out) {
  extern __shared__ __align__(16) uint8_t mpsm[];
  uint8_t* Wr = mpsm;                                     // [ST][WR][RB]
  __half* Xs = (__half*)(mpsm + MP_ST * MP_WSTAGE);       // [ST][TR][KS]
  __shared__ int srow[MP_TR], sslot[MP_TR];
  __shared__ float s2s[MP_WR];
  constexpr int K = GU ? E : FF, NKS = K / MP_KS;
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, j = it & 0xffff;
  const int r0 = j * MP_TR, nrows = min(MP_TR, ecnt[e] - r0), off = eoff[e] + r0;
  const int fb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  auto wrow = [&](int r, const QW*& W) -> size_t {
    if constexpr (GU) { W = (r & 8) ? &w.up : &w.gate; return (size_t)e * FF + fb * 64 + 8 * (r >> 4) + (r & 7); }
    else { W = &w.down; return (size_t)e * E + fb * MP_WR + r; }
  };
  if (tid < MP_TR) {
    const int slot = tid < nrows ? elist[off + tid] : -1;
    sslot[tid] = slot;
    srow[tid] = slot < 0 ? -1 : (GU ? slot / TOPK : slot);
  }
  // 読みの受け持ち: q は行 tid >> 1 の 16 B（半分 tid & 1）、倍率は tid < 128 の行 tid の 4 B
  const QW* W0; const QW* W2;
  const size_t g0 = wrow(tid >> 1, W0), g2 = wrow(tid & 127, W2);
  const uint8_t* p0 = W0->q + g0 * (size_t)W0->q_rs;
  const uint8_t* p2 = W2->q + g2 * (size_t)W2->q_rs;
  if (tid < MP_WR) s2s[tid] = __ldg((const float*)W2->d + g2) * 0x1p14f;
  __syncthreads();  // srow
  auto ld = [&](int ks, int sb) {
    const int k0 = ks * MP_KS, gb = (k0 >> 8) * 144, qo = (k0 & 255) >> 1, so = (k0 & 255) >> 4;  // 256 要素 = q 128 B + 倍率 16 B
    uint8_t* d = Wr + sb * MP_WSTAGE;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(d + (tid >> 1) * MP_RB + (tid & 1) * 16)),
                 "l"(p0 + gb + qo + (tid & 1) * 16));
    if (tid < MP_WR)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(d + tid * MP_RB + 32)), "l"(p2 + gb + 128 + so));
    __half* xd = Xs + sb * (MP_TR * MP_KS);
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int i = tid + 256 * q, r = i >> 3, ch = i & 7, src = srow[r];
      const __half* xp = x16 + (size_t)(src < 0 ? 0 : src) * K + k0 + ch * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(xd + m16_sw(r, ch))), "l"(xp),
                   "r"(src < 0 ? 0 : 16));
    }
  };
  constexpr int WTV = 8 / WMV, NI = 8 / WMV, RPW = 128 / WMV, TPW = MP_TR / WTV, NT = TPW / 8;  // warp あたりの重みの行 RPW、トークン TPW
  const int wm = w8 % WMV, wt = w8 / WMV;
  const bool act = TPW * wt < nrows;
  float acc[NI][NT][4];
#pragma unroll
  for (int a = 0; a < NI; a++)
#pragma unroll
    for (int b = 0; b < NT; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
#pragma unroll
  for (int s = 0; s < MP_ST - 1; s++) {
    if (s < NKS) ld(s, s);
    t8_commit();
  }
  for (int ks = 0; ks < NKS; ks++) {
    t8_wait<MP_ST - 2>();
    __syncthreads();  // 段 ks が見える。段 (ks − 1) % ST の計算は終わった
    if (ks + MP_ST - 1 < NKS) ld(ks + MP_ST - 1, (ks + MP_ST - 1) % MP_ST);
    t8_commit();
    if (!act) continue;
    const int sb = ks % MP_ST;
    const uint8_t* Wst = Wr + sb * MP_WSTAGE;
    const __half* Xb = Xs + sb * (MP_TR * MP_KS);
#pragma unroll
    for (int kk = 0; kk < MP_KS / 16; kk++) {
      uint32_t b[NT / 2][4];
#pragma unroll
      for (int p = 0; p < NT / 2; p++) fg_ldsm4(b[p], Xb + m16_sw(TPW * wt + 16 * p + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1)));
#pragma unroll
      for (int i = 0; i < NI; i++) {
        const uint8_t* Wa = Wst + (RPW * wm + 16 * i + g) * MP_RB;
        const uint8_t* Wb = Wa + 8 * MP_RB;
        const uint2 qa = *(const uint2*)(Wa + 8 * kk), qb = *(const uint2*)(Wb + 8 * kk);
        const __half2 sa = __half2half2(__float2half_rn(fp8e4m3_dev(Wa[32 + kk]))), sbh = __half2half2(__float2half_rn(fp8e4m3_dev(Wb[32 + kk])));
        const uint32_t a0 = hmul2u(e2m1x2_h2((qa.x >> (8 * c)) & 0xffu), sa), a1 = hmul2u(e2m1x2_h2((qb.x >> (8 * c)) & 0xffu), sbh);
        const uint32_t a2 = hmul2u(e2m1x2_h2((qa.y >> (8 * c)) & 0xffu), sa), a3 = hmul2u(e2m1x2_h2((qb.y >> (8 * c)) & 0xffu), sbh);
#pragma unroll
        for (int p = 0; p < NT / 2; p++) {
          pf_mma(acc[i][2 * p], a0, a1, a2, a3, b[p][0], b[p][1]);
          pf_mma(acc[i][2 * p + 1], a0, a1, a2, a3, b[p][2], b[p][3]);
        }
      }
    }
  }
  if (!act) return;
#pragma unroll
  for (int i = 0; i < NI; i++) {
    const int ra = RPW * wm + 16 * i + g, rb = ra + 8;
    const float sa = s2s[ra], sb = s2s[rb];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const int tr = TPW * wt + 8 * nt + 2 * c + e2;
        if (tr >= nrows) continue;
        const int slot = sslot[tr];
        if constexpr (GU) {
          const float gt = acc[i][nt][e2] * sa, up = acc[i][nt][2 + e2] * sb;
          const int f = fb * 64 + 8 * ((RPW / 16) * wm + i) + g;  // 行 r の特徴 8·(r >> 4) + (r & 7)
          out[(size_t)slot * FF + f] = __float2half_rn(pf_sat16(siluf_(gt) * up));
        } else {
          const int tt = slot / TOPK, k = slot - tt * TOPK;
          __half* o = out + ((size_t)tt * TOPK + k) * E + fb * MP_WR;
          o[ra] = __float2half_rn(pf_sat16(acc[i][nt][e2] * sa));
          o[rb] = __float2half_rn(pf_sat16(acc[i][nt][2 + e2] * sb));
        }
      }
  }
}

inline void launch_moe16(const MoeW& w, const int* ecnt, const int* eoff, const int* elist, const int* items, int items_max, const int* eoff2,
                         const int* items2, int items_max2, const __half* x16, __half* h16, __half* part, cudaStream_t st) {
  static const int mode = getenv("SENKOU_M16_MODE") ? atoi(getenv("SENKOU_M16_MODE")) : 0;  // 調べる用（結果は壊れる）: 1 活性化を読まない 2 重みを読まない 3 mma なし
  static const int wr = getenv("SENKOU_M16_WR") ? atoi(getenv("SENKOU_M16_WR")) : 256;    // 0065: 1 ブロックの重みの行（前は 128）
  auto go = [&](auto gu, auto md, auto wrc) {
    constexpr bool G = decltype(gu)::value; constexpr int MD = decltype(md)::value, W_ = decltype(wrc)::value;
    constexpr int sm = 2 * (W_ + M16_TR) * M16_KS * 2;
    static bool prep = false;
    if (!prep) { smem_prepare((const void*)k_moe16<G, MD, W_>, sm, "k_moe16"); prep = true; }
    static const bool m16r = !getenv("SENKOU_M16R") || atoi(getenv("SENKOU_M16R")) != 0;  // 0067 wave3
    if (G && MD == 0 && W_ == 256 && m16r) {
      static bool prepr = false;
      if (!prepr) { smem_prepare((const void*)k_moe16r, sm, "k_moe16r"); prepr = true; }
      k_moe16r<<<dim3(2 * FF / W_, items_max), 256, sm, st>>>(w, ecnt, eoff, elist, items, x16, h16);
    } else if (G) k_moe16<G, MD, W_><<<dim3(2 * FF / W_, items_max), 256, sm, st>>>(w, ecnt, eoff, elist, items, x16, h16);
    else k_moe16<G, MD, W_><<<dim3(E / W_, items_max2), 256, sm, st>>>(w, ecnt, eoff2, elist, items2, h16, part);
  };
  using T_ = std::true_type; using F_ = std::false_type;
  using C0 = std::integral_constant<int, 0>; using W1 = std::integral_constant<int, 128>; using W2 = std::integral_constant<int, 256>;
  // 0065: k_moe16p は 32K の prefill で gate/up 5.73〜5.77 / down 3.78〜3.80 ms（warp の並び 4 / 8）で、k_moe16 の WR 256（5.46 / 3.59）より遅い。
  // 既定は k_moe16 の WR 256（SENKOU_M16_WR=128 で前の形）、SENKOU_M16P=1 で k_moe16p（SENKOU_M16P_WM で warp の並び）
  static const bool pv = FAST16 && getenv("SENKOU_M16P") && atoi(getenv("SENKOU_M16P")) != 0;
  if (mode == 0 && pv) {
    static const int wmv = getenv("SENKOU_M16P_WM") ? atoi(getenv("SENKOU_M16P_WM")) : 8;
    auto gp = [&](auto wmc) {
      constexpr int WV = decltype(wmc)::value;
      static bool prep = false;
      if (!prep) { smem_prepare((const void*)k_moe16p<true, WV>, MP_SMEM, "k_moe16p"); smem_prepare((const void*)k_moe16p<false, WV>, MP_SMEM, "k_moe16p"); prep = true; }
      k_moe16p<true, WV><<<dim3(2 * FF / MP_WR, items_max), 256, MP_SMEM, st>>>(w, ecnt, eoff, elist, items, x16, h16);
      k_moe16p<false, WV><<<dim3(E / MP_WR, items_max2), 256, MP_SMEM, st>>>(w, ecnt, eoff2, elist, items2, h16, part);
    };
    if (wmv == 2) gp(std::integral_constant<int, 2>{});
    else if (wmv == 4) gp(std::integral_constant<int, 4>{});
    else gp(std::integral_constant<int, 8>{});
    return;
  }
  if (mode == 0) {
    if (wr == 128) { go(T_{}, C0{}, W1{}); go(F_{}, C0{}, W1{}); }
    else { go(T_{}, C0{}, W2{}); go(F_{}, C0{}, W2{}); }
  } else {
    switch (mode) {
      case 1: go(T_{}, std::integral_constant<int, 1>{}, W2{}); go(F_{}, std::integral_constant<int, 1>{}, W2{}); break;
      case 2: go(T_{}, std::integral_constant<int, 2>{}, W2{}); go(F_{}, std::integral_constant<int, 2>{}, W2{}); break;
      default: go(T_{}, std::integral_constant<int, 3>{}, W2{}); go(F_{}, std::integral_constant<int, 3>{}, W2{}); break;
    }
  }
}

// 0065: 使うエキスパートが少なく、1 つのエキスパートのトークンが数行のとき（まとめた decode の行モード、短い prefill）の MoE（k_moe16s<GU>）。
// k_moe16 は 1 ブロック = トークン 128 行 × 重み 128 行で、1 SM に 1 ブロック、K 64 ずつの重みのレジスタ先読みが 1 段だけ。
// 16 本の投機（本体 32 行、1 層で使うエキスパートは平均 69.5 個。SENKOU_ECNT_STAT）で読みが gate/up 約 120 GB/s、down 約 140 GB/s だった。
//  - 1 ブロック = (エキスパート e のトークン 16 行, 重み 128 行)。表は TR 16 の k_t8_scan<16>（gate/up と down で同じ表）
//  - NVFP4 の生のバイト（行あたり K 128 = 64 B + FP8 の倍率 8 B）を cp.async の 3 段で共有メモリへ。
//    mma の A 断片はそこから直接（1 バイト = 要素 2 個 → half2、× fp16(FP8 の倍率)。k_moe16 の展開と同じ値）
//  - 活性化は fp16 を cp.async で（16 行 × K 128、XOR の並び）。出力の倍率・活性化・書き方は k_moe16 と同じ
constexpr int MS_WR = 128, MS_KS = 128, MS_TR = 16, MS_ST = 3, MS_RB = 80;
constexpr int MS_WSTAGE = MS_WR * MS_RB, MS_XSTAGE = MS_TR * MS_KS * 2;
constexpr int MS_SMEM = MS_ST * (MS_WSTAGE + MS_XSTAGE);  // 43 KB（1 SM に 2 ブロック）
__device__ __forceinline__ int ms_xsw(int r, int ch) { return r * MS_KS + ((ch ^ (r & 7)) << 3); }  // 行 256 B、16 B のかたまり 16 個

template <bool GU>
__global__ void __launch_bounds__(256, 2) k_moe16s(const MoeW w, const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist,
                                                   const int* __restrict__ items, const __half* __restrict__ x16, __half* __restrict__ out) {
  extern __shared__ __align__(16) uint8_t mssm[];
  uint8_t* Wr = mssm;                                   // [ST][WR][RB]
  __half* Xs = (__half*)(mssm + MS_ST * MS_WSTAGE);      // [ST][TR][KS]
  __shared__ int srow[MS_TR], sslot[MS_TR];
  __shared__ float s2s[MS_WR];
  constexpr int K = GU ? E : FF, NKS = K / MS_KS;
  static_assert(K % MS_KS == 0, "K は 128 の倍数");
  if ((int)blockIdx.y >= eoff[NEXP]) return;
  const int it = items[blockIdx.y], e = it >> 16, j = it & 0xffff;
  const int r0 = j * MS_TR, nrows = min(MS_TR, ecnt[e] - r0), off = eoff[e] + r0;
  const int fb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  auto wrow = [&](int r, const QW*& W) -> size_t {
    if constexpr (GU) { W = (r & 8) ? &w.up : &w.gate; return (size_t)e * FF + fb * 64 + 8 * (r >> 4) + (r & 7); }
    else { W = &w.down; return (size_t)e * E + fb * MS_WR + r; }
  };
  if (tid < MS_TR) {
    const int slot = tid < nrows ? elist[off + tid] : -1;
    sslot[tid] = slot;
    srow[tid] = slot < 0 ? -1 : (GU ? slot / TOPK : slot);
  }
  // 読みの受け持ち: q は行 tid >> 2 と + 64 の 16 B（かたまり tid & 3）、倍率は tid < 128 の行 tid の 8 B
  const QW* W0; const QW* W1; const QW* W2;
  const size_t g0 = wrow(tid >> 2, W0), g1 = wrow((tid >> 2) + 64, W1), g2 = wrow(tid & 127, W2);
  const uint8_t* p0 = W0->q + g0 * (size_t)W0->q_rs;
  const uint8_t* p1 = W1->q + g1 * (size_t)W1->q_rs;
  const uint8_t* p2 = W2->q + g2 * (size_t)W2->q_rs;
  if (tid < MS_WR) s2s[tid] = __ldg((const float*)W2->d + g2) * 0x1p14f;
  __syncthreads();  // srow
  const int xr = tid >> 4, xch = tid & 15, xsrc = srow[xr];
  const __half* xp = x16 + (size_t)(xsrc < 0 ? 0 : xsrc) * K + xch * 8;
  auto ld = [&](int ks, int sb) {
    const int k0 = ks * MS_KS, gb = (k0 >> 8) * 144, s0 = (k0 & 255) >> 5;  // 256 要素 = q 128 B + 倍率 16 B
    uint8_t* d = Wr + sb * MS_WSTAGE;
    const int ch = tid & 3;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(d + (tid >> 2) * MS_RB + ch * 16)), "l"(p0 + gb + (s0 + ch) * 16));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(d + ((tid >> 2) + 64) * MS_RB + ch * 16)), "l"(p1 + gb + (s0 + ch) * 16));
    if (tid < MS_WR)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned)__cvta_generic_to_shared(d + tid * MS_RB + 64)), "l"(p2 + gb + 128 + 2 * s0));
    __half* xd = Xs + sb * (MS_TR * MS_KS);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(xd + ms_xsw(xr, xch))), "l"(xp + k0),
                 "r"(xsrc < 0 ? 0 : 16));
  };
  float acc[2][4];
#pragma unroll
  for (int b = 0; b < 2; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
#pragma unroll
  for (int s = 0; s < MS_ST - 1; s++) {
    if (s < NKS) ld(s, s);
    t8_commit();
  }
  const int ra = 16 * w8 + g, rb = ra + 8;
  for (int ks = 0; ks < NKS; ks++) {
    t8_wait<MS_ST - 2>();
    __syncthreads();  // 段 ks が見える。段 (ks − 1) % ST の計算は終わった
    if (ks + MS_ST - 1 < NKS) ld(ks + MS_ST - 1, (ks + MS_ST - 1) % MS_ST);
    t8_commit();
    const int sb = ks % MS_ST;
    const uint8_t* Wa = Wr + sb * MS_WSTAGE + ra * MS_RB;
    const uint8_t* Wb = Wa + 8 * MS_RB;
    const __half* Xb = Xs + sb * (MS_TR * MS_KS);
#pragma unroll
    for (int kk = 0; kk < MS_KS / 16; kk++) {
      const uint2 qa = *(const uint2*)(Wa + 8 * kk), qb = *(const uint2*)(Wb + 8 * kk);
      const __half2 sa = __half2half2(__float2half_rn(fp8e4m3_dev(Wa[64 + kk]))), sbh = __half2half2(__float2half_rn(fp8e4m3_dev(Wb[64 + kk])));
      const uint32_t a0 = hmul2u(e2m1x2_h2((qa.x >> (8 * c)) & 0xffu), sa), a1 = hmul2u(e2m1x2_h2((qb.x >> (8 * c)) & 0xffu), sbh);
      const uint32_t a2 = hmul2u(e2m1x2_h2((qa.y >> (8 * c)) & 0xffu), sa), a3 = hmul2u(e2m1x2_h2((qb.y >> (8 * c)) & 0xffu), sbh);
      uint32_t b[4];
      fg_ldsm4(b, Xb + ms_xsw((lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1)));
      pf_mma(acc[0], a0, a1, a2, a3, b[0], b[1]);
      pf_mma(acc[1], a0, a1, a2, a3, b[2], b[3]);
    }
  }
  // acc[nt][q]: 重みの行 ra（q < 2）/ rb（q ≥ 2）、トークン行 8nt + 2c + (q & 1)
  const float sa = s2s[ra], sbv = s2s[rb];
#pragma unroll
  for (int nt = 0; nt < 2; nt++)
#pragma unroll
    for (int e2 = 0; e2 < 2; e2++) {
      const int tr = 8 * nt + 2 * c + e2;
      if (tr >= nrows) continue;
      const int slot = sslot[tr];
      if constexpr (GU) {
        const float gt = acc[nt][e2] * sa, up = acc[nt][2 + e2] * sbv;
        out[(size_t)slot * FF + fb * 64 + 8 * w8 + g] = __float2half_rn(pf_sat16(siluf_(gt) * up));
      } else {
        const int tt = slot / TOPK, k = slot - tt * TOPK;
        __half* o = out + ((size_t)tt * TOPK + k) * E + fb * MS_WR;
        o[ra] = __float2half_rn(pf_sat16(acc[nt][e2] * sa));
        o[rb] = __float2half_rn(pf_sat16(acc[nt][2 + e2] * sbv));
      }
    }
}

// 0065: k_moe16w（k_moe16s の次）。k_moe16s は 1 段 = 128 行 × K 128 で、行ごとの読みが 72 B（NVFP4 のかたまり 144 B の途中）から始まり
// 128 B の境界にそろわない。読みだけの計測で、128 B 境界にそろえた読みは 248 GB/s、144 B 刻みでは 184 GB/s（bench の bw5）。
// ここでは 1 段 = 板（16 行の組 SUBS 個 × K 全部）で、読みはそろった連続（GU: gate 8 行 9216 B + up 8 行、DN: 64 行 18432 B）。
//  - warp = (16 行の組 sub, NVFP4 のかたまり kp = 256 要素)。GU: 1 組 × 8 かたまり、DN: 4 組 × 2 かたまり
//  - X の B 断片はかたまり kp の分（16 × 2 × 2 = 64 個）をレジスタに置く（ブロックの間ずっと同じ）
//  - 板の終わりに warp の部分和（共有メモリ 8 KB）を固定の順で足し、行の倍率（始めに共有メモリへ）を掛けて書く
//  - 仕事の記録 rec[y] = {e, 行数, slot 16 個}（k_moe_rec）で、ブロックの始めの依存した読みを 1 回に
// 単体の計測（n 32 トークン、使うエキスパート 69）: gate/up + down 777 → 609 µs
constexpr int MW_REC = 18;
__global__ void k_moe_rec(const int* __restrict__ ecnt, const int* __restrict__ eoff, const int* __restrict__ elist, const int* __restrict__ items, int* __restrict__ rec) {
  const int y = blockIdx.x, t = threadIdx.x;  // 16 スレッド
  if (y >= eoff[NEXP]) return;
  const int it = items[y], e = it >> 16, j = it & 0xffff, r0 = j * MS_TR, nrows = min(MS_TR, ecnt[e] - r0), off = eoff[e] + r0;
  if (t == 0) { rec[y * MW_REC] = e; rec[y * MW_REC + 1] = nrows; }
  rec[y * MW_REC + 2 + t] = t < nrows ? elist[off + t] : -1;
}
template <bool GU, bool PAD = false> struct MWCfg {
  static constexpr int K = GU ? E : FF, NG = FAST16 ? K / 256 : 1, RBY = NG * 144;  // かたまりの数、行のバイト（80B の形では使わない）
  // 0067 wave2: 共有メモリの行に詰め物（前は RS = RBY + 16）を入れない。cp.async の書き先が 16 B ずつずれると、読みが 197 GB/s で
  // 頭打ちになる（詰め物なしなら 236、wave2/moelite）。バンクは 16 B の塊の通し番号 i を i ^ (行 & 7) に置いてずらす。
  // PAD = true は前の形（比べる用、SENKOU_MOE16W_PAD=1）。値はどちらも同じ（足す順は変えていない）
  static constexpr int CPR = RBY / 16, RS = PAD ? RBY + 16 : RBY;
  static constexpr int SUBS = 8 / NG, SLAB = 16 * SUBS, STB = SLAB * RS, ST = 2;
  static constexpr int NSL = 128 / SLAB;
  static constexpr int SMEM = ST * STB + 8 * 256 * 4;
  static_assert(!FAST16 || (K % 256 == 0 && 8 % NG == 0), "warp = 16 行の組 × かたまり");
  static_assert(!FAST16 || (SLAB * CPR) % 8 == 0, "塊の入れ替え i ^ (行 & 7) は 8 塊の組の中で閉じる");
};
template <bool GU, bool PAD = false>
__global__ void __launch_bounds__(256, 2) k_moe16w(const MoeW w, const int* __restrict__ eoff, const int* __restrict__ rec, const __half* __restrict__ x16,
                                                   __half* __restrict__ out) {
  using C = MWCfg<GU, PAD>;
  extern __shared__ __align__(16) uint8_t mwsm[];
  uint8_t* Wr = mwsm;                                 // [ST][STB]
  float* red = (float*)(mwsm + C::ST * C::STB);       // [8 warp][16 行 × 16 トークン]
  __shared__ int sslot[MS_TR];
  __shared__ float s2[128];                           // 行の scale2·2^14（GU: gate 64 + up 64、DN: 128 行）
  constexpr int K = C::K;
  // 0067 wave2: ブロックは仕事 y = blockIdx.y, + gridDim.y, … を順に（前は gridDim.y = 仕事の上限 272 で、使わない約 200 行ぶんのブロックが
  // 共有メモリの枠を取ってから終わっていた）。gridDim.y = 上限なら前と同じ 1 回
  const int fb = blockIdx.x, ny = eoff[NEXP];
  for (int y = blockIdx.y; y < ny; y += gridDim.y) {
  const int tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  const int e = rec[y * MW_REC], nrows = rec[y * MW_REC + 1];
  auto ld = [&](int s, int sb) {
    uint8_t* d = Wr + sb * C::STB;
    constexpr int NCH = C::SLAB * C::RBY / 16, CPR = C::CPR;
#pragma unroll
    for (int i0 = 0; i0 < NCH; i0 += 256) {
      const int i = i0 + tid;
      if (NCH % 256 == 0 || i < NCH) {
        const int r = i / CPR, cc = i - r * CPR;
        const uint8_t* src;
        if constexpr (GU) { const QW& W = r < 8 ? w.gate : w.up; src = W.q + ((size_t)e * FF + fb * 64 + 8 * s + (r & 7)) * (size_t)W.q_rs + cc * 16; }
        else src = w.down.q + ((size_t)e * E + fb * 128 + C::SLAB * s + r) * (size_t)w.down.q_rs + cc * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(PAD ? d + r * C::RS + cc * 16 : d + ((i ^ (r & 7)) << 4))), "l"(src));
      }
    }
  };
#pragma unroll
  for (int s = 0; s < C::ST - 1; s++) { if (s < C::NSL) ld(s, s); t8_commit(); }
  if (tid < MS_TR) sslot[tid] = rec[y * MW_REC + 2 + tid];
  if (tid < 128) {
    if constexpr (GU) s2[tid] = __ldg((const float*)(tid < 64 ? w.gate.d : w.up.d) + (size_t)e * FF + fb * 64 + (tid & 63)) * 0x1p14f;
    else s2[tid] = __ldg((const float*)w.down.d + (size_t)e * E + fb * 128 + tid) * 0x1p14f;
  }
  __syncthreads();  // sslot, s2
  const int sub = w8 / C::NG, kp = w8 % C::NG;
  uint32_t bx[16][2][2];  // B 断片: トークン行 8nt + g、K = kp·256 + 16kk + 2c（.. + 8）
#pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    const int slot = sslot[8 * nt + g];
    const __half* xr = x16 + (size_t)(slot < 0 ? 0 : (GU ? slot / TOPK : slot)) * K + kp * 256 + 2 * c;
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      bx[kk][nt][0] = slot < 0 ? 0u : __ldg((const unsigned*)(xr + 16 * kk));
      bx[kk][nt][1] = slot < 0 ? 0u : __ldg((const unsigned*)(xr + 16 * kk + 8));
    }
  }
  for (int s = 0; s < C::NSL; s++) {
    t8_wait<C::ST - 2>();
    __syncthreads();  // 段 s が見える。前の板の red の読みは終わった
    if (s + C::ST - 1 < C::NSL) ld(s + C::ST - 1, (s + C::ST - 1) % C::ST);
    t8_commit();
    // 行 16sub + g と + 8 の、かたまり kp の先頭の塊 ia, ib。塊 i は (i ^ g) << 4 に置いてある（行 & 7 = g）
    const uint8_t* Wst = Wr + (s % C::ST) * C::STB;
    const int ia = (16 * sub + g) * C::CPR + 9 * kp, ib = ia + 8 * C::CPR;
    const uint8_t* Ra = Wst + (16 * sub + g) * C::RS + kp * 144;  // PAD（前の形）
    const uint8_t* Rb = Ra + 8 * C::RS;
    float acc[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      const uint2 qa = PAD ? *(const uint2*)(Ra + 8 * kk) : *(const uint2*)(Wst + (((ia + (kk >> 1)) ^ g) << 4) + 8 * (kk & 1));
      const uint2 qb = PAD ? *(const uint2*)(Rb + 8 * kk) : *(const uint2*)(Wst + (((ib + (kk >> 1)) ^ g) << 4) + 8 * (kk & 1));
      const __half2 sah = __half2half2(__float2half_rn(fp8e4m3_dev(PAD ? Ra[128 + kk] : Wst[(((ia + 8) ^ g) << 4) + kk]))),
                    sbh = __half2half2(__float2half_rn(fp8e4m3_dev(PAD ? Rb[128 + kk] : Wst[(((ib + 8) ^ g) << 4) + kk])));
      const uint32_t a0 = hmul2u(e2m1x2_h2((qa.x >> (8 * c)) & 0xffu), sah), a1 = hmul2u(e2m1x2_h2((qb.x >> (8 * c)) & 0xffu), sbh);
      const uint32_t a2 = hmul2u(e2m1x2_h2((qa.y >> (8 * c)) & 0xffu), sah), a3 = hmul2u(e2m1x2_h2((qb.y >> (8 * c)) & 0xffu), sbh);
      pf_mma(acc[0], a0, a1, a2, a3, bx[kk][0][0], bx[kk][0][1]);
      pf_mma(acc[1], a0, a1, a2, a3, bx[kk][1][0], bx[kk][1][1]);
    }
    float* rr = red + w8 * 256;
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int q = 0; q < 4; q++) rr[(g + 8 * (q >> 1)) * 16 + 8 * nt + 2 * c + (q & 1)] = acc[nt][q];
    __syncthreads();
    if constexpr (GU) {  // 1 板 = 特徴 8 個（gate 行 i、up 行 8 + i）× トークン 16
      if (tid < 128) {
        const int i = tid >> 4, t = tid & 15;
        float gt = 0.f, upv = 0.f;
#pragma unroll
        for (int ww = 0; ww < 8; ww++) { gt += red[ww * 256 + i * 16 + t]; upv += red[ww * 256 + (8 + i) * 16 + t]; }
        if (t < nrows) {
          const int fl = 8 * s + i;
          out[(size_t)sslot[t] * FF + fb * 64 + fl] = __float2half_rn(pf_sat16(siluf_(gt * s2[fl]) * (upv * s2[64 + fl])));
        }
      }
    } else {  // 1 板 = 4 組 × 16 行 × トークン 16（1 スレッド 4 個）。組 q の 2 かたまりを足す
#pragma unroll
      for (int q = 0; q < C::SUBS; q++) {
        const int r = tid >> 4, t = tid & 15;
        float v = 0.f;
#pragma unroll
        for (int kq = 0; kq < C::NG; kq++) v += red[(q * C::NG + kq) * 256 + tid];
        if (t < nrows) {
          const int rl = C::SLAB * s + 16 * q + r, slot = sslot[t], tt = slot / TOPK, k = slot - tt * TOPK;
          out[((size_t)tt * TOPK + k) * E + fb * 128 + rl] = __float2half_rn(pf_sat16(v * s2[rl]));
        }
      }
    }
  }
  __syncthreads();  // 次の仕事の sslot / s2 / 段の置き場を書く前に、この仕事の読みを終える
  }
}

// 表（TR 16。gate/up と down で同じ）と 2 本。n はトークン数。rec: 仕事の記録の置き場（pf_items_max(B)·18 個）
inline void launch_moe16s(const MoeW& w, const int* ecnt, const int* sel_e, int n, int* eoff, int* ecur, int* items, int* elist, int* rec, const __half* x16,
                          __half* h16, __half* part, cudaStream_t st) {
  static bool prepared = false;
  static const bool old = getenv("SENKOU_MOE16S_OLD") != nullptr;  // 比較用に k_moe16s
  if (!prepared) {
    smem_prepare((const void*)k_moe16s<true>, MS_SMEM, "k_moe16s");
    smem_prepare((const void*)k_moe16s<false>, MS_SMEM, "k_moe16s");
    smem_prepare((const void*)k_moe16w<true>, MWCfg<true>::SMEM, "k_moe16w");
    smem_prepare((const void*)k_moe16w<false>, MWCfg<false>::SMEM, "k_moe16w");
    smem_prepare((const void*)k_moe16w<true, true>, MWCfg<true, true>::SMEM, "k_moe16w pad");
    smem_prepare((const void*)k_moe16w<false, true>, MWCfg<false, true>::SMEM, "k_moe16w pad");
    prepared = true;
  }
  k_t8_scan<MS_TR><<<1, NEXP, 0, st>>>(ecnt, eoff, ecur, items);
  k_pf_fill<<<(n * TOPK + 255) / 256, 256, 0, st>>>(sel_e, n * TOPK, ecur, elist);
  const int im = t8_items_max(n * TOPK, MS_TR);
  if (old || !FAST16) {
    k_moe16s<true><<<dim3(2 * FF / MS_WR, im), 256, MS_SMEM, st>>>(w, ecnt, eoff, elist, items, x16, h16);
    k_moe16s<false><<<dim3(E / MS_WR, im), 256, MS_SMEM, st>>>(w, ecnt, eoff, elist, items, h16, part);
    return;
  }
  k_moe_rec<<<im, MS_TR, 0, st>>>(ecnt, eoff, elist, items, rec);
  // 0067 wave2: SENKOU_MOE16W_P=1 なら常駐できるブロック数ぶんだけ起動して仕事を回す（既定は前の im 行）
  static const int pmode = getenv("SENKOU_MOE16W_P") ? atoi(getenv("SENKOU_MOE16W_P")) : 0;  // 既定は前の形（仕事を回す形は単体で 1% 遅かった）
  static int cap_gu = 0, cap_dn = 0;
  if (!cap_gu) {
    cap_gu = occ_blocks((const void*)k_moe16w<true>, 256, MWCfg<true>::SMEM) * n_sm();
    cap_dn = occ_blocks((const void*)k_moe16w<false>, 256, MWCfg<false>::SMEM) * n_sm();
  }
  const int pg = pmode ? std::min(im, std::max(1, cap_gu / (2 * FF / 128))) : im, pd = pmode ? std::min(im, std::max(1, cap_dn / (E / 128))) : im;
  static const bool pad = getenv("SENKOU_MOE16W_PAD") && atoi(getenv("SENKOU_MOE16W_PAD")) != 0;  // 0067 wave2: 前の共有メモリの形（比べる用）
  if (pad) {
    k_moe16w<true, true><<<dim3(2 * FF / 128, pg), 256, MWCfg<true, true>::SMEM, st>>>(w, eoff, rec, x16, h16);
    k_moe16w<false, true><<<dim3(E / 128, pd), 256, MWCfg<false, true>::SMEM, st>>>(w, eoff, rec, h16, part);
    return;
  }
  k_moe16w<true><<<dim3(2 * FF / 128, pg), 256, MWCfg<true>::SMEM, st>>>(w, eoff, rec, x16, h16);
  k_moe16w<false><<<dim3(E / 128, pd), 256, MWCfg<false>::SMEM, st>>>(w, eoff, rec, h16, part);
}


// ================================================================ 0068 Phase 3B: prefill の HC の改良版（hc_fused.cuh は今回の作業範囲の外なので、ここに置く）
// k_hc_upmix16x = k_hc_upmix16<XH = true> の mix（後段）だけを変えたもの。前の形は warp が 1 トークンずつ、ストリーム 4 本の xh を 64 B ずつ
// 読んでから掛けていて（読みが直列）、120K で 2.16 s（mma の 16%、帯域の 4 割）だった。ここでは各スレッドが (トークン tid / 4, k の 8 個 = 16 B) の
// xh 4 本を GEMM の前に読み始め（レジスタ 16 個）、後段で 8 個ずつまとめて書く。GEMM・gate の置き場・足す順（c = 0..3）・式は前と同じで、値はビット一致。
// SENKOU_HCUPX=0 で前の k_hc_upmix16
__global__ void __launch_bounds__(256, 2) k_hc_upmix16x(const __half* __restrict__ lo16, const __half* __restrict__ Wup, const __half* __restrict__ xh, int n,
                                                        float* __restrict__ mixed, __half* __restrict__ mixed16) {
  extern __shared__ __align__(16) uint8_t husm[];
  __half* As = (__half*)husm;                    // [2][64][64]
  __half* Bs = As + 2 * HU_TT * HU_KS;           // [2][128][64]
  const int t0 = blockIdx.x * HU_TT, k0 = blockIdx.y * HU_KW, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int nt = min(HU_TT, n - t0);
  auto ld = [&](int ks, int buf) {
    __half* A = As + buf * HU_TT * HU_KS;
    __half* B = Bs + buf * HU_NC * HU_KS;
    for (int i = tid; i < (HU_TT + HU_NC) * 8; i += 256) {
      const int r = i >> 3, ch = i & 7;
      const bool isA = r < HU_TT;
      const int rr = isA ? r : r - HU_TT;
      bool ok = true;
      const __half* src;
      if (isA) { ok = rr < nt; src = lo16 + (size_t)(t0 + (ok ? rr : 0)) * LR + ks * HU_KS + ch * 8; }
      else { const int cc = rr / HU_KW, kk = rr - cc * HU_KW; src = Wup + (size_t)(cc * E + k0 + kk) * LR + ks * HU_KS + ch * 8; }
      const unsigned d = (unsigned)__cvta_generic_to_shared((isA ? A : B) + hu_sw(rr, ch));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    t8_commit();
  };
  // 後段の受け持ち: トークン ml = tid >> 2、k = k0 + 8·(tid & 3) .. + 7。xh 4 本（16 B ずつ）を先に読む
  const int ml = tid >> 2, mq = tid & 3;
  uint4 xv[HC];
  if (ml < nt) {
#pragma unroll
    for (int cc = 0; cc < HC; cc++) xv[cc] = __ldcs((const uint4*)(xh + (size_t)(t0 + ml) * HCD + cc * E + k0 + 8 * mq));
  }
  const int rg = w & 3, nh = w >> 2;
  float acc[8][4];
#pragma unroll
  for (int a = 0; a < 8; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
  constexpr int NKS = LR / HU_KS;
  ld(0, 0);
  for (int ks = 0; ks < NKS; ks++) {
    const int buf = ks & 1;
    t8_wait<0>();
    __syncthreads();
    if (ks + 1 < NKS) ld(ks + 1, buf ^ 1);
    const __half* A = As + buf * HU_TT * HU_KS;
    const __half* B = Bs + buf * HU_NC * HU_KS;
#pragma unroll
    for (int kk = 0; kk < HU_KS / 16; kk++) {
      uint32_t a[4];
      fg_ldsm4(a, A + hu_sw(16 * rg + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
      for (int p = 0; p < 4; p++) {
        uint32_t b[4];
        fg_ldsm4(b, B + hu_sw(64 * nh + 16 * p + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1)));
        pf_mma(acc[2 * p], a[0], a[1], a[2], a[3], b[0], b[1]);
        pf_mma(acc[2 * p + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
  }
  t8_wait<0>();
  __syncthreads();
  float* G = (float*)husm;  // [64][128 + 4]（k_hc_upmix16 と同じ）
  constexpr int GLD = HU_NC + 4;
  const int g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int a = 0; a < 8; a++)
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int tl = 16 * rg + g + 8 * hr, col = 64 * nh + 8 * a + 2 * c;
      *(float2*)(G + tl * GLD + col) = make_float2(acc[a][2 * hr], acc[a][2 * hr + 1]);
    }
  __syncthreads();
  if (ml >= nt) return;
  const int t = t0 + ml;
  float m[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    float a = 0.f;
#pragma unroll
    for (int cc = 0; cc < HC; cc++) {
      const float x = __half2float(reinterpret_cast<const __half*>(&xv[cc])[j]);
      a += x * sigmoidf_(G[ml * GLD + cc * HU_KW + 8 * mq + j]);
    }
    m[j] = a * (1.0f / HC);
  }
  const size_t o = (size_t)t * E + k0 + 8 * mq;
  if (mixed) {
    *(float4*)(mixed + o) = make_float4(m[0], m[1], m[2], m[3]);
    *(float4*)(mixed + o + 4) = make_float4(m[4], m[5], m[6], m[7]);
  }
  uint4 hv;
  __half* hp = reinterpret_cast<__half*>(&hv);
#pragma unroll
  for (int j = 0; j < 8; j++) hp[j] = __float2half_rn(pf_sat16(m[j]));
  *(uint4*)(mixed16 + o) = hv;
}

// k_hc_dn16x<PD> = k_hc_dn16<XH = true, MB = 2> に、PD かたまり先の xh の行を L2 へ先に頼む（prefetch.global.L2）を足したもの。
// xh の読み（行 64 B、行の間隔 16 KB）は 2 段の cp.async だけでは隠れず、8K の塊 1 回 1.15 ms（読みの下限 0.56、mma の下限 0.31）だった。
// 計算・足す順は前と同じでビット一致。SENKOU_HCDNX=PD（0 で前の k_hc_dn16）
template <int PD>
__global__ void __launch_bounds__(256, 2) k_hc_dn16x(const __half* __restrict__ xh, const __half* __restrict__ W, int n, __half* __restrict__ lo16,
                                                     float* __restrict__ inj) {
  __shared__ __align__(16) __half As[2][HD_ASL];
  __shared__ __align__(16) __half Bs[2][HD_BSL];
  const int t0 = blockIdx.x * HD_TT, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int nt = min(HD_TT, n - t0);
  constexpr int NKS = HCD / HD_KS;
  const int ar = tid >> 2, ach = tid & 3;
  const __half* arow = xh + (size_t)(t0 + (ar < nt ? ar : 0)) * HCD;
  auto ldb = [&](int ks, int buf) {
    for (int i = tid; i < HD_NP * 4; i += 256) {
      const int r = i >> 2, ch = i & 3;
      const bool ok = r < HD_N;
      const __half* src = W + (size_t)(ok ? r : 0) * HCD + ks * HD_KS + ch * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(&Bs[buf][hd_sw(r, ch)]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    {
      const bool ok = ar < nt;
      const __half* src = arow + ks * HD_KS + ach * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(&As[buf][hd_sw(ar, ach)]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
      if (PD > 0 && ach == 0 && ok && ks + PD < NKS && ((ks + PD) & 1) == 0)  // 2 かたまり = 128 B の線を 1 回
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(arow + (ks + PD) * HD_KS));
    }
    t8_commit();
  };
  if (PD > 0 && ach == 0 && ar < nt) {  // 最初の PD かたまり
#pragma unroll
    for (int q = 0; q < PD; q += 2) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(arow + q * HD_KS));
  }
  float acc[17][4];
#pragma unroll
  for (int a = 0; a < 17; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
  const int rg = w & 3, nh = w >> 2;
  ldb(0, 0);
  for (int ks = 0; ks < NKS; ks++) {
    const int buf = ks & 1;
    t8_wait<0>();
    __syncthreads();
    if (ks + 1 < NKS) ldb(ks + 1, buf ^ 1);
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t a[4];
      fg_ldsm4(a, &As[buf][hd_sw(16 * rg + (lane & 15), 2 * kk + (lane >> 4))]);
#pragma unroll
      for (int p = 0; p < 8; p++) {
        uint32_t b[4];
        const int nr = 136 * nh + 16 * p + (lane & 7) + 8 * (lane >> 4);
        fg_ldsm4(b, &Bs[buf][hd_sw(nr, 2 * kk + ((lane >> 3) & 1))]);
        pf_mma(acc[2 * p], a[0], a[1], a[2], a[3], b[0], b[1]);
        pf_mma(acc[2 * p + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
      {
        const __half* bp = &Bs[buf][hd_sw(136 * nh + 128 + g, 2 * kk) + 2 * c];
        const __half* bq = &Bs[buf][hd_sw(136 * nh + 128 + g, 2 * kk + 1) + 2 * c];
        pf_mma(acc[16], a[0], a[1], a[2], a[3], *(const uint32_t*)bp, *(const uint32_t*)bq);
      }
    }
  }
#pragma unroll
  for (int a = 0; a < 17; a++)
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int tl = 16 * rg + g + 8 * hr;
      if (tl >= nt) continue;
      const int t = t0 + tl;
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int o = 136 * nh + 8 * a + 2 * c + e;
        const float v = acc[a][2 * hr + e];
        if (o < LR) lo16[(size_t)t * LR + o] = __float2half_rn(pf_sat16(siluf_(v * (1.0f / HC))));
        else if (o < HD_N) inj[t * HC + (o - LR)] = v;
      }
    }
}


// 0068 Phase 3B: 長い prefill の HC（行モードでなく、xh がある、K を分けない）を k_hc_dn16<true, 2> + k_hc_upmix16x で。それ以外は launch_hc_fused。
// SENKOU_HCUPX=0 で前の launch_hc_fused（k_hc_upmix16）。SENKOU_HCDNX=PD（既定 0）で dn も xh の L2 先読みつきの k_hc_dn16x<PD>
inline bool hc_upx_on() { static const bool on = !getenv("SENKOU_HCUPX") || atoi(getenv("SENKOU_HCUPX")) != 0; return on; }
inline void launch_hc_fused3b(const float* res, const __half* xh, const float* wn, const __half* Wdn, const __half* Wup, int n, float* rs, __half* lo16,
                              float* inj, float* mixed, __half* mixed16, cudaStream_t st, float* part = nullptr, __half* xh_tmp = nullptr) {
  const int nb = (n + HD_TT - 1) / HD_TT;
  const bool split = part && nb < 16;
  static const int dn_mb = getenv("SENKOU_HCDN_MB") ? atoi(getenv("SENKOU_HCDN_MB")) : 2;
  if (!FAST16 || !xh || split || dn_mb != 2 || !hc_upx_on() || (part && n <= HR_NMAX && hc_rows_on())) {
    launch_hc_fused(res, xh, wn, Wdn, Wup, n, rs, lo16, inj, mixed, mixed16, st, part, xh_tmp);
    return;
  }
  static bool prepared = false;
  if (!prepared) { smem_prepare((const void*)k_hc_upmix16x, HU_SMEM, "k_hc_upmix16x"); prepared = true; }
  static const int pd = getenv("SENKOU_HCDNX") ? atoi(getenv("SENKOU_HCDNX")) : 0;
  if (pd >= 8) k_hc_dn16x<8><<<nb, 256, 0, st>>>(xh, Wdn, n, lo16, inj);
  else if (pd > 0) k_hc_dn16x<4><<<nb, 256, 0, st>>>(xh, Wdn, n, lo16, inj);
  else k_hc_dn16<true, 2><<<nb, 256, 0, st>>>(res, xh, wn, Wdn, n, rs, lo16, inj, nullptr);
  k_hc_upmix16x<<<dim3(nb, E / HU_KW), 256, HU_SMEM, st>>>(lo16, Wup, xh, n, mixed, mixed16);
}

}  // namespace senkou
