// 0064: 高速モードの prefill の HC（hyper-connection の前半: norm → down / inject → act → up → mix）を 2 本の kernel に。
// 前（pf_hc16）は norm16 → cuBLAS → act16 → cuBLAS（gate を fp16 で書く）→ mix16 の 5 本で、1 トークン約 120 KB を読み書きしていた
// （res の fp32 32 KB を読み、xh16 16 KB を書いて 2 回読み、gate16 16 KB を書いて読む）。ここでは
//  - k_hc_dn16: res を直接読み、ストリームごとの rs を出し、fp16((res·rs)·wn) を共有メモリで作って down | inject（260 行）とテンソルコアで掛け、
//    lo16 = fp16(silu(v / HC)) と inj を書く（xh16 / hcp を作らない）
//  - k_hc_upmix16: lo16 × up（列 = ストリーム c の k0..k0+31）をテンソルコアで、gate を共有メモリに置き、
//    mixed = mean_c(((res·rs)·wn)·sigmoid(gate)) を fp32 と fp16 で書く（gate16 を作らない。x も gate も fp32 のまま掛ける）
// 足す順は前と違う。値は fp16 のテンソルコアの丸めの範囲で前と同じ（senkou_35b の SENKOU_HC_CHECK で比べる）
#pragma once
#include "fa_sparse.cuh"

namespace senkou {

// ---- k_hc_dn16: ブロック = 64 トークン、8 warp（行 16·(w & 3)、列の半分 w >> 2 = 136 列 = n タイル 17 個）
constexpr int HD_TT = 64, HD_KS = 32, HD_N = LR + HC, HD_NP = 272;  // 出力 260 列を 272 に
constexpr int HD_ASL = HD_TT * HD_KS, HD_BSL = HD_NP * HD_KS;        // half の数
static_assert(!FAST16 || (LR == 256 && HC == 4 && HCD % HD_KS == 0 && E % HD_KS == 0), "k_hc_dn16 は LR 256");
// 行 64 B（16 B のかたまり 4 個）。行 r のかたまり ch を (r >> 1) & 3 で XOR（ldmatrix の 8 行が別のバンク）
__device__ __forceinline__ int hd_sw(int r, int ch) { return r * HD_KS + ((ch ^ ((r >> 1) & 3)) << 3); }

// XH = true: 前の合わせ（k_comb_xh）が書いた xh = fp16((res·rs)·wn) [t][HCD] を A にそのまま使う（res を読まない。rs も書かない）
template <bool XH, int MB = 1>
__global__ void __launch_bounds__(256, MB) k_hc_dn16(const float* __restrict__ res, const __half* __restrict__ xh, const float* __restrict__ wn,
                                                     const __half* __restrict__ W, int n, float* __restrict__ rs_out, __half* __restrict__ lo16,
                                                     float* __restrict__ inj, float* __restrict__ part) {
  // part != nullptr: K を gridDim.y 等分した部分和を part[y][t][HD_N] に書く（行の少ないまとめた decode。k_hc_dn_fin が足して act）
  __shared__ __align__(16) __half As[2][HD_ASL];
  __shared__ __align__(16) __half Bs[2][HD_BSL];
  __shared__ float s_rs[HD_TT][HC];
  const int t0 = blockIdx.x * HD_TT, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int nt = min(HD_TT, n - t0);
  // 1) rs: warp w がトークン 8w..8w+7 の 4 ストリーム
  if (!XH)
  for (int r = 0; r < 8; r++) {
    const int tl = 8 * w + r;
#pragma unroll
    for (int cc = 0; cc < HC; cc++) {
      float ss = 0.f;
      if (tl < nt) {
        const float4* p = (const float4*)(res + ((size_t)(t0 + tl) * HC + cc) * E);
#pragma unroll 4
        for (int i = lane; i < E / 4; i += 32) { const float4 v = p[i]; ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
      }
      ss = warp_sum(ss);
      if (lane == 0) {
        const float rv = 1.0f / sqrtf(ss / (float)E + EPS);
        s_rs[tl][cc] = rv;
        if (tl < nt && blockIdx.y == 0) rs_out[(t0 + tl) * HC + cc] = rv;
      }
    }
  }
  __syncthreads();
  // 2) A のかたまり: 64 トークン × 32 k（fp32 2048 個 = float4 512 個、1 スレッド 2 個）を (res·rs)·wn の fp16 に
  float4 ra[2];
  auto lda = [&](int ks) {
    if (XH) return;
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int i = tid + e * 256, tl = i >> 3, c4 = i & 7;
      ra[e] = tl < nt ? *(const float4*)(res + (size_t)(t0 + tl) * HCD + ks * HD_KS + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  auto sta = [&](int ks, int buf) {
    if (XH) return;
    const int kg = ks * HD_KS, cc = kg / E;
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int i = tid + e * 256, tl = i >> 3, c4 = i & 7;
      const float rv = s_rs[tl][cc];
      const float4 wv = ldg4f(wn + kg + c4 * 4);
      const float4 v = ra[e];
      f16_st4(&As[buf][hd_sw(tl, c4 >> 1) + (c4 & 1) * 4], make_float4((v.x * rv) * wv.x, (v.y * rv) * wv.y, (v.z * rv) * wv.z, (v.w * rv) * wv.w));
    }
  };
  auto ldb = [&](int ks, int buf) {  // B: 272 行 × 32 k（16 B × 4 / 行）。260 行より後は 0
    for (int i = tid; i < HD_NP * 4; i += 256) {
      const int r = i >> 2, ch = i & 3;
      const bool ok = r < HD_N;
      const __half* src = W + (size_t)(ok ? r : 0) * HCD + ks * HD_KS + ch * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(&Bs[buf][hd_sw(r, ch)]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    if (XH) {  // A: 64 トークン × 32 k（16 B × 4 / 行）、1 スレッド 1 個
      const int r = tid >> 2, ch = tid & 3;
      const bool ok = r < nt;
      const __half* src = xh + (size_t)(t0 + (ok ? r : 0)) * HCD + ks * HD_KS + ch * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(&As[buf][hd_sw(r, ch)]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    t8_commit();
  };
  float acc[17][4];
#pragma unroll
  for (int a = 0; a < 17; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
  const int rg = w & 3, nh = w >> 2;
  constexpr int NKS = HCD / HD_KS;
  const int kper = NKS / gridDim.y, kb = blockIdx.y * kper, ke = kb + kper;
  lda(kb); ldb(kb, 0); sta(kb, 0);
  for (int ks = kb; ks < ke; ks++) {
    const int buf = (ks - kb) & 1;
    t8_wait<0>();
    __syncthreads();  // かたまり ks（A / B）が見える。前のかたまりの計算は終わった
    if (ks + 1 < ke) { lda(ks + 1); ldb(ks + 1, buf ^ 1); }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t a[4];
      fg_ldsm4(a, &As[buf][hd_sw(16 * rg + (lane & 15), 2 * kk + (lane >> 4))]);
#pragma unroll
      for (int p = 0; p < 8; p++) {  // n タイル 2p, 2p+1
        uint32_t b[4];
        const int nr = 136 * nh + 16 * p + (lane & 7) + 8 * (lane >> 4);
        fg_ldsm4(b, &Bs[buf][hd_sw(nr, 2 * kk + ((lane >> 3) & 1))]);
        pf_mma(acc[2 * p], a[0], a[1], a[2], a[3], b[0], b[1]);
        pf_mma(acc[2 * p + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
      {  // n タイル 16（列 136·nh + 128..135）
        const __half* bp = &Bs[buf][hd_sw(136 * nh + 128 + g, 2 * kk) + 2 * c];
        const __half* bq = &Bs[buf][hd_sw(136 * nh + 128 + g, 2 * kk + 1) + 2 * c];
        pf_mma(acc[16], a[0], a[1], a[2], a[3], *(const uint32_t*)bp, *(const uint32_t*)bq);
      }
    }
    if (ks + 1 < ke) sta(ks + 1, buf ^ 1);
  }
  if (part) {
#pragma unroll
    for (int a = 0; a < 17; a++)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int tl = 16 * rg + g + 8 * hr;
        if (tl >= nt) continue;
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int o = 136 * nh + 8 * a + 2 * c + e;
          if (o < HD_N) part[((size_t)blockIdx.y * n + t0 + tl) * HD_N + o] = acc[a][2 * hr + e];
        }
      }
    return;
  }
  // 3) act: 列 o < 256 → lo16、256..259 → inj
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

// ---- k_hc_upmix16: ブロック = (64 トークン, k0 = 32·blockIdx.y)。列 j = c·32 + kk は up の行 c·E + k0 + kk。K = LR = 256 を 64 ずつ 4 回
constexpr int HU_TT = 64, HU_KW = 32, HU_NC = HC * HU_KW, HU_KS = 64;  // 128 列
__device__ __forceinline__ int hu_sw(int r, int ch) { return r * HU_KS + ((ch ^ (r & 7)) << 3); }  // 行 128 B
constexpr int HU_SMEM = 2 * (HU_TT + HU_NC) * HU_KS * 2;  // 48 KB
static_assert(HU_SMEM >= HU_TT * HU_NC * 4, "gate の置き場（fp32 64 × 128）が入る");

template <bool XH>
__global__ void __launch_bounds__(256, 2) k_hc_upmix16(const __half* __restrict__ lo16, const __half* __restrict__ Wup, const float* __restrict__ res,
                                                        const __half* __restrict__ xh, const float* __restrict__ rs, const float* __restrict__ wn, int n, float* __restrict__ mixed,
                                                        __half* __restrict__ mixed16) {
  extern __shared__ __align__(16) uint8_t husm[];
  __half* As = (__half*)husm;                    // [2][64][64]
  __half* Bs = As + 2 * HU_TT * HU_KS;           // [2][128][64]
  const int t0 = blockIdx.x * HU_TT, k0 = blockIdx.y * HU_KW, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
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
  float* G = (float*)husm;  // [64][128 + 4]
  constexpr int GLD = HU_NC + 4;
#pragma unroll
  for (int a = 0; a < 8; a++)
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int tl = 16 * rg + g + 8 * hr, col = 64 * nh + 8 * a + 2 * c;
      *(float2*)(G + tl * GLD + col) = make_float2(acc[a][2 * hr], acc[a][2 * hr + 1]);
    }
  __syncthreads();
  // mix: スレッドの kk = lane、トークン tl = w + 8·i
  const int kk = lane, k = k0 + kk;
  float wv[HC];
#pragma unroll
  for (int cc = 0; cc < HC; cc++) wv[cc] = wn[cc * E + k];
  for (int tl = w; tl < nt; tl += 8) {
    const int t = t0 + tl;
    float a = 0.f;
#pragma unroll
    for (int cc = 0; cc < HC; cc++) {
      const float x = XH ? __half2float(xh[(size_t)t * HCD + cc * E + k]) : (res[((size_t)t * HC + cc) * E + k] * rs[t * HC + cc]) * wv[cc];
      a += x * sigmoidf_(G[tl * GLD + cc * HU_KW + kk]);
    }
    const float m = a * (1.0f / HC);
    if (mixed) mixed[(size_t)t * E + k] = m;  // 0066: fp32 を読む人がいないときは nullptr（1 トークン 8 KB の書き込みを省く）
    mixed16[(size_t)t * E + k] = __float2half_rn(pf_sat16(m));
  }
}
static_assert(HU_TT * (HU_NC + 4) * 4 <= HU_SMEM, "G fits");

// split-K の部分和を足して act（k_hc_dn16 の 3) と同じ）
__global__ void k_hc_dn_fin(const float* __restrict__ part, int S, int n, __half* __restrict__ lo16, float* __restrict__ inj) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * HD_N; i += gridDim.x * blockDim.x) {
    const int t = i / HD_N, o = i - t * HD_N;
    float v = 0.f;
    for (int s = 0; s < S; s++) v += part[(size_t)s * n * HD_N + i];
    if (o < LR) lo16[(size_t)t * LR + o] = __float2half_rn(pf_sat16(siluf_(v * (1.0f / HC))));
    else inj[t * HC + (o - LR)] = v;
  }
}
constexpr int HD_SPLIT = 32;  // 行の少ないとき（ブロック 64 行が 16 個未満）の K の分け方。部分和の場所は HD_SPLIT·n·HD_N 個

// ---- 0067 wave2: 行モード（まとめた decode、n ≤ 48 行）の HC。k_hc_dn16 は 32 ブロック（48 SM に足りない）で、1 段の読みが
// 272 行 × 64 B（行の間隔 16 KB）、k_hc_upmix16 は 1 ブロック 4 段の 2 段パイプラインで、どちらも 88 / 139 GB/s だった。
// ここでは重みを共有メモリを通さずに mma の A 断片へ直接読む: warp = 重み 16 行、レーン (g, c) は行 g と g + 8 の
// 物理 k = 64jj + 16c .. +15（32 B、ldg32）を jj = 0..3 で読む（命令ごとに 8 行 × 128 B）。8 half のかたまり p = 64jj + 16c + 8hh ごとに
// mma 2 回: k の枠 2c, 2c+1, 2c+8, 2c+9 ↔ 物理 p + 4m + {0,1,2,3}（m = 0, 1）。x も同じ入れ替えで読む
// （x の p .. p+7 を 16 B で 1 回。prefill.cuh の pf_mma の上の注記と同じ形）。全部の読みを最初に出すので、1 起動で重み全体が
// 1 回の波で流れる。値は fp16 × fp16 の fp32 和で前と同じ精度（足す順だけ違う）
constexpr int HR_NMAX = 48, HR_KC = 256, HR_NSPLIT = HCD / HR_KC, HR_XLD = HR_KC + 8;  // x の行 528 B（≡ 16 mod 128: 16 B 読みの衝突なし）
static_assert(!FAST16 || HR_NSPLIT == HD_SPLIT, "部分和の置き場（HD_SPLIT·n·HD_N）を共有");
// x の行 [rows][HR_KC] を Xs（行 HR_XLD half）へ。t ≥ n は 0
__device__ __forceinline__ void hr_stage_x(__half* Xs, int rows, const __half* __restrict__ src, size_t ld, int n) {
  for (int i = threadIdx.x; i < rows * (HR_KC / 8); i += blockDim.x) {
    const int r = i / (HR_KC / 8), ch = i - r * (HR_KC / 8);
    const bool ok = r < n;
    const __half* p = src + (size_t)(ok ? r : 0) * ld + ch * 8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(Xs + r * HR_XLD + ch * 8)), "l"(p), "r"(ok ? 16 : 0));
  }
  t8_commit();
}
// A（行 g / g + 8 の 256 k）と x（Xs の 8nt + g 行）で acc[nt] に。wa / wb は 16 B × 8（j = 2jj + hh: 物理 64jj + 16c + 8hh）
template <int NT>
__device__ __forceinline__ void hr_mma(float (&acc)[NT][4], const uint4 (&wa)[8], const uint4 (&wb)[8], const __half* Xs, int g, int c) {
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const uint4 xb = *(const uint4*)(Xs + (8 * nt + g) * HR_XLD + 64 * (j >> 1) + 16 * c + 8 * (j & 1));
      pf_mma(acc[nt], wa[j].x, wb[j].x, wa[j].y, wb[j].y, xb.x, xb.y);
      pf_mma(acc[nt], wa[j].z, wb[j].z, wa[j].w, wb[j].w, xb.z, xb.w);
    }
}
// down | inject（260 行 × HCD）: ブロック = (K の 256 幅 blockIdx.x, 行の組 8 個 blockIdx.y)。組 16（行 256..259）は blockIdx.y = 2 の warp 0 だけ。
// 部分和を part[s][t][HD_N] へ（k_hc_dn_fin が s の順に足して act）
template <int NT>
__global__ void __launch_bounds__(256, 2) k_hc_dn_r(const __half* __restrict__ xh, const __half* __restrict__ W, int n, float* __restrict__ part) {
  __shared__ __align__(16) __half Xs[NT * 8 * HR_XLD];
  const int s = blockIdx.x, k0 = s * HR_KC, tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  const int rg = blockIdx.y * 8 + w8, r0 = 16 * rg + g, r1 = r0 + 8;
  uint4 wa[8], wb[8];
  {
    const bool o0 = r0 < HD_N, o1 = r1 < HD_N;
    const __half* p0 = W + (size_t)(o0 ? r0 : 0) * HCD + k0 + 16 * c;
    const __half* p1 = W + (size_t)(o1 ? r1 : 0) * HCD + k0 + 16 * c;
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const u4x2 va = o0 ? ldg32(p0 + 64 * jj) : u4x2{}, vb = o1 ? ldg32(p1 + 64 * jj) : u4x2{};
      wa[2 * jj] = va.a; wa[2 * jj + 1] = va.b; wb[2 * jj] = vb.a; wb[2 * jj + 1] = vb.b;
    }
  }
  hr_stage_x(Xs, NT * 8, xh + k0, HCD, n);
  t8_wait<0>();
  __syncthreads();
  if (rg * 16 >= HD_N) return;
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  hr_mma<NT>(acc, wa, wb, Xs, g, c);
  // acc[nt][q]: 重みの行 r0（q < 2）/ r1（q ≥ 2）、トークン 8nt + 2c + (q & 1)
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int t = 8 * nt + 2 * c + e;
      if (t >= n) continue;
      float* o = part + ((size_t)s * n + t) * HD_N;
      if (r0 < HD_N) o[r0] = acc[nt][e];
      if (r1 < HD_N) o[r1] = acc[nt][2 + e];
    }
}
// up（HC·E 行 × LR）と mix: warp = k 4 個 × ストリーム 4 本（16 行: 行 i → ストリーム i >> 2、k = kb + (i & 3)）。ブロック = 8 warp = k 32 個。
// mixed[t][k] = mean_c(xh[t][c·E + k]·sigmoid(gate))（足す順は c = 0..3 で k_hc_upmix16 と同じ）
template <int NT>
__global__ void __launch_bounds__(256, 2) k_hc_upmix_r(const __half* __restrict__ lo16, const __half* __restrict__ Wup, const __half* __restrict__ xh, int n,
                                                        float* __restrict__ mixed, __half* __restrict__ mixed16) {
  __shared__ __align__(16) __half Xs[NT * 8 * HR_XLD];
  const int tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  const int kb = (blockIdx.x * 8 + w8) * 4;
  const int s0 = g >> 2, kq = g & 3, k = kb + kq;  // 行 g: ストリーム s0、行 g + 8: ストリーム s0 + 2
  uint4 wa[8], wb[8];
  {
    const __half* p0 = Wup + (size_t)(s0 * E + k) * LR + 16 * c;
    const __half* p1 = Wup + (size_t)((s0 + 2) * E + k) * LR + 16 * c;
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const u4x2 va = ldg32(p0 + 64 * jj), vb = ldg32(p1 + 64 * jj);
      wa[2 * jj] = va.a; wa[2 * jj + 1] = va.b; wb[2 * jj] = vb.a; wb[2 * jj + 1] = vb.b;
    }
  }
  hr_stage_x(Xs, NT * 8, lo16, LR, n);
  t8_wait<0>();
  __syncthreads();
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  hr_mma<NT>(acc, wa, wb, Xs, g, c);
  // レーン (g, c) は (ストリーム s0 と s0 + 2, k) のトークン 8nt + 2c + e。相手のレーン g + 4（lane + 16）がストリーム s0 + 1 と s0 + 3
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int t = 8 * nt + 2 * c + e, tt = t < n ? t : 0;
      const float xa = __half2float(xh[(size_t)tt * HCD + s0 * E + k]), xb = __half2float(xh[(size_t)tt * HCD + (s0 + 2) * E + k]);
      const float ua = xa * sigmoidf_(acc[nt][e]), ub = xb * sigmoidf_(acc[nt][2 + e]);
      const float va = __shfl_xor_sync(0xffffffffu, ua, 16), vb = __shfl_xor_sync(0xffffffffu, ub, 16);
      if (g < 4 && t < n) {
        float a = 0.f;
        a += ua; a += va; a += ub; a += vb;  // ストリーム 0, 1, 2, 3 の順
        const float m = a * (1.0f / HC);
        if (mixed) mixed[(size_t)t * E + k] = m;
        mixed16[(size_t)t * E + k] = __float2half_rn(pf_sat16(m));
      }
    }
}
template <int NT>
inline void hc_rows_go(const __half* xh, const __half* Wdn, const __half* Wup, int n, __half* lo16, float* inj, float* mixed, __half* mixed16, float* part, cudaStream_t st) {
  k_hc_dn_r<NT><<<dim3(HR_NSPLIT, 3), 256, 0, st>>>(xh, Wdn, n, part);
  k_hc_dn_fin<<<(n * HD_N + 255) / 256, 256, 0, st>>>(part, HR_NSPLIT, n, lo16, inj);
  k_hc_upmix_r<NT><<<E / 32, 256, 0, st>>>(lo16, Wup, xh, n, mixed, mixed16);
}
inline bool hc_rows_on() { static const bool on = !getenv("SENKOU_HCR") || atoi(getenv("SENKOU_HCR")) != 0; return on; }
// xh != nullptr なら k_comb_xh が書いた xh を使う（res / rs は読まない）。part != nullptr かつ行が少なければ K を分ける
inline void launch_hc_fused(const float* res, const __half* xh, const float* wn, const __half* Wdn, const __half* Wup, int n, float* rs, __half* lo16,
                            float* inj, float* mixed, __half* mixed16, cudaStream_t st, float* part = nullptr, __half* xh_tmp = nullptr) {
  static bool prepared = false;
  if (!prepared) {
    smem_prepare((const void*)k_hc_upmix16<false>, HU_SMEM, "k_hc_upmix16");
    smem_prepare((const void*)k_hc_upmix16<true>, HU_SMEM, "k_hc_upmix16 xh");
    prepared = true;
  }
  // 0067 wave2: 行モード（n ≤ 48）は k_hc_dn_r / k_hc_upmix_r。xh がなければ（前の合わせが xh を書かなかった層）k_hc_norm16 で xh_tmp に作る
  if (FAST16 && part && n <= HR_NMAX && hc_rows_on() && (xh || xh_tmp)) {
    if (!xh) {
      k_hc_norm16<<<dim3(HC, n), 256, 0, st>>>(res, wn, rs, xh_tmp);
      xh = xh_tmp;
    }
    switch ((n + 7) / 8) {
      case 1: hc_rows_go<1>(xh, Wdn, Wup, n, lo16, inj, mixed, mixed16, part, st); break;
      case 2: hc_rows_go<2>(xh, Wdn, Wup, n, lo16, inj, mixed, mixed16, part, st); break;
      case 3: hc_rows_go<3>(xh, Wdn, Wup, n, lo16, inj, mixed, mixed16, part, st); break;
      case 4: hc_rows_go<4>(xh, Wdn, Wup, n, lo16, inj, mixed, mixed16, part, st); break;
      case 5: hc_rows_go<5>(xh, Wdn, Wup, n, lo16, inj, mixed, mixed16, part, st); break;
      default: hc_rows_go<6>(xh, Wdn, Wup, n, lo16, inj, mixed, mixed16, part, st); break;
    }
    return;
  }
  const int nb = (n + HD_TT - 1) / HD_TT, S = part && nb < 16 ? HD_SPLIT : 1;
  float* pp = S > 1 ? part : nullptr;
  const dim3 gd(nb, S), gu((n + HU_TT - 1) / HU_TT, E / HU_KW);
  // 0066: SM あたり 2 ブロック（128 レジスタ、退避なし）。32K の prefill で 1.22 → 1.07 ms / 回。SENKOU_HCDN_MB=1 で前の形
  static const int dn_mb = getenv("SENKOU_HCDN_MB") ? atoi(getenv("SENKOU_HCDN_MB")) : 2;
  if (xh && dn_mb == 2) k_hc_dn16<true, 2><<<gd, 256, 0, st>>>(res, xh, wn, Wdn, n, rs, lo16, inj, pp);
  else if (xh) k_hc_dn16<true><<<gd, 256, 0, st>>>(res, xh, wn, Wdn, n, rs, lo16, inj, pp);
  else k_hc_dn16<false><<<gd, 256, 0, st>>>(res, xh, wn, Wdn, n, rs, lo16, inj, pp);
  if (pp) k_hc_dn_fin<<<(n * HD_N + 255) / 256, 256, 0, st>>>(pp, S, n, lo16, inj);
  if (xh) k_hc_upmix16<true><<<gu, 256, HU_SMEM, st>>>(lo16, Wup, res, xh, rs, wn, n, mixed, mixed16);
  else k_hc_upmix16<false><<<gu, 256, HU_SMEM, st>>>(lo16, Wup, res, xh, rs, wn, n, mixed, mixed16);
}

// ---- k_comb_xh: 合わせ（res を更新）と、次の HC の norm を 1 本で。ブロック = トークン 1 個、256 スレッド（k = 4·tid と 1024 + 4·tid の float4）
// MODE 0 = k_pf_hccomb（res[c] += y·2σ(inj[c]/4)）、MODE 1 = k_moe_comb16（y = Σ_k part·w + ysh·σ(shg)）。res に書く値は各元のカーネルと同じ式・同じ順。
// 加えて rs[c] = 1/√(Σ res² / E + eps)（足す順は k_hc_norm16 と違う）と xh = fp16((res·rs)·wn)（= k_hc_norm16 の xh16）を書く。
// 次の HC は xh だけを読む（k_hc_dn16<true> / k_hc_upmix16<true>。res の fp32 を 3 回読む代わりに fp16 を 2 回）
static_assert(!FAST16 || (E == 2048 && HC == 4), "k_comb_xh は E 2048、HC 4");
template <int MODE>
__global__ void __launch_bounds__(256) k_comb_xh(float* __restrict__ res, const float* __restrict__ y, const float* __restrict__ inj,
                                                 const float* __restrict__ sel_w, const __half* __restrict__ part, const float* __restrict__ shg,
                                                 const float* __restrict__ wn, __half* __restrict__ xh) {
  __shared__ float red[8][HC];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  float wc[HC];
#pragma unroll
  for (int c = 0; c < HC; c++) wc[c] = sigmoidf_(inj[t * HC + c] * 0.25f) * 2.0f;
  float4 v[2][HC];
  float ss[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int k0 = h * 1024 + tid * 4;
    float4 o;
    if (MODE == 0) {
      o = *(const float4*)(y + (size_t)t * E + k0);
    } else {
      float4 moe = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < TOPK; k++) {
        const uint2 pu = *(const uint2*)(part + ((size_t)t * TOPK + k) * E + k0);
        const float2 p01 = __half22float2(*(const __half2*)&pu.x), p23 = __half22float2(*(const __half2*)&pu.y);
        const float wk = sel_w[t * TOPK + k];
        moe.x = fmaf(p01.x, wk, moe.x); moe.y = fmaf(p01.y, wk, moe.y); moe.z = fmaf(p23.x, wk, moe.z); moe.w = fmaf(p23.y, wk, moe.w);
      }
      const float sg = sigmoidf_(shg[t]);
      const float4 sh = *(const float4*)(y + (size_t)t * E + k0);
      o = make_float4(moe.x + sh.x * sg, moe.y + sh.y * sg, moe.z + sh.z * sg, moe.w + sh.w * sg);
    }
#pragma unroll
    for (int c = 0; c < HC; c++) {
      float4* p = (float4*)(res + ((size_t)t * HC + c) * E + k0);
      float4 r = *p;
      if (MODE == 0) { r.x = r.x + o.x * wc[c]; r.y = r.y + o.y * wc[c]; r.z = r.z + o.z * wc[c]; r.w = r.w + o.w * wc[c]; }
      else { r.x = fmaf(o.x, wc[c], r.x); r.y = fmaf(o.y, wc[c], r.y); r.z = fmaf(o.z, wc[c], r.z); r.w = fmaf(o.w, wc[c], r.w); }
      *p = r;
      v[h][c] = r;
      ss[c] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
  }
#pragma unroll
  for (int c = 0; c < HC; c++) { const float s = warp_sum(ss[c]); if (lane == 0) red[w][c] = s; }
  __syncthreads();
  float rs[HC];
#pragma unroll
  for (int c = 0; c < HC; c++) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += red[i][c];
    rs[c] = 1.0f / sqrtf(s / (float)E + EPS);
  }
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int k0 = h * 1024 + tid * 4;
#pragma unroll
    for (int c = 0; c < HC; c++) {
      const float4 wv = ldg4f(wn + c * E + k0), r = v[h][c];
      f16_st4(xh + (size_t)t * HCD + c * E + k0, make_float4((r.x * rs[c]) * wv.x, (r.y * rs[c]) * wv.y, (r.z * rs[c]) * wv.z, (r.w * rs[c]) * wv.w));
    }
  }
}

// ---- 0064: 高速モードの prefill の PLE（k_ple は 4 ブロックでトークンを順に回していた。8K の塊で約 41 ms）を 3 本に
// 1) k_pf16_ple_gate: ブロック = (c, t)。gate を出し、正規化した gated（= ring に入る値）を key の場所に上書きし、res += gated（gv）
// 2) k_pf16_ple_conv: 要素ごと。conv（位置 < p0 は ring、以降は 1 の出力）→ silu を res に足す
// 3) k_pf16_ple_ring: 最後の 32 位置ぶんを ring へ
// 足す順だけ k_ple と違う（k_ple は res + (gv + conv)、ここは (res + gv) + conv）
__global__ void __launch_bounds__(256) k_pf16_ple_gate(float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ nk,
                                                       const float* __restrict__ nq, const float* __restrict__ nc, float* __restrict__ res) {
  __shared__ float red[32];
  constexpr int PER = E / 256;
  const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  float* kp = key + (size_t)t * HCD + c * E;
  float* rp = res + ((size_t)t * HC + c) * E;
  float kv[PER], qv[PER];
  float ssk = 0.f, ssq = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 256;
    kv[i] = kp[n]; qv[i] = rp[n];
    ssk += kv[i] * kv[i]; ssq += qv[i] * qv[i];
  }
  const float rk = 1.0f / sqrtf(block_sum(ssk, red) / (float)E + EPS);
  const float rq = 1.0f / sqrtf(block_sum(ssq, red) / (float)E + EPS);
  float dot = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 256;
    dot += ((kv[i] * rk) * nk[c * E + n]) * ((qv[i] * rq) * nq[c * E + n]);
  }
  const float s = block_sum(dot, red) * (1.0f / sqrtf((float)E));
  const float mag = sqrtf(fminf(fmaxf(fabsf(s), 1e-6f), INFINITY));
  const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
  const float gate = sigmoidf_(sg * mag);
  float gv[PER], ssg = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) { gv[i] = value[(size_t)t * E + tid + i * 256] * gate; ssg += gv[i] * gv[i]; }
  const float rg = 1.0f / sqrtf(block_sum(ssg, red) / (float)E + EPS);
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int n = tid + i * 256;
    kp[n] = (gv[i] * rg) * nc[c * E + n];
    rp[n] = qv[i] + gv[i];
  }
}
__global__ void k_pf16_ple_conv(const float* __restrict__ g, const float* __restrict__ ring, const float* __restrict__ conv_w, int p0, int n,
                                float* __restrict__ res) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)n * HCD; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i / HCD), ch = (int)(i - (size_t)t * HCD), pos = p0 + t;
    float co = 0.f;
#pragma unroll
    for (int k = 0; k < PLE_K; k++) {
      const int pp = pos - (PLE_K - 1 - k) * PLE_DIL;
      const float xv = pp >= p0 ? g[(size_t)(pp - p0) * HCD + ch] : (pp >= 0 ? ring[(size_t)(pp & (PLE_RING - 1)) * HCD + ch] : 0.f);
      const float term = xv * conv_w[(size_t)ch * 4 + k];
      co = k == 0 ? term : co + term;
    }
    res[i] = res[i] + siluf_(co);
  }
}
__global__ void k_pf16_ple_ring(const float* __restrict__ g, int p0, int n, float* __restrict__ ring) {
  const int t0 = max(0, n - PLE_RING), m = n - t0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m * HCD; i += gridDim.x * blockDim.x) {
    const int t = t0 + i / HCD, ch = i % HCD;
    ring[(size_t)((p0 + t) & (PLE_RING - 1)) * HCD + ch] = g[(size_t)t * HCD + ch];
  }
}

}  // namespace senkou
