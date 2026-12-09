// 0065: 行モード（まとめた decode、n ≤ 64 行）の dense の Q8_0 を、展開した fp16 のキャッシュを通さずに直接読む GEMM（k_q8g）。
// 前は PfGemm の wcached（fp16 に展開して持ち続ける重み）+ cuBLAS で、読むバイトが Q8_0 の約 2 倍（16 本の投機で 1 ステップ 17〜18 ms）。
//  - 1 ブロック = 重み 128 行 × 全 n 行。8 warp が重み 16 行ずつ、n は 16 行ごとの n8 タイル 2 枚（NT = 2·⌈n/16⌉）
//  - K は 64 ずつ: Q8_0 のブロック 2 個を fp16(float(d)·q)（wcached と同じ値）に直して共有メモリへ、x は cp.async
//  - 重みの行が少ない出力（ssm_out / wo / 共有 down の 2048 行）は K を gridDim.y 等分して部分和を ws に書き、k_q8g_sum が固定の順で足す（決定的）
#pragma once
#include "moe16.cuh"

namespace senkou {

constexpr int Q8G_WR = 128, Q8G_KS = 64, Q8G_NMAX = 64, Q8G_SEGS = 6;
struct Q8Seg {
  const int8_t* q; const __half* d;
  int q_rs, d_rs, rows;
  float* y; int ldy;
  int b0;  // このセグメントの最初のブロック（blockIdx.x）
  int r0;  // 部分和の行（全セグメントをつないだ行）の先頭
};
struct Q8Segs { Q8Seg s[Q8G_SEGS]; int ns, nb, Rtot; };

template <int NT>
__global__ void __launch_bounds__(256, 2) k_q8g(const Q8Segs S, const __half* __restrict__ x16, int K, int n, int kper, float* __restrict__ ws) {
  extern __shared__ __align__(16) uint8_t q8sm[];
  __half* Ws = (__half*)q8sm;                  // [2][WR][KS]
  __half* Xs = Ws + 2 * Q8G_WR * Q8G_KS;       // [2][NT·8][KS]
  int si = 0;
#pragma unroll 1
  while (si + 1 < S.ns && (int)blockIdx.x >= S.s[si + 1].b0) si++;
  const Q8Seg& sg = S.s[si];
  const int rb = ((int)blockIdx.x - sg.b0) * Q8G_WR;
  const int k0 = (int)blockIdx.y * kper, NKS = kper / Q8G_KS;
  const int tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5, g = lane >> 2, c = lane & 3;
  // 展開の受け持ち: 行 ur = tid >> 1、32 要素（Q8_0 の 1 ブロック）uh = tid & 1
  const int ur = tid >> 1, uh = tid & 1;
  const int grow = min(rb + ur, sg.rows - 1);
  const int8_t* qp = sg.q + (size_t)grow * sg.q_rs + k0 + 32 * uh;
  const __half* dp = sg.d + (size_t)grow * sg.d_rs + (k0 >> 5) + uh;
  uint4 c0, c1; __half cd;
  auto ldw = [&](int ks) {
    c0 = ldg16((const uint8_t*)(qp + ks * Q8G_KS));
    c1 = ldg16((const uint8_t*)(qp + ks * Q8G_KS + 16));
    cd = dp[2 * ks];
  };
  auto stw = [&](int buf) {
    const float d = __half2float(cd);
    __half* dst = Ws + buf * Q8G_WR * Q8G_KS;
    uint32_t h[16];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const uint32_t x = q < 4 ? u4w(c0, q) : u4w(c1, q - 4);
      const float f0 = (float)(int8_t)(x & 0xff), f1 = (float)(int8_t)((x >> 8) & 0xff);
      const float f2 = (float)(int8_t)((x >> 16) & 0xff), f3 = (float)(int8_t)(x >> 24);
      const __half2 a = __halves2half2(__float2half_rn(f0 * d), __float2half_rn(f1 * d));
      const __half2 b = __halves2half2(__float2half_rn(f2 * d), __float2half_rn(f3 * d));
      h[2 * q] = *reinterpret_cast<const uint32_t*>(&a);
      h[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
#pragma unroll
    for (int q = 0; q < 4; q++) *(uint4*)(dst + m16_sw(ur, 4 * uh + q)) = make_uint4(h[4 * q], h[4 * q + 1], h[4 * q + 2], h[4 * q + 3]);
  };
  auto ldx = [&](int ks, int buf) {
    __half* dst = Xs + buf * NT * 8 * Q8G_KS;
    for (int i = tid; i < NT * 8 * 8; i += 256) {
      const int r = i >> 3, ch = i & 7;
      const bool ok = r < n;
      const __half* p = x16 + (size_t)(ok ? r : 0) * K + k0 + ks * Q8G_KS + ch * 8;
      const unsigned dd = (unsigned)__cvta_generic_to_shared(dst + m16_sw(r, ch));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dd), "l"(p), "r"(ok ? 16 : 0));
    }
    t8_commit();
  };
  float acc[NT][4];
#pragma unroll
  for (int b = 0; b < NT; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  ldw(0); ldx(0, 0); stw(0);
  if (NKS > 1) ldw(1);
  for (int ks = 0; ks < NKS; ks++) {
    const int buf = ks & 1;
    t8_wait<0>();
    __syncthreads();
    if (ks + 1 < NKS) ldx(ks + 1, buf ^ 1);
    const __half* Wb = Ws + buf * Q8G_WR * Q8G_KS;
    const __half* Xb = Xs + buf * NT * 8 * Q8G_KS;
#pragma unroll
    for (int kk = 0; kk < Q8G_KS / 16; kk++) {
      uint32_t a[4];
      fg_ldsm4(a, Wb + m16_sw(16 * w8 + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
      for (int p = 0; p < NT / 2; p++) {
        uint32_t b[4];
        fg_ldsm4(b, Xb + m16_sw(16 * p + (lane & 7) + 8 * (lane >> 4), 2 * kk + ((lane >> 3) & 1)));
        pf_mma(acc[2 * p], a[0], a[1], a[2], a[3], b[0], b[1]);
        pf_mma(acc[2 * p + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
    if (ks + 1 < NKS) {
      stw(buf ^ 1);
      if (ks + 2 < NKS) ldw(ks + 2);
    }
  }
  // acc[nt][q]: 重みの行 16·w8 + g（q < 2）/ + 8（q ≥ 2）、x の行 8nt + 2c + (q & 1)
  const int ra = rb + 16 * w8 + g, rbb = ra + 8;
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int e2 = 0; e2 < 2; e2++) {
      const int t = 8 * nt + 2 * c + e2;
      if (t >= n) continue;
      if (gridDim.y == 1) {
        if (ra < sg.rows) sg.y[(size_t)t * sg.ldy + ra] = acc[nt][e2];
        if (rbb < sg.rows) sg.y[(size_t)t * sg.ldy + rbb] = acc[nt][2 + e2];
      } else {
        float* o = ws + ((size_t)blockIdx.y * n + t) * S.Rtot + sg.r0;
        if (ra < sg.rows) o[ra] = acc[nt][e2];
        if (rbb < sg.rows) o[rbb] = acc[nt][2 + e2];
      }
    }
}

// ---- 0067 wave2: k_q8r（k_q8g の次）。k_q8g は 1 ブロック 128 行 × 2 ブロック/SM で、重みの先読みが 1 段（ブロックあたり 8 KB、SM あたり 16 KB）
// しかなく、in-proj（12352 行 = 97 ブロック）は 96 枠に 1 ブロック余って 2 周目が出ていた（単体で 169 GB/s）。
//  - 1 ブロック = 4 warp × 16 行 = 64 行（全ブロックが同時に常駐する範囲で K を分ける）
//  - 重みは共有メモリを通さずレジスタへ 2 段先まで（段 = K 128）。レーン (g, c) は行 g / g + 8 の 32c .. の 32 B（ldg32。命令ごとに 8 行 × 128 B）
//    = Q8_0 のブロック c がちょうど 1 個（d は 1 個）
//  - Q8_0 → fp16: (q ^ 0x80) を 0x64 の上位バイトと組んで 1024 + q + 128 の fp16 にし、1152 を引いて（厳密）d を掛ける（hmul2、= rn(q·d) で k_q8g と同じ値）
//  - mma の k の枠 2c, 2c+1, 2c+8, 2c+9 ↔ 物理 32c + 4u + {0, 1, 2, 3}（u = 0..7）。x（共有メモリ、行 272 B、16 B のかたまり ch を
//    ch ^ ((ch >> 3) & 1) << 1 に置く）も同じ入れ替えで 16 B × 4
// 足す順は k_q8g と違う（丸めの違いだけ）。SENKOU_Q8G_OLD=1 で k_q8g
constexpr int Q8R_WR = 64, Q8R_KS = 128, Q8R_XLD = Q8R_KS + 8;
__device__ __forceinline__ int q8r_ch(int ch) { return ch ^ (((ch >> 3) & 1) << 1); }
__device__ __forceinline__ uint32_t q8r_h2(uint32_t w, uint32_t sel, __half2 d) {  // w の 2 バイト（sel）→ half2(q·d)
  const uint32_t u = __byte_perm(w ^ 0x80808080u, 0x64646464u, sel);
  __half2 h = *reinterpret_cast<const __half2*>(&u);
  h = __hsub2(h, __half2half2(__ushort_as_half((unsigned short)0x6480)));  // 1152
  h = __hmul2(h, d);
  return *reinterpret_cast<const uint32_t*>(&h);
}
struct Q8rW { u4x2 a, b; __half da, db; };
template <int NT>
__global__ void __launch_bounds__(128, 5) k_q8r(const Q8Segs S, const __half* __restrict__ x16, int K, int n, int kper, float* __restrict__ ws) {
  extern __shared__ __align__(16) uint8_t q8rsm[];
  __half* Xs = (__half*)q8rsm;  // [2][NT·8][Q8R_XLD]
  int si = 0;
#pragma unroll 1
  while (si + 1 < S.ns && (int)blockIdx.x >= S.s[si + 1].b0) si++;
  const Q8Seg& sg = S.s[si];
  const int tid = threadIdx.x, lane = tid & 31, w4 = tid >> 5, g = lane >> 2, c = lane & 3;
  const int rb = ((int)blockIdx.x - sg.b0) * Q8R_WR + 16 * w4;
  const int k0 = (int)blockIdx.y * kper, NKS = kper / Q8R_KS;
  const int ra = rb + g, rbb = ra + 8;
  constexpr int QB = 32;  // 1 ブロック（32 要素）のバイト
  const int8_t* qa = sg.q + (size_t)min(ra, sg.rows - 1) * sg.q_rs + (k0 / 32 + c) * QB;
  const int8_t* qb = sg.q + (size_t)min(rbb, sg.rows - 1) * sg.q_rs + (k0 / 32 + c) * QB;
  const __half* da = sg.d + (size_t)min(ra, sg.rows - 1) * sg.d_rs + (k0 >> 5) + c;
  const __half* db = sg.d + (size_t)min(rbb, sg.rows - 1) * sg.d_rs + (k0 >> 5) + c;
  using Wst = Q8rW;
  auto ldw = [&](int ks, Wst& w) {
    const int o = ks * (Q8R_KS / 32) * QB;
    w.a = ldg32(qa + o); w.b = ldg32(qb + o);
    w.da = da[ks * 4]; w.db = db[ks * 4];
  };
  auto ldx = [&](int ks, int buf) {
    __half* dst = Xs + buf * NT * 8 * Q8R_XLD;
    for (int i = tid; i < NT * 8 * (Q8R_KS / 8); i += 128) {
      const int r = i / (Q8R_KS / 8), ch = i - r * (Q8R_KS / 8);
      const bool ok = r < n;
      const __half* p = x16 + (size_t)(ok ? r : 0) * K + k0 + ks * Q8R_KS + ch * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst + r * Q8R_XLD + q8r_ch(ch) * 8)), "l"(p), "r"(ok ? 16 : 0));
    }
    t8_commit();
  };
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  auto step = [&](int ks, const Wst& w) {
    const __half* Xb = Xs + (ks & 1) * NT * 8 * Q8R_XLD;
    const __half2 d2a = __half2half2(w.da), d2b = __half2half2(w.db);
#pragma unroll
    for (int v = 0; v < 4; v++) {  // x の 16 B のかたまり 4c + v（u = 2v, 2v + 1）
      uint4 xv[NT];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) xv[nt] = *(const uint4*)(Xb + (8 * nt + g) * Q8R_XLD + q8r_ch(4 * c + v) * 8);
#pragma unroll
      for (int uu = 0; uu < 2; uu++) {
        const int u = 2 * v + uu;
        const uint32_t ea = u4w(u < 4 ? w.a.a : w.a.b, u & 3), eb = u4w(u < 4 ? w.b.a : w.b.b, u & 3);
        const uint32_t a0 = q8r_h2(ea, 0x4140u, d2a), a2 = q8r_h2(ea, 0x4342u, d2a);  // バイト 0, 1 / 2, 3
        const uint32_t a1 = q8r_h2(eb, 0x4140u, d2b), a3 = q8r_h2(eb, 0x4342u, d2b);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          if (uu) pf_mma(acc[nt], a0, a1, a2, a3, xv[nt].z, xv[nt].w);
          else pf_mma(acc[nt], a0, a1, a2, a3, xv[nt].x, xv[nt].y);
        }
      }
    }
  };
  Wst wA, wB;
  ldx(0, 0);
  ldw(0, wA);
  if (NKS > 1) ldw(1, wB);
  for (int ks = 0; ks < NKS; ks += 2) {
    t8_wait<0>();
    __syncthreads();  // x の段 ks が見える。段 ks − 1 の計算は全 warp が終えた（その置き場に ks + 1 を入れてよい）
    if (ks + 1 < NKS) ldx(ks + 1, 1);
    step(ks, wA);
    if (ks + 2 < NKS) ldw(ks + 2, wA);
    if (ks + 1 >= NKS) break;
    t8_wait<0>();
    __syncthreads();
    if (ks + 2 < NKS) ldx(ks + 2, 0);
    step(ks + 1, wB);
    if (ks + 3 < NKS) ldw(ks + 3, wB);
  }
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int e2 = 0; e2 < 2; e2++) {
      const int t = 8 * nt + 2 * c + e2;
      if (t >= n) continue;
      if (gridDim.y == 1) {
        if (ra < sg.rows) sg.y[(size_t)t * sg.ldy + ra] = acc[nt][e2];
        if (rbb < sg.rows) sg.y[(size_t)t * sg.ldy + rbb] = acc[nt][2 + e2];
      } else {
        float* o = ws + ((size_t)blockIdx.y * n + t) * S.Rtot + sg.r0;
        if (ra < sg.rows) o[ra] = acc[nt][e2];
        if (rbb < sg.rows) o[rbb] = acc[nt][2 + e2];
      }
    }
}

// 部分和: y = Σ_s ws[s][t][r]（s の順は固定）
__global__ void k_q8g_sum(const Q8Segs S, const float* __restrict__ ws, int n, int nsplit) {
  const int tot = n * S.Rtot;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += gridDim.x * blockDim.x) {
    float v = ws[i];
    for (int s = 1; s < nsplit; s++) v += ws[(size_t)s * tot + i];
    const int t = i / S.Rtot, rr = i - t * S.Rtot;
    int si = 0;
    while (si + 1 < S.ns && rr >= S.s[si + 1].r0) si++;
    S.s[si].y[(size_t)t * S.s[si].ldy + rr - S.s[si].r0] = v;
  }
}

// 0067 wave2: k_q8r の起動（R は k_q8r の 64 行ブロックで b0 を振ったもの）
inline void q8r_launch(Q8Segs R, const __half* x, int K, int n, float* ws, size_t wscap, cudaStream_t st) {
  static int cap[9] = {};
  const int nt = 2 * ((n + 15) / 16), sm = 2 * nt * 8 * Q8R_XLD * 2;
  const void* f = nt == 2 ? (const void*)k_q8r<2> : nt == 4 ? (const void*)k_q8r<4> : nt == 6 ? (const void*)k_q8r<6> : (const void*)k_q8r<8>;
  if (!cap[nt]) { smem_prepare(f, sm, "k_q8r"); cap[nt] = occ_blocks(f, 128, sm) * n_sm(); }
  R.nb = 0;
  for (int i = 0; i < R.ns; i++) { R.s[i].b0 = R.nb; R.nb += (R.s[i].rows + Q8R_WR - 1) / Q8R_WR; }
  int sp = 1;
  while (R.nb * sp * 2 <= cap[nt] && K % (2 * sp * Q8R_KS) == 0 && K / (2 * sp) >= 256 && (size_t)2 * sp * n * R.Rtot <= wscap) sp *= 2;
  const dim3 gr(R.nb, sp);
  switch (nt) {
    case 2: k_q8r<2><<<gr, 128, sm, st>>>(R, x, K, n, K / sp, ws); break;
    case 4: k_q8r<4><<<gr, 128, sm, st>>>(R, x, K, n, K / sp, ws); break;
    case 6: k_q8r<6><<<gr, 128, sm, st>>>(R, x, K, n, K / sp, ws); break;
    default: k_q8r<8><<<gr, 128, sm, st>>>(R, x, K, n, K / sp, ws); break;
  }
  if (sp > 1) k_q8g_sum<<<std::min(256, (n * R.Rtot + 255) / 256), 256, 0, st>>>(R, ws, n, sp);
}
// PfGemm::q8hook: outs のうち Q8_0（K が 64 の倍数）を 1 回の起動で計算し、受け持った出力のビットを返す
inline unsigned q8g_run(const PfOut* outs, int cnt, const __half* x, int K, int n, float* ws, size_t wscap, cudaStream_t st) {
  static const bool on = !getenv("SENKOU_Q8G") || atoi(getenv("SENKOU_Q8G")) != 0;
  if (!on || n <= 0 || n > Q8G_NMAX || K % Q8G_KS) return 0;
  static int nsm = 0;
  if (!nsm) {
    int dev; SENKOU_CK(cudaGetDevice(&dev));
    SENKOU_CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    for (int nt = 2; nt <= 8; nt += 2) {
      const int sm = (2 * Q8G_WR + 2 * nt * 8) * Q8G_KS * 2;
      const void* f = nt == 2 ? (const void*)k_q8g<2> : nt == 4 ? (const void*)k_q8g<4> : nt == 6 ? (const void*)k_q8g<6> : (const void*)k_q8g<8>;
      smem_prepare(f, sm, "k_q8g");
    }
  }
  Q8Segs S{}; unsigned done = 0;
  for (int i = 0; i < cnt && i < 32 && S.ns < Q8G_SEGS; i++) {
    const QW& w = *outs[i].w;
    if (w.fmt != FMT_Q8_0 || w.K != K || w.q_rs != K) continue;
    Q8Seg& s = S.s[S.ns++];
    s.q = (const int8_t*)w.q; s.d = w.d; s.q_rs = w.q_rs; s.d_rs = w.d_rs; s.rows = w.rows;
    s.y = outs[i].y; s.ldy = outs[i].ldy;
    s.b0 = S.nb; s.r0 = S.Rtot;
    S.nb += (w.rows + Q8G_WR - 1) / Q8G_WR; S.Rtot += w.rows;
    done |= 1u << i;
  }
  if (!S.ns) return 0;
  static const bool old = getenv("SENKOU_Q8G_OLD") && atoi(getenv("SENKOU_Q8G_OLD")) != 0;
  if (!old && K % Q8R_KS == 0) {  // 0067 wave2: k_q8r（64 行のブロック。全ブロックが同時に常駐する範囲で K を分ける）
    q8r_launch(S, x, K, n, ws, wscap, st);
    return done;
  }
  // ブロックが SM 2 周に満たなければ K を分ける（1 ブロックの K は 256 以上）
  int sp = 1;
  while (S.nb * sp * 2 <= 2 * nsm && K % (2 * sp * Q8G_KS) == 0 && K / (2 * sp) >= 256 && (size_t)2 * sp * n * S.Rtot <= wscap) sp *= 2;
  const int nt = 2 * ((n + 15) / 16), sm = (2 * Q8G_WR + 2 * nt * 8) * Q8G_KS * 2;
  const dim3 gr(S.nb, sp);
  switch (nt) {
    case 2: k_q8g<2><<<gr, 256, sm, st>>>(S, x, K, n, K / sp, ws); break;
    case 4: k_q8g<4><<<gr, 256, sm, st>>>(S, x, K, n, K / sp, ws); break;
    case 6: k_q8g<6><<<gr, 256, sm, st>>>(S, x, K, n, K / sp, ws); break;
    default: k_q8g<8><<<gr, 256, sm, st>>>(S, x, K, n, K / sp, ws); break;
  }
  if (sp > 1) k_q8g_sum<<<std::min(256, (n * S.Rtot + 255) / 256), 256, 0, st>>>(S, ws, n, sp);
  return done;
}

}  // namespace senkou
