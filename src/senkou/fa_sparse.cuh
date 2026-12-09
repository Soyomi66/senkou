// 0064: 高速モードの prefill の full attention を、GQA の 8 ヘッドと連続 8 クエリでまとめた疎な flash attention にする（k_fa16g）。
// 前の k_fa16（prefill_tc.cuh）は (q ヘッド, クエリ 64 個) のブロックで、64 行の誰かが見る 32 位置のタイルを全部計算していた。
// 32K の末尾では 1 クエリが見るのは 2052 キーなのに、タイルの和集合は約 2.1 万キーで、計算の約 9 割が見えないキーだった（0064 の qsa_stats）。
// ここでは 1 ブロック = (KV ヘッド j, 連続 8 クエリ) で、行は 8 クエリ × j の 8 ヘッド = 64 行。キーは 8 クエリの選んだ塊（4 位置）の和集合だけ
// （32K の末尾で約 5.2K キー）を 8 塊 = 32 キーずつ読む。K / V の読みは 8 ヘッドで共有する。
//  - k_fa_union: グループ（8 クエリ）ごとに塊の和集合の一覧を作る。全部見る行（cnt < 0）があるグループは一覧を作らず「0..最後の塊」とする
//  - k_fa16g: 8 warp = 行の組 4 つ（warp rg がクエリ 2rg と 2rg+1 の 8 ヘッド = 16 行）× キーの半分 2 つ（warp kh がタイルのキー 16kh..16kh+15）。
//    キーの半分ごとに別の (m, l, O) を持ち、最後に共有メモリで合わせる。Q / K / V は fp16、共有メモリは 16 B のかたまりを行で XOR して並べる
//    （行の長さ 512 B のまま、ldmatrix の 8 行が別のバンクに当たる）
// 出力 = softmax(q·k / √HD)·v · sigmoid(gate)（k_fa16 と同じ式。足す順と exp2 の使い方は違う）
#pragma once
#include "prefill_tc.cuh"

namespace senkou {

#ifndef FG_Q_DEFAULT
#define FG_Q_DEFAULT 8  // 0067 wave4: 計測で決める
#endif
constexpr int FG_Q = 8;                        // 1 ブロックのクエリ数（0064 の形。0067 wave4 からテンプレートの Q = 8 / 4 / 2）
constexpr int FG_KT = 32;                      // 1 タイルのキー（= 8 塊）
constexpr int FG_LMAX = FG_Q * IDX_NB + 8;     // 疎なグループの一覧の長さの上限（各クエリ 512 塊 + 末尾の塊 3 個まで）
constexpr int FG_ROWS = FG_Q * GQA;            // 64 行
static_assert(!FAST16 || (GQA == 8 && HD == 256), "k_fa16g は GQA 8、HD 256");
constexpr int FG_SMEM = (FG_ROWS * HD + 2 * 2 * FG_KT * HD) * 2;  // Q + K / V の 2 段（half）= 96 KB
static_assert(FG_SMEM >= 4 * 16 * HD * 4 + 2 * 4 * 16 * 4, "最後の合わせ（warp kh = 1 の O と m, l）が入る");
// 0067 wave4: 少数クエリ版。Q クエリ × 8 ヘッド = 8Q 行、warp は Q 本（行の組 Q/2 × キーの半分 2）。共有メモリ Q·4 KB + 64 KB なので
// Q = 4 は 1 SM に 2 ブロック、Q = 2 は 3 ブロック（warp の数は SM あたりほぼ同じ）。和集合の無駄（行 × キー）は Q に比例して減り、K / V の読みは増える
template <int Q> struct FgCfg {
  static constexpr int ROWS = Q * GQA, NRG = Q / 2, THREADS = 32 * Q, LMAX = Q * IDX_NB + 8;
  static constexpr int SMEM = (ROWS * HD + 2 * 2 * FG_KT * HD) * 2;
  static constexpr int MINB = Q == 8 ? 1 : Q == 4 ? 2 : 3;
  static_assert(Q == 2 || Q == 4 || Q == 8, "Q = 2 / 4 / 8");
  static_assert(SMEM >= NRG * 16 * HD * 4 + 2 * NRG * 16 * 4, "最後の合わせが入る");
};
// 一覧の領域（int の数）: どの Q でも足りる大きさ
inline size_t fg_list_elems(int B) {
  size_t m = 0;
  for (int q : {2, 4, 8}) m = std::max(m, (size_t)((B + q - 1) / q) * (size_t)(q * IDX_NB + 8));
  return m;
}
inline size_t fg_cnt_elems(int B) { return (size_t)(B + 1) / 2 + 1; }
// 既定の Q（SENKOU_FA_Q=8/4/2 で選ぶ。SENKOU_FA_Q8=1 は 0064 の Q = 8）
inline int fg_q_default() {
  static const int q = [] {
    if (getenv("SENKOU_FA_Q8") && atoi(getenv("SENKOU_FA_Q8")) != 0) return 8;
    const char* e = getenv("SENKOU_FA_Q");
    const int v = e ? atoi(e) : FG_Q_DEFAULT;
    return v == 2 || v == 4 ? v : 8;
  }();
  return q;
}

// QSA のない full attention の層: どの行も全部見る（cnt = −1）
__global__ void k_pf_cnt_dense(int* __restrict__ cnt, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) cnt[t] = -1;
}
// 一覧: glist[g][..] = 塊の番号（昇順）、gcnt[g] = 数。全部見るグループは gcnt = −(塊の数)、一覧は使わない
template <int Q>
__global__ void __launch_bounds__(256) k_fa_union(const int* __restrict__ cnt, const uint32_t* __restrict__ selm, int mw, const Round* __restrict__ R,
                                                  int n, int* __restrict__ glist, int* __restrict__ gcnt) {
  constexpr int LMAX = FgCfg<Q>::LMAX;
  __shared__ int s_dense, s_base;
  __shared__ int s_scan[256];
  const int grp = blockIdx.x, t0 = grp * Q, tid = threadIdx.x;
  const int nq = min(Q, n - t0), p0 = R->p0;
  const int qlast = p0 + t0 + nq - 1, nblk = qlast / IDX_CR + 1;
  if (tid == 0) { s_dense = 0; s_base = 0; }
  __syncthreads();
  if (tid < nq && cnt[t0 + tid] < 0) s_dense = 1;
  __syncthreads();
  if (s_dense) { if (tid == 0) gcnt[grp] = -nblk; return; }
  const int nbf = (p0 + t0 + 1) / IDX_CR;  // 最初のクエリの完全な塊の数。nbf.. は誰かの末尾の塊
  const int nw = (nblk + 31) / 32;
  int* L = glist + (size_t)grp * LMAX;
  for (int w0 = 0; w0 < nw; w0 += 256) {
    const int wd = w0 + tid;
    uint32_t v = 0u;
    if (wd < nw) {
      for (int q = 0; q < nq; q++) v |= selm[(size_t)(t0 + q) * mw + wd];
      const int lo = max(nbf, 32 * wd), hi = min(nblk - 1, 32 * wd + 31);  // 末尾の塊 nbf..nblk−1
      if (lo <= hi) {
        const int a = lo - 32 * wd, b = hi - 32 * wd;
        v |= (b == 31 ? 0xFFFFFFFFu : ((1u << (b + 1)) - 1u)) & ~((1u << a) - 1u);
      }
      if (32 * wd + 31 >= nblk) v &= (nblk - 32 * wd >= 32) ? 0xFFFFFFFFu : ((1u << (nblk - 32 * wd)) - 1u);
    }
    const int pc = __popc(v);
    s_scan[tid] = pc;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {  // 包含の前置和
      const int x = tid >= o ? s_scan[tid - o] : 0;
      __syncthreads();
      s_scan[tid] += x;
      __syncthreads();
    }
    int pos = s_base + s_scan[tid] - pc;
    uint32_t x = v;
    while (x) { const int b = __ffs(x) - 1; x &= x - 1u; if (pos < LMAX) L[pos] = 32 * wd + b; pos++; }
    __syncthreads();
    if (tid == 255) s_base += s_scan[255];
    __syncthreads();
  }
  if (tid == 0) gcnt[grp] = min(s_base, LMAX);
}

// 共有メモリの half 行列（行 512 B）の 16 B のかたまり ch を行 r で XOR した位置（half の番号）
__device__ __forceinline__ int fg_sw(int r, int ch) { return r * HD + ((ch ^ (r & 7)) << 3); }
__device__ __forceinline__ void fg_ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}

template <int Q>
__global__ void __launch_bounds__(FgCfg<Q>::THREADS, FgCfg<Q>::MINB) k_fa16g(const float* __restrict__ qbuf, const float* __restrict__ qf, const __half* __restrict__ Kh,
                                                  const __half* __restrict__ Vh, const int* __restrict__ cnt, const uint32_t* __restrict__ selm, int mw,
                                                  const int* __restrict__ glist, const int* __restrict__ gcnt, float* __restrict__ out,
                                                  const Round* __restrict__ R, int n, __half* __restrict__ out16) {
  // 0067 wave3: out16 != nullptr なら出力を fp16（pf_h2sat = k_pf_to16 と同じ飽和と丸め）で out16 [t][NH·HD] に書き、out は書かない
  constexpr int ROWS = FgCfg<Q>::ROWS, NRG = FgCfg<Q>::NRG, LMAX = FgCfg<Q>::LMAX;
  extern __shared__ __align__(16) uint8_t fgsm[];
  __half* Qs = (__half*)fgsm;                 // [8Q][HD]（XOR の並び）
  __half* KVs = Qs + ROWS * HD;               // [段 2][K 32 行 | V 32 行][HD]
  __shared__ __align__(16) uint8_t s_vis[2][Q * 8];      // [段][クエリ q·8 + 塊 e]: 行のクエリ q がタイルの塊 e を見るか
  __shared__ int s_pos[2][8];                 // [段][塊 e] = 塊の先頭の位置（無い塊は大きい値）
  const int grp = blockIdx.x, j = blockIdx.y, t0 = grp * Q, tid = threadIdx.x;
  const int lane = tid & 31, w = tid >> 5, rg = w % NRG, kh = w / NRG, g = lane >> 2, c = lane & 3;
  const int p0 = R->p0;
  const int nq = min(Q, n - t0);
  const int qlast = p0 + t0 + nq - 1;
  const int gc = gcnt[grp];
  const bool gdense = gc < 0;
  const int nblkL = gdense ? -gc : gc;
  const int* L = glist + (size_t)grp * LMAX;
  const int ntile = (nblkL + 7) / 8;
  // Q → 共有メモリ。行 r = 16·rg + 8·hr + hh: クエリ t0 + 2·rg + hr、ヘッド j·GQA + hh
  for (int i = tid; i < ROWS * HD / 8; i += blockDim.x) {
    const int r = i / (HD / 8), ch = i - r * (HD / 8);
    const int qi = 2 * (r >> 4) + ((r >> 3) & 1), hh = r & 7;
    const int t = t0 + qi;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
    if (qi < nq) {
      const float* src = qbuf + ((size_t)t * NH + j * GQA + hh) * HD + ch * 8;
      a = *(const float4*)src; b = *(const float4*)(src + 4);
    }
    __half* d = Qs + fg_sw(r, ch);
    f16_st4(d, a); f16_st4(d + 4, b);
  }
  // 行ごとの情報（このスレッドの 2 行 = クエリ 2rg と 2rg + 1）
  // タイル li の準備: 塊の番号 → 位置、見えるか、K / V を cp.async で段 li & 1 へ
  auto blk_of = [&](int li, int e) -> int {
    const int k = li * 8 + e;
    if (k >= nblkL) return -1;
    return gdense ? k : L[k];
  };
  auto prep = [&](int li) {
    const int st = li & 1;
    __half* Kd = KVs + st * 2 * FG_KT * HD;
    __half* Vd = Kd + FG_KT * HD;
    // K / V: 32 キー × 2 × 32 かたまり = 2048 個の 16 B
    for (int i = tid; i < 2 * FG_KT * (HD / 8); i += blockDim.x) {
      const int wv = i / (FG_KT * HD / 8), rem = i - wv * (FG_KT * HD / 8);
      const int r = rem / (HD / 8), ch = rem - r * (HD / 8);
      const int b = blk_of(li, r >> 2);
      const int p = b < 0 ? -1 : b * IDX_CR + (r & 3);
      const bool ok = p >= 0 && p <= qlast;
      const __half* src = (wv ? Vh : Kh) + ((size_t)(ok ? p : 0) * NKV + j) * HD + ch * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared((wv ? Vd : Kd) + fg_sw(r, ch));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    t8_commit();
    if (tid < Q * 8) {
      const int q = tid >> 3, e = tid & 7;
      const int b = blk_of(li, e);
      bool v = false;
      if (b >= 0 && q < nq) {
        const int t = t0 + q, qp = p0 + t;
        if (b * IDX_CR <= qp) {
          if (cnt[t] < 0) v = true;
          else {
            const int nbq = (qp + 1) / IDX_CR;
            v = b >= nbq || ((selm[(size_t)t * mw + (b >> 5)] >> (b & 31)) & 1u);
          }
        }
      }
      s_vis[st][tid] = v ? 1 : 0;
      if (q == 0) s_pos[st][e] = b < 0 ? 0x3fffffff : b * IDX_CR;
    }
  };
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float o[32][4];
#pragma unroll
  for (int a = 0; a < 32; a++) o[a][0] = o[a][1] = o[a][2] = o[a][3] = 0.f;
  const float sl2 = 1.4426950408889634f / sqrtf((float)HD);  // scale·log2(e)
  const int q0 = 2 * rg, q1 = 2 * rg + 1;
  const int qp0 = p0 + t0 + q0, qp1 = p0 + t0 + q1;
  if (ntile > 0) prep(0);
  for (int li = 0; li < ntile; li++) {
    const int st = li & 1;
    t8_wait<0>();
    __syncthreads();  // タイル li が見える。前のタイルの計算は全部終わった（もう片方の段に次を書いてよい）
    if (li + 1 < ntile) prep(li + 1);
    // この warp の塊 4kh..4kh+3 を、行のクエリ q0 / q1 のどちらかが見るか
    const uint8_t* vis = s_vis[st];
    const uint32_t v0 = *(const uint32_t*)(vis + q0 * 8 + 4 * kh), v1 = *(const uint32_t*)(vis + q1 * 8 + 4 * kh);
    if ((v0 | v1) == 0u) continue;  // warp で同じ分岐
    const __half* Ks = KVs + st * 2 * FG_KT * HD;
    const __half* Vs = Ks + FG_KT * HD;
    // S = Q·Kᵀ（16 行 × 16 キー = n タイル 2 個）
    float s[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < HD / 16; ks++) {
      uint32_t a[4], b[4];
      fg_ldsm4(a, Qs + fg_sw(16 * rg + (lane & 15), 2 * ks + (lane >> 4)));
      // K: 行 = キー 16kh + (lane & 7) + 8·(lane >> 4)、かたまり 2ks + ((lane >> 3) & 1) → b0,b1 = n タイル 0、b2,b3 = n タイル 1
      fg_ldsm4(b, Ks + fg_sw(16 * kh + (lane & 7) + 8 * (lane >> 4), 2 * ks + ((lane >> 3) & 1)));
      pf_mma(s[0], a[0], a[1], a[2], a[3], b[0], b[1]);
      pf_mma(s[1], a[0], a[1], a[2], a[3], b[2], b[3]);
    }
    // マスクとオンラインの softmax（行 g = クエリ q0、行 g + 8 = クエリ q1）
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int q = hr ? q1 : q0, qp = hr ? qp1 : qp0;
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int kc = 16 * kh + 8 * nt + 2 * c + e;  // タイルの中のキー
          const int eb = kc >> 2;
          const int p = s_pos[st][eb] + (kc & 3);
          const bool ok = q < nq && vis[q * 8 + eb] && p <= qp;
          const float v = ok ? s[nt][2 * hr + e] * sl2 : -INFINITY;
          s[nt][2 * hr + e] = v;
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[hr], mx);
      const float cf = mnew == -INFINITY ? 1.f : exp2f(m[hr] - mnew);
      float rsum = 0.f;
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const float v = s[nt][2 * hr + e];
          const float pv = v == -INFINITY ? 0.f : exp2f(v - mnew);
          s[nt][2 * hr + e] = pv;
          rsum += pv;
        }
      rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
      rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
      l[hr] = l[hr] * cf + rsum;
      m[hr] = mnew;
#pragma unroll
      for (int dt = 0; dt < 32; dt++) { o[dt][2 * hr] *= cf; o[dt][2 * hr + 1] *= cf; }
    }
    // O += P·V（P は A の断片、V は ldmatrix.trans。キー 16kh..16kh+15 が k の 16）
    const uint32_t a0 = pf_h2(s[0][0], s[0][1]), a1 = pf_h2(s[0][2], s[0][3]);
    const uint32_t a2 = pf_h2(s[1][0], s[1][1]), a3 = pf_h2(s[1][2], s[1][3]);
#pragma unroll
    for (int dt = 0; dt < 32; dt += 2) {
      uint32_t r[4];
      // 行 = キー 16kh + (lane & 7) + 8·((lane >> 3) & 1)、かたまり dt + (lane >> 4) → r0,r1 = 次元 8dt..、r2,r3 = 8(dt+1)..
      f16_ldsm4t(r, Vs + fg_sw(16 * kh + (lane & 7) + 8 * ((lane >> 3) & 1), dt + (lane >> 4)));
      pf_mma(o[dt], a0, a1, a2, a3, r[0], r[1]);
      pf_mma(o[dt + 1], a0, a1, a2, a3, r[2], r[3]);
    }
  }
  t8_wait<0>();
  __syncthreads();  // 共有メモリを合わせに使う
  float* Os = (float*)fgsm;                    // [rg][16 行][HD]（warp kh = 1 の O）
  float* Ms = Os + NRG * 16 * HD;              // [rg][16 行]: m, l
  float* Ls = Ms + NRG * 16;
  const int r0 = g, r1 = g + 8;
  if (kh == 1) {
#pragma unroll
    for (int dt = 0; dt < 32; dt++) {
      const int d = 8 * dt + 2 * c;
      *(float2*)(Os + ((size_t)rg * 16 + r0) * HD + d) = make_float2(o[dt][0], o[dt][1]);
      *(float2*)(Os + ((size_t)rg * 16 + r1) * HD + d) = make_float2(o[dt][2], o[dt][3]);
    }
    if (c == 0) { Ms[rg * 16 + r0] = m[0]; Ms[rg * 16 + r1] = m[1]; Ls[rg * 16 + r0] = l[0]; Ls[rg * 16 + r1] = l[1]; }
  }
  __syncthreads();
  if (kh == 0) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rr = hr ? r1 : r0;
      const int q = hr ? q1 : q0;
      const float mb = Ms[rg * 16 + rr], lb = Ls[rg * 16 + rr];
      const float mn = fmaxf(m[hr], mb);
      const float ca = mn == -INFINITY ? 0.f : exp2f(m[hr] - mn), cb = mn == -INFINITY ? 0.f : exp2f(mb - mn);
      const float lt = l[hr] * ca + lb * cb;
      const float inv = lt > 0.f ? 1.0f / lt : 0.f;
      if (q >= nq) continue;
      const int t = t0 + q, h = j * GQA + g;
      const float* gt = qf + (size_t)t * NH * 2 * HD + h * 2 * HD + HD;
      float* op = out + ((size_t)t * NH + h) * HD;
#pragma unroll
      for (int dt = 0; dt < 32; dt++) {
        const int d = 8 * dt + 2 * c;
        const float2 ob = *(const float2*)(Os + ((size_t)rg * 16 + rr) * HD + d);
        const float2 gg = *(const float2*)(gt + d);
        const float x0 = (o[dt][2 * hr] * ca + ob.x * cb) * inv, x1 = (o[dt][2 * hr + 1] * ca + ob.y * cb) * inv;
        const float y0 = x0 * sigmoidf_(gg.x), y1 = x1 * sigmoidf_(gg.y);
        if (out16) *(__half2*)(out16 + ((size_t)t * NH + h) * HD + d) = pf_h2sat(y0, y1);
        else *(float2*)(op + d) = make_float2(y0, y1);
      }
    }
  }
}

template <int Q>
inline void launch_fa16g_q(const float* qbuf, const float* qf, const __half* Kh, const __half* Vh, const int* cnt, const uint32_t* selm, int mw,
                           int* glist, int* gcnt, float* out, const Round* R, int n, cudaStream_t st, __half* out16) {
  static bool prepared = false;
  if (!prepared) { smem_prepare((const void*)k_fa16g<Q>, FgCfg<Q>::SMEM, "k_fa16g"); prepared = true; }
  const int ng = (n + Q - 1) / Q;
  k_fa_union<Q><<<ng, 256, 0, st>>>(cnt, selm, mw, R, n, glist, gcnt);
  k_fa16g<Q><<<dim3(ng, NKV), FgCfg<Q>::THREADS, FgCfg<Q>::SMEM, st>>>(qbuf, qf, Kh, Vh, cnt, selm, mw, glist, gcnt, out, R, n, out16);
}
// glist は fg_list_elems(n)、gcnt は fg_cnt_elems(n) 個以上。q = 0 なら既定（fg_q_default）
inline void launch_fa16g(const float* qbuf, const float* qf, const __half* Kh, const __half* Vh, const int* cnt, const uint32_t* selm, int mw,
                         int* glist, int* gcnt, float* out, const Round* R, int n, cudaStream_t st, __half* out16 = nullptr, int q = 0) {
  if (q == 0) q = fg_q_default();
  if (q == 2) launch_fa16g_q<2>(qbuf, qf, Kh, Vh, cnt, selm, mw, glist, gcnt, out, R, n, st, out16);
  else if (q == 4) launch_fa16g_q<4>(qbuf, qf, Kh, Vh, cnt, selm, mw, glist, gcnt, out, R, n, st, out16);
  else launch_fa16g_q<8>(qbuf, qf, Kh, Vh, cnt, selm, mw, glist, gcnt, out, R, n, st, out16);
}

}  // namespace senkou

namespace senkou {
// ---------------------------------------------------------------- 0064: QSA の上位 512 塊の選択（k_idx_sel16 の置き換え）
// k_idx_sel16 は点数を全部共有メモリへ写し（(ctx/4 + 1)·4 B。約 9.8 万位置が上限）、8 bit ずつ 4 回のヒストグラムを atomicAdd で作っていた。
// 点数は relu の和で指数のビットがほぼ同じなので、最初の回は 1〜3 個の箱に全スレッドが集まる。ここでは点数を global（L2）から直接読み、
// 12 / 12 / 8 bit の 3 回で、warp の中で同じ箱をまとめてから足す（__match_any_sync）。選ぶ規則は k_idx_sel16 と同じ
// （ビット列として大きい順に 512 個、同点は番号の小さい方。一覧は塊の番号の昇順、その後ろに末尾の位置）
constexpr int SEL2_T = 1024;
__device__ __forceinline__ void sel2_hist_add(int* hist, int bin) {
  const unsigned am = __activemask();
  const unsigned grp = __match_any_sync(am, bin);
  if ((threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&hist[bin], __popc(grp));
}
// ブロック全体の排他的な前置和（1 スレッド 1 フラグ）。tot に合計
__device__ __forceinline__ int sel2_scan(bool f, int* s_w, int& tot) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const unsigned m = __ballot_sync(0xffffffffu, f);
  if (lane == 0) s_w[w] = __popc(m);
  __syncthreads();
  if (w == 0) {
    const int v = s_w[lane];
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
    s_w[32 + lane] = inc - v;
    if (lane == 31) s_w[64] = inc;
  }
  __syncthreads();
  const int r = s_w[32 + w] + __popc(m & ((1u << lane) - 1u));
  tot = s_w[64];
  __syncthreads();
  return r;
}
// 0065: pos があれば行 tg の位置は pos[tg]（まとめた decode の行）。t0 は行の起点（sc は起点からの行、lst / cnt / pos は全体の行）
// 1 行の選択の本体（k_idx_sel2 と、k_idx_sel3 の候補が多すぎ / 少なすぎるときの戻り先）。hist は 4096 個、s_w は 72 個の共有メモリ
__device__ __forceinline__ void sel2_row(const uint32_t* __restrict__ u, int nb, int q, int* __restrict__ lst, int* __restrict__ cnt_slot,
                                         int* hist, int* s_w, uint32_t& s_pre, int& s_need) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  __syncthreads();
  if (tid == 0) { s_pre = 0u; s_need = IDX_NB; }
  uint32_t hmask = 0u;
  const int SH[3] = {20, 8, 0}, NBITS[3] = {12, 12, 8};
#pragma unroll 1
  for (int ps = 0; ps < 3; ps++) {
    const int sh = SH[ps], nbin = 1 << NBITS[ps];
    for (int i = tid; i < nbin; i += SEL2_T) hist[i] = 0;
    __syncthreads();
    const uint32_t pre = s_pre;
    for (int b = tid; b < nb; b += SEL2_T) {
      const uint32_t x = u[b];
      if ((x & hmask) == pre) sel2_hist_add(hist, (int)((x >> sh) & (uint32_t)(nbin - 1)));
    }
    __syncthreads();
    // 上の箱からの累積が need に届く箱。スレッド i が箱 [k·i, k·i + k)（k = nbin / 1024）を持ち、上から下への累積をブロックで取る
    const int k = nbin / SEL2_T > 0 ? nbin / SEL2_T : 1;
    int my = 0;
    const int hi_i = SEL2_T - 1 - tid;  // 上から数えた順（スレッド 0 が一番上の箱を持つ）
    const int b0 = hi_i * k;
    if (b0 < nbin) for (int e = 0; e < k; e++) my += hist[b0 + e];
    // 上の箱から: スレッド tid は箱の組 hi_i（大きい箱の組ほど tid が小さい）
    int inc = my;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
    if (lane == 31) s_w[w] = inc;
    __syncthreads();
    if (w == 0) {
      const int v = s_w[lane];
      int ii = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, ii, o); if (lane >= o) ii += x; }
      s_w[32 + lane] = ii - v;
    }
    __syncthreads();
    const int above = s_w[32 + w] + inc - my;  // この組より上の箱の合計
    const int need = s_need;
    __syncthreads();
    if (b0 < nbin && above < need && above + my >= need) {  // 届く箱はこの組の中（ちょうど 1 スレッド）
      int cum = above;
      for (int e = k - 1; e >= 0; e--) {
        const int bin = b0 + e;
        if (cum + hist[bin] >= need) { s_pre = pre | ((uint32_t)bin << sh); s_need = need - cum; break; }
        cum += hist[bin];
      }
    }
    hmask |= (uint32_t)(nbin - 1) << sh;
    __syncthreads();
  }
  const uint32_t thr = s_pre;
  const int need_eq = s_need;
  int base = 0, eq_base = 0;
  for (int c0 = 0; c0 < nb; c0 += SEL2_T) {
    const int b = c0 + tid;
    const uint32_t x = b < nb ? u[b] : 0u;
    const bool eq = b < nb && x == thr;
    int teq;
    const int er = sel2_scan(eq, s_w, teq) + eq_base;
    const bool sel = b < nb && (x > thr || (eq && er < need_eq));
    int tsel;
    const int r = sel2_scan(sel, s_w, tsel) + base;
    if (sel) {
#pragma unroll
      for (int e = 0; e < IDX_CR; e++) lst[r * IDX_CR + e] = b * IDX_CR + e;
    }
    base += tsel; eq_base += teq;
  }
  if (w == 0) {
    const int tail0 = nb * IDX_CR;
    for (int p = tail0 + lane; p <= q; p += 32) lst[IDX_NB * IDX_CR + (p - tail0)] = p;
    if (lane == 0) *cnt_slot = IDX_NB * IDX_CR + (q + 1 - tail0);
  }
}
__global__ void __launch_bounds__(SEL2_T) k_idx_sel2(const float* __restrict__ sc, int ldsc, int* __restrict__ lst_out, int* __restrict__ cnt_out,
                                                     const Round* __restrict__ R, const int* __restrict__ pos = nullptr, int t0 = 0) {
  __shared__ int hist[4096];
  __shared__ int s_w[72];
  __shared__ uint32_t s_pre;
  __shared__ int s_need;
  const int t = blockIdx.x, tid = threadIdx.x;
  const int tg = t0 + t;
  const int q = pos ? pos[tg] : R->p0 + tg;
  const int nb = (q + 1) / IDX_CR;
  if (nb <= IDX_NB) { if (tid == 0) cnt_out[tg] = -1; return; }
  sel2_row((const uint32_t*)(sc + (size_t)t * ldsc), nb, q, lst_out + (size_t)tg * IDX_LST, cnt_out + tg, hist, s_w, s_pre, s_need);
}

// ---------------------------------------------------------------- 0066: k_idx_sel3（k_idx_sel2 と同じ一覧を、行を 1 回読むだけで）
// k_idx_sel2 は行を 4 回読み（12 / 12 / 8 bit のヒストグラムを __match_any_sync と atomicAdd で、最後に 1024 個ごとにブロックの前置和 2 回）、
// 120K の prefill で 1 回 4.8 ms（読みの下限の約 2.4 倍。行を L2 に収めても変わらない = 計算が律速。0066）。ここでは
//  1) 行の標本（間隔 stride、2048 個まで）の上から r 番目（r·stride ≈ 768）を T にする
//  2) 行を 1 回読み、T 以上を候補（値と番号、SEL3_CAP 個まで）として共有メモリへ（warp でまとめて追記）
//  3) 候補の中で上から 512 番目の値 thr と、thr と同じ値から取る数 need を 8 bit × 4 回で（候補は少ないので安い）
//  4) thr より大きい候補と、thr と同じ候補のうち番号の小さい need 個をビットマップ（動的共有メモリ、行の塊 1 個 = 1 bit）に立て、番号の昇順に書き出す
// 候補が 512 未満か SEL3_CAP を超えたら sel2_row に戻る。thr 以上の要素はすべて T 以上なので候補に入っている → 選ぶ規則と一覧は k_idx_sel2 と同じ
constexpr int SEL3_CAP = 2048, SEL3_TARGET = 768;
static_assert(2 * SEL3_CAP <= 4096, "候補（値と番号）は hist の場所を使う");
inline int sel3_smem(int ldsc) { return (ldsc + 31) / 32 * 4; }
// 共有メモリの値 v[0..n) の上から k 番目（1 始まり）: s_pre = その値のビット、s_need = その値と同じ要素から取る数
__device__ __forceinline__ void sel3_kth(const uint32_t* v, int n, int k, int* h, uint32_t& s_pre, int& s_need, int& s_eqn) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (tid == 0) { s_pre = 0u; s_need = k; }
  uint32_t mask = 0u;
#pragma unroll 1
  for (int sh = 24; sh >= 0; sh -= 8) {
    for (int i = tid; i < 256; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const uint32_t pre = s_pre;
    for (int i = tid; i < n; i += blockDim.x) { const uint32_t x = v[i]; if ((x & mask) == pre) sel2_hist_add(h, (int)((x >> sh) & 255u)); }
    __syncthreads();
    if (w == 0) {  // レーン l が箱 255 − 8l − e（e = 0..7）を上から持つ
      int my = 0;
#pragma unroll
      for (int e = 0; e < 8; e++) my += h[255 - 8 * lane - e];
      int inc = my;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
      const int above = inc - my, need = s_need;
      __syncwarp();
      if (above < need && above + my >= need) {
        int cum = above;
        for (int e = 0; e < 8; e++) {
          const int bin = 255 - 8 * lane - e;
          if (cum + h[bin] >= need) { s_pre = pre | ((uint32_t)bin << sh); s_need = need - cum; s_eqn = h[bin]; break; }
          cum += h[bin];
        }
      }
    }
    mask |= 255u << sh;
    __syncthreads();
  }
}
// ブロック全体の排他的な前置和（int）。tot に合計
__device__ __forceinline__ int sel3_scan(int v, int* s_w, int& tot) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
  if (lane == 31) s_w[w] = inc;
  __syncthreads();
  if (w == 0) {
    const int x0 = s_w[lane];
    int ii = x0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, ii, o); if (lane >= o) ii += x; }
    s_w[32 + lane] = ii - x0;
    if (lane == 31) s_w[64] = ii;
  }
  __syncthreads();
  const int r = s_w[32 + w] + inc - v;
  tot = s_w[64];
  __syncthreads();
  return r;
}
__global__ void __launch_bounds__(SEL2_T) k_idx_sel3(const float* __restrict__ sc, int ldsc, int* __restrict__ lst_out, int* __restrict__ cnt_out,
                                                     const Round* __restrict__ R, const int* __restrict__ pos = nullptr, int t0 = 0) {
  extern __shared__ uint32_t s3bm[];       // ビットマップ（(ldsc + 31) / 32 語）
  __shared__ __align__(16) int hist[4096];  // sel2_row のヒストグラム。候補の値 cv[SEL3_CAP] と番号 ci[SEL3_CAP] もここ
  __shared__ int h256[256];
  __shared__ int s_w[72];
  __shared__ uint32_t s_pre;
  __shared__ int s_need, s_cnt, s_eqn;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int tg = t0 + t;
  const int q = pos ? pos[tg] : R->p0 + tg;
  const int nb = (q + 1) / IDX_CR;
  if (nb <= IDX_NB) { if (tid == 0) cnt_out[tg] = -1; return; }
  const uint32_t* u = (const uint32_t*)(sc + (size_t)t * ldsc);
  int* lst = lst_out + (size_t)tg * IDX_LST;
  uint32_t* cv = (uint32_t*)hist;
  int* ci = hist + SEL3_CAP;
  // 1) 標本の上から r 番目を T に。標本は 4 個（16 B）の塊を kg 塊おきに（読むセクタを減らす）。行が SEL3_CAP 個以下なら全部が候補（T = 0）
  uint32_t T = 0u;
  if (tid == 0) s_cnt = 0;
  if (nb > SEL3_CAP) {
    const int ng = nb / 4, kg = (ng + SEL3_CAP / 4 - 1) / (SEL3_CAP / 4), nsg = (ng + kg - 1) / kg, ns = 4 * nsg;
    const int r = min(ns, (SEL3_TARGET + kg - 1) / kg);
    for (int i = tid; i < nsg; i += SEL2_T) *(uint4*)(cv + 4 * i) = ((const uint4*)u)[(size_t)i * kg];
    __syncthreads();
    sel3_kth(cv, ns, r, h256, s_pre, s_need, s_eqn);
    T = s_pre;
  } else {
    __syncthreads();
  }
  // 2) T 以上を候補に（cv を上書きするのは sel3_kth の最後の __syncthreads の後）
  // 1 スレッドが 4 個 × 2 組を先に読む（ldsc は 4 の倍数で行は 16 B の境目から。読みの遅延を隠す。1 個ずつだと 120K で 5 ms）
  const uint4* u4 = (const uint4*)u;
  constexpr int SEL3_U = 2;
  for (int b0 = 0; b0 < nb; b0 += 4 * SEL2_T * SEL3_U) {
    uint4 xv[SEL3_U];
#pragma unroll
    for (int k = 0; k < SEL3_U; k++) {
      const int i4 = b0 / 4 + k * SEL2_T + tid;
      xv[k] = 4 * i4 < nb ? u4[i4] : make_uint4(0u, 0u, 0u, 0u);
    }
    int c = 0;
#pragma unroll
    for (int k = 0; k < SEL3_U; k++) {
      const int bb = 4 * (b0 / 4 + k * SEL2_T + tid);
      c += (bb < nb && xv[k].x >= T) + (bb + 1 < nb && xv[k].y >= T) + (bb + 2 < nb && xv[k].z >= T) + (bb + 3 < nb && xv[k].w >= T);
    }
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
    int base = 0;
    if (lane == 31 && inc) base = atomicAdd(&s_cnt, inc);
    base = __shfl_sync(0xffffffffu, base, 31);
    int at = base + inc - c;
#pragma unroll
    for (int k = 0; k < SEL3_U; k++) {
      const int bb = 4 * (b0 / 4 + k * SEL2_T + tid);
      const uint32_t xs[4] = {xv[k].x, xv[k].y, xv[k].z, xv[k].w};
#pragma unroll
      for (int e = 0; e < 4; e++)
        if (bb + e < nb && xs[e] >= T) { if (at < SEL3_CAP) { cv[at] = xs[e]; ci[at] = bb + e; } at++; }
    }
  }
  __syncthreads();
  const int C = s_cnt;
  if (C < IDX_NB || C > SEL3_CAP) {
    sel2_row(u, nb, q, lst, cnt_out + tg, hist, s_w, s_pre, s_need);
    return;
  }
  // 3) 候補の上から 512 番目
  sel3_kth(cv, C, IDX_NB, h256, s_pre, s_need, s_eqn);
  const uint32_t thr = s_pre;
  const int need_eq = s_need, eqn = s_eqn;
  // 4) ビットマップ
  const int W = (nb + 31) / 32;
  for (int i = tid; i < W; i += SEL2_T) s3bm[i] = 0u;
  __syncthreads();
  for (int i = tid; i < C; i += SEL2_T) {
    const uint32_t x = cv[i];
    bool sel = x >= thr;
    if (x == thr && need_eq < eqn) {  // 同じ値の中で番号の小さい need_eq 個（全部取るときは数えない）
      const int bi = ci[i];
      int rk = 0;
      for (int j = 0; j < C; j++) rk += (cv[j] == thr && ci[j] < bi);
      sel = rk < need_eq;
    }
    if (sel) atomicOr(&s3bm[ci[i] >> 5], 1u << (ci[i] & 31));
  }
  __syncthreads();
  int base = 0;
  for (int w0 = 0; w0 < W; w0 += SEL2_T) {
    const int wi = w0 + tid;
    uint32_t bits = wi < W ? s3bm[wi] : 0u;
    int tot;
    int o = sel3_scan(__popc(bits), s_w, tot) + base;
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1u;
      const int b = wi * 32 + bpos;
#pragma unroll
      for (int e = 0; e < IDX_CR; e++) lst[o * IDX_CR + e] = b * IDX_CR + e;
      o++;
    }
    base += tot;
  }
  if ((tid >> 5) == 0) {
    const int tail0 = nb * IDX_CR;
    for (int p = tail0 + lane; p <= q; p += 32) lst[IDX_NB * IDX_CR + (p - tail0)] = p;
    if (lane == 0) cnt_out[tg] = IDX_NB * IDX_CR + (q + 1 - tail0);
  }
}

// ---------------------------------------------------------------- 0065: decode の QSA の点数を global へ（文脈が k_idx_select の共有メモリに入らないとき）
// 式と足す順は k_idx_select と同じ（同じ点数 → k_idx_sel2 で同じ一覧）。ブロック = (塊 ISG_B 個の範囲, 行)、8 warp が塊を 1 個ずつ。
// 行 tg = t0 + blockIdx.y の位置は pos[tg]（まとめた decode）か R->p0 + tg、圧縮鍵は IP0 + slot[tg]·sIP（slot がなければ IP0）
constexpr int ISG_B = 256;
__global__ void __launch_bounds__(256) k_idx_score_g(const float* __restrict__ iq, const float* __restrict__ IP0, size_t sIP, const int* __restrict__ slot,
                                                     const int* __restrict__ pos, const Round* __restrict__ R, int t0, float* __restrict__ sc, int ldsc) {
  __shared__ float qs[IDX_H * IDX_D];
  const int t = blockIdx.y, tg = t0 + t, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int q = pos ? pos[tg] : R->p0 + tg;
  const int nb = (q + 1) / IDX_CR, b0 = blockIdx.x * ISG_B;
  if (nb <= IDX_NB || b0 >= nb) return;
  const float* IP = IP0 + (slot ? (size_t)slot[tg] * sIP : (size_t)0);
  for (int i = tid; i < IDX_H * IDX_D; i += blockDim.x) qs[i] = iq[(size_t)tg * IDX_H * IDX_D + i];
  __syncthreads();
  const int b1 = min(nb, b0 + ISG_B);
  for (int b = b0 + wid; b < b1; b += blockDim.x >> 5) {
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
    if (lane == 0) sc[(size_t)t * ldsc + b] = tot;
  }
}

// ---------------------------------------------------------------- 0068 Phase 3B: k_idx_fsc（点数 + 候補の絞り込み）と k_idx_sel4（候補から選ぶ）
// k_idx_score16h が点数の行（塊の数 nb 個の fp32）を全部書き、k_idx_sel3 がそれを 1 回読んでいた。長い文脈では行が大きく（1M で 1 行 1 MB）、
// 480K の prefill で attn.idx が 12%。ここでは
//  1) k_idx_fsc: k_idx_score16h と同じ mma・同じ式で点数を出す（値はビット一致）。先に標本のタイル S 個（64 塊ずつ、等間隔）の点数から、
//     クエリごとに上から R 番目を閾値 T にし（期待の候補数 FSC_M = 1536）、本番の走査で T 以上（uint32 のビット列で比べる。k_idx_sel3 と同じ）の
//     (値, 番号) だけを sc の行の先頭（値 FSC_CAP 個、番号 FSC_CAP 個、件数 1 個）に書く。候補が 512 未満か FSC_CAP を超えたクエリが
//     ブロックにあれば、そのクエリだけ点数の行を全部書き直し、件数を −2 にする
//  2) k_idx_sel4: 件数 −2 の行は sel2_row（k_idx_sel2 と同じ）。それ以外は候補の中の上から 512 番目 thr を k_idx_sel3 と同じ手順で選び、
//     一覧を書く。候補が 512 以上なら thr ≥ T なので thr 以上の要素は全部候補にある → 一覧は k_idx_sel2 / sel3 と同じ
// 使えるのは ldsc > 2·FSC_CAP（文脈 32K 以上）のとき。SENKOU_IDXF=0 で前の k_idx_score16h + k_idx_sel3、SENKOU_IDXF_CHECK=1 で両方を回して比べる
constexpr int FSC_CAP = 4096, FSC_M = 1536, FSC_TOPR = 24;
inline bool fsc_ok(int ldsc) { return ldsc > 2 * FSC_CAP; }
__device__ __forceinline__ void fsc_ins(uint32_t (&tp)[FSC_TOPR], uint32_t x) {  // 降順の上位 FSC_TOPR 個に x を入れる
  if (x <= tp[FSC_TOPR - 1]) return;
  tp[FSC_TOPR - 1] = x;
#pragma unroll
  for (int i = FSC_TOPR - 1; i > 0; i--) {
    const uint32_t a = tp[i - 1], b = tp[i];
    if (b > a) { tp[i - 1] = b; tp[i] = a; }
  }
}
__global__ void __launch_bounds__(256) k_idx_fsc(const float* __restrict__ iq, const __half* __restrict__ IPh, float* __restrict__ sc, int ldsc,
                                                 const Round* __restrict__ R, int n, int r0) {
  __shared__ __align__(16) __half ks[2][IX_KT * IX_LD];
  __shared__ int s_cnt[IX_QT];
  __shared__ int s_fb;
  const int t0 = r0 + blockIdx.x * IX_QT, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int p0 = R->p0;
  const int nq = min(IX_QT, r0 + n - t0);
  const int nbmax = (p0 + t0 + nq) / IDX_CR;
  if (nbmax <= IDX_NB) return;
  const int ql = 8 * w + g, tq = t0 + ql;
  const bool qv = ql < nq;
  const int nbq = qv ? (p0 + tq + 1) / IDX_CR : 0;
  const bool qsel = nbq > IDX_NB;  // このクエリは選ぶ
  uint32_t* rowp = (uint32_t*)(sc + (size_t)(qv ? tq - r0 : 0) * ldsc);
  if (tid < IX_QT) s_cnt[tid] = 0;
  if (tid == 0) s_fb = 0;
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
  // ms > 0: 標本のタイル b0 / IX_KT 番目（行 r の塊は標本の通し番号 i = b0 + r の (2i + 1)·nbmax / (2·ms)）
  auto ld = [&](int b0, int buf, int ms = 0) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int i = tid + e * 256, r = i >> 4, ch = i & 15;
      const int b = ms ? (int)(((long long)(b0 + r) * 2 + 1) * nbmax / (2LL * ms)) : b0 + r;
      const bool ok = b < nbmax;
      const __half* src = IPh + (size_t)(ok ? b : 0) * IDX_D + ch * 8;
      const unsigned d = (unsigned)__cvta_generic_to_shared(&ks[buf][r * IX_LD + ch * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
    }
    t8_commit();
  };
  // タイルの点数（k_idx_score16h と同じ mma と式）。v[2·nt + e] は塊 b0 + 8·nt + 2·c + e
  auto score = [&](int buf, uint32_t (&v)[16]) {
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
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
      for (int e = 0; e < 2; e++)
        v[2 * nt + e] = __float_as_uint(((fmaxf(acc[0][nt][e], 0.f) + fmaxf(acc[0][nt][2 + e], 0.f)) + fmaxf(acc[1][nt][e], 0.f)) + fmaxf(acc[1][nt][2 + e], 0.f));
  };
  const int ntl = (nbmax + IX_KT - 1) / IX_KT;
  // 1) 閾値 T。塊が FSC_CAP 個以下なら全部が候補（T = 0）
  uint32_t T = 0u;
  if (nbmax > FSC_CAP) {
    // 標本 ms = 64·S 個（塊を等間隔に 1 個ずつ）。上から Reff 番目を T に。期待の候補数 Reff·nb / ms ≈ FSC_M（Reff は FSC_TOPR まで）
    const int S = min(ntl, max(1, (int)(((long long)nbmax * FSC_TOPR + (long long)IX_KT * FSC_M - 1) / ((long long)IX_KT * FSC_M))));
    const int ms = IX_KT * S;
    const int Reff = min(FSC_TOPR, max(1, (int)((long long)FSC_M * ms / nbmax)));
    uint32_t tp[FSC_TOPR];
#pragma unroll
    for (int i = 0; i < FSC_TOPR; i++) tp[i] = 0u;
    int nval = 0;
    ld(0, 0, ms);
    for (int s = 0; s < S; s++) {
      const int buf = s & 1;
      t8_wait<0>();
      __syncthreads();
      if (s + 1 < S) ld((s + 1) * IX_KT, buf ^ 1, ms);
      if (!__any_sync(0xffffffffu, qsel)) continue;
      uint32_t v[16];
      score(buf, v);
      if (qsel) {
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int si = s * IX_KT + 8 * nt + 2 * c + e;
            const int b = (int)(((long long)si * 2 + 1) * nbmax / (2LL * ms));
            if (b < nbq) { fsc_ins(tp, v[2 * nt + e]); nval++; }
          }
      }
    }
    t8_wait<0>();
    __syncthreads();
    // 同じクエリの 4 レーン（c = 0..3）の上位を合わせて上から Reff 番目。標本が Reff 個に足りなければ T = 0（全部が候補 → 多すぎれば書き直し）
    int tot = nval;
    tot += __shfl_xor_sync(0xffffffffu, tot, 1); tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    uint32_t last = 0u;
    for (int r = 0; r < Reff; r++) {
      uint32_t m = tp[0];
      m = max(m, __shfl_xor_sync(0xffffffffu, m, 1)); m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
      // 最大を持つレーンのうち c の最も小さい 1 本が外す
      const unsigned own = __ballot_sync(0xffffffffu, tp[0] == m) >> (lane & ~3) & 0xFu;
      if ((own & ((1u << c) - 1u)) == 0u && tp[0] == m) {
#pragma unroll
        for (int i = 0; i < FSC_TOPR - 1; i++) tp[i] = tp[i + 1];
        tp[FSC_TOPR - 1] = 0u;
      }
      last = m;
    }
    T = tot >= Reff ? last : 0u;
  }
  // 2) 本番の走査: T 以上を候補に。PASS 1 は書き直し（候補が足りない / 多すぎるクエリの点数の行を全部）
  for (int pass = 0; pass < 2; pass++) {
    const bool fbq = pass == 1 && qsel && (s_cnt[ql] < IDX_NB || s_cnt[ql] > FSC_CAP);
    if (pass == 1) {
      if (!s_fb) break;
      __syncthreads();  // s_cnt を読み終えてから
    }
    ld(0, 0);
    int buf = 0;
    for (int b0 = 0; b0 < nbmax; b0 += IX_KT, buf ^= 1) {
      t8_wait<0>();
      __syncthreads();
      if (b0 + IX_KT < nbmax) ld(b0 + IX_KT, buf ^ 1);
      if (!__any_sync(0xffffffffu, pass == 0 ? qsel : fbq)) continue;
      uint32_t v[16];
      score(buf, v);
      if (pass == 0) {
        int k = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) k += qsel && b0 + 8 * (j >> 1) + 2 * c + (j & 1) < nbq && v[j] >= T;
        if (__any_sync(0xffffffffu, k > 0) && k > 0) {
          int at = atomicAdd(&s_cnt[ql], k);
#pragma unroll
          for (int j = 0; j < 16; j++) {
            const int b = b0 + 8 * (j >> 1) + 2 * c + (j & 1);
            if (qsel && b < nbq && v[j] >= T) {
              if (at < FSC_CAP) { rowp[at] = v[j]; rowp[FSC_CAP + at] = (uint32_t)b; }
              at++;
            }
          }
        }
      } else if (fbq) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int b = b0 + 8 * (j >> 1) + 2 * c + (j & 1);
          if (b < nbq) rowp[b] = v[j];
        }
      }
    }
    t8_wait<0>();
    __syncthreads();
    if (pass == 0) {
      if (tid < IX_QT && tid < nq) {
        const int nbt = (p0 + t0 + tid + 1) / IDX_CR, cn = s_cnt[tid];
        if (nbt > IDX_NB && (cn < IDX_NB || cn > FSC_CAP)) s_fb = 1;
      }
      __syncthreads();
    }
  }
  // 件数（書き直した行は −2）。書き直した行は点数が [0, nbq) を占めるので、件数は行の最後（ldsc − 1。nbq < ldsc）に
  if (qsel && c == 0) {
    const int cn = s_cnt[ql];
    rowp[ldsc - 1] = (uint32_t)((cn < IDX_NB || cn > FSC_CAP) ? -2 : cn);
  }
}
__global__ void __launch_bounds__(SEL2_T) k_idx_sel4(const float* __restrict__ sc, int ldsc, int* __restrict__ lst_out, int* __restrict__ cnt_out,
                                                     const Round* __restrict__ R, int t0 = 0) {
  extern __shared__ uint32_t s4bm[];                 // ビットマップ（sel3_smem(ldsc)）
  __shared__ __align__(16) uint32_t cbuf[2 * FSC_CAP];  // 候補の値と番号。書き直した行では sel2_row の hist（4096 個）
  __shared__ int h256[256];
  __shared__ int s_w[72];
  __shared__ uint32_t s_pre;
  __shared__ int s_need, s_eqn;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int tg = t0 + t;
  const int q = R->p0 + tg;
  const int nb = (q + 1) / IDX_CR;
  if (nb <= IDX_NB) { if (tid == 0) cnt_out[tg] = -1; return; }
  const uint32_t* u = (const uint32_t*)(sc + (size_t)t * ldsc);
  int* lst = lst_out + (size_t)tg * IDX_LST;
  const int C = (int)u[ldsc - 1];
  if (C < 0) {
    sel2_row(u, nb, q, lst, cnt_out + tg, (int*)cbuf, s_w, s_pre, s_need);
    return;
  }
  uint32_t* cv = cbuf;
  int* ci = (int*)cbuf + FSC_CAP;
  for (int i = tid; i < C; i += SEL2_T) { cv[i] = u[i]; ci[i] = (int)u[FSC_CAP + i]; }
  __syncthreads();
  sel3_kth(cv, C, IDX_NB, h256, s_pre, s_need, s_eqn);
  const uint32_t thr = s_pre;
  const int need_eq = s_need, eqn = s_eqn;
  const int W = (nb + 31) / 32;
  for (int i = tid; i < W; i += SEL2_T) s4bm[i] = 0u;
  __syncthreads();
  for (int i = tid; i < C; i += SEL2_T) {
    const uint32_t x = cv[i];
    bool sel = x >= thr;
    if (x == thr && need_eq < eqn) {
      const int bi = ci[i];
      int rk = 0;
      for (int j = 0; j < C; j++) rk += (cv[j] == thr && ci[j] < bi);
      sel = rk < need_eq;
    }
    if (sel) atomicOr(&s4bm[ci[i] >> 5], 1u << (ci[i] & 31));
  }
  __syncthreads();
  int base = 0;
  for (int w0 = 0; w0 < W; w0 += SEL2_T) {
    const int wi = w0 + tid;
    uint32_t bits = wi < W ? s4bm[wi] : 0u;
    int tot;
    int o = sel3_scan(__popc(bits), s_w, tot) + base;
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1u;
      const int b = wi * 32 + bpos;
#pragma unroll
      for (int e = 0; e < IDX_CR; e++) lst[o * IDX_CR + e] = b * IDX_CR + e;
      o++;
    }
    base += tot;
  }
  if ((tid >> 5) == 0) {
    const int tail0 = nb * IDX_CR;
    for (int p = tail0 + lane; p <= q; p += 32) lst[IDX_NB * IDX_CR + (p - tail0)] = p;
    if (lane == 0) cnt_out[tg] = IDX_NB * IDX_CR + (q + 1 - tail0);
  }
}

}  // namespace senkou
