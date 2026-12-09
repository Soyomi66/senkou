// senkou の単体テスト。実モデルは読まない（乱数で作った重みと、ggml の式を写した CPU 参照で比べる）。
//   ./build/senkou_test            全部
//   ./build/senkou_test gemv       名前に含む項目だけ
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>
#include "model.hpp"
#include "legacy_kernels.cuh"
#include "accept.cuh"
#include "prefill.cuh"
#include "prefill_tc.cuh"
#include "q8g.cuh"
#include "cli.hpp"
#include "batch.cuh"
#include "prefix_cache.hpp"
#include "serve_io.hpp"
#include "dflash2.cuh"
#include <dirent.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <deque>
#include <functional>

using namespace senkou;
namespace LG = senkou_legacy;
// 最適化前のカーネル（legacy_kernels.cuh）に同じ記述子を渡すための写し（構造体の並びは同じ）
template <class A, class B> static A conv(const B& b) { static_assert(sizeof(A) == sizeof(B), "layout"); A a; memcpy(&a, &b, sizeof a); return a; }
namespace senkou_legacy {
__global__ void k_dequant_probe_rows(QW w, int rows, float* y) {
  for (int r = blockIdx.x; r < rows; r += gridDim.x) dequant_row_dev(w, (size_t)r, y + (size_t)r * w.K, threadIdx.x, blockDim.x);
}
}  // namespace senkou_legacy

static int g_fail = 0;
static void report(const char* name, bool ok, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt);
  char buf[512]; vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
  printf("[%s] %-34s %s\n", ok ? "PASS" : "FAIL", name, buf);
  if (!ok) g_fail++;
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  uint32_t u32() { return (uint32_t)(u64() >> 32); }
  float uni() { return (u32() >> 8) * (1.0f / 16777216.0f); }        // [0,1)
  float sym() { return uni() * 2.f - 1.f; }                          // [-1,1)
  float gauss() { float a = uni() + 1e-7f, b = uni(); return sqrtf(-2.f * logf(a)) * cosf(6.2831853f * b); }
};

template <class T> T* dev_copy(const std::vector<T>& v) {
  T* p; SENKOU_CK(cudaMalloc((void**)&p, std::max<size_t>(v.size(), 1) * sizeof(T)));
  if (!v.empty()) SENKOU_CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template <class T> std::vector<T> host_copy(const T* p, size_t n) {
  std::vector<T> v(n); SENKOU_CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v;
}
static QW upload(const Packed& P, std::vector<void*>& keep) {
  QW w{}; w.fmt = P.fmt; w.K = P.K; w.rows = (int)P.rows; w.q_rs = P.q_rs; w.aux_rs = P.aux_rs; w.d_rs = P.d_rs;
  w.q = dev_copy(P.q); keep.push_back((void*)w.q);
  if (!P.aux.empty()) { w.aux = dev_copy(P.aux); keep.push_back((void*)w.aux); }
  if (!P.d.empty()) { w.d = (const __half*)dev_copy(P.d); keep.push_back((void*)w.d); }
  return w;
}

// ---------------------------------------------------------------- 乱数の ggml ブロック列
static uint16_t rand_d(Rng& r, float lo, float hi) { return f2h(lo + (hi - lo) * r.uni()); }
// 0060: NVFP4 の行（qs は乱数、sc は正の FP8（指数 4..12 = 2^-3..2^5）、scale2 は dscale·(1〜3)·1e-3）
static std::vector<uint8_t> rand_nvfp4(int64_t rows, int K, Rng& r, float dscale) {
  const size_t rb = ggml_row_bytes(GT_NVFP4, K);
  std::vector<uint8_t> v(rb * rows);
  for (int64_t i = 0; i < rows; i++) {
    uint8_t* R = v.data() + i * rb;
    for (int b = 0; b < K / 256; b++) {
      for (int j = 0; j < 128; j++) R[b * 144 + j] = (uint8_t)r.u32();
      for (int j = 0; j < 16; j++) R[b * 144 + 128 + j] = (uint8_t)(((4 + r.u32() % 9) << 3) | (r.u32() & 7));
    }
    const float s2 = dscale * 1e-3f * (1.f + 2.f * r.uni());
    memcpy(R + (K / 256) * 144, &s2, 4);
  }
  return v;
}
// 0061: Q3F の行（ビット面は乱数、u8 は 1..255、行の s は dscale·(0.5〜1.5)·4e-6 で |w| ≲ dscale·0.13）
static std::vector<uint8_t> rand_q3f(int64_t rows, int K, Rng& r, float dscale) {
  const size_t rb = ggml_row_bytes(GT_Q3F, K); const int nc = K / 32;
  std::vector<uint8_t> v(rb * rows);
  for (int64_t i = 0; i < rows; i++) {
    uint8_t* R = v.data() + i * rb;
    for (int j = 0; j < 12 * nc; j++) R[j] = (uint8_t)r.u32();
    for (int c = 0; c < nc; c++) R[12 * nc + c] = (uint8_t)(1 + r.u32() % 255);
    const float s = dscale * 4e-6f * (0.5f + r.uni());
    memcpy(R + 13 * nc, &s, 4);
  }
  return v;
}
static std::vector<uint8_t> rand_blocks(uint32_t type, int64_t rows, int K, Rng& r, float dscale = 1.f) {
  if (type == GT_NVFP4) return rand_nvfp4(rows, K, r, dscale);
  if (type == GT_Q3F) return rand_q3f(rows, K, r, dscale);
  if (type == GT_FP8_B128) {  // 0069: fp8 は NaN（0x7F / 0xFF）以外の全バイト、倍率は正（|w| ≲ 1.1·dscale）
    const size_t rb = ggml_row_bytes(type, K);
    std::vector<uint8_t> v(rb * rows);
    for (int64_t i = 0; i < rows * (K / 128); i++) {
      uint8_t* B = v.data() + i * 132;
      for (int j = 0; j < 128; j++) { uint8_t b = (uint8_t)r.u32(); if ((b & 0x7F) == 0x7F) b ^= 1; B[j] = b; }
      const float sc = (1e-3f + 3.9e-2f * r.uni()) * dscale / 16.f;
      memcpy(B + 128, &sc, 4);
    }
    return v;
  }
  const size_t rb = ggml_row_bytes(type, K);
  std::vector<uint8_t> v(rb * rows);
  for (auto& b : v) b = (uint8_t)r.u32();
  int qk, bs; ggml_block(type, qk, bs);
  const int64_t nblk = rows * (K / qk);
  for (int64_t i = 0; i < nblk; i++) {
    uint8_t* B = v.data() + i * bs;
    uint16_t d;
    switch (type) {
      case GT_F32: { const float x = r.gauss(); memcpy(B, &x, 4); break; }
      case GT_BF16: { const float x = r.gauss() * (dscale < 1.f ? dscale : 1.f); uint32_t u; memcpy(&u, &x, 4); const uint16_t h = (uint16_t)(u >> 16); memcpy(B, &h, 2); break; }
      case GT_Q6_K: d = rand_d(r, 1e-4f * dscale, 3e-3f * dscale); memcpy(B + 208, &d, 2); break;
      case GT_Q4_K: case GT_Q5_K: {  // 0059: d と dmin（正。実モデルと同じ向き）
        d = rand_d(r, 1e-4f * dscale, 3e-3f * dscale); memcpy(B, &d, 2);
        const uint16_t dm = rand_d(r, 1e-4f * dscale, 4e-3f * dscale); memcpy(B + 2, &dm, 2); break;
      }
      case GT_F16: { const uint16_t h = f2h(r.gauss() * dscale); memcpy(B, &h, 2); break; }
      case GT_Q5_1: {  // 0069: d（正）と m（符号つき）
        d = rand_d(r, 1e-3f * dscale, 4e-2f * dscale); memcpy(B, &d, 2);
        uint16_t m = rand_d(r, 1e-3f * dscale, 4e-1f * dscale); if (r.u32() & 1) m |= 0x8000; memcpy(B + 2, &m, 2); break;
      }
      case GT_Q8_0: case GT_Q5_0: case GT_Q2_0: case GT_IQ4_NL:
      case GT_IQ4_XS: case GT_IQ3_XXS: case GT_IQ2_S:
        d = rand_d(r, 1e-3f * dscale, 4e-2f * dscale); if (r.u32() & 1) d |= 0x8000; memcpy(B, &d, 2); break;
    }
  }
  return v;
}

// ---------------------------------------------------------------- 1) 全形式の GEMV（T = 1, 4, 8）と、値どおりのデコード
__global__ void k_dequant_rows(QW w, int rows, float* y) {
  for (int r = blockIdx.x; r < rows; r += gridDim.x) dequant_row_dev(w, (size_t)r, y + (size_t)r * w.K, threadIdx.x, blockDim.x);
}
// 最適化前の k_gemv（エンジンと同じ起動の形）
template <int T>
static void legacy_gemv(const std::vector<Seg>& v, const float* x, int ldx, const int* pos, std::vector<void*>& keep) {
  std::vector<LG::Seg> lv;
  int rb = 0;
  for (auto s : v) { s.row_begin = rb; rb += s.w.rows; lv.push_back(conv<LG::Seg>(s)); }
  LG::Seg* d = dev_copy(lv); keep.push_back(d);
  const int blocks = std::max(1, std::min((rb + 7) / 8, 4096));
  LG::k_gemv<T><<<blocks, 256>>>(d, (int)lv.size(), rb, x, ldx, pos);
}
static void legacy_gemv_T(int T, const std::vector<Seg>& v, const float* x, int ldx, const int* pos, std::vector<void*>& keep) {
  switch (T) {
    case 1: legacy_gemv<1>(v, x, ldx, pos, keep); break; case 2: legacy_gemv<2>(v, x, ldx, pos, keep); break;
    case 3: legacy_gemv<3>(v, x, ldx, pos, keep); break; case 4: legacy_gemv<4>(v, x, ldx, pos, keep); break;
    case 5: legacy_gemv<5>(v, x, ldx, pos, keep); break; case 6: legacy_gemv<6>(v, x, ldx, pos, keep); break;
    case 7: legacy_gemv<7>(v, x, ldx, pos, keep); break; case 8: legacy_gemv<8>(v, x, ldx, pos, keep); break;
  }
}

// GPU の y と CPU の y（double）を、行ごとの Σ|w·x| で割った誤差で比べる
static double rel_err(const std::vector<float>& W, const std::vector<float>& X, const std::vector<float>& Y, int rows, int K, int T) {
  double worst = 0;
  for (int t = 0; t < T; t++)
    for (int r = 0; r < rows; r++) {
      double s = 0, a = 0;
      for (int k = 0; k < K; k++) { const double p = (double)W[(size_t)r * K + k] * X[(size_t)t * K + k]; s += p; a += fabs(p); }
      worst = std::max(worst, fabs(Y[(size_t)t * rows + r] - s) / (a + 1e-30));
    }
  return worst;
}

static void test_gemv_one(const char* name, uint32_t gtype, int K, int rows, Rng& rng, bool q4f = false) {
  std::vector<void*> keep;
  std::vector<float> W((size_t)rows * K);
  Packed P;
  if (q4f) {
    std::vector<float> src((size_t)rows * K);
    for (auto& v : src) v = rng.gauss() * 0.02f;
    P = quantize_q4f(src.data(), rows, K);
    for (int r = 0; r < rows; r++) ref_dequant_q4f_row(P, r, W.data() + (size_t)r * K);
  } else {
    std::vector<uint8_t> blk = rand_blocks(gtype, rows, K, rng);
    const size_t rb = ggml_row_bytes(gtype, K);
    for (int r = 0; r < rows; r++) ref_dequant_row(gtype, blk.data() + r * rb, K, W.data() + (size_t)r * K);
    P = repack(gtype, blk.data(), rows, K);
  }
  // 16 B 境界と、パディングなし（行の長さ = 中身の長さ）
  const bool aligned = P.q_rs % 16 == 0;
  QW w = upload(P, keep);
  // 値どおり: GPU のデコード結果が CPU 参照とビット単位で同じ
  float* dy; SENKOU_CK(cudaMalloc(&dy, W.size() * 4)); keep.push_back(dy);
  k_dequant_rows<<<std::min(rows, 1024), 128>>>(w, rows, dy);
  SENKOU_CK(cudaGetLastError());
  std::vector<float> Wg = host_copy(dy, W.size());
  const bool bitexact = memcmp(Wg.data(), W.data(), W.size() * 4) == 0;
  // 最適化前のデコード（legacy、__constant__ の表）とも同じビット列
  LG::k_dequant_probe_rows<<<std::min(rows, 1024), 128>>>(conv<LG::QW>(w), rows, dy);
  SENKOU_CK(cudaDeviceSynchronize());
  const bool bitexact_lg = memcmp(host_copy(dy, W.size()).data(), W.data(), W.size() * 4) == 0;
  double worst = 0;
  int lg_diff = 0;
  for (int T : {1, 4, 8}) {
    std::vector<float> X((size_t)T * K);
    for (auto& v : X) v = rng.gauss();
    float* dx = dev_copy(X); keep.push_back(dx);
    float *dout, *dlg; SENKOU_CK(cudaMalloc(&dout, (size_t)T * rows * 4)); keep.push_back(dout);
    SENKOU_CK(cudaMalloc(&dlg, (size_t)T * rows * 4)); keep.push_back(dlg);
    Seg s{}; s.w = w; s.y = dout; s.ldy = rows; s.op = OP_STORE;
    SegList L = make_seglist({s}); keep.push_back(L.d);
    launch_gemv(T, L, dx, K, K, nullptr, 0);
    s.y = dlg;
    legacy_gemv_T(T, {s}, dx, K, nullptr, keep);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> Y = host_copy(dout, (size_t)T * rows), Yl = host_copy(dlg, (size_t)T * rows);
    worst = std::max(worst, rel_err(W, X, Y, rows, K, T));
    for (size_t i = 0; i < Y.size(); i++) lg_diff += memcmp(&Y[i], &Yl[i], 4) != 0;
  }
  char nm[64]; snprintf(nm, sizeof nm, "gemv %s K=%d", name, K);
  report(nm, worst < 1e-4 && bitexact && bitexact_lg && lg_diff == 0 && aligned,
         "T=1,4,8 max rel err %.2e, dequant bit-exact %s/legacy %s, vs legacy gemv %d diffs, row %d B (16B %s), %.3f bpw",
         worst, bitexact ? "yes" : "NO", bitexact_lg ? "yes" : "NO", lg_diff, P.q_rs, aligned ? "ok" : "NG", 8.0 * (P.q_rs + P.aux_rs + 2.0 * P.d_rs) / K);
  for (void* p : keep) cudaFree(p);
}
static void test_gemv() {
  Rng rng(1);
  struct C { const char* n; uint32_t t; int K; } cs[] = {
    {"Q8_0", GT_Q8_0, 2560}, {"Q8_0", GT_Q8_0, 10240}, {"Q6_K", GT_Q6_K, 2560}, {"Q6_K", GT_Q6_K, 6144},
    {"Q5_0", GT_Q5_0, 640}, {"Q2_0", GT_Q2_0, 640}, {"Q2_0", GT_Q2_0, 2560}, {"IQ4_NL", GT_IQ4_NL, 640}, {"IQ4_NL", GT_IQ4_NL, 160},
    {"IQ4_XS", GT_IQ4_XS, 2560}, {"IQ3_XXS", GT_IQ3_XXS, 2560}, {"IQ2_S", GT_IQ2_S, 2560},
    {"BF16", GT_BF16, 2560}, {"F32", GT_F32, 2560}, {"F32", GT_F32, 10240},
  };
  for (auto& c : cs) test_gemv_one(c.n, c.t, c.K, 200, rng);
  test_gemv_one("Q4F", 0, 2560, 200, rng, true);
  test_gemv_one("Q4F", 0, 320, 200, rng, true);
  // 2 形式の組（Q6_K + F32、Q6_K + BF16）と、K が大きくタイルに分ける場合（Q8_0 K=6144 の T=5..8）、OP の種類を、最適化前とビット単位で
  struct PC { const char* n; uint32_t a, b; int K, ra, rb; } pcs[] = {
    {"Q6_K+F32 K=2560", GT_Q6_K, GT_F32, 2560, 300, 96}, {"Q6_K+BF16 K=2560", GT_Q6_K, GT_BF16, 2560, 260, 128},
    {"Q8_0 K=6144 (tiles)", GT_Q8_0, GT_Q8_0, 6144, 300, 0}, {"F32+Q6_K K=2560", GT_F32, GT_Q6_K, 2560, 513, 640},
  };
  for (auto& pc : pcs) {
    std::vector<void*> keep;
    auto ba = rand_blocks(pc.a, pc.ra, pc.K, rng); QW wa = upload(repack(pc.a, ba.data(), pc.ra, pc.K), keep);
    QW wb{};
    if (pc.rb) { auto bb = rand_blocks(pc.b, pc.rb, pc.K, rng); wb = upload(repack(pc.b, bb.data(), pc.rb, pc.K), keep); }
    int diffs = 0, nval = 0;
    for (int T = 1; T <= 8; T++) {
      std::vector<float> X((size_t)T * pc.K); for (auto& v : X) v = rng.gauss();
      std::vector<float> Y0(40000); for (auto& v : Y0) v = rng.gauss();
      std::vector<float> inj((size_t)T * 4); for (auto& v : inj) v = rng.gauss();
      float* dx = dev_copy(X); float* dinj = dev_copy(inj); keep.push_back(dx); keep.push_back(dinj);
      float* dy[2]; for (auto& p : dy) { p = dev_copy(Y0); keep.push_back(p); }
      int* dpos = dev_copy(std::vector<int>{5}); keep.push_back(dpos);
      for (int which = 0; which < 2; which++) {
        std::vector<Seg> v;
        Seg s{}; s.w = wa; s.y = dy[which]; s.ldy = std::max(512, pc.ra); s.op = pc.ra > 512 ? OP_RING16 : OP_SILU_SCALE; s.alpha = 0.25f; v.push_back(s);
        if (pc.rb) { Seg s2{}; s2.w = wb; s2.y = dy[which] + 16384; s2.ldy = std::max(512, pc.rb); s2.op = OP_HCCOMB; s2.p0 = dinj; v.push_back(s2); }
        if (which == 0) { SegList L = make_seglist(v); keep.push_back(L.d); launch_gemv(T, L, dx, pc.K, pc.K, dpos, 0); }
        else legacy_gemv_T(T, v, dx, pc.K, dpos, keep);
      }
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<float> a = host_copy(dy[0], Y0.size()), b = host_copy(dy[1], Y0.size());
      for (size_t i = 0; i < a.size(); i++) { diffs += memcmp(&a[i], &b[i], 4) != 0; nval += a[i] != Y0[i]; }
    }
    char nm[64]; snprintf(nm, sizeof nm, "gemv pair %s", pc.n);
    report(nm, diffs == 0 && nval > 0, "T=1..8 vs legacy: %d diffs (%d values written)", diffs, nval);
    for (void* p : keep) cudaFree(p);
  }
  // 0068 Phase 3A: 35B の形式の組で「T 行の各行 == その行だけを T = 1 で」（投機の検証の行が T に依らないこと）。OP_STORE、K 2048
  struct RC { const char* n; uint32_t a, b; int ra, rb; } rcs[] = {
    {"Q8_0+BF16", GT_Q8_0, GT_BF16, 300, 96}, {"Q8_0+F32", GT_Q8_0, GT_F32, 300, 96}, {"BF16+BF16", GT_BF16, GT_BF16, 300, 96},
    {"BF16+Q8_0", GT_BF16, GT_Q8_0, 300, 96}, {"Q8_0", GT_Q8_0, GT_Q8_0, 397, 0}, {"BF16", GT_BF16, GT_BF16, 397, 0}, {"F32", GT_F32, GT_F32, 397, 0},
  };
  for (auto& rc : rcs) {
    const int K = 2048, R = rc.ra + rc.rb;
    std::vector<void*> keep;
    auto ba = rand_blocks(rc.a, rc.ra, K, rng); QW wa = upload(repack(rc.a, ba.data(), rc.ra, K), keep);
    QW wb{};
    if (rc.rb) { auto bb = rand_blocks(rc.b, rc.rb, K, rng); wb = upload(repack(rc.b, bb.data(), rc.rb, K), keep); }
    if (!gemv_pair_supported(wa.fmt, rc.rb ? wb.fmt : wa.fmt)) { for (void* p : keep) cudaFree(p); continue; }  // 125B のビルドにない組
    float* dy = nullptr; SENKOU_CK(cudaMalloc(&dy, (size_t)TMAX * R * 4)); keep.push_back(dy);
    std::vector<Seg> v;
    Seg s0{}; s0.w = wa; s0.y = dy; s0.ldy = R; s0.op = OP_STORE; v.push_back(s0);
    if (rc.rb) { Seg s1{}; s1.w = wb; s1.y = dy + rc.ra; s1.ldy = R; s1.op = OP_STORE; v.push_back(s1); }
    SegList L = make_seglist(v); keep.push_back(L.d);
    std::vector<float> X((size_t)TMAX * K); for (auto& x : X) x = rng.gauss();
    float* dx = dev_copy(X); keep.push_back(dx);
    std::vector<std::vector<float>> one(TMAX);
    for (int t = 0; t < TMAX; t++) {
      launch_gemv(1, L, dx + (size_t)t * K, K, K, nullptr, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<float> y = host_copy(dy, (size_t)R); one[t] = y;
    }
    int diffs = 0, nv = 0, worstT = 0;
    for (int T = 2; T <= TMAX; T++) {
      launch_gemv(T, L, dx, K, K, nullptr, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<float> y = host_copy(dy, (size_t)T * R);
      for (int t = 0; t < T; t++)
        for (int r = 0; r < R; r++) { nv++; if (memcmp(&y[(size_t)t * R + r], &one[t][r], 4)) { diffs++; worstT = T; } }
    }
    char nm[80]; snprintf(nm, sizeof nm, "gemv rows %s (T rows == T=1)", rc.n);
    report(nm, diffs == 0, "K %d, rows %d, T=2..%d: %d / %d values differ (last T with a diff %d)", K, R, TMAX, diffs, nv, worstT);
    for (void* p : keep) cudaFree(p);
  }
}

// ---------------------------------------------------------------- 2) GDN の状態更新と巻き戻し
// CPU 参照: delta-net-base.cpp の build_delta_net_autoregressive を 1 トークンずつ（conv・silu・L2 norm・gate・β・RMSNorm・sigmoid(z) まで）
struct GdnRef {
  std::vector<float> S;  // [48][128 v][128 k]
  std::vector<std::vector<float>> raw;  // 位置ごとの W_qkv の出力
  std::vector<float> cw, dt, sa, nw;
  GdnRef(const std::vector<float>& cw_, const std::vector<float>& dt_, const std::vector<float>& sa_, const std::vector<float>& nw_)
    : S((size_t)NVH * DS * DS, 0.f), cw(cw_), dt(dt_), sa(sa_), nw(nw_) {}
  // 位置 pos のトークン（raw[pos] を置いてから呼ぶ）。out[VD]
  void step(int pos, const float* z, const float* ab, float* out) {
    std::vector<float> conv(QKV);
    for (int ch = 0; ch < QKV; ch++) {
      float acc = 0.f;
      for (int k = 0; k < 4; k++) { const int pp = pos - 3 + k; acc += (pp >= 0 ? raw[pp][ch] : 0.f) * cw[(size_t)ch * 4 + k]; }
      conv[ch] = acc / (1.0f + expf(-acc));
    }
    auto l2 = [](float* v) {
      double ss = 0; for (int i = 0; i < DS; i++) ss += (double)v[i] * v[i];
      const float sc = 1.0f / sqrtf((float)(ss / DS) + EPS / DS), inv = 1.0f / sqrtf((float)DS);
      for (int i = 0; i < DS; i++) v[i] = (v[i] * sc) * inv;
    };
    std::vector<float> q(NKH * DS), k(NKH * DS);
    for (int i = 0; i < NKH * DS; i++) { q[i] = conv[i]; k[i] = conv[NKH * DS + i]; }
    for (int h = 0; h < NKH; h++) { l2(&q[h * DS]); l2(&k[h * DS]); }
    for (int h = 0; h < NVH; h++) {
      const float* kh = &k[(h % NKH) * DS]; const float* qh = &q[(h % NKH) * DS];
      const float* vh = &conv[2 * NKH * DS + h * DS];
      const float al = ab[h] + dt[h];
      const float g = (al > 20.f ? al : logf(1.f + expf(al))) * sa[h];
      const float beta = 1.f / (1.f + expf(-ab[NVH + h]));
      const float eg = expf(g);
      float* Sh = &S[(size_t)h * DS * DS];
      float o[DS];
      for (int j = 0; j < DS; j++) {
        double sk = 0;
        for (int i = 0; i < DS; i++) { Sh[j * DS + i] *= eg; sk += (double)Sh[j * DS + i] * kh[i]; }
        const float d = (vh[j] - (float)sk) * beta;
        double oo = 0;
        for (int i = 0; i < DS; i++) { Sh[j * DS + i] += kh[i] * d; oo += (double)Sh[j * DS + i] * (qh[i] / sqrtf((float)DS)); }
        o[j] = (float)oo;
      }
      double ss = 0; for (int j = 0; j < DS; j++) ss += (double)o[j] * o[j];
      const float sc = 1.0f / sqrtf((float)(ss / DS) + EPS);
      for (int j = 0; j < DS; j++) out[h * DS + j] = (o[j] * sc) * nw[j] * (1.f / (1.f + expf(-z[h * DS + j])));
    }
  }
};
template <int T> static void launch_gdn(GdnArgs a, const Round* R) { k_gdn<T><<<NVH, 512>>>(a, R); }
static void launch_gdn_T(int T, GdnArgs a, const Round* R) {
  switch (T) { case 1: launch_gdn<1>(a, R); break; case 2: launch_gdn<2>(a, R); break; case 3: launch_gdn<3>(a, R); break;
               case 4: launch_gdn<4>(a, R); break; case 5: launch_gdn<5>(a, R); break; case 6: launch_gdn<6>(a, R); break;
               case 7: launch_gdn<7>(a, R); break; case 8: launch_gdn<8>(a, R); break; }
}
static void test_gdn() {
  Rng rng(7);
  std::vector<float> cw((size_t)QKV * 4), dt(NVH), sa(NVH), nw(DS);
  for (auto& v : cw) v = rng.sym() * 0.5f;
  for (auto& v : dt) v = rng.sym();
  for (auto& v : sa) v = -expf(rng.sym());
  for (auto& v : nw) v = 1.f + 0.1f * rng.sym();
  GdnRef ref(cw, dt, sa, nw);
  std::vector<void*> keep;
  GdnArgs a{};
  float *S, *ring, *z, *ab, *log, *out;
  SENKOU_CK(cudaMalloc(&S, (size_t)NVH * DS * DS * 4)); SENKOU_CK(cudaMemset(S, 0, (size_t)NVH * DS * DS * 4));
  SENKOU_CK(cudaMalloc(&ring, (size_t)GDN_RING * QKV * 4)); SENKOU_CK(cudaMemset(ring, 0, (size_t)GDN_RING * QKV * 4));
  SENKOU_CK(cudaMalloc(&z, (size_t)TMAX * VD * 4)); SENKOU_CK(cudaMalloc(&ab, (size_t)TMAX * 2 * NVH * 4));
  SENKOU_CK(cudaMalloc(&log, (size_t)TMAX * NVH * LOGW * 4)); SENKOU_CK(cudaMalloc(&out, (size_t)TMAX * VD * 4));
  a.S = S; a.ring = ring; a.z = z; a.ab = ab; a.log = log; a.out = out;
  a.conv_w = dev_copy(cw); a.dt = dev_copy(dt); a.ssm_a = dev_copy(sa); a.norm_w = dev_copy(nw);
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  // ラウンド: (T, 採用数)。採用しなかったトークンは次のラウンドで別の値に置き換える（投機の不採用と同じ）
  const int plan[][2] = {{4, 4}, {5, 2}, {8, 3}, {1, 1}, {6, 6}, {3, 1}, {8, 8}, {2, 0}, {7, 5}};
  int p0 = 0, n_pend = 0;
  double worst = 0;
  int npos = 0;
  for (auto& pl : plan) {
    const int T = pl[0], acc = pl[1];
    std::vector<float> zh((size_t)T * VD), abh((size_t)T * 2 * NVH);
    std::vector<std::vector<float>> rw(T, std::vector<float>(QKV));
    for (auto& v : zh) v = rng.gauss();
    for (auto& v : abh) v = rng.gauss();
    for (auto& r : rw) for (auto& v : r) v = rng.gauss();
    for (int t = 0; t < T; t++) SENKOU_CK(cudaMemcpy(ring + (size_t)((p0 + t) & 15) * QKV, rw[t].data(), QKV * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(z, zh.data(), zh.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(ab, abh.data(), abh.size() * 4, cudaMemcpyHostToDevice));
    Round R{p0, n_pend, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
    launch_gdn_T(T, a, dR);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> og = host_copy(out, (size_t)T * VD);
    // 参照は「採用したトークン」の列を 1 本ずつ進める。採用しない T − acc 個の出力も、その位置までの状態から作られているはず
    GdnRef probe = ref;
    for (int t = 0; t < T; t++) {
      if ((int)probe.raw.size() <= p0 + t) probe.raw.resize(p0 + t + 1);
      probe.raw[p0 + t] = rw[t];
      std::vector<float> o(VD);
      probe.step(p0 + t, &zh[(size_t)t * VD], &abh[(size_t)t * 2 * NVH], o.data());
      for (int i = 0; i < VD; i++) worst = std::max(worst, (double)fabsf(o[i] - og[(size_t)t * VD + i]) / (1.0 + fabsf(o[i])));
      npos++;
      if (t + 1 == acc) ref = probe;
    }
    if (acc == 0) ref.raw.resize(p0);
    ref.raw.resize(p0 + acc);
    p0 += acc; n_pend = acc;
  }
  // 最後に確定（T=1 のラウンドの頭で n_pend 件を当てる）した S を比べる
  {
    std::vector<float> zh(VD, 0.f), abh(2 * NVH, 0.f), rw(QKV, 0.f);
    SENKOU_CK(cudaMemcpy(ring + (size_t)(p0 & 15) * QKV, rw.data(), QKV * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(z, zh.data(), zh.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(ab, abh.data(), abh.size() * 4, cudaMemcpyHostToDevice));
    Round R{p0, n_pend, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
    launch_gdn_T(1, a, dR);
    SENKOU_CK(cudaDeviceSynchronize());
  }
  std::vector<float> Sg = host_copy(S, (size_t)NVH * DS * DS);
  double sworst = 0;
  for (size_t i = 0; i < Sg.size(); i++) sworst = std::max(sworst, (double)fabsf(Sg[i] - ref.S[i]) / (1.0 + fabsf(ref.S[i])));
  report("gdn update + rollback", worst < 1e-4 && sworst < 1e-4, "%d outputs over 9 rounds (accept 0..8): out err %.2e, committed S err %.2e (pos %d)",
         npos, worst, sworst, p0);
}

// ---------------------------------------------------------------- 3) HC mix / combine
static float* g_hpart = nullptr;
static void hc_run(int T, const SegList& pre, const float* res, const float* wn, float* rs, QW up, float* lo, float* inj, float* mixed) {
  if (!g_hpart) SENKOU_CK(cudaMalloc(&g_hpart, (size_t)HC * TMAX * HC_PART_LD * 4));
  launch_hc_pre(T, pre, res, wn, rs, g_hpart, 0);
  launch_hc_mix(T, up, pre, g_hpart, lo, inj, res, rs, wn, mixed, 0);
}
template <int T> static void hc_run_legacy(const LG::Seg* pre, int rows_pre, const float* res, const float* wn, float* rs, QW up, const float* lo, float* mixed) {
  LG::k_hc_pre<T><<<std::max(1, (rows_pre + 7) / 8), 256>>>(pre, 2, rows_pre, res, wn, rs);
  LG::k_hc_mix<T><<<E / 8, 256>>>(conv<LG::QW>(up), lo, res, rs, wn, mixed);
}
static void hc_run_legacy_T(int T, const LG::Seg* pre, int rows_pre, const float* res, const float* wn, float* rs, QW up, const float* lo, float* mixed) {
  switch (T) {
    case 1: hc_run_legacy<1>(pre, rows_pre, res, wn, rs, up, lo, mixed); break; case 2: hc_run_legacy<2>(pre, rows_pre, res, wn, rs, up, lo, mixed); break;
    case 3: hc_run_legacy<3>(pre, rows_pre, res, wn, rs, up, lo, mixed); break; case 4: hc_run_legacy<4>(pre, rows_pre, res, wn, rs, up, lo, mixed); break;
    case 5: hc_run_legacy<5>(pre, rows_pre, res, wn, rs, up, lo, mixed); break; case 6: hc_run_legacy<6>(pre, rows_pre, res, wn, rs, up, lo, mixed); break;
    case 7: hc_run_legacy<7>(pre, rows_pre, res, wn, rs, up, lo, mixed); break; case 8: hc_run_legacy<8>(pre, rows_pre, res, wn, rs, up, lo, mixed); break;
  }
}
static void test_hc() {
  Rng rng(11);
  std::vector<void*> keep;
  // W_down（Q8_0、10240 → 320）、W_up（Q8_0、320 → 10240）、W_inject（F32、10240 → 4）、W_out（Q6_K、2560 → 2560）
  // 重みの大きさは実モデル並み（|w| ≈ 0.01〜0.05）
  auto bd = rand_blocks(GT_Q8_0, LR, HCD, rng, 0.02f), bu = rand_blocks(GT_Q8_0, HCD, LR, rng, 0.05f), bo = rand_blocks(GT_Q6_K, E, E, rng);
  std::vector<float> Wd((size_t)LR * HCD), Wu((size_t)HCD * LR), Wi((size_t)HC * HCD), Wo((size_t)E * E), wn(HCD);
  for (int r = 0; r < LR; r++) ref_dequant_row(GT_Q8_0, bd.data() + r * ggml_row_bytes(GT_Q8_0, HCD), HCD, &Wd[(size_t)r * HCD]);
  for (int r = 0; r < HCD; r++) ref_dequant_row(GT_Q8_0, bu.data() + r * ggml_row_bytes(GT_Q8_0, LR), LR, &Wu[(size_t)r * LR]);
  for (int r = 0; r < E; r++) ref_dequant_row(GT_Q6_K, bo.data() + r * ggml_row_bytes(GT_Q6_K, E), E, &Wo[(size_t)r * E]);
  for (auto& v : Wi) v = rng.gauss() * 0.01f;
  for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
  QW qd = upload(repack(GT_Q8_0, bd.data(), LR, HCD), keep), qu = upload(repack(GT_Q8_0, bu.data(), HCD, LR), keep);
  QW qo = upload(repack(GT_Q6_K, bo.data(), E, E), keep);
  std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
  QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
  float* dwn = dev_copy(wn);
  float *dres, *drs, *dlo, *dinj, *dmix;
  SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
  SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4));
  double worst_mix = 0, worst_comb = 0, lg_rel = 0;
  int lg_diff = 0;
  for (int T = 1; T <= 8; T++) {
    std::vector<float> res((size_t)T * HCD);
    for (auto& v : res) v = rng.gauss() * 3.f;
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC; s0.row_begin = 0;
    s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE; s1.row_begin = LR;
    // 最適化前（legacy）の結果を先に取る（lo、inject、rs、mixed、combine 後の res）
    SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    std::vector<LG::Seg> lsv = {conv<LG::Seg>(s0), conv<LG::Seg>(s1)};
    LG::Seg* lds = dev_copy(lsv); keep.push_back(lds);
    hc_run_legacy_T(T, lds, LR + HC, dres, dwn, drs, qu, dlo, dmix);
    Seg sc{}; sc.w = qo; sc.y = dres; sc.ldy = E; sc.op = OP_HCCOMB; sc.p0 = dinj; sc.row_begin = 0;
    legacy_gemv_T(T, {sc}, dmix, E, nullptr, keep);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> lg_lo = host_copy(dlo, (size_t)T * LR), lg_inj = host_copy(dinj, (size_t)T * HC), lg_rs = host_copy(drs, (size_t)T * HC);
    std::vector<float> lg_mix = host_copy(dmix, (size_t)T * E), lg_res = host_copy(dres, (size_t)T * HCD);
    SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    SegList pre = make_seglist({s0, s1}); keep.push_back(pre.d);
    hc_run(T, pre, dres, dwn, drs, qu, dlo, dinj, dmix);
    // combine: block_out = W_o · mixed を OP_HCCOMB で res に
    SegList scl = make_seglist({sc}); keep.push_back(scl.d);
    launch_gemv(T, scl, dmix, E, E, nullptr, 0);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> mixg = host_copy(dmix, (size_t)T * E), resg = host_copy(dres, (size_t)T * HCD);
    auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) { int n = 0; for (size_t i = 0; i < a.size(); i++) n += memcmp(&a[i], &b[i], 4) != 0; return n; };
    auto rdiff = [](const std::vector<float>& a, const std::vector<float>& b) {  // max |a − b| / (max |a| + 1e-30)
      double m = 0, mx = 0; for (size_t i = 0; i < a.size(); i++) { m = std::max(m, (double)fabsf(a[i] - b[i])); mx = std::max(mx, (double)fabsf(a[i])); } return m / (mx + 1e-30); };
    lg_diff += ndiff(lg_rs, host_copy(drs, (size_t)T * HC));
    lg_rel = std::max({lg_rel, rdiff(lg_lo, host_copy(dlo, (size_t)T * LR)), rdiff(lg_inj, host_copy(dinj, (size_t)T * HC)), rdiff(lg_mix, mixg), rdiff(lg_res, resg)});
    // CPU（build_hc_mix / build_hc_combine の式）
    for (int t = 0; t < T; t++) {
      std::vector<float> xn(HCD), lo(LR), inj(HC), gate(HCD), mixed(E);
      for (int c = 0; c < HC; c++) {
        double ss = 0; for (int n = 0; n < E; n++) ss += (double)res[(size_t)t * HCD + c * E + n] * res[(size_t)t * HCD + c * E + n];
        const float sc2 = 1.0f / sqrtf((float)(ss / E) + EPS);
        for (int n = 0; n < E; n++) xn[c * E + n] = (res[(size_t)t * HCD + c * E + n] * sc2) * wn[c * E + n];
      }
      for (int r = 0; r < LR; r++) { double s = 0; for (int k = 0; k < HCD; k++) s += (double)Wd[(size_t)r * HCD + k] * xn[k];
                                     const float v = (float)s * 0.25f; lo[r] = v / (1.f + expf(-v)); }
      for (int r = 0; r < HC; r++) { double s = 0; for (int k = 0; k < HCD; k++) s += (double)Wi[(size_t)r * HCD + k] * xn[k]; inj[r] = (float)s; }
      for (int r = 0; r < HCD; r++) { double s = 0; for (int k = 0; k < LR; k++) s += (double)Wu[(size_t)r * LR + k] * lo[k]; gate[r] = (float)s; }
      for (int n = 0; n < E; n++) {
        float m = 0.f;
        for (int c = 0; c < HC; c++) m = c == 0 ? xn[n] / (1.f + expf(-gate[n])) : m + xn[c * E + n] / (1.f + expf(-gate[c * E + n]));
        mixed[n] = m * 0.25f;
        double l1 = 0; for (int c = 0; c < HC; c++) l1 += fabs(xn[c * E + n]) * 0.25;
        worst_mix = std::max(worst_mix, (double)fabsf(mixed[n] - mixg[(size_t)t * E + n]) / (l1 + 1e-30));
      }
      for (int n = 0; n < E; n++) {
        double s = 0; for (int k = 0; k < E; k++) s += (double)Wo[(size_t)n * E + k] * mixg[(size_t)t * E + k];
        for (int c = 0; c < HC; c++) {
          const float w = 2.0f / (1.f + expf(-inj[c] * 0.25f));
          const float want = res[(size_t)t * HCD + c * E + n] + (float)s * w;
          worst_comb = std::max(worst_comb, (double)fabsf(want - resg[(size_t)t * HCD + c * E + n]) / (1.0 + fabsf(want)));
        }
      }
    }
  }
  report("hc mix (norm+down+silu+inject, up+sigmoid+mix)", worst_mix < 1e-4 && lg_diff == 0 && lg_rel < 1e-5,
         "T=1..8 max err / L1 %.2e, vs legacy rs %d diffs, lo/inj/mix/res max rel %.2e (split-K order)", worst_mix, lg_diff, lg_rel);
  report("hc combine (OP_HCCOMB)", worst_comb < 1e-4, "T=1..8 max err %.2e", worst_comb);
  for (void* p : keep) cudaFree(p);
}

// ---------------------------------------------------------------- 4) IMROPE
__global__ void k_rope_test(const float* x, const int* pos4, float* y, int n, RopeP rp) {
  const int r = blockIdx.x, d = threadIdx.x;  // 256 スレッド = 1 ヘッド
  __shared__ float buf[HD];
  buf[d] = x[(size_t)r * HD + d];
  __syncthreads();
  float v = buf[d];
  if (d < ROT) {
    int p4[4] = {pos4[r * 4], pos4[r * 4 + 1], pos4[r * 4 + 2], pos4[r * 4 + 3]};
    float c, s;
    rope_cs(p4, d % (ROT / 2), rp.sec, rp.theta_scale, c, s);
    v = d < ROT / 2 ? buf[d] * c - buf[d + ROT / 2] * s : buf[d - ROT / 2] * s + buf[d] * c;
  }
  y[(size_t)r * HD + d] = v;
}
static void test_rope() {
  Rng rng(5);
  const int n = 64;
  const int sec[4] = {11, 11, 10, 0};
  const float base = 1e7f, theta_scale = powf(base, -2.0f / ROT);
  std::vector<float> x((size_t)n * HD), yr((size_t)n * HD);
  std::vector<int> p4(n * 4);
  for (auto& v : x) v = rng.gauss();
  for (int r = 0; r < n; r++) {
    const int p = (int)(rng.u32() % 200000);
    const bool text = r < n / 2;  // 前半はテキスト（4 つ同じ）、後半は画像のように別々
    for (int k = 0; k < 4; k++) p4[r * 4 + k] = text ? p : (int)(rng.u32() % 4096);
  }
  // CPU: ggml_mrope_cache_init（is_imrope）+ rotate_pairs(n_dims, n_dims/2)
  for (int r = 0; r < n; r++) {
    float cache[ROT];
    float th[4] = {(float)p4[r * 4], (float)p4[r * 4 + 1], (float)p4[r * 4 + 2], (float)p4[r * 4 + 3]};
    const int sect_dims = sec[0] + sec[1] + sec[2] + sec[3];
    for (int i0 = 0; i0 < ROT; i0 += 2) {
      const int sector = (i0 / 2) % sect_dims;
      float theta;
      if (sector % 3 == 1 && sector < 3 * sec[1]) theta = th[1];
      else if (sector % 3 == 2 && sector < 3 * sec[2]) theta = th[2];
      else if (sector % 3 == 0 && sector < 3 * sec[0]) theta = th[0];
      else theta = th[3];
      cache[i0] = cosf(theta); cache[i0 + 1] = sinf(theta);
      for (auto& t : th) t *= theta_scale;
    }
    for (int d = 0; d < HD; d++) yr[(size_t)r * HD + d] = x[(size_t)r * HD + d];
    for (int i0 = 0; i0 < ROT; i0 += 2) {
      const int ic = i0 / 2;
      const float c = cache[i0], s = cache[i0 + 1];
      const float x0 = x[(size_t)r * HD + ic], x1 = x[(size_t)r * HD + ic + ROT / 2];
      yr[(size_t)r * HD + ic] = x0 * c - x1 * s;
      yr[(size_t)r * HD + ic + ROT / 2] = x0 * s + x1 * c;
    }
  }
  float* dx = dev_copy(x); int* dp = dev_copy(p4); float* dy; SENKOU_CK(cudaMalloc(&dy, x.size() * 4));
  RopeP rp{{sec[0], sec[1], sec[2], sec[3]}, theta_scale};
  k_rope_test<<<n, HD>>>(dx, dp, dy, n, rp);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> yg = host_copy(dy, x.size());
  double worst = 0;
  for (size_t i = 0; i < yg.size(); i++) worst = std::max(worst, (double)fabsf(yg[i] - yr[i]));
  report("imrope (sections 11,11,10,0)", worst < 1e-4, "64 heads (text + 4-axis pos up to 2e5), max abs err %.2e", worst);
  cudaFree(dx); cudaFree(dp); cudaFree(dy);
}

// ---------------------------------------------------------------- 5) PLE n-gram ハッシュ
static void test_ple_hash() {
  // 実モデルの GGUF と同じ定数（qwen4exp.ple.*）
  PleHash H;
  H.n_gram = 3; H.per_gram = 8; H.n_heads = 16; H.eos = 248044;
  const uint64_t mu[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
  const uint64_t of[16] = {0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
  const uint64_t vs[16] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
  for (int i = 0; i < 3; i++) H.mult[i] = mu[i];
  for (int h = 0; h < 16; h++) { H.offs[h] = (uint32_t)of[h]; H.vocab[h] = (uint32_t)vs[h]; }
  // 参照（qwen4exp.cpp の式を別に書いたもの）
  auto ref = [&](const std::vector<int>& seq, int i, int64_t* out) {
    int64_t c0 = seq[i], c1, c2;
    int64_t t1 = i >= 1 ? seq[i - 1] : -1;
    bool cut = t1 < 0 || t1 == H.eos;
    c1 = cut ? H.eos : t1;
    int64_t t2 = cut ? -1 : (i >= 2 ? seq[i - 2] : -1);
    cut = cut || t2 < 0 || t2 == H.eos;
    c2 = cut ? H.eos : t2;
    const uint64_t m2 = ((uint64_t)c0 * mu[0]) ^ ((uint64_t)c1 * mu[1]);
    const uint64_t m3 = m2 ^ ((uint64_t)c2 * mu[2]);
    for (int g = 0; g < 8; g++) { out[g] = (int64_t)(m2 % vs[g] + of[g]); out[8 + g] = (int64_t)(m3 % vs[8 + g] + of[8 + g]); }
  };
  Rng rng(3);
  std::vector<int> seq(4000);
  for (auto& v : seq) v = (int)(rng.u32() % 248320);
  for (int i = 0; i < 4000; i += 37) seq[i] = 248044;  // EOS を混ぜる
  int bad = 0, oob = 0;
  for (int i = 0; i < (int)seq.size(); i++) {
    int64_t a[16], b[16];
    ple_rows(H, seq.data(), i, a); ref(seq, i, b);
    for (int h = 0; h < 16; h++) { bad += a[h] != b[h]; oob += a[h] < (int64_t)of[h] || a[h] >= (int64_t)(of[h] + vs[h]); }
  }
  // EOS の直後は (t, EOS, EOS)、先頭は (t, EOS, EOS) と同じ行になる
  std::vector<int> s1 = {5, 7}, s2 = {248044, 5, 7}, s3 = {9, 248044, 7};
  int64_t r1[16], r2[16], r3[16];
  ple_rows(H, s1.data(), 0, r1); ple_rows(H, s2.data(), 1, r2);
  const bool eos_start = memcmp(r1, r2, sizeof r1) == 0;
  ple_rows(H, s1.data(), 1, r1); ple_rows(H, s3.data(), 2, r3);
  int64_t r4[16]; std::vector<int> s4 = {248044, 7}; ple_rows(H, s4.data(), 1, r4);
  const bool eos_cut = memcmp(r3, r4, sizeof r3) == 0;   // 2 つ前より前は EOS で切れる
  report("ple n-gram hash", bad == 0 && oob == 0 && eos_start && eos_cut, "4000 positions x 16 heads: mismatch %d, out of range %d, EOS reset %s/%s",
         bad, oob, eos_start ? "ok" : "NG", eos_cut ? "ok" : "NG");
}

// ---------------------------------------------------------------- 6) MoE の和集合スケジューラ（+ gate/up/down の通し）
// 新しい MoE（共有エキスパートの gate/up はルーターと同じ k_gemv2 で）
static void moe_run(int T, MoeW w, const MoeSched* S, const float* x, float* h, float* gsh, float* ush, float* part, const float* shg,
                    const float* inj, float* res, std::vector<void*>& keep) {
  Seg a{}, b{};
  a.w = w.sgate; a.y = gsh; a.ldy = FF; a.op = OP_STORE;
  b.w = w.sup; b.y = ush; b.ldy = FF; b.op = OP_STORE;
  SegList L = make_seglist({a, b}); keep.push_back(L.d);
  launch_gemv(T, L, x, E, E, nullptr, 0);
  launch_moe(T, w, S, x, h, gsh, ush, part, shg, inj, res, 0);
}
template <int T> static void moe_run_legacy(MoeW w, const MoeSched* S, const float* x, float* h, const float* shg, const float* inj, float* res) {
  const LG::MoeW lw = conv<LG::MoeW>(w);
  LG::k_moe_gateup<T><<<48 * 8, 256>>>(lw, (const LG::MoeSched*)S, x, h);
  LG::k_moe_down<T><<<E / 8, 256>>>(lw, (const LG::MoeSched*)S, h, shg, inj, res);
}
static void test_moe_one(uint32_t GU, uint32_t DN, uint32_t SGU, uint32_t SDN, bool cpu_ref, uint64_t seed, bool legacy = true) {  // 0059: legacy = false は最適化前の版と比べない（新しい形式）
  Rng rng(seed);
  std::vector<void*> keep;
  const int NE_USE = 64;  // 重みは先頭 64 個だけ作る（ルーターの logits で他を選ばせない）
  // 重みの大きさは実モデル並み（|w| ≈ 0.01〜0.05）
  auto bg = rand_blocks(GU, (int64_t)NE_USE * FF, E, rng, 0.05f), bu = rand_blocks(GU, (int64_t)NE_USE * FF, E, rng, 0.05f);
  auto bd = rand_blocks(DN, (int64_t)NE_USE * E, FF, rng, 0.1f);
  auto bsg = rand_blocks(SGU, FF, E, rng, 5.f), bsu = rand_blocks(SGU, FF, E, rng, 5.f);
  // 0061: SDN = 0 は共有の down を Q4F に（.senkoucal の較正済みの共有エキスパート。moe down の組 (Q3F, Q4F) の確認）
  std::vector<uint8_t> bsd = SDN ? rand_blocks(SDN, E, FF, rng, 0.5f) : std::vector<uint8_t>();
  Packed Psd;
  if (!SDN) { std::vector<float> g((size_t)E * FF); for (auto& v : g) v = rng.gauss() * 0.03f; Psd = quantize_q4f(g.data(), E, FF); }
  MoeW w{};
  w.gate = upload(repack(GU, bg.data(), (int64_t)NE_USE * FF, E), keep);
  w.up = upload(repack(GU, bu.data(), (int64_t)NE_USE * FF, E), keep);
  w.down = upload(repack(DN, bd.data(), (int64_t)NE_USE * E, FF), keep);
  w.sgate = upload(repack(SGU, bsg.data(), FF, E), keep);
  w.sup = upload(repack(SGU, bsu.data(), FF, E), keep);
  w.sdown = SDN ? upload(repack(SDN, bsd.data(), E, FF), keep) : upload(Psd, keep);
  auto deq = [&](uint32_t t, const std::vector<uint8_t>& b, int64_t row, int K, float* y) {
    if (&b == &bsd && !SDN) { ref_dequant_q4f_row(Psd, row, y); return; }
    ref_dequant_row(t, b.data() + row * ggml_row_bytes(t, K), K, y);
  };
  float *dlog, *dx, *dh, *dshg, *dinj, *dres; MoeSched* dS;
  SENKOU_CK(cudaMalloc(&dlog, TMAX * NEXP * 4)); SENKOU_CK(cudaMalloc(&dx, TMAX * E * 4)); SENKOU_CK(cudaMalloc(&dh, (size_t)(TMAX * TOPK + 1) * TMAX * FF * 4));
  SENKOU_CK(cudaMalloc(&dshg, TMAX * 4)); SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4));
  SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
  float *dgsh, *dush, *dpart, *dres_lg;
  SENKOU_CK(cudaMalloc(&dgsh, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dush, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)TMAX * (TOPK + 1) * E * 4));
  SENKOU_CK(cudaMalloc(&dres_lg, (size_t)TMAX * HCD * 4));
  int sched_bad = 0; double worst = 0, lg_rel = 0; int nu_tot = 0, lg_diff = 0;
  double i8_rel = 0;  // M4: --gu-i8 の h と fp32 の h の差（使われる (u, t) の行の最大 / |h| の最大）
  float* dh8; SENKOU_CK(cudaMalloc(&dh8, (size_t)(TMAX * TOPK + 1) * TMAX * FF * 4));
  for (int T = 1; T <= 8; T++) {
    std::vector<float> lg((size_t)T * NEXP), x((size_t)T * E), shg(T), inj(T * HC), res((size_t)T * HCD);
    for (int t = 0; t < T; t++)
      for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = e < NE_USE ? rng.gauss() * 2.f : -30.f + rng.sym();
    if (T == 3) { lg[0 * NEXP + 5] = lg[0 * NEXP + 9] = 4.0f; }  // 同点（番号の小さい方が先）
    for (auto& v : x) v = rng.gauss();
    for (auto& v : shg) v = rng.gauss();
    for (auto& v : inj) v = rng.gauss();
    for (auto& v : res) v = rng.gauss();
    SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dshg, shg.data(), shg.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dres_lg, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    k_moe_sched<<<1, NEXP>>>(dlog, dS, T);
    if (legacy) switch (T) { case 1: moe_run_legacy<1>(w, dS, dx, dh, dshg, dinj, dres_lg); break; case 2: moe_run_legacy<2>(w, dS, dx, dh, dshg, dinj, dres_lg); break;
                 case 3: moe_run_legacy<3>(w, dS, dx, dh, dshg, dinj, dres_lg); break; case 4: moe_run_legacy<4>(w, dS, dx, dh, dshg, dinj, dres_lg); break;
                 case 5: moe_run_legacy<5>(w, dS, dx, dh, dshg, dinj, dres_lg); break; case 6: moe_run_legacy<6>(w, dS, dx, dh, dshg, dinj, dres_lg); break;
                 case 7: moe_run_legacy<7>(w, dS, dx, dh, dshg, dinj, dres_lg); break; case 8: moe_run_legacy<8>(w, dS, dx, dh, dshg, dinj, dres_lg); break; }
    moe_run(T, w, dS, dx, dh, dgsh, dush, dpart, dshg, dinj, dres, keep);
    SENKOU_CK(cudaDeviceSynchronize());
    MoeSched S; SENKOU_CK(cudaMemcpy(&S, dS, sizeof S, cudaMemcpyDeviceToHost));
    std::vector<float> resg = host_copy(dres, res.size()), reslg = host_copy(dres_lg, res.size());
    {
      launch_moe_gu(T, w, dS, dx, dh, 0, false); launch_moe_gu(T, w, dS, dx, dh8, 0, true);
      SENKOU_CK(cudaDeviceSynchronize());
      const size_t nh = (size_t)S.n_u * T * FF;
      std::vector<float> h32 = host_copy(dh, nh), h8 = host_copy(dh8, nh);
      double m = 0, mx = 0;
      for (int u = 0; u < S.n_u; u++)
        for (int t = 0; t < T; t++) if ((S.umask[u] >> t) & 1)
          for (int r = 0; r < FF; r++) { const size_t i = ((size_t)u * T + t) * FF + r; m = std::max(m, (double)fabsf(h8[i] - h32[i])); mx = std::max(mx, (double)fabsf(h32[i])); }
      i8_rel = std::max(i8_rel, m / (mx + 1e-30));
    }
    // M4: gate/up（と down の連続レーン版）は足す順が前と違うので、前との差は MoE が足した量に対する相対で見る
    if (legacy) { double m = 0, mx = 0; for (size_t i = 0; i < resg.size(); i++) { lg_diff += memcmp(&resg[i], &reslg[i], 4) != 0;
        m = std::max(m, (double)fabsf(resg[i] - reslg[i])); mx = std::max(mx, (double)fabsf(reslg[i] - res[i])); }
      lg_rel = std::max(lg_rel, m / (mx + 1e-30)); }
    if (!cpu_ref) { nu_tot += S.n_u; continue; }
    // CPU 参照: softmax → 降順の top-10（同点は番号の小さい方）→ 和で割る。和集合は番号の昇順
    std::vector<int> sel(T * TOPK); std::vector<float> sw(T * TOPK); std::vector<int> mask(NEXP, 0);
    for (int t = 0; t < T; t++) {
      float mx = -INFINITY; for (int e = 0; e < NEXP; e++) mx = std::max(mx, lg[t * NEXP + e]);
      double s = 0; std::vector<float> p(NEXP);
      for (int e = 0; e < NEXP; e++) { p[e] = expf(lg[t * NEXP + e] - mx); s += p[e]; }
      for (int e = 0; e < NEXP; e++) p[e] = p[e] * (float)(1.0 / s);
      std::vector<int> idx(NEXP); for (int e = 0; e < NEXP; e++) idx[e] = e;
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
      float ws = 0; for (int k = 0; k < TOPK; k++) { sel[t * TOPK + k] = idx[k]; sw[t * TOPK + k] = p[idx[k]]; ws += p[idx[k]]; mask[idx[k]] |= 1 << t; }
      ws = std::max(ws, 6.103515625e-5f);
      for (int k = 0; k < TOPK; k++) sw[t * TOPK + k] /= ws;
    }
    std::vector<int> ue; for (int e = 0; e < NEXP; e++) if (mask[e]) ue.push_back(e);
    nu_tot += (int)ue.size();
    if (S.n_u != (int)ue.size()) sched_bad++;
    else {
      for (int u = 0; u < S.n_u; u++) sched_bad += S.ue[u] != ue[u] || S.umask[u] != mask[ue[u]];
      for (int i = 0; i < T * TOPK; i++) {
        sched_bad += S.ue[S.sel_u[i]] != sel[i];
        sched_bad += fabsf(S.sel_w[i] - sw[i]) > 1e-5f * std::max(1.f, sw[i]);
      }
    }
    // 出力（gate/up/silu → down → 重み付きの和 + 共有 → hc_combine）
    std::vector<float> wg(E), wu(E), wd(FF);
    std::vector<float> sh_h(FF);
    for (int t = 0; t < T; t++) {
      std::vector<double> out(E, 0.0), oabs(E, 0.0);
      std::vector<float> hcur(FF);
      for (int k = 0; k <= TOPK; k++) {
        const bool shared = k == TOPK;
        const int e = shared ? -1 : sel[t * TOPK + k];
        for (int r = 0; r < FF; r++) {
          if (shared) { deq(SGU, bsg, r, E, wg.data()); deq(SGU, bsu, r, E, wu.data()); }
          else { deq(GU, bg, (int64_t)e * FF + r, E, wg.data()); deq(GU, bu, (int64_t)e * FF + r, E, wu.data()); }
          double g = 0, u = 0; for (int i = 0; i < E; i++) { g += (double)wg[i] * x[t * E + i]; u += (double)wu[i] * x[t * E + i]; }
          hcur[r] = (float)(g / (1.0 + exp(-g)) * u);
        }
        const float wk = shared ? 1.f / (1.f + expf(-shg[t])) : sw[t * TOPK + k];
        for (int n = 0; n < E; n++) {
          if (shared) deq(SDN, bsd, n, FF, wd.data()); else deq(DN, bd, (int64_t)e * E + n, FF, wd.data());
          double s = 0, sa = 0; for (int i = 0; i < FF; i++) { s += (double)wd[i] * hcur[i]; sa += fabs((double)wd[i] * hcur[i]); }
          out[n] += s * wk; oabs[n] += sa * fabs(wk);
        }
      }
      for (int n = 0; n < E; n++)
        for (int c = 0; c < HC; c++) {
          const double want = res[(size_t)t * HCD + c * E + n] + out[n] * (2.0 / (1.0 + exp(-inj[t * HC + c] * 0.25)));
          const double wc = 2.0 / (1.0 + exp(-inj[t * HC + c] * 0.25));
          const double e_ = fabs(want - resg[(size_t)t * HCD + c * E + n]) / (fabs(res[(size_t)t * HCD + c * E + n]) + oabs[n] * wc + 1e-30);
          if (e_ > worst && getenv("SENKOU_DEBUG")) printf("  T=%d t=%d n=%d c=%d want %.6g got %.6g out %.6g res %.6g\n", T, t, n, c, want, resg[(size_t)t * HCD + c * E + n], out[n], res[(size_t)t * HCD + c * E + n]);
          worst = std::max(worst, e_);
        }
    }
  }
  char nm[96];
  snprintf(nm, sizeof nm, "moe %s/%s + %s/%s", fmt_name(fmt_of_ggml(GU)), fmt_name(fmt_of_ggml(DN)), fmt_name(fmt_of_ggml(SGU)), SDN ? fmt_name(fmt_of_ggml(SDN)) : "Q4F");
  if (cpu_ref) {
    report("moe union scheduler", sched_bad == 0, "T=1..8: %d unique experts total, mismatches %d (top-10 order, weights, union, masks)", nu_tot, sched_bad);
    if (legacy) report(nm, worst < 1e-4 && lg_rel < 1e-5, "T=1..8 max err / L1 %.2e, vs legacy %d diffs (max rel to moe delta %.2e)", worst, lg_diff, lg_rel);
    else report(nm, worst < 1e-4, "T=1..8 max err / L1 %.2e vs CPU (fp64)", worst);
  } else {
    report(nm, lg_rel < 1e-5, "T=1..8 vs legacy %d diffs, max rel to moe delta %.2e (%d unique experts)", lg_diff, lg_rel, nu_tot);
  }
  {
    char n2[112]; snprintf(n2, sizeof n2, "moe gu int8 x (%s)", fmt_name(fmt_of_ggml(GU)));
    report(n2, i8_rel < 3e-2, "T=1..8 max |h_i8 - h_f32| / max |h_f32| = %.2e", i8_rel);
  }
  cudaFree(dh8);
  cudaFree(dgsh); cudaFree(dush); cudaFree(dpart); cudaFree(dres_lg);
  for (void* p : keep) cudaFree(p);
}
static void test_moe() {
  test_moe_one(GT_IQ3_XXS, GT_Q5_0, GT_Q6_K, GT_Q8_0, true, 13);
  test_moe_one(GT_IQ4_XS, GT_IQ4_NL, GT_Q6_K, GT_Q8_0, false, 14);
  test_moe_one(GT_IQ2_S, GT_Q2_0, GT_Q6_K, GT_Q8_0, false, 15);
  test_moe_one(GT_Q8_0, GT_Q8_0, GT_Q8_0, GT_Q8_0, false, 16);
#ifdef SENKOU_ARCH_35B
  test_moe_one(GT_IQ4_XS, GT_Q4_K, GT_Q8_0, GT_Q8_0, true, 17, false);  // 0059: 35B の本体（down Q4_K、共有 Q8_0）
  test_moe_one(GT_Q5_K, GT_Q5_K, GT_Q5_K, GT_Q5_K, true, 18, false);    // 内蔵 MTP（blk.40 は全部 Q5_K）
#endif
}

// ---------------------------------------------------------------- 6b) 高速モード（Q4F）の T に依らない結果（3B）
// T 個まとめた結果の各行が、その行だけを T = 1 で回した結果とビット単位で同じか。足す順は T に依らないので一致するはず。
// 退避をなくすために hc_mix の Q4F の T = 7 を T = 8 の版で、moe_dn の Q2_0 + Q4F の T = 5..6 を NMAX 8 の版で回すので、その確認
static void test_q4f_tcons() {
  Rng rng(21);
  std::vector<void*> keep;
  auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) { int n = 0; for (size_t i = 0; i < a.size(); i++) n += memcmp(&a[i], &b[i], 4) != 0; return n; };
  auto gauss_vec = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = rng.gauss() * sc; return v; };
  {  // hc_mix（up が Q4F）
    std::vector<float> Wu = gauss_vec((size_t)HCD * LR, 0.05f), wn(HCD);
    for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
    QW qu = upload(quantize_q4f(Wu.data(), HCD, LR), keep);
    float* dwn = dev_copy(wn); keep.push_back(dwn);
    float *dres, *drs, *dlo, *dmix;
    SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
    SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4));
    keep.push_back(dres); keep.push_back(drs); keep.push_back(dlo); keep.push_back(dmix);
    // M4: lo は hc_pre の部分和 part[c][t][r] から k_hc_mix の先頭で作る。part を乱数で与える
    float* dpart; SENKOU_CK(cudaMalloc(&dpart, (size_t)HC * TMAX * HC_PART_LD * 4)); keep.push_back(dpart);
    SegList pre; pre.rows = LR;  // inject なし（k_hc_mix は rows しか見ない）
    auto put_part = [&](const std::vector<float>& P, int T, int t0, int nT) {  // P[c][t][LR]（T 行）の t0.. の nT 行を dpart の先頭へ
      for (int c = 0; c < HC; c++)
        for (int t = 0; t < nT; t++)
          SENKOU_CK(cudaMemcpy(dpart + ((size_t)c * TMAX + t) * HC_PART_LD, P.data() + ((size_t)c * T + t0 + t) * LR, LR * 4, cudaMemcpyHostToDevice));
    };
    int diff = 0, rows = 0;
    for (int T = 1; T <= 8; T++) {
      std::vector<float> res = gauss_vec((size_t)T * HCD, 3.f), P = gauss_vec((size_t)HC * T * LR, 1.f), rs(T * HC);
      for (auto& v : rs) v = 0.3f + 0.1f * rng.sym();
      SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice)); put_part(P, T, 0, T);
      SENKOU_CK(cudaMemcpy(drs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice));
      launch_hc_mix(T, qu, pre, dpart, dlo, nullptr, dres, drs, dwn, dmix, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<float> mb = host_copy(dmix, (size_t)T * E);
      for (int t = 0; t < T; t++) {
        SENKOU_CK(cudaMemcpy(dres, res.data() + (size_t)t * HCD, HCD * 4, cudaMemcpyHostToDevice)); put_part(P, T, t, 1);
        SENKOU_CK(cudaMemcpy(drs, rs.data() + t * HC, HC * 4, cudaMemcpyHostToDevice));
        launch_hc_mix(1, qu, pre, dpart, dlo, nullptr, dres, drs, dwn, dmix, 0);
        SENKOU_CK(cudaDeviceSynchronize());
        std::vector<float> m1 = host_copy(dmix, E), mt(mb.begin() + (size_t)t * E, mb.begin() + (size_t)(t + 1) * E);
        diff += ndiff(m1, mt); rows++;
      }
    }
    report("hc mix Q4F (T rows == T=1)", diff == 0, "T=1..8, %d rows: %d diffs", rows, diff);
  }
  {  // M6: hc_pre（down Q4F + inject F32、k_hc_pre_q4。T > 4 は 4 トークンずつ 2 回）の「T 行 == T=1」（部分和 part と rs）
    std::vector<float> Wd = gauss_vec((size_t)LR * HCD, 0.02f), Wi = gauss_vec((size_t)HC * HCD, 0.01f), wn(HCD);
    for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
    QW qd = upload(quantize_q4f(Wd.data(), LR, HCD), keep);
    QW qi = upload(repack(GT_F32, (const uint8_t*)Wi.data(), HC, HCD), keep);
    float* dwn = dev_copy(wn); keep.push_back(dwn);
    float *dres, *drs, *dpart, *dlo, *dinj;
    SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
    SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)HC * TMAX * HC_PART_LD * 4));
    keep.push_back(dres); keep.push_back(drs); keep.push_back(dlo); keep.push_back(dinj); keep.push_back(dpart);
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
    s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
    SegList L = make_seglist({s0, s1});
    int diff = 0, rows = 0;
    for (int T = 1; T <= 8; T++) {
      std::vector<float> res = gauss_vec((size_t)T * HCD, 3.f);
      SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
      launch_hc_pre(T, L, dres, dwn, drs, dpart, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<float> pb = host_copy(dpart, (size_t)HC * TMAX * HC_PART_LD), rb = host_copy(drs, T * HC);
      for (int t = 0; t < T; t++) {
        SENKOU_CK(cudaMemcpy(dres, res.data() + (size_t)t * HCD, HCD * 4, cudaMemcpyHostToDevice));
        launch_hc_pre(1, L, dres, dwn, drs, dpart, 0);
        SENKOU_CK(cudaDeviceSynchronize());
        std::vector<float> p1 = host_copy(dpart, (size_t)HC * TMAX * HC_PART_LD), r1 = host_copy(drs, HC);
        for (int c = 0; c < HC; c++) {
          for (int r = 0; r < LR + HC; r++)
            diff += memcmp(&p1[(size_t)c * TMAX * HC_PART_LD + r], &pb[((size_t)c * TMAX + t) * HC_PART_LD + r], 4) != 0;
          diff += memcmp(&r1[c], &rb[t * HC + c], 4) != 0;
        }
        rows++;
      }
    }
    report("hc pre Q4F+F32 (T rows == T=1)", diff == 0, "T=1..8, %d rows: %d diffs", rows, diff);
  }
  {  // MoE: エキスパート IQ2_S / Q2_0、共有 Q4F（--dense-q4）
    const int NE_USE = 64;
    auto bg = rand_blocks(GT_IQ2_S, (int64_t)NE_USE * FF, E, rng, 0.05f), bu = rand_blocks(GT_IQ2_S, (int64_t)NE_USE * FF, E, rng, 0.05f);
    auto bd = rand_blocks(GT_Q2_0, (int64_t)NE_USE * E, FF, rng, 0.1f);
    std::vector<float> sg = gauss_vec((size_t)FF * E, 0.05f), su = gauss_vec((size_t)FF * E, 0.05f), sd = gauss_vec((size_t)E * FF, 0.05f);
    MoeW w{};
    w.gate = upload(repack(GT_IQ2_S, bg.data(), (int64_t)NE_USE * FF, E), keep);
    w.up = upload(repack(GT_IQ2_S, bu.data(), (int64_t)NE_USE * FF, E), keep);
    w.down = upload(repack(GT_Q2_0, bd.data(), (int64_t)NE_USE * E, FF), keep);
    w.sgate = upload(quantize_q4f(sg.data(), FF, E), keep); w.sup = upload(quantize_q4f(su.data(), FF, E), keep);
    w.sdown = upload(quantize_q4f(sd.data(), E, FF), keep);
    float *dlog, *dx, *dh, *dshg, *dinj, *dres, *dgsh, *dush, *dpart; MoeSched* dS;
    SENKOU_CK(cudaMalloc(&dlog, TMAX * NEXP * 4)); SENKOU_CK(cudaMalloc(&dx, TMAX * E * 4)); SENKOU_CK(cudaMalloc(&dh, (size_t)(TMAX * TOPK + 1) * TMAX * FF * 4));
    SENKOU_CK(cudaMalloc(&dshg, TMAX * 4)); SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4));
    SENKOU_CK(cudaMalloc(&dgsh, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dush, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)TMAX * (TOPK + 1) * E * 4));
    SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
    for (void* p : {(void*)dlog, (void*)dx, (void*)dh, (void*)dshg, (void*)dinj, (void*)dres, (void*)dgsh, (void*)dush, (void*)dpart, (void*)dS}) keep.push_back(p);
    int diff = 0, rows = 0, moved = 0;
    for (int T = 1; T <= 8; T++) {
      std::vector<float> lg((size_t)T * NEXP), x = gauss_vec((size_t)T * E, 1.f), shg = gauss_vec(T, 1.f), inj = gauss_vec(T * HC, 1.f), res = gauss_vec((size_t)T * HCD, 1.f);
      for (int t = 0; t < T; t++)
        for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = e < NE_USE ? rng.gauss() * 2.f : -30.f + rng.sym();
      auto run = [&](int TT, int t0) {
        SENKOU_CK(cudaMemcpy(dlog, lg.data() + (size_t)t0 * NEXP, (size_t)TT * NEXP * 4, cudaMemcpyHostToDevice));
        SENKOU_CK(cudaMemcpy(dx, x.data() + (size_t)t0 * E, (size_t)TT * E * 4, cudaMemcpyHostToDevice));
        SENKOU_CK(cudaMemcpy(dshg, shg.data() + t0, TT * 4, cudaMemcpyHostToDevice));
        SENKOU_CK(cudaMemcpy(dinj, inj.data() + t0 * HC, TT * HC * 4, cudaMemcpyHostToDevice));
        SENKOU_CK(cudaMemcpy(dres, res.data() + (size_t)t0 * HCD, (size_t)TT * HCD * 4, cudaMemcpyHostToDevice));
        k_moe_sched<<<1, NEXP>>>(dlog, dS, TT);
        moe_run(TT, w, dS, dx, dh, dgsh, dush, dpart, dshg, dinj, dres, keep);
        SENKOU_CK(cudaDeviceSynchronize());
        return host_copy(dres, (size_t)TT * HCD);
      };
      std::vector<float> rb = run(T, 0);
      std::vector<float> r0(res.begin(), res.begin() + (size_t)T * HCD);
      moved += ndiff(rb, r0) > 0;
      for (int t = 0; t < T; t++) {
        std::vector<float> r1 = run(1, t), rt(rb.begin() + (size_t)t * HCD, rb.begin() + (size_t)(t + 1) * HCD);
        diff += ndiff(r1, rt); rows++;
      }
    }
    report("moe IQ2_S/Q2_0 + shared Q4F (T rows == T=1)", diff == 0 && moved == 8, "T=1..8, %d rows: %d diffs (res changed in %d/8)", rows, diff, moved);
  }
  for (void* p : keep) cudaFree(p);
}

// ---------------------------------------------------------------- 7) 1 bit の 2 段の出力層
static void test_head1(int KTOP) {  // KTOP: --head-approx の K（64 / 128 / 256 / 1024）
  Rng rng(17);
  const int rows = 16384, K = E;
  std::vector<void*> keep;
  auto bo = rand_blocks(GT_Q6_K, rows, K, rng);
  std::vector<float> W((size_t)rows * K);
  for (int r = 0; r < rows; r++) ref_dequant_row(GT_Q6_K, bo.data() + r * ggml_row_bytes(GT_Q6_K, K), K, &W[(size_t)r * K]);
  QW qo = upload(repack(GT_Q6_K, bo.data(), rows, K), keep);
  std::vector<uint32_t> bits; std::vector<float> sc;
  build_head1_host(W.data(), rows, K, bits, sc);
  Head1 h{rows, K, K / 32, dev_copy(bits), dev_copy(sc)};
  int ok_arg = 0, n_case = 0; double worst = 0;
  float *dx, *dscore, *dvals; int *dcand, *didx;
  const int NC = KTOP + 1;  // 最後の欄はドラフト（extra[t+1]）
  float *dval, *dlse, *ddl; int* dtop;
  SENKOU_CK(cudaMalloc(&dx, TMAX * K * 4)); SENKOU_CK(cudaMalloc(&dscore, (size_t)TMAX * rows * 4)); SENKOU_CK(cudaMalloc(&dvals, TMAX * NC * 4));
  SENKOU_CK(cudaMalloc(&dcand, TMAX * NC * 4)); SENKOU_CK(cudaMalloc(&didx, TMAX * 4)); SENKOU_CK(cudaMalloc(&dval, TMAX * 4));
  SENKOU_CK(cudaMalloc(&dlse, TMAX * 4)); SENKOU_CK(cudaMalloc(&ddl, TMAX * 4)); SENKOU_CK(cudaMalloc(&dtop, TMAX * NCAND * 4));
  uint32_t* dtk; int* dti; SENKOU_CK(cudaMalloc(&dtk, TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&dti, TMAX * TOPK_WS * 4));
  int ok_sel = 0, ok_extra = 0, ok_top = 0, ok_score = 0, n_score = 0;
  long top_hit = 0, top_n = 0;
  for (int T : {1, 4, 8}) {
    // x は本物の隠れ状態に似せて、ある行の方向に強く寄せる（出力層の最大がはっきりしている場合）
    std::vector<float> x((size_t)T * K);
    for (int t = 0; t < T; t++) {
      const int r0 = (int)(rng.u32() % rows);
      for (int k = 0; k < K; k++) x[(size_t)t * K + k] = rng.gauss() * 0.3f + W[(size_t)r0 * K + k] * 400.f;
    }
    SENKOU_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int> drafts(TMAX); for (auto& d : drafts) d = (int)(rng.u32() % rows);
    int* ddr = dev_copy(drafts); keep.push_back(ddr);
    launch_head1_score(T, h, dx, K, nullptr, dscore, 0);
    launch_topk(dscore, rows, KTOP, NC, ddr, T, dtk, dti, dcand, 0);
    k_head_exact_rows<<<dim3((NC + 7) / 8, T), 256>>>(qo, dcand, NC, dx, K, nullptr, dvals);
    k_cand_finish<<<T, 32>>>(dvals, dcand, KTOP, NC, didx, dval, dlse, ddl, dtop);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<int> gi = host_copy(didx, T), cand = host_copy(dcand, (size_t)T * NC), top = host_copy(dtop, (size_t)T * NCAND);
    std::vector<float> vals = host_copy(dvals, (size_t)T * NC), dl = host_copy(ddl, T), score = host_copy(dscore, (size_t)T * rows);
    for (int t = 0; t < T; t++) {
      double best = -1e300; int bi = -1;
      std::vector<double> full(rows);
      for (int r = 0; r < rows; r++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double)W[(size_t)r * K + k] * x[(size_t)t * K + k];
        full[r] = s; if (s > best) { best = s; bi = r; }
      }
      n_case++; ok_arg += gi[t] == bi;
      for (int j = 0; j < NC; j++) {
        const int r = cand[(size_t)t * NC + j];
        double a = 0; for (int k = 0; k < K; k++) a += fabs((double)W[(size_t)r * K + k] * x[(size_t)t * K + k]);
        worst = std::max(worst, fabs(vals[(size_t)t * NC + j] - full[r]) / a);
      }
      // 1 段目の選択: 点数の上位 KTOP（同点は番号の小さい方）が、番号の昇順で並んでいること
      {
        std::vector<int> ord(rows); for (int r = 0; r < rows; r++) ord[r] = r;
        const float* sr = &score[(size_t)t * rows];
        std::partial_sort(ord.begin(), ord.begin() + KTOP, ord.end(), [&](int a, int b) { return sr[a] != sr[b] ? sr[a] > sr[b] : a < b; });
        std::sort(ord.begin(), ord.begin() + KTOP);
        bool sel = true; for (int j = 0; j < KTOP; j++) sel &= cand[(size_t)t * NC + j] == ord[j];
        ok_sel += sel;
      }
      // ドラフトの欄と、その logit（厳密）
      const int want_d = t + 1 < T ? drafts[t + 1] : cand[(size_t)t * NC];
      ok_extra += cand[(size_t)t * NC + KTOP] == want_d && fabs(dl[t] - full[want_d]) < 1e-3 * (1 + fabs(full[want_d]));
      // 上位 NCAND（候補の中の降順、同点は番号の小さい方）
      std::vector<std::pair<float, int>> cv;
      for (int j = 0; j < NC; j++) cv.push_back({-vals[(size_t)t * NC + j], cand[(size_t)t * NC + j]});
      std::sort(cv.begin(), cv.end());
      bool tok = true; for (int k = 0; k < NCAND; k++) tok &= top[(size_t)t * NCAND + k] == cv[k].second;
      ok_top += tok;
      // 1 段目の点数（CPU: scale · Σ sign·x）。M4 の __dp4a 版は x を int8（s_t = max|x| / 127）にするので、
      // 差の上限 scale · K · s_t / 2 で見る（200 行）。全行の fp32 の点数の上位 KTOP と、GPU の点数の上位 KTOP の重なりも数える
      double amax = 0; for (int k = 0; k < K; k++) amax = std::max(amax, (double)fabs(x[(size_t)t * K + k]));
      const double st_ = amax / 127.0;
      for (int q = 0; q < 200; q++) {
        const int r = (int)(rng.u32() % rows);
        double sref = 0; for (int k = 0; k < K; k++) sref += ((bits[(size_t)r * (K / 32) + k / 32] >> (k % 32)) & 1 ? 1.0 : -1.0) * x[(size_t)t * K + k];
        sref *= sc[r];
        n_score++; ok_score += fabs(score[(size_t)t * rows + r] - sref) <= sc[r] * (0.5 * K * st_ * 1.0001) + 1e-6;
      }
      {
        std::vector<double> sf(rows);
        for (int r = 0; r < rows; r++) {
          double a = 0; for (int k = 0; k < K; k++) a += ((bits[(size_t)r * (K / 32) + k / 32] >> (k % 32)) & 1 ? 1.0 : -1.0) * x[(size_t)t * K + k];
          sf[r] = a * sc[r];
        }
        std::vector<int> o1(rows), o2(rows); for (int r = 0; r < rows; r++) o1[r] = o2[r] = r;
        const float* sr = &score[(size_t)t * rows];
        std::partial_sort(o1.begin(), o1.begin() + KTOP, o1.end(), [&](int a, int b) { return sf[a] > sf[b]; });
        std::partial_sort(o2.begin(), o2.begin() + KTOP, o2.end(), [&](int a, int b) { return sr[a] > sr[b]; });
        std::sort(o1.begin(), o1.begin() + KTOP); std::sort(o2.begin(), o2.begin() + KTOP);
        std::vector<int> in; std::set_intersection(o1.begin(), o1.begin() + KTOP, o2.begin(), o2.begin() + KTOP, std::back_inserter(in));
        top_hit += in.size(); top_n += KTOP;
      }
    }
  }
  char nm[64]; snprintf(nm, sizeof nm, "head 1-bit + exact top-%d (Q6_K)", KTOP);
  const double hit = top_n ? (double)top_hit / top_n : 0.0;
  report(nm, ok_arg == n_case && worst < 1e-4 && ok_extra == n_case && ok_top == n_case && ok_score == n_score && ok_sel == n_case && hit >= 0.9,
         "top-k select %d/%d, argmax match %d/%d, exact rows rel err %.2e, draft slot %d/%d, top-%d %d/%d, 1-bit score %d/%d (int8 bound), "
         "top-%d overlap vs fp32 score %.4f", ok_sel, n_case, ok_arg, n_case, worst, ok_extra, n_case, NCAND, ok_top, n_case, ok_score, n_score, KTOP, hit);
  cudaFree(dtk); cudaFree(dti);
  for (void* p : keep) cudaFree(p);
}


// ---------------------------------------------------------------- 7b) M8A: 2 bit の 2 段の出力層（HEAD_2BIT）
// 表の作成（GPU の k_head2_build と CPU の head2_quant_block_host）、1 段目の点数（CPU の同じ int8 の式）、上位 KTOP の選択と
// Q6_K の厳密な再計算・argmax・ドラフトの欄・候補の logsumexp（--eps-pmin の分母。ドラフトの欄の重複除外込み）を照合する
static void test_head2(int KTOP) {
  Rng rng(23);
  const int rows = 16384, K = E, NB = K / H2_BLK;
  std::vector<void*> keep;
  auto bo = rand_blocks(GT_Q6_K, rows, K, rng);
  std::vector<float> W((size_t)rows * K);
  for (int r = 0; r < rows; r++) ref_dequant_row(GT_Q6_K, bo.data() + r * ggml_row_bytes(GT_Q6_K, K), K, &W[(size_t)r * K]);
  QW qo = upload(repack(GT_Q6_K, bo.data(), rows, K), keep);
  float* dw = dev_copy(W); keep.push_back(dw);
  uint4* dqs; __half* dd;
  SENKOU_CK(cudaMalloc(&dqs, (size_t)rows * NB * 16)); SENKOU_CK(cudaMalloc(&dd, (size_t)rows * NB * 2)); keep.push_back(dqs); keep.push_back(dd);
  k_head2_build<<<1024, 256>>>(dw, rows, K, dqs, dd);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<uint4> qs = host_copy(dqs, (size_t)rows * NB);
  std::vector<__half> dh = host_copy(dd, (size_t)rows * NB);
  Head2 h{rows, K, NB, dqs, dd};
  // 表: CPU の参照と q・d が同じ塊の割合と、復元誤差（GPU ≤ CPU·(1 + 1e-3)）。1 bit の復元誤差とも比べる
  long same = 0, nblk = 0, worse = 0; double e2 = 0, ec = 0, e1 = 0, ew = 0;
  for (int r = 0; r < rows; r += 7)
    for (int b = 0; b < NB; b++) {
      const float* w = &W[(size_t)r * K + b * H2_BLK];
      uint8_t q[H2_BLK]; float d;
      head2_quant_block_host(w, q, d);
      const float dg = __half2float(dh[(size_t)r * NB + b]);
      bool eq = dg == d;
      double eg = 0, er = 0;
      for (int e = 0; e < H2_BLK; e++) {
        const int qg = head2_q_host(qs[(size_t)r * NB + b], e);
        eq &= qg == q[e];
        eg += pow(w[e] - dg * (2 * qg - 3), 2); er += pow(w[e] - d * (2 * q[e] - 3), 2); ew += (double)w[e] * w[e];
      }
      same += eq; nblk++; worse += eg > er * (1 + 1e-3) + 1e-30; e2 += eg; ec += er;
    }
  for (int r = 0; r < rows; r += 7) {
    double s = 0; for (int k = 0; k < K; k++) s += fabs(W[(size_t)r * K + k]);
    s /= K; for (int k = 0; k < K; k++) { const float w = W[(size_t)r * K + k]; e1 += pow(w - (w >= 0 ? s : -s), 2); }
  }
  float *dx, *dscore, *dvals; int *dcand, *didx;
  const int NC = KTOP + 1;
  float *dval, *dlse, *ddl; int* dtop;
  SENKOU_CK(cudaMalloc(&dx, TMAX * K * 4)); SENKOU_CK(cudaMalloc(&dscore, (size_t)TMAX * rows * 4)); SENKOU_CK(cudaMalloc(&dvals, TMAX * NC * 4));
  SENKOU_CK(cudaMalloc(&dcand, TMAX * NC * 4)); SENKOU_CK(cudaMalloc(&didx, TMAX * 4)); SENKOU_CK(cudaMalloc(&dval, TMAX * 4));
  SENKOU_CK(cudaMalloc(&dlse, TMAX * 4)); SENKOU_CK(cudaMalloc(&ddl, TMAX * 4)); SENKOU_CK(cudaMalloc(&dtop, TMAX * NCAND * 4));
  uint32_t* dtk; int* dti; SENKOU_CK(cudaMalloc(&dtk, TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&dti, TMAX * TOPK_WS * 4));
  int ok_arg = 0, n_case = 0, ok_sel = 0, ok_extra = 0, ok_lse = 0, ok_score = 0, n_score = 0; double worst = 0, worst_s = 0;
  long top_hit = 0, top_n = 0;
  for (int T : {1, 2, 3, 4, 5, 8}) {
    std::vector<float> x((size_t)T * K);
    for (int t = 0; t < T; t++) {
      const int r0 = (int)(rng.u32() % rows);
      for (int k = 0; k < K; k++) x[(size_t)t * K + k] = rng.gauss() * 0.3f + W[(size_t)r0 * K + k] * 400.f;
    }
    SENKOU_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    // ドラフトの欄: 半分は候補に入っていそうな行（argmax の行の近く）、半分は乱数の行（候補の外 → lse に足す側）
    std::vector<int> drafts(TMAX); for (auto& d : drafts) d = (int)(rng.u32() % rows);
    int* ddr = dev_copy(drafts); keep.push_back(ddr);
    launch_head2_score(T, h, dx, K, nullptr, dscore, 0);
    launch_topk(dscore, rows, KTOP, NC, ddr, T, dtk, dti, dcand, 0);
    k_head_exact_rows<<<dim3((NC + 7) / 8, T), 256>>>(qo, dcand, NC, dx, K, nullptr, dvals);
    k_cand_finish<<<T, 32>>>(dvals, dcand, KTOP, NC, didx, dval, dlse, ddl, dtop);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<int> gi = host_copy(didx, T), cand = host_copy(dcand, (size_t)T * NC);
    std::vector<float> vals = host_copy(dvals, (size_t)T * NC), dl = host_copy(ddl, T), lse = host_copy(dlse, T), score = host_copy(dscore, (size_t)T * rows);
    for (int t = 0; t < T; t++) {
      const float* xt = &x[(size_t)t * K];
      double best = -1e300; int bi = -1;
      std::vector<double> full(rows);
      for (int r = 0; r < rows; r++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double)W[(size_t)r * K + k] * xt[k];
        full[r] = s; if (s > best) { best = s; bi = r; }
      }
      n_case++; ok_arg += gi[t] == bi;
      for (int j = 0; j < NC; j++) {
        const int r = cand[(size_t)t * NC + j];
        double a = 0; for (int k = 0; k < K; k++) a += fabs((double)W[(size_t)r * K + k] * xt[k]);
        worst = std::max(worst, fabs(vals[(size_t)t * NC + j] - full[r]) / a);
      }
      const float* sr = &score[(size_t)t * rows];
      {
        std::vector<int> ord(rows); for (int r = 0; r < rows; r++) ord[r] = r;
        std::partial_sort(ord.begin(), ord.begin() + KTOP, ord.end(), [&](int a, int b) { return sr[a] != sr[b] ? sr[a] > sr[b] : a < b; });
        std::sort(ord.begin(), ord.begin() + KTOP);
        bool sel = true; for (int j = 0; j < KTOP; j++) sel &= cand[(size_t)t * NC + j] == ord[j];
        ok_sel += sel;
      }
      const int want_d = t + 1 < T ? drafts[t + 1] : cand[(size_t)t * NC];
      ok_extra += cand[(size_t)t * NC + KTOP] == want_d && fabs(dl[t] - full[want_d]) < 1e-3 * (1 + fabs(full[want_d]));
      // --eps-pmin の分母: 候補 KTOP 行 + ドラフトの欄（重複しなければ）の厳密な値の logsumexp
      {
        std::vector<int> set(cand.begin() + (size_t)t * NC, cand.begin() + (size_t)t * NC + KTOP);
        const int dr = cand[(size_t)t * NC + KTOP];
        if (std::find(set.begin(), set.end(), dr) == set.end()) set.push_back(dr);
        double m = -1e300; for (int r : set) m = std::max(m, full[r]);
        double se = 0; for (int r : set) se += exp(full[r] - m);
        const double ref = m + log(se);
        ok_lse += fabs(lse[t] - ref) < 1e-3 * (1 + fabs(ref));
      }
      // 1 段目の点数: CPU で同じ int8 の式（xq = rn(x / s_t)、s_t = max|x| / 127）
      float amax = 0.f; for (int k = 0; k < K; k++) amax = std::max(amax, fabsf(xt[k]));
      const float st_ = amax > 0.f ? amax / 127.f : 1.f, inv = 1.0f / st_;
      std::vector<int> xq(K);
      for (int k = 0; k < K; k++) xq[k] = std::max(-127, std::min(127, (int)rintf(xt[k] * inv)));
      auto cpu_score = [&](int r, bool fp32x) {
        double s = 0, a = 0;
        for (int b = 0; b < NB; b++) {
          const double d = __half2float(dh[(size_t)r * NB + b]);
          double sb = 0;
          for (int e = 0; e < H2_BLK; e++) {
            const int L = 2 * head2_q_host(qs[(size_t)r * NB + b], e) - 3;
            sb += L * (fp32x ? (double)xt[b * H2_BLK + e] : (double)xq[b * H2_BLK + e]);
            a += fabs(d * L * (fp32x ? xt[b * H2_BLK + e] : xq[b * H2_BLK + e] * st_));
          }
          s += d * sb;
        }
        return std::make_pair(fp32x ? s : s * st_, a);
      };
      for (int q = 0; q < 200; q++) {
        const int r = (int)(rng.u32() % rows);
        const auto ref = cpu_score(r, false);
        const double err = fabs(sr[r] - ref.first) / (ref.second + 1e-30);
        worst_s = std::max(worst_s, err);
        n_score++; ok_score += err < 1e-5;
      }
      {
        std::vector<double> sf(rows);
        for (int r = 0; r < rows; r++) sf[r] = cpu_score(r, true).first;
        std::vector<int> o1(rows), o2(rows); for (int r = 0; r < rows; r++) o1[r] = o2[r] = r;
        std::partial_sort(o1.begin(), o1.begin() + KTOP, o1.end(), [&](int a, int b) { return sf[a] > sf[b]; });
        std::partial_sort(o2.begin(), o2.begin() + KTOP, o2.end(), [&](int a, int b) { return sr[a] > sr[b]; });
        std::sort(o1.begin(), o1.begin() + KTOP); std::sort(o2.begin(), o2.begin() + KTOP);
        std::vector<int> in; std::set_intersection(o1.begin(), o1.begin() + KTOP, o2.begin(), o2.begin() + KTOP, std::back_inserter(in));
        top_hit += in.size(); top_n += KTOP;
      }
    }
  }
  char nm[64]; snprintf(nm, sizeof nm, "head 2-bit + exact top-%d (Q6_K)", KTOP);
  const double hit = top_n ? (double)top_hit / top_n : 0.0;
  const bool ok_tab = worse == 0 && same >= nblk * 0.99;
  report(nm, ok_tab && ok_arg == n_case && worst < 1e-4 && ok_extra == n_case && ok_lse == n_case && ok_score == n_score && ok_sel == n_case && hit >= 0.9,
         "table == cpu %ld/%ld (worse %ld, rel mse 2-bit %.4f cpu %.4f, 1-bit %.4f), top-k select %d/%d, argmax %d/%d, exact rel err %.2e, "
         "draft slot %d/%d, lse(pmin) %d/%d, int8 score %d/%d (max rel %.1e), top-%d overlap vs fp32 x %.4f",
         same, nblk, worse, e2 / ew, ec / ew, e1 * NB / (ew * NB), ok_sel, n_case, ok_arg, n_case, worst, ok_extra, n_case, ok_lse, n_case,
         ok_score, n_score, worst_s, KTOP, hit);
  cudaFree(dx); cudaFree(dscore); cudaFree(dvals); cudaFree(dcand); cudaFree(didx); cudaFree(dval); cudaFree(dlse); cudaFree(ddl); cudaFree(dtop);
  cudaFree(dtk); cudaFree(dti);
  for (void* p : keep) cudaFree(p);
}


// M5 --draft-head-words: 1 bit 表の先頭 dw 語だけの表（80 / 48 / 32 語）。点数 = scale · s_t · (2·S1 − Σq)（使う次元だけ）を CPU の
// 同じ int8 の式と照合する（x の量子化は全次元の max|x|）
static void test_m5_head1w() {
  Rng rng(23);
  const int rows = 8192, K = E, W = K / 32;
  std::vector<uint32_t> bits((size_t)rows * W); for (auto& b : bits) b = rng.u32();
  std::vector<float> sc(rows); for (auto& v : sc) v = 0.01f + 0.001f * rng.uni();
  std::vector<float> x(K); for (auto& v : x) v = rng.gauss();
  float* dx = dev_copy(x); float* dscore; SENKOU_CK(cudaMalloc(&dscore, (size_t)rows * 4));
  float m = 0.f; for (float v : x) m = std::max(m, fabsf(v));
  const float s_t = m > 0.f ? m / 127.f : 1.f, inv = 1.0f / s_t;
  std::vector<int> q(K); for (int k = 0; k < K; k++) q[k] = std::max(-127, std::min(127, (int)std::nearbyint(x[k] * inv)));
  bool all = true; char msg[256] = ""; int off = 0;
  for (int dw : {E / 32, 48, 32}) {
    std::vector<uint32_t> b2((size_t)rows * dw);
    for (int r = 0; r < rows; r++) for (int w = 0; w < dw; w++) b2[(size_t)r * dw + w] = bits[(size_t)r * W + w];
    Head1 h{rows, K, dw, dev_copy(b2), dev_copy(sc)};
    launch_head1_score(1, h, dx, K, nullptr, dscore, 0);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> g = host_copy(dscore, rows);
    int sq = 0; for (int k = 0; k < 32 * dw; k++) sq += q[k];
    int bad = 0;
    for (int r = 0; r < rows; r++) {
      int s1 = 0; for (int k = 0; k < 32 * dw; k++) if ((b2[(size_t)r * dw + k / 32] >> (k % 32)) & 1) s1 += q[k];
      const float ref = (float)(2 * s1 - sq) * (sc[r] * s_t);
      bad += g[r] != ref;
    }
    all &= bad == 0;
    off += snprintf(msg + off, sizeof msg - off, "%swords %d mismatch %d/%d", dw == E / 32 ? "" : ", ", dw, bad, rows);
    cudaFree((void*)h.bits); cudaFree((void*)h.scale);
  }
  report("m5 head1 words full/48/32 (int8 score, bitwise)", all, "%s", msg);
  cudaFree(dx); cudaFree(dscore);
}

static double qwb_(const QW& w) { return (double)w.rows * (w.q_rs + w.aux_rs + 2.0 * w.d_rs); }
#define SENKOU_T_SWITCH_TEST(Tv, ...) switch (Tv) { \
    case 1: { constexpr int TT = 1; __VA_ARGS__; } break; case 2: { constexpr int TT = 2; __VA_ARGS__; } break; \
    case 4: { constexpr int TT = 4; __VA_ARGS__; } break; case 8: { constexpr int TT = 8; __VA_ARGS__; } break; }
template <int T> static void moe_gateup_launch(MoeW w, const MoeSched* S, const float* x, float* h) { LG::k_moe_gateup<T><<<48 * 8, 256>>>(conv<LG::MoeW>(w), (const LG::MoeSched*)S, x, h); }
template <int T> static void moe_down_launch(MoeW w, const MoeSched* S, const float* h, const float* shg, const float* inj, float* res) { LG::k_moe_down<T><<<E / 8, 256>>>(conv<LG::MoeW>(w), (const LG::MoeSched*)S, h, shg, inj, res); }
template <int T> static void head1_launch(Head1 h, const float* x, int ldx, float* score) {
  static bool once = false; if (!once) { SENKOU_CK(cudaFuncSetAttribute(LG::k_head1_score<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, TMAX * E * 4)); once = true; }
  LG::k_head1_score<T><<<48 * 8, 256, (size_t)T * h.K * 4>>>(conv<LG::Head1>(h), x, ldx, score);
}

// ---------------------------------------------------------------- 8) 速度（./build/senkou_test bench のときだけ。実モデル並みの形を乱数で）
// L2（24 MiB）を毎回 64 MiB の書き込みで追い出してから 1 回ずつ測り、中央値を出す
static float* g_flush = nullptr;
__global__ void k_flush_read(const float4* p, size_t n, float* sink) {
  float s = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { const float4 v = p[i]; s += v.x + v.y + v.z + v.w; }
  if (s == 12345.f) *sink = s;
}
template <class F> static double time_med(F&& f, int reps = 15) {
  if (!g_flush) { SENKOU_CK(cudaMalloc(&g_flush, 64 << 20)); SENKOU_CK(cudaMemset(g_flush, 0, 64 << 20)); }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> v;
  for (int i = 0; i < reps + 2; i++) {
    k_flush_read<<<48 * 8, 256>>>((const float4*)g_flush, (64 << 20) / 16, g_flush);
    cudaEventRecord(a); f(); cudaEventRecord(b); SENKOU_CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); if (i >= 2) v.push_back(ms);
  }
  SENKOU_CK(cudaGetLastError());
  std::sort(v.begin(), v.end());
  cudaEventDestroy(a); cudaEventDestroy(b);
  return v[v.size() / 2];
}
static QW rand_qw(uint32_t gt, int64_t rows, int K, Rng& rng, std::vector<void*>& keep, float ds = 1.f) {
  auto b = rand_blocks(gt, rows, K, rng, ds);
  return upload(repack(gt, b.data(), rows, K), keep);
}
static void bench_all() {
  Rng rng(99);
  std::vector<void*> keep;
  float *dx, *dy;
  SENKOU_CK(cudaMalloc(&dx, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&dy, (size_t)TMAX * 32768 * 4));
  { std::vector<float> x((size_t)TMAX * HCD); for (auto& v : x) v = rng.gauss(); SENKOU_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice)); }
  // GEMV（1 本の行列）
  struct G { const char* n; uint32_t t; int rows, K; } gs[] = {
    {"Q6_K 16384x2560 (gdn_proj)", GT_Q6_K, 16384, 2560}, {"Q8_0 2560x6144 (gdn_out)", GT_Q8_0, 2560, 6144},
    {"Q6_K 2560x6144 (attn_out)", GT_Q6_K, 2560, 6144}, {"F32 512x2560 (router)", GT_F32, 513, 2560},
  };
  for (auto& g : gs) {
    QW w = rand_qw(g.t, g.rows, g.K, rng, keep);
    Seg s{}; s.w = w; s.y = dy; s.ldy = g.rows; s.op = OP_STORE; s.row_begin = 0;
    SegList L = make_seglist({s}); keep.push_back(L.d);
    const double mb = (double)g.rows * (w.q_rs + w.aux_rs + 2.0 * w.d_rs) / 1e6;
    printf("bench gemv %-28s %7.1f MB:", g.n, mb);
    for (int T : {1, 2, 4, 8}) {
      const double ms = time_med([&] { launch_gemv(T, L, dx, g.K, g.K, nullptr, 0); });
      const double ml = time_med([&] { legacy_gemv_T(T, {s}, dx, g.K, nullptr, keep); });
      printf("  T=%d %.3f ms (%.0f GB/s, legacy %.3f)", T, ms, mb / ms, ml);
    }
    printf("\n");
  }
  // HC（down Q8_0 10240→320 + inject F32、up Q8_0 320→10240）
  {
    QW qd = rand_qw(GT_Q8_0, LR, HCD, rng, keep, 0.02f), qu = rand_qw(GT_Q8_0, HCD, LR, rng, keep, 0.05f), qi = rand_qw(GT_F32, HC, HCD, rng, keep);
    float *dwn, *drs, *dlo, *dinj, *dmix, *dres;
    SENKOU_CK(cudaMalloc(&dwn, HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
    SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4)); SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4));
    SENKOU_CK(cudaMemcpy(dres, dx, (size_t)TMAX * HCD * 4, cudaMemcpyDeviceToDevice));
    { std::vector<float> wn(HCD, 1.f); SENKOU_CK(cudaMemcpy(dwn, wn.data(), HCD * 4, cudaMemcpyHostToDevice)); }
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC; s0.row_begin = 0;
    s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE; s1.row_begin = LR;
    SegList pre = make_seglist({s0, s1}); keep.push_back(pre.d);
    LG::Seg* lds = dev_copy(std::vector<LG::Seg>{conv<LG::Seg>(s0), conv<LG::Seg>(s1)}); keep.push_back(lds);
    const double mb = (qwb_(qd) + qwb_(qu) + qwb_(qi)) / 1e6;
    printf("bench hc (down+inject+up)              %7.1f MB:", mb);
    for (int T : {1, 2, 4, 8}) {
      const double ms = time_med([&] { hc_run(T, pre, dres, dwn, drs, qu, dlo, dinj, dmix); });
      const double ml = time_med([&] { hc_run_legacy_T(T, lds, LR + HC, dres, dwn, drs, qu, dlo, dmix); });
      printf("  T=%d %.3f ms (%.0f GB/s, legacy %.3f)", T, ms, mb / ms, ml);
    }
    printf("\n");
  }
  // MoE（IQ3_XXS gate/up、Q5_0 down、共有 Q6_K/Q8_0）。ルーターの logits は乱数（実データより散らばる）
  {
    struct M { const char* n; uint32_t gu, dn; } ms_[] = {{"IQ3_XXS/Q5_0", GT_IQ3_XXS, GT_Q5_0}, {"IQ4_XS/IQ4_NL", GT_IQ4_XS, GT_IQ4_NL}};
    for (auto& m : ms_) {
      std::vector<void*> k2;
      MoeW w{};
      w.gate = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng, k2, 0.05f); w.up = rand_qw(m.gu, (int64_t)NEXP * FF, E, rng, k2, 0.05f);
      w.down = rand_qw(m.dn, (int64_t)NEXP * E, FF, rng, k2, 0.1f);
      w.sgate = rand_qw(GT_Q6_K, FF, E, rng, k2, 5.f); w.sup = rand_qw(GT_Q6_K, FF, E, rng, k2, 5.f); w.sdown = rand_qw(GT_Q8_0, E, FF, rng, k2, 0.5f);
      float *dlog, *dh, *dshg, *dinj, *dres, *dgsh, *dush, *dpart; MoeSched* dS;
      SENKOU_CK(cudaMalloc(&dgsh, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dush, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)TMAX * (TOPK + 1) * E * 4));
      SENKOU_CK(cudaMalloc(&dlog, TMAX * NEXP * 4)); SENKOU_CK(cudaMalloc(&dh, (size_t)(TMAX * TOPK + 1) * TMAX * FF * 4));
      SENKOU_CK(cudaMalloc(&dshg, TMAX * 4)); SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4));
      SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
      SENKOU_CK(cudaMemset(dshg, 0, TMAX * 4)); SENKOU_CK(cudaMemset(dinj, 0, TMAX * HC * 4)); SENKOU_CK(cudaMemset(dres, 0, (size_t)TMAX * HCD * 4));
      const double per_e = (qwb_(w.gate) + qwb_(w.up) + qwb_(w.down)) / NEXP / 1e6, sh = (qwb_(w.sgate) + qwb_(w.sup) + qwb_(w.sdown)) / 1e6;
      printf("bench moe %-14s", m.n);
      for (int T : {1, 2, 4, 8}) {
        std::vector<float> lg((size_t)T * NEXP);
        // 実データ寄り: トークン間でエキスパートが重なる（前半のトークンの上位を後のトークンにも寄せる）
        std::vector<float> base(NEXP); for (auto& v : base) v = rng.gauss() * 2.f;
        for (int t = 0; t < T; t++) for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
        SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
        k_moe_sched<<<1, NEXP>>>(dlog, dS, T);
        SENKOU_CK(cudaDeviceSynchronize());
        MoeSched S; SENKOU_CK(cudaMemcpy(&S, dS, sizeof S, cudaMemcpyDeviceToHost));
        const double mb = S.n_u * per_e + sh;
        double tg = 0, td = 0;
        SENKOU_T_SWITCH_TEST(T, tg = time_med([&] { moe_gateup_launch<TT>(w, dS, dx, dh); }); td = time_med([&] { moe_down_launch<TT>(w, dS, dh, dshg, dinj, dres); }));
        const double tn = time_med([&] { moe_run(T, w, dS, dx, dh, dgsh, dush, dpart, dshg, dinj, dres, keep); });
        printf("  T=%d n_u %d new %.3f (%.0f GB/s) legacy gu %.3f dn %.3f ms", T, S.n_u, tn, mb / tn, tg, td);
      }
      printf("\n");
      for (void* p : k2) cudaFree(p);
      cudaFree(dlog); cudaFree(dh); cudaFree(dshg); cudaFree(dinj); cudaFree(dres); cudaFree(dS); cudaFree(dgsh); cudaFree(dush); cudaFree(dpart);
    }
  }
  // 出力層の 1 bit（248,320 行）
  {
    const int rows = 248320, K = E;
    std::vector<uint32_t> bits((size_t)rows * (K / 32)); for (auto& b : bits) b = rng.u32();
    std::vector<float> sc(rows); for (auto& v : sc) v = 0.01f + 0.001f * rng.uni();
    Head1 h{rows, K, K / 32, dev_copy(bits), dev_copy(sc)};
    float* dscore; SENKOU_CK(cudaMalloc(&dscore, (size_t)TMAX * rows * 4));
    uint32_t* btk; int* bti; SENKOU_CK(cudaMalloc(&btk, TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&bti, TMAX * TOPK_WS * 4));
    printf("bench head1 score 248320 rows          %7.1f MB:", rows * (K / 8.0 + 4) / 1e6);
    for (int T : {1, 2, 4, 8}) {
      double ms = 0;
      ms = time_med([&] { launch_head1_score(T, h, dx, K, nullptr, dscore, 0); });
      double ml = 0;
      SENKOU_T_SWITCH_TEST(T, ml = time_med([&] { head1_launch<TT>(h, dx, K, dscore); }));
      const double tk = time_med([&] { launch_topk(dscore, rows, 64, 65, nullptr, T, btk, bti, (int*)dy, 0); });
      printf("  T=%d %.3f ms (legacy %.3f, topk %.3f)", T, ms, ml, tk);
    }
    printf("\n");
    cudaFree((void*)h.bits); cudaFree((void*)h.scale); cudaFree(dscore); cudaFree(btk); cudaFree(bti);
  }
  for (void* p : keep) cudaFree(p);
}

// ---------------------------------------------------------------- M5
// hc_pre + hc_mix の 1 回の起動（k_hc_fused）が、2 回の起動とビット単位で同じか（lo、inject、rs、mixed）。バリアを 200 回続けて回す
static void test_m5_hcfused() {
  hc_q4_flag() = 0;  // M6: 比べる相手は前の k_hc_pre + k_hc_mix（--hc-fused はその 2 本をまとめたもの）
  Rng rng(51);
  std::vector<void*> keep;
  auto gauss_vec = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = rng.gauss() * sc; return v; };
  auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) { int n = 0; for (size_t i = 0; i < a.size(); i++) n += memcmp(&a[i], &b[i], 4) != 0; return n; };
  std::vector<float> Wd = gauss_vec((size_t)LR * HCD, 0.02f), Wu = gauss_vec((size_t)HCD * LR, 0.05f), Wi = gauss_vec((size_t)HC * HCD, 0.01f), wn(HCD);
  for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
  QW qd = upload(quantize_q4f(Wd.data(), LR, HCD), keep), qu = upload(quantize_q4f(Wu.data(), HCD, LR), keep);
  std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
  QW qi_f = upload(repack(GT_F32, wib.data(), HC, HCD), keep), qi_q = upload(quantize_q4f(Wi.data(), HC, HCD), keep);
  float* dwn = dev_copy(wn); keep.push_back(dwn);
  float *dres, *drs, *dlo, *dinj, *dmix, *dpart;
  SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
  SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)HC * TMAX * HC_PART_LD * 4));
  HcBar bar{}; { unsigned* b; SENKOU_CK(cudaMalloc(&b, 8)); SENKOU_CK(cudaMemset(b, 0, 8)); bar.cnt = b; bar.gen = b + 1; keep.push_back(b); }
  int diff = 0, nrun = 0, nfb = 0;
  for (int inj = 0; inj < 3; inj++)  // inject F32 / Q4F / なし（出力層の hc）
    for (int T = 1; T <= 4; T++) {
      std::vector<float> res = gauss_vec((size_t)T * HCD, 3.f);
      SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
      Seg s0{}, s1{};
      s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
      s1.w = inj == 0 ? qi_f : qi_q; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
      SegList pre = inj < 2 ? make_seglist({s0, s1}) : make_seglist({s0}); keep.push_back(pre.d);
      SENKOU_CK(cudaMemset(dinj, 0, TMAX * HC * 4));
      launch_hc_pre(T, pre, dres, dwn, drs, dpart, 0);
      launch_hc_mix(T, qu, pre, dpart, dlo, dinj, dres, drs, dwn, dmix, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      const std::vector<float> a_lo = host_copy(dlo, (size_t)T * LR), a_inj = host_copy(dinj, (size_t)T * HC), a_rs = host_copy(drs, (size_t)T * HC),
                               a_mix = host_copy(dmix, (size_t)T * E);
      for (int it = 0; it < 200; it++) {
        SENKOU_CK(cudaMemset(dlo, 0, TMAX * LR * 4)); SENKOU_CK(cudaMemset(dinj, 0, TMAX * HC * 4)); SENKOU_CK(cudaMemset(drs, 0, TMAX * HC * 4));
        SENKOU_CK(cudaMemset(dmix, 0, (size_t)TMAX * E * 4)); SENKOU_CK(cudaMemset(dpart, 0xff, (size_t)HC * TMAX * HC_PART_LD * 4));
        if (!launch_hc_fused(T, pre, dres, dwn, drs, dpart, qu, dlo, dinj, dmix, bar, 0)) { nfb++; break; }
        SENKOU_CK(cudaDeviceSynchronize());
        if (it % 40 == 0 || it == 199) {
          const int d1 = ndiff(a_lo, host_copy(dlo, (size_t)T * LR)), d2 = ndiff(a_inj, host_copy(dinj, (size_t)T * HC)), d3 = ndiff(a_rs, host_copy(drs, (size_t)T * HC)),
                    d4 = ndiff(a_mix, host_copy(dmix, (size_t)T * E));
          if ((d1 | d2 | d3 | d4) && getenv("SENKOU_DEBUG")) printf("  inj %d T %d it %d: lo %d inj %d rs %d mix %d\n", inj, T, it, d1, d2, d3, d4);
          diff += d1 + d2 + d3 + d4;
        }
        nrun++;
      }
    }
  report("hc fused == pre+mix (bitwise)", diff == 0 && nfb == 0, "T=1..4 x inject F32/Q4F/none x 200 launches: %d runs, %d diffs, %d fallbacks", nrun, diff, nfb);
  for (void* p : keep) cudaFree(p);
  hc_q4_flag() = getenv("SENKOU_HC_OLD") ? 0 : 1;
}

// 和集合を意識した top-p（k_moe_sched の tau < 1）を CPU の参照と比べる。tau = 1 は既定の呼び出しとビット単位で同じか
static void test_m5_topp() {
  Rng rng(52);
  float* dlog; MoeSched* dS; SENKOU_CK(cudaMalloc(&dlog, TMAX * NEXP * 4)); SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
  int bad = 0, same_bad = 0, ncase = 0; double nu0 = 0, nu1 = 0;
  for (int rep = 0; rep < 20; rep++)
    for (int T = 1; T <= 8; T++) {
      std::vector<float> lg((size_t)T * NEXP), base(NEXP);
      for (auto& v : base) v = rng.gauss() * 2.f;
      for (int t = 0; t < T; t++) for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
      MoeSched A, B;
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T); SENKOU_CK(cudaMemcpy(&A, dS, sizeof A, cudaMemcpyDeviceToHost));
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T, MoeTopP{1.f, 1.f, 4}); SENKOU_CK(cudaMemcpy(&B, dS, sizeof B, cudaMemcpyDeviceToHost));
      same_bad += A.n_u != B.n_u || memcmp(A.ue, B.ue, 4 * A.n_u) || memcmp(A.umask, B.umask, 4 * A.n_u) || memcmp(A.sel_u, B.sel_u, 4 * T * TOPK) ||
                  memcmp(A.sel_w, B.sel_w, 4 * T * TOPK);
      const float tau = 0.85f + 0.1f * (rep % 3) * 0.5f, tl = rep % 2 ? tau : 0.8f; const int mk = 3 + rep % 3;
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T, MoeTopP{tau, tl, mk}); SENKOU_CK(cudaMemcpy(&B, dS, sizeof B, cudaMemcpyDeviceToHost));
      SENKOU_CK(cudaDeviceSynchronize());
      // CPU: A（tau = 1）の top-10 と重みから核と和集合を作る
      std::vector<int> mask(NEXP, 0);
      for (int t = 0; t < T; t++) {
        float c = 0.f;
        for (int k = 0; k < TOPK; k++) { const int e = A.ue[A.sel_u[t * TOPK + k]]; mask[e] |= 1 << t; c += A.sel_w[t * TOPK + k]; if (k + 1 >= mk && c >= (t == T - 1 ? tl : tau)) break; }
      }
      for (int i = 0; i < T * TOPK; i++) { const int e = A.ue[A.sel_u[i]]; if (mask[e]) mask[e] |= 1 << (i / TOPK); }
      std::vector<int> ue; for (int e = 0; e < NEXP; e++) if (mask[e]) ue.push_back(e);
      if (B.n_u != (int)ue.size()) { bad++; continue; }
      for (int u = 0; u < B.n_u; u++) bad += B.ue[u] != ue[u] || B.umask[u] != mask[ue[u]];
      for (int t = 0; t < T; t++) {
        double s = 0; for (int k = 0; k < TOPK; k++) { const int e = A.ue[A.sel_u[t * TOPK + k]]; if ((mask[e] >> t) & 1) s += A.sel_w[t * TOPK + k]; }
        for (int k = 0; k < TOPK; k++) {
          const int i = t * TOPK + k, e = A.ue[A.sel_u[i]];
          const bool keep = (mask[e] >> t) & 1;
          if (keep) bad += B.sel_u[i] < 0 || B.ue[B.sel_u[i]] != e || fabs(B.sel_w[i] - A.sel_w[i] / s) > 1e-6;
          else bad += B.sel_u[i] != -1 || B.sel_w[i] != 0.f;
        }
      }
      nu0 += A.n_u; nu1 += B.n_u; ncase++;
    }
  report("moe top-p sched (union-aware)", bad == 0 && same_bad == 0, "%d cases T=1..8: mismatches %d, tau=1 vs default %d; mean |U| %.1f -> %.1f",
         ncase, bad, same_bad, nu0 / ncase, nu1 / ncase);
  // 落とした選択の part を読まないか: part を NaN で埋めても、0 で埋めたときと同じ出力
  {
    std::vector<void*> keep;
    const int NE_USE = 64;
    auto bg = rand_blocks(GT_IQ4_XS, (int64_t)NE_USE * FF, E, rng, 0.05f), bu = rand_blocks(GT_IQ4_XS, (int64_t)NE_USE * FF, E, rng, 0.05f);
    auto bd = rand_blocks(GT_IQ4_NL, (int64_t)NE_USE * E, FF, rng, 0.1f);
    auto bsg = rand_blocks(GT_Q8_0, FF, E, rng, 5.f), bsu = rand_blocks(GT_Q8_0, FF, E, rng, 5.f), bsd = rand_blocks(GT_Q8_0, E, FF, rng, 0.5f);
    MoeW w{};
    w.gate = upload(repack(GT_IQ4_XS, bg.data(), (int64_t)NE_USE * FF, E), keep); w.up = upload(repack(GT_IQ4_XS, bu.data(), (int64_t)NE_USE * FF, E), keep);
    w.down = upload(repack(GT_IQ4_NL, bd.data(), (int64_t)NE_USE * E, FF), keep);
    w.sgate = upload(repack(GT_Q8_0, bsg.data(), FF, E), keep); w.sup = upload(repack(GT_Q8_0, bsu.data(), FF, E), keep); w.sdown = upload(repack(GT_Q8_0, bsd.data(), E, FF), keep);
    float *dx, *dh, *dgsh, *dush, *dpart, *dshg, *dinj, *dres;
    SENKOU_CK(cudaMalloc(&dx, TMAX * E * 4)); SENKOU_CK(cudaMalloc(&dh, (size_t)(TMAX * TOPK + 1) * TMAX * FF * 4));
    SENKOU_CK(cudaMalloc(&dgsh, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dush, TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)TMAX * (TOPK + 1) * E * 4));
    SENKOU_CK(cudaMalloc(&dshg, TMAX * 4)); SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4));
    int nan_bad = 0, ndrop = 0, comb_bad = 0;
    for (int T = 1; T <= 4; T++) {
      std::vector<float> lg((size_t)T * NEXP), x((size_t)T * E), sh(T), inj(T * HC), res((size_t)T * HCD);
      for (int t = 0; t < T; t++) for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = e < NE_USE ? rng.gauss() * 2.f : -30.f;
      for (auto& v : x) v = rng.gauss(); for (auto& v : sh) v = rng.gauss(); for (auto& v : inj) v = rng.gauss(); for (auto& v : res) v = rng.gauss();
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
      SENKOU_CK(cudaMemcpy(dshg, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice));
      std::vector<float> out[3];
      for (int f = 0; f < 3; f++) {
        SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
        SENKOU_CK(cudaMemset(dpart, f ? 0xff : 0, (size_t)TMAX * (TOPK + 1) * E * 4));  // 0xffffffff = NaN
        Seg a{}, b{}; a.w = w.sgate; a.y = dgsh; a.ldy = FF; a.op = OP_STORE; b.w = w.sup; b.y = dush; b.ldy = FF; b.op = OP_STORE;
        SegList L = make_seglist({a, b}); keep.push_back(L.d);
        launch_gemv(T, L, dx, E, E, nullptr, 0);
        k_moe_sched<<<1, NEXP>>>(dlog, dS, T, MoeTopP{0.8f, 0.8f, 3});
        launch_moe_gu(T, w, dS, dx, dh, 0, false);
        if (f < 2) { launch_moe_dn(T, w, dS, dh, dgsh, dush, dpart, 0); launch_moe_comb(T, dS, dpart, dshg, dinj, dres, 0); }
        else launch_moe_dn(T, w, dS, dh, dgsh, dush, dpart, 0, DnComb{dshg, dinj, dres, true});  // M6: down の中で合わせる
        SENKOU_CK(cudaDeviceSynchronize());
        out[f] = host_copy(dres, res.size());
      }
      MoeSched S; SENKOU_CK(cudaMemcpy(&S, dS, sizeof S, cudaMemcpyDeviceToHost));
      for (int i = 0; i < T * TOPK; i++) ndrop += S.sel_u[i] < 0;
      for (size_t i = 0; i < out[0].size(); i++) nan_bad += !std::isfinite(out[1][i]) || memcmp(&out[0][i], &out[1][i], 4) != 0;
      for (size_t i = 0; i < out[0].size(); i++) comb_bad += memcmp(&out[0][i], &out[2][i], 4) != 0;
    }
    report("moe top-p skips dropped parts", nan_bad == 0 && ndrop > 0, "T=1..4: %d dropped selections, %d outputs differ with NaN-filled part", ndrop, nan_bad);
    report("moe down+combine fused (bitwise)", comb_bad == 0, "T=1..4: %d outputs differ from separate combine", comb_bad);
    cudaFree(dx); cudaFree(dh); cudaFree(dgsh); cudaFree(dush); cudaFree(dpart); cudaFree(dshg); cudaFree(dinj); cudaFree(dres);
    for (void* p : keep) cudaFree(p);
  }
  cudaFree(dlog); cudaFree(dS);
}

// --eps-rep: 生成した本文の直近 W 位置の 3-gram と同じになるドラフトは緩く受け入れない（プロンプトの 3-gram と、窓の外は対象外）
static void test_m5_eps_rep() {
  const int V = 64, np = 10;
  int *dtok, *dzi, *dhist, *dmt, *dsel, *dnp; float *dzv, *dlg, *ddl; Round *dR; Ctl* dctl;
  SENKOU_CK(cudaMalloc(&dtok, TMAX * 4)); SENKOU_CK(cudaMalloc(&dzi, TMAX * 4)); SENKOU_CK(cudaMalloc(&dhist, 256 * 4)); SENKOU_CK(cudaMalloc(&dmt, TMAX * 4));
  SENKOU_CK(cudaMalloc(&dsel, 4)); SENKOU_CK(cudaMalloc(&dnp, 4)); SENKOU_CK(cudaMalloc(&dzv, TMAX * 4)); SENKOU_CK(cudaMalloc(&dlg, TMAX * V * 4));
  SENKOU_CK(cudaMalloc(&ddl, TMAX * 4)); SENKOU_CK(cudaMalloc(&dR, 3 * TMAX * sizeof(Round))); SENKOU_CK(cudaMalloc(&dctl, sizeof(Ctl)));
  SENKOU_CK(cudaMemcpy(dnp, &np, 4, cudaMemcpyHostToDevice));
  // 本体の argmax は常に 1（logit 10）、ドラフトの logit は 9（差 1 < eps 2 なので緩く受け入れる）。ドラフトは d1, d2
  auto run = [&](const std::vector<int>& hist, int d1, int d2, int W) {
    const int n = (int)hist.size() - 1;  // 今の位置（hist[n] = y0）
    Round R[3] = {}; R[0].p0 = n;
    SENKOU_CK(cudaMemcpy(dR, R, sizeof R, cudaMemcpyHostToDevice));
    std::vector<int> h(256, 0); std::copy(hist.begin(), hist.end(), h.begin());
    SENKOU_CK(cudaMemcpy(dhist, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    const int tok[3] = {hist[n], d1, d2}, zi[3] = {1, 1, 1}; const float zv[3] = {10, 10, 10}, dl[3] = {9, 9, 9};
    SENKOU_CK(cudaMemcpy(dtok, tok, 12, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dzi, zi, 12, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dzv, zv, 12, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(ddl, dl, 12, cudaMemcpyHostToDevice));
    AcceptArgs A{};
    A.T = 3; A.Kd = 2; A.Rm = dR; A.Ru = dR + 1; A.Rc = dR + 2; A.tok = dtok; A.zi = dzi; A.zv = dzv; A.logits = dlg; A.V = V; A.dlog = ddl;
    for (int i = 0; i < TMAX; i++) A.epsd[i] = 2.f;
    A.np = dnp; A.copy_n = 0; A.rep_w = W; A.rep_n = 3; A.ban_n = 0; A.hist = dhist; A.mtp_tok = dmt; A.sel_row = dsel; A.ctl = dctl;
    k_accept<<<1, 256>>>(A);
    Ctl c; SENKOU_CK(cudaMemcpy(&c, dctl, sizeof c, cudaMemcpyDeviceToHost));
    return c.a;
  };
  // プロンプト 0..9 = 20..29、本文 10.. = 40 41 42 43 44 45、y0 = 41 の位置 16。ドラフト 42 → (45? ) の 3-gram を作る
  std::vector<int> base = {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 40, 41, 42, 43, 44, 45, 40, 41};  // n = 17、(40, 41, 42) は本文の位置 10..12 に
  int bad = 0;
  bad += run(base, 42, 50, 0) != 2;     // rep なし: 2 個とも緩く受け入れる
  bad += run(base, 42, 50, 128) != 0;   // (40, 41, 42) は本文にある → d1 は緩く受け入れない
  bad += run(base, 43, 50, 128) != 2;   // (40, 41, 43) はない
  bad += run(base, 42, 50, 6) != 0;     // 窓 6 位置: 3-gram の終わり 12 = q + 1 − W なので窓の中
  bad += run(base, 42, 50, 5) != 2;     // 窓 5 位置: 窓の外
  bad += run(base, 50, 42, 128) != 2;   // d2 = 42 の文脈は (41, 50) なので一致しない
  std::vector<int> pr = {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 21, 22};  // 本文 (21, 22) のあとの 23 はプロンプトの 3-gram（rep の対象外）
  bad += run(pr, 23, 50, 128) != 2;
  // 2 個目のドラフトが、1 個目を受け入れた文脈で繰り返しになる: 本文 40 41 42 ... 、y0 = 40、d1 = 41（新しい 3-gram (x, 40, 41)?）
  std::vector<int> b2 = {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 40, 41, 42, 43, 9, 40};
  bad += run(b2, 41, 42, 128) != 1;     // (9, 40, 41) は無い → 受け入れ、(40, 41, 42) はある → d2 は緩く受け入れない
  report("accept --eps-rep (3-gram in generated text)", bad == 0, "%d mismatches", bad);
  cudaFree(dtok); cudaFree(dzi); cudaFree(dhist); cudaFree(dmt); cudaFree(dsel); cudaFree(dnp); cudaFree(dzv); cudaFree(dlg); cudaFree(ddl); cudaFree(dR); cudaFree(dctl);
}

// ---------------------------------------------------------------- M7（Codex レビューの修正）
// GGUF の読み取り: 壊れたファイルを子プロセスで開き、範囲外を読まずに exit(1) で止まること（シグナルで落ちない）。正しいファイルは開ける
namespace m7g {
struct W {
  std::vector<uint8_t> b;
  template <class T> void put(T v) { const uint8_t* p = (const uint8_t*)&v; b.insert(b.end(), p, p + sizeof v); }
  void str(const std::string& s) { put<uint64_t>(s.size()); b.insert(b.end(), s.begin(), s.end()); }
};
struct TI { std::string name; std::vector<uint64_t> ne; uint32_t type; uint64_t off; uint32_t nd_override = 0; };
// align: general.alignment の値（壊れた値も書く）、data_bytes: データ領域の長さ、cut: 最後に削るバイト数、strlen_bad: 最初のキーの長さを壊す
static std::vector<uint8_t> build(const std::vector<TI>& ts, uint32_t align, uint64_t data_bytes, size_t cut = 0, bool strlen_bad = false) {
  W w;
  w.b.insert(w.b.end(), {'G', 'G', 'U', 'F'});
  w.put<uint32_t>(3); w.put<uint64_t>(ts.size()); w.put<uint64_t>(1);
  if (strlen_bad) w.put<uint64_t>(1ull << 40); else w.str("general.alignment");
  w.put<uint32_t>(4); w.put<uint32_t>(align);
  for (auto& t : ts) {
    w.str(t.name);
    w.put<uint32_t>(t.nd_override ? t.nd_override : (uint32_t)t.ne.size());
    for (auto x : t.ne) w.put<uint64_t>(x);
    w.put<uint32_t>(t.type); w.put<uint64_t>(t.off);
  }
  const uint64_t a = (align >= 1 && align <= 4096 && (align & (align - 1)) == 0) ? align : 32;  // 壊れた値のときは 32 で詰める
  while (w.b.size() % a) w.b.push_back(0);
  w.b.resize(w.b.size() + data_bytes, 0);
  if (cut) w.b.resize(w.b.size() > cut ? w.b.size() - cut : 0);
  return w.b;
}
// 0 = 開けた、1 = exit(1)、それ以外 = シグナルなど（-signal）
static int try_open(const std::vector<uint8_t>& bytes) {
  char path[] = "/tmp/senkou_test_gguf_XXXXXX";
  const int fd = mkstemp(path);
  if (fd < 0) return -100;
  if (write(fd, bytes.data(), bytes.size()) != (ssize_t)bytes.size()) { close(fd); unlink(path); return -101; }
  close(fd);
  fflush(stdout); fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    const int dn = open("/dev/null", O_WRONLY); if (dn >= 0) dup2(dn, 2);
    senkou::gguf::File f; senkou::gguf::open_one(f, path);
    _exit(0);
  }
  int st = 0; waitpid(pid, &st, 0);
  unlink(path);
  return WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
}
}  // namespace m7g
static void test_m7_gguf() {
  using namespace m7g;
  int bad = 0; std::string fails;
  auto expect = [&](const char* nm, const std::vector<uint8_t>& b, int want) {
    const int r = try_open(b);
    if (r != want) { bad++; char x[96]; snprintf(x, sizeof x, " %s(got %d)", nm, r); fails += x; }
  };
  expect("valid", build({{"a", {32, 2}, 0, 0}}, 32, 256), 0);
  expect("valid-q8", build({{"a", {64, 2}, 8, 0}, {"b", {32}, 0, 160}}, 32, 512), 0);
  expect("ndims0", build({{"a", {}, 0, 0}}, 32, 256), 1);
  expect("ndims5", build({{"a", {32, 1, 1, 1, 1}, 0, 0}}, 32, 256), 1);
  { TI t{"a", {32, 2}, 0, 0}; t.nd_override = 0xFFFFFFFFu; expect("ndims-neg", build({t}, 32, 256), 1); }
  expect("ne0", build({{"a", {32, 0}, 0, 0}}, 32, 256), 1);
  expect("truncated-header", build({{"a", {32, 2}, 0, 0}}, 32, 0, 300), 1);
  expect("truncated-data", build({{"a", {32, 2}, 0, 0}}, 32, 100), 1);
  expect("align0", build({{"a", {32, 2}, 0, 0}}, 0, 256), 1);
  expect("align-huge", build({{"a", {32, 2}, 0, 0}}, 0xFFFFFFFFu, 256), 1);
  expect("align3", build({{"a", {32, 2}, 0, 0}}, 3, 256), 1);
  expect("off-past-end", build({{"a", {32, 2}, 0, 1u << 20}}, 32, 256), 1);
  expect("off-misaligned", build({{"a", {32, 2}, 0, 4}}, 32, 512), 1);
  expect("bytes-overflow", build({{"a", {1ull << 62, 16}, 0, 0}}, 32, 256), 1);
  expect("off-overflow", build({{"a", {32, 2}, 0, ~0ull - 16}}, 32, 256), 1);
  expect("block-mismatch", build({{"a", {33, 2}, 8, 0}}, 32, 256), 1);
  expect("strlen", build({{"a", {32, 2}, 0, 0}}, 32, 256, 0, true), 1);
  { auto b = build({{"a", {32, 2}, 0, 0}}, 32, 256); memcpy(b.data() + 8, "\xff\xff\xff\xff\xff\xff\xff\x0f", 8); expect("ntensors", b, 1); }
  report("m7 gguf parser rejects corrupt files", bad == 0, "18 files (2 valid, 16 corrupt): %d unexpected%s", bad, fails.c_str());
}

// 採用の --ban-ngram（M7）: 履歴の打ち切りなし（65 個目より後の禁止も効く）、緩い採用で禁止のドラフトを通さない、候補が全部禁止なら argmax に戻して数える、
// 生成の先頭トークン（k_ban_first）も同じ判定
static void test_m7_accept_ban() {
  const int V = 256, HN = 512;
  int *dtok, *dzi, *dhist, *dmt, *dsel, *dnp, *dcand, *dout; float *dzv, *dlg, *ddl, *dlse; Round* dR; Ctl* dctl; uint8_t* dctrl;
  SENKOU_CK(cudaMalloc(&dtok, TMAX * 4)); SENKOU_CK(cudaMalloc(&dzi, TMAX * 4)); SENKOU_CK(cudaMalloc(&dhist, HN * 4)); SENKOU_CK(cudaMalloc(&dmt, TMAX * 4));
  SENKOU_CK(cudaMalloc(&dsel, 4)); SENKOU_CK(cudaMalloc(&dnp, 4)); SENKOU_CK(cudaMalloc(&dzv, TMAX * 4)); SENKOU_CK(cudaMalloc(&dlg, TMAX * V * 4));
  SENKOU_CK(cudaMalloc(&ddl, TMAX * 4)); SENKOU_CK(cudaMalloc(&dlse, TMAX * 4)); SENKOU_CK(cudaMalloc(&dR, 3 * TMAX * sizeof(Round))); SENKOU_CK(cudaMalloc(&dctl, sizeof(Ctl)));
  SENKOU_CK(cudaMalloc(&dcand, TMAX * NCAND * 4)); SENKOU_CK(cudaMalloc(&dout, 2 * 4)); SENKOU_CK(cudaMalloc(&dctrl, V));
  SENKOU_CK(cudaMemset(dctrl, 0, V));
  // 履歴: (5, 100+k) を 100 組、最後に (5, 7)、今の位置の トークンは 5。ban 2（直前 1 個の文脈）で禁止 = {100..199, 7}（7 は 101 個目）
  std::vector<int> hist;
  for (int k = 0; k < 100; k++) { hist.push_back(5); hist.push_back(100 + k); }
  hist.push_back(5); hist.push_back(7); hist.push_back(5);
  const int n = (int)hist.size() - 1, np = 4;
  SENKOU_CK(cudaMemcpy(dnp, &np, 4, cudaMemcpyHostToDevice));
  struct R { Ctl c; std::vector<int> h; };
  auto run = [&](std::vector<int> cand, int d1, float dlog1, float eps) {
    Round Rr[3] = {}; Rr[0].p0 = n;
    SENKOU_CK(cudaMemcpy(dR, Rr, sizeof Rr, cudaMemcpyHostToDevice));
    std::vector<int> h(HN, 0); std::copy(hist.begin(), hist.end(), h.begin());
    SENKOU_CK(cudaMemcpy(dhist, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    cand.resize((size_t)2 * NCAND, 50);
    SENKOU_CK(cudaMemcpy(dcand, cand.data(), cand.size() * 4, cudaMemcpyHostToDevice));
    const int tok[2] = {5, d1}, zi[2] = {cand[0], cand[NCAND]}; const float zv[2] = {10, 10}, dl[2] = {dlog1, 0}, ls[2] = {11, 11};
    SENKOU_CK(cudaMemcpy(dtok, tok, 8, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dzi, zi, 8, cudaMemcpyHostToDevice));
    SENKOU_CK(cudaMemcpy(dzv, zv, 8, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(ddl, dl, 8, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dlse, ls, 8, cudaMemcpyHostToDevice));
    AcceptArgs A{};
    A.T = 2; A.Kd = 1; A.Rm = dR; A.Ru = dR + 1; A.Rc = dR + 2; A.tok = dtok; A.zi = dzi; A.zv = dzv; A.cand = dcand; A.logits = dlg; A.V = V; A.dlog = ddl;
    for (int i = 0; i < TMAX; i++) A.epsd[i] = eps;
    A.np = dnp; A.ban_n = 2; A.hist = dhist; A.ctrl = dctrl; A.mtp_tok = dmt; A.sel_row = dsel; A.ctl = dctl; A.lse = nullptr; A.pmin_log = -INFINITY;
    k_accept<<<1, 256>>>(A);
    SENKOU_CK(cudaDeviceSynchronize());
    R r; SENKOU_CK(cudaMemcpy(&r.c, dctl, sizeof r.c, cudaMemcpyDeviceToHost)); r.h = host_copy(dhist, HN);
    return r;
  };
  int bad = 0; std::string why;
  auto chk = [&](bool ok, const char* w) { if (!ok) { bad++; why += " "; why += w; } };
  // 1) 7 は 101 個目の禁止。厳密（eps 0）でドラフト 9 → 行 0 は 8 を選ぶ（a = 0）
  { R r = run({7, 8, 9}, 9, 0.f, 0.f); chk(r.c.a == 0 && r.c.out[0] == 8 && r.h[n + 1] == 8 && r.c.ban_fb == 0, "full-history"); }
  // 2) 緩い採用: ドラフト 7（禁止、logit の差 0）は eps 2 でも通さない → 8
  { R r = run({7, 8, 9}, 7, 10.f, 2.f); chk(r.c.a == 0 && r.c.out[0] == 8, "eps-banned-draft"); }
  // 3) 緩い採用: 禁止でないドラフト 9（差 1）は通す（a = 1）
  { R r = run({7, 8, 9}, 9, 9.f, 2.f); chk(r.c.a == 1 && r.c.out[0] == 9, "eps-allowed-draft"); }
  // 4) 候補 8 個がすべて禁止 → 先頭（argmax）に戻し、回数を数える
  { R r = run({100, 101, 102, 103, 104, 105, 106, 7}, 9, 0.f, 0.f); chk(r.c.a == 0 && r.c.out[0] == 100 && r.c.ban_fb == 1, "all-banned-fallback"); }
  // 5) 制御トークンは置き換えに選ばない（候補 2 番目が制御 → 3 番目）
  { const uint8_t one = 1; SENKOU_CK(cudaMemcpy(dctrl + 8, &one, 1, cudaMemcpyHostToDevice));
    R r = run({7, 8, 9}, 9, 0.f, 0.f); chk(r.c.out[0] == 9, "ctrl-skip");
    SENKOU_CK(cudaMemset(dctrl, 0, V)); }
  // 6) k_ban_first: 同じ履歴・位置で先頭トークンを選ぶ
  {
    std::vector<int> h(HN, 0); std::copy(hist.begin(), hist.end(), h.begin());
    SENKOU_CK(cudaMemcpy(dhist, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int> c = {7, 8, 9, 10, 11, 12, 13, 14};
    SENKOU_CK(cudaMemcpy(dcand, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemset(dout, 0, 8));
    k_ban_first<<<1, 256>>>(dhist, n, 2, dcand, dctrl, dout, dout + 1);
    std::vector<int> o = host_copy(dout, 2); chk(o[0] == 8 && o[1] == 0, "first-token");
    c = {100, 101, 102, 103, 104, 105, 106, 107};
    SENKOU_CK(cudaMemcpy(dcand, c.data(), c.size() * 4, cudaMemcpyHostToDevice));
    k_ban_first<<<1, 256>>>(dhist, n, 2, dcand, dctrl, dout, dout + 1);
    o = host_copy(dout, 2); chk(o[0] == 100 && o[1] == 1, "first-token-fallback");
  }
  report("m7 accept --ban-ngram (full history, eps, first)", bad == 0, "%d mismatches%s", bad, why.c_str());
  cudaFree(dtok); cudaFree(dzi); cudaFree(dhist); cudaFree(dmt); cudaFree(dsel); cudaFree(dnp); cudaFree(dzv); cudaFree(dlg); cudaFree(ddl); cudaFree(dlse);
  cudaFree(dR); cudaFree(dctl); cudaFree(dcand); cudaFree(dout); cudaFree(dctrl);
}

// k_cand_finish の logsumexp（--eps-pmin の分母）: ドラフトの欄（候補の外）を含め、上位 ktop に同じ番号があれば数えない
static void test_m7_cand_lse() {
  const int ktop = 4, nc = 5;
  float *dv, *dlse, *dval, *ddl; int *dc, *didx;
  SENKOU_CK(cudaMalloc(&dv, nc * 4)); SENKOU_CK(cudaMalloc(&dc, nc * 4)); SENKOU_CK(cudaMalloc(&dlse, 4)); SENKOU_CK(cudaMalloc(&dval, 4)); SENKOU_CK(cudaMalloc(&ddl, 4)); SENKOU_CK(cudaMalloc(&didx, 4));
  auto run = [&](std::vector<int> c, std::vector<float> v) {
    SENKOU_CK(cudaMemcpy(dv, v.data(), nc * 4, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dc, c.data(), nc * 4, cudaMemcpyHostToDevice));
    k_cand_finish<<<1, 32>>>(dv, dc, ktop, nc, didx, dval, dlse, ddl, nullptr);
    float l; SENKOU_CK(cudaMemcpy(&l, dlse, 4, cudaMemcpyDeviceToHost)); return l;
  };
  auto lse = [](std::vector<float> v) { double m = -1e30; for (float x : v) m = std::max(m, (double)x); double s = 0; for (float x : v) s += exp(x - m); return m + log(s); };
  const float a = run({1, 2, 3, 4, 9}, {1.f, 2.f, 3.f, 4.f, 2.5f});        // 候補の外のドラフト: 5 個とも
  const float b = run({1, 2, 3, 4, 2}, {1.f, 2.f, 3.f, 4.f, 2.f});         // 重複: 4 個だけ
  const float c = run({1, 2, 3, 4, 9}, {1.f, 2.f, 3.f, 4.f, 6.f});         // ドラフトが最大
  const bool ok = fabs(a - lse({1, 2, 3, 4, 2.5f})) < 1e-5 && fabs(b - lse({1, 2, 3, 4})) < 1e-5 && fabs(c - lse({1, 2, 3, 4, 6})) < 1e-5;
  report("m7 cand lse includes the extra draft", ok, "outside %.6f, duplicate %.6f, draft max %.6f", a, b, c);
  cudaFree(dv); cudaFree(dc); cudaFree(dlse); cudaFree(dval); cudaFree(ddl); cudaFree(didx);
}

// --moe-tail-topp だけ（tau = 1）、T = 1 でも末尾の行に tau_last が効く（CPU の参照と同じ選択）。tau = tau_last = 1 は既定とビット単位で同じ
static void test_m7_tail_topp() {
  Rng rng(71);
  float* dlog; MoeSched* dS; SENKOU_CK(cudaMalloc(&dlog, TMAX * NEXP * 4)); SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
  int bad = 0, ncase = 0, pruned = 0;
  for (int rep = 0; rep < 10; rep++)
    for (int T : {1, 2, 4, 8}) {
      std::vector<float> lg((size_t)T * NEXP);
      for (auto& v : lg) v = rng.gauss() * 2.f;
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
      MoeSched A, B;
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T); SENKOU_CK(cudaMemcpy(&A, dS, sizeof A, cudaMemcpyDeviceToHost));
      const float tl = 0.5f + 0.05f * (rep % 4); const int mk = 2 + rep % 3;
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T, MoeTopP{1.f, tl, mk}); SENKOU_CK(cudaMemcpy(&B, dS, sizeof B, cudaMemcpyDeviceToHost));
      std::vector<int> mask(NEXP, 0);
      for (int t = 0; t < T; t++) {
        float c = 0.f;
        for (int k = 0; k < TOPK; k++) { const int e = A.ue[A.sel_u[t * TOPK + k]]; mask[e] |= 1 << t; c += A.sel_w[t * TOPK + k]; if (k + 1 >= mk && c >= (t == T - 1 ? tl : 1.f)) break; }
      }
      for (int i = 0; i < T * TOPK; i++) { const int e = A.ue[A.sel_u[i]]; if (mask[e]) mask[e] |= 1 << (i / TOPK); }
      int nd = 0;
      for (int t = 0; t < T; t++)
        for (int k = 0; k < TOPK; k++) {
          const int i = t * TOPK + k, e = A.ue[A.sel_u[i]];
          const bool keep = (mask[e] >> t) & 1;
          if (keep) bad += B.sel_u[i] < 0 || B.ue[B.sel_u[i]] != e; else { bad += B.sel_u[i] != -1; nd++; }
        }
      pruned += nd > 0; ncase++;
    }
  report("m7 moe tail-only top-p (tau=1, T=1)", bad == 0 && pruned == ncase, "%d cases: %d mismatches, last row pruned in %d", ncase, bad, pruned);
  cudaFree(dlog); cudaFree(dS);
}

// 共有メモリの opt-in の判定（静的 + 動的、デバイスの上限）と、hc_fused の協調起動が CUDA Graph の取り込みの中でも 2 回の起動とビット単位で同じか
static void test_m7_smem_coop() {
  const int lim = smem_optin_max(), st = smem_static((const void*)k_idx_select);
  const bool a = smem_try_prepare((const void*)k_idx_select, (8192 / IDX_CR + 1) * 4);
  const bool b = !smem_try_prepare((const void*)k_idx_select, lim - st + 4);
  const bool c = smem_try_prepare((const void*)k_idx_select, lim - st);
  report("m7 smem opt-in incl. static, rejects over limit", a && b && c, "limit %d B, k_idx_select static %d B: ctx 8192 %d, limit+4 rejected %d, exactly limit %d", lim, st, a, b, c);
  // hc_fused（協調起動）をグラフに取り込む
  hc_q4_flag() = 0;
  Rng rng(72);
  std::vector<void*> keep;
  auto gauss_vec = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = rng.gauss() * sc; return v; };
  std::vector<float> Wd = gauss_vec((size_t)LR * HCD, 0.02f), Wu = gauss_vec((size_t)HCD * LR, 0.05f), Wi = gauss_vec((size_t)HC * HCD, 0.01f), wn(HCD);
  for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
  QW qd = upload(quantize_q4f(Wd.data(), LR, HCD), keep), qu = upload(quantize_q4f(Wu.data(), HCD, LR), keep);
  std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
  QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
  float* dwn = dev_copy(wn); keep.push_back(dwn);
  float *dres, *drs, *dlo, *dinj, *dmix, *dpart;
  SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
  SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)HC * TMAX * HC_PART_LD * 4));
  cudaStream_t s; SENKOU_CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  int diff = 0, fb = 0;
  for (int T = 1; T <= 4; T++) {
    std::vector<float> res = gauss_vec((size_t)T * HCD, 3.f);
    SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
    s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
    SegList pre = make_seglist({s0, s1}); keep.push_back(pre.d);
    launch_hc_pre(T, pre, dres, dwn, drs, dpart, s);
    launch_hc_mix(T, qu, pre, dpart, dlo, dinj, dres, drs, dwn, dmix, s);
    SENKOU_CK(cudaStreamSynchronize(s));
    const std::vector<float> ref = host_copy(dmix, (size_t)T * E), rlo = host_copy(dlo, (size_t)T * LR);
    SENKOU_CK(cudaMemset(dmix, 0, (size_t)TMAX * E * 4)); SENKOU_CK(cudaMemset(dlo, 0, TMAX * LR * 4));
    cudaGraph_t g; cudaGraphExec_t ge;
    SENKOU_CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    const bool ok = launch_hc_fused(T, pre, dres, dwn, drs, dpart, qu, dlo, dinj, dmix, HcBar{}, s);
    SENKOU_CK(cudaStreamEndCapture(s, &g));
    if (!ok) { fb++; SENKOU_CK(cudaGraphDestroy(g)); continue; }
    SENKOU_CK(cudaGraphInstantiate(&ge, g, 0));
    for (int it = 0; it < 50; it++) SENKOU_CK(cudaGraphLaunch(ge, s));
    SENKOU_CK(cudaStreamSynchronize(s));
    const std::vector<float> got = host_copy(dmix, (size_t)T * E), glo = host_copy(dlo, (size_t)T * LR);
    for (size_t i = 0; i < got.size(); i++) diff += memcmp(&got[i], &ref[i], 4) != 0;
    for (size_t i = 0; i < glo.size(); i++) diff += memcmp(&glo[i], &rlo[i], 4) != 0;
    SENKOU_CK(cudaGraphExecDestroy(ge)); SENKOU_CK(cudaGraphDestroy(g));
  }
  report("m7 hc fused cooperative in CUDA Graph", diff == 0 && fb == 0, "T=1..4 x 50 graph launches: %d diffs, %d fallbacks", diff, fb);
  SENKOU_CK(cudaStreamDestroy(s));
  cudaFree(dres); cudaFree(drs); cudaFree(dlo); cudaFree(dinj); cudaFree(dmix); cudaFree(dpart);
  for (void* p : keep) cudaFree(p);
  hc_q4_flag() = getenv("SENKOU_HC_OLD") ? 0 : 1;
}

// 変換（--dense-q4 など）を行の塊ごとにしても、行列全体を一度に詰めたときとビット単位で同じ。行数 = 1 bit 表の行数の近似（K = min(approx, rows)）の選択

// ---------------------------------------------------------------- M8B: まとめた prefill の部品 vs decode の経路（T = 1 を 1 トークンずつ）
static double m8_rel(const std::vector<float>& a, const std::vector<float>& b) {  // max |a − b| / max |b|
  double m = 0, mx = 0;
  for (size_t i = 0; i < a.size(); i++) { m = std::max(m, (double)fabsf(a[i] - b[i])); mx = std::max(mx, (double)fabsf(b[i])); }
  return m / (mx + 1e-30);
}
static int m8_ndiff(const std::vector<float>& a, const std::vector<float>& b) { int n = 0; for (size_t i = 0; i < a.size(); i++) n += memcmp(&a[i], &b[i], 4) != 0; return n; }
// dense: PfGemm（fp32 SGEMM / fp16 GemmEx、行のタイルに分けて展開）vs launch_gemv(T = 1)
static void test_m8b_dense() {
  Rng rng(81);
  for (int n : {37, 512}) {  // 512: split-K（タイルが 48 未満で K を分ける）を通る形
  const int K = 2560, rows = 640;
  std::vector<float> X((size_t)n * K);
  for (auto& v : X) v = rng.gauss();
  float* dX = dev_copy(X);
  float *dy, *dref; SENKOU_CK(cudaMalloc(&dy, (size_t)n * rows * 4)); SENKOU_CK(cudaMalloc(&dref, (size_t)n * rows * 4));
  PfGemm g32, g16; g32.fp16 = false; g16.fp16 = true;
  g32.init(0); g32.alloc((size_t)1 << 20, (size_t)n * K);  // 1M 要素: 640 × 2560 を 2 つのタイルに
  g16.h = g32.h; g16.alloc((size_t)1 << 20, (size_t)n * K);
  for (uint32_t gt : std::vector<uint32_t>{(uint32_t)GT_Q6_K, (uint32_t)GT_Q8_0, (uint32_t)GT_BF16, (uint32_t)GT_F32, 0xFFFFFFFFu}) {
    std::vector<void*> keep;
    QW w;
    if (gt != 0xFFFFFFFFu) w = upload(repack(gt, rand_blocks(gt, rows, K, rng, 0.05f).data(), rows, K), keep);
    else { std::vector<float> src((size_t)rows * K); for (auto& v : src) v = rng.gauss() * 0.02f; w = upload(quantize_q4f(src.data(), rows, K), keep); }
    for (int t = 0; t < n; t++) {
      Seg s{}; s.w = w; s.y = dref + (size_t)t * rows; s.ldy = rows; s.op = OP_STORE;
      SegList L = make_seglist({s}); keep.push_back(L.d);
      launch_gemv(1, L, dX + (size_t)t * K, K, K, nullptr, 0);
    }
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> ref = host_copy(dref, (size_t)n * rows);
    g32.run({{&w, dy, rows}}, dX, K, K, n, 0); SENKOU_CK(cudaDeviceSynchronize());
    const double e32 = m8_rel(host_copy(dy, (size_t)n * rows), ref);
    g16.run({{&w, dy, rows}}, dX, K, K, n, 0); SENKOU_CK(cudaDeviceSynchronize());
    const double e16 = m8_rel(host_copy(dy, (size_t)n * rows), ref);
    char nm[64]; snprintf(nm, sizeof nm, "m8b dense gemm %s", gt == 0xFFFFFFFFu ? "Q4F" : fmt_name(w.fmt));
    report(nm, e32 < 2e-6 && e16 < 1e-2, "n=%d K=%d rows=%d (2 tiles, fp16 split-K %d): fp32 SGEMM rel %.2e, fp16 GemmEx rel %.2e vs gemv T=1", n, K, rows,
           g16.splits(409, n, K), e32, e16);
    for (void* p : keep) cudaFree(p);
    // 0065: wcached の鍵は重みのポインタ。放した重みのアドレスが次の形式で再び使われると、前の形式の fp16 を返していた（Q8_0 が Q6_K の値で FAIL）
    for (auto& kv : g16.wc) cudaFree(kv.second);
    g16.wc.clear();
  }
  g16.h = nullptr; g32.release(); g16.release();
  cudaFree(dX); cudaFree(dy); cudaFree(dref);
  }
}
// 0065: 行モードの Q8_0 直読み GEMM（k_q8g、PfGemm::q8hook）vs 同じ PfGemm の fp16 cuBLAS（wcached）と gemv T = 1。
// 出力 3 つ（行 640 / 33 / 1、y は別々）と Q8_0 でない出力（BF16、cuBLAS に残る）を 1 回の run16 で。K 4096 は split-K
static void test_q8g() {
  Rng rng(650);
  double worst16 = 0, worstg = 0; int nsplit = 0, ncase = 0;
  for (int K : {2048, 4096}) {
    std::vector<void*> keep;
    const int rows[4] = {640, 33, 1, 96};
    const uint32_t gts[4] = {GT_Q8_0, GT_Q8_0, GT_Q8_0, GT_BF16};
    QW w[4];
    for (int i = 0; i < 4; i++) w[i] = upload(repack(gts[i], rand_blocks(gts[i], rows[i], K, rng, 0.05f).data(), rows[i], K), keep);
    for (int n : {1, 5, 16, 37, 48, 64}) {
      std::vector<float> X((size_t)n * K);
      for (auto& v : X) v = rng.gauss();
      std::vector<__half> Xh(X.size());
      for (size_t i = 0; i < X.size(); i++) { Xh[i] = __float2half_rn(X[i]); X[i] = __half2float(Xh[i]); }
      float* dX = dev_copy(X);
      __half* dXh; SENKOU_CK(cudaMalloc(&dXh, Xh.size() * 2)); SENKOU_CK(cudaMemcpy(dXh, Xh.data(), Xh.size() * 2, cudaMemcpyHostToDevice));
      float *y[4], *yr[4], *yg[4];
      for (int i = 0; i < 4; i++) {
        const size_t sz = (size_t)n * rows[i] * 4;
        SENKOU_CK(cudaMalloc(&y[i], sz)); SENKOU_CK(cudaMalloc(&yr[i], sz)); SENKOU_CK(cudaMalloc(&yg[i], sz));
        for (int t = 0; t < n; t++) {
          Seg s{}; s.w = w[i]; s.y = yg[i] + (size_t)t * rows[i]; s.ldy = rows[i]; s.op = OP_STORE;
          SegList L = make_seglist({s}); keep.push_back(L.d);
          launch_gemv(1, L, dX + (size_t)t * K, K, K, nullptr, 0);
        }
      }
      PfGemm g; g.fp16 = true; g.init(0); g.alloc((size_t)1 << 20, (size_t)n * K);
      g.run16({{&w[0], yr[0], rows[0]}, {&w[1], yr[1], rows[1]}, {&w[3], yr[3], rows[3]}, {&w[2], yr[2], rows[2]}}, dXh, K, n, 0);
      g.q8hook = q8g_run;
      g.run16({{&w[0], y[0], rows[0]}, {&w[1], y[1], rows[1]}, {&w[3], y[3], rows[3]}, {&w[2], y[2], rows[2]}}, dXh, K, n, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      for (int i = 0; i < 4; i++) {
        const auto a = host_copy(y[i], (size_t)n * rows[i]), r = host_copy(yr[i], (size_t)n * rows[i]), gg = host_copy(yg[i], (size_t)n * rows[i]);
        const double e16 = m8_rel(a, r), eg = m8_rel(a, gg);
        if (e16 > 1e-4 || eg > 1e-2) printf("  q8g K %d n %d out %d: rel %.2e vs cuBLAS fp16, %.2e vs gemv\n", K, n, i, e16, eg);
        worst16 = std::max(worst16, e16); worstg = std::max(worstg, eg);
      }
      ncase++;
      int nb = 0; for (int i = 0; i < 3; i++) nb += (rows[i] + 127) / 128;
      nsplit += K == 4096;  // 7 ブロック: SM 2 周に満たないので K を分ける
      g.destroy();
      for (int i = 0; i < 4; i++) { cudaFree(y[i]); cudaFree(yr[i]); cudaFree(yg[i]); }
      cudaFree(dX); cudaFree(dXh);
    }
    for (void* p : keep) cudaFree(p);
  }
  report("q8g Q8_0 small-n gemm", worst16 < 1e-4 && worstg < 1e-2, "%d cases (K 2048/4096, n 1..64, 3 Q8_0 outs + 1 BF16 out): max rel %.2e vs cuBLAS fp16 (wcached), %.2e vs gemv T=1",
         ncase, worst16, worstg);
}
// split-K の形（実際の呼び出しの R / K / ldy）を、分けない cublasSgemm と比べる
static void test_m8b_splitk() {
  Rng rng(90);
  struct Sh { int R, K, ldy; } shs[] = {{1, 2560, 1}, {4, 10240, 324}, {48, 2560, 96}, {320, 10240, 324}, {512, 2560, 512}, {640, 2560, 640}};
  double worst = 0; int nsplit = 0;
  for (int n : {256, 512, 1023, 1024}) {
    for (auto& sh : shs) {
      std::vector<float> A((size_t)sh.R * sh.K), X((size_t)n * sh.K);
      for (auto& v : A) v = rng.gauss(); for (auto& v : X) v = rng.gauss();
      float *dA = dev_copy(A), *dX = dev_copy(X), *y1, *y2;
      SENKOU_CK(cudaMalloc(&y1, (size_t)n * sh.ldy * 4)); SENKOU_CK(cudaMalloc(&y2, (size_t)n * sh.ldy * 4));
      SENKOU_CK(cudaMemset(y1, 0, (size_t)n * sh.ldy * 4)); SENKOU_CK(cudaMemset(y2, 0, (size_t)n * sh.ldy * 4));
      PfGemm g; g.split_fp32 = true; g.init(0); g.alloc((size_t)1 << 20, 0);
      SENKOU_CB(cublasSetMathMode(g.h, CUBLAS_PEDANTIC_MATH));
      const int S = g.splits(sh.R, n, sh.K); nsplit += S > 1;
      g.gemm(dA, sh.R, sh.K, dX, sh.K, n, y1, sh.ldy, 0);
      const float one = 1.f, zero = 0.f;
      SENKOU_CB(cublasSgemm(g.h, CUBLAS_OP_T, CUBLAS_OP_N, sh.R, n, sh.K, &one, dA, sh.K, dX, sh.K, &zero, y2, sh.ldy));
      SENKOU_CK(cudaDeviceSynchronize());
      const double e = m8_rel(host_copy(y1, (size_t)n * sh.ldy), host_copy(y2, (size_t)n * sh.ldy));
      if (e > 1e-5) printf("  splitk R %d K %d ldy %d n %d S %d: rel %.2e\n", sh.R, sh.K, sh.ldy, n, S, e);
      worst = std::max(worst, e);
      g.destroy();
      for (void* p : {(void*)dA, (void*)dX, (void*)y1, (void*)y2}) cudaFree(p);
    }
  }
  report("m8b dense split-K", worst < 1e-5 && nsplit > 0, "6 shapes x n 256/512/1023/1024 (%d split): max rel %.2e vs one cublasSgemm", nsplit, worst);
}
// HC: k_pf_hc_norm + GEMM(down | inject) + k_pf_hc_act + GEMM(up) + k_pf_hc_mix vs hc_pre + hc_mix（T = 1）
static void test_m8b_hc() {
  Rng rng(82);
  std::vector<void*> keep;
  const int n = 23;
  auto bd = rand_blocks(GT_Q8_0, LR, HCD, rng, 0.02f), bu = rand_blocks(GT_Q8_0, HCD, LR, rng, 0.05f);
  QW qd = upload(repack(GT_Q8_0, bd.data(), LR, HCD), keep), qu = upload(repack(GT_Q8_0, bu.data(), HCD, LR), keep);
  std::vector<float> Wi((size_t)HC * HCD), wn(HCD), res((size_t)n * HCD);
  for (auto& v : Wi) v = rng.gauss() * 0.01f;
  for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
  for (auto& v : res) v = rng.gauss() * 3.f;
  std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
  QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
  float *dwn = dev_copy(wn), *dres = dev_copy(res), *drs, *dlo, *dinj, *dmix;
  SENKOU_CK(cudaMalloc(&drs, HC * 4)); SENKOU_CK(cudaMalloc(&dlo, LR * 4)); SENKOU_CK(cudaMalloc(&dinj, n * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)n * E * 4));
  for (int t = 0; t < n; t++) {
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
    s1.w = qi; s1.y = dinj + t * HC; s1.ldy = HC; s1.op = OP_STORE;
    SegList pre = make_seglist({s0, s1}); keep.push_back(pre.d);
    hc_run(1, pre, dres + (size_t)t * HCD, dwn, drs, qu, dlo, dinj + t * HC, dmix + (size_t)t * E);
  }
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> rmix = host_copy(dmix, (size_t)n * E), rinj = host_copy(dinj, (size_t)n * HC);
  PfGemm g; g.init(0); g.alloc((size_t)8 << 20, (size_t)n * HCD);
  float *xn, *gate, *hcp, *lo2, *inj2, *mix2;
  SENKOU_CK(cudaMalloc(&xn, (size_t)n * HCD * 4)); SENKOU_CK(cudaMalloc(&gate, (size_t)n * HCD * 4)); SENKOU_CK(cudaMalloc(&hcp, (size_t)n * (LR + HC) * 4));
  SENKOU_CK(cudaMalloc(&lo2, (size_t)n * LR * 4)); SENKOU_CK(cudaMalloc(&inj2, n * HC * 4)); SENKOU_CK(cudaMalloc(&mix2, (size_t)n * E * 4));
  k_pf_hc_norm<<<dim3(HC, n), 256>>>(dres, dwn, xn);
  g.run({{&qd, hcp, LR + HC}, {&qi, hcp + LR, LR + HC}}, xn, HCD, HCD, n, 0);
  k_pf_hc_act<<<64, 256>>>(hcp, n, lo2, inj2);
  g.run({{&qu, gate, HCD}}, lo2, LR, LR, n, 0);
  k_pf_hc_mix<<<256, 256>>>(xn, gate, n, mix2);
  SENKOU_CK(cudaDeviceSynchronize());
  const double em = m8_rel(host_copy(mix2, (size_t)n * E), rmix), ei = m8_rel(host_copy(inj2, (size_t)n * HC), rinj);
  report("m8b hc batch", em < 1e-5 && ei < 1e-5, "n=%d: mixed rel %.2e, inject rel %.2e vs hc_pre + hc_mix T=1", n, em, ei);
  g.release();
  for (void* p : keep) cudaFree(p);
  cudaFree(xn); cudaFree(gate); cudaFree(hcp); cudaFree(lo2); cudaFree(inj2); cudaFree(mix2); cudaFree(dwn); cudaFree(dres); cudaFree(drs); cudaFree(dlo); cudaFree(dinj); cudaFree(dmix);
}
// GDN: まとめた prep + rec（塊 1 つ / 2 つ）→ 続きを k_gdn<1> vs 全部 k_gdn<1>（1 トークンずつ、毎回 1 件を確定）。出力と最後の S
static void test_m8b_gdn() {
  Rng rng(83);
  const int N = 45, NB = 37;
  std::vector<float> cw((size_t)QKV * 4), dt(NVH), sa(NVH), nw(DS);
  for (auto& v : cw) v = rng.sym() * 0.5f;
  for (auto& v : dt) v = rng.sym();
  for (auto& v : sa) v = -expf(rng.sym());
  for (auto& v : nw) v = 1.f + 0.1f * rng.sym();
  std::vector<float> qkv((size_t)N * QKV), z((size_t)N * VD), ab((size_t)N * 2 * NVH);
  for (auto& v : qkv) v = rng.gauss();
  for (auto& v : z) v = rng.gauss();
  for (auto& v : ab) v = rng.gauss();
  float *dcw = dev_copy(cw), *ddt = dev_copy(dt), *dsa = dev_copy(sa), *dnw = dev_copy(nw), *dqkv = dev_copy(qkv), *dz = dev_copy(z), *dab = dev_copy(ab);
  float *S, *ring, *log, *out, *cb, *gb; Round* dR;
  SENKOU_CK(cudaMalloc(&S, (size_t)NVH * DS * DS * 4)); SENKOU_CK(cudaMalloc(&ring, (size_t)GDN_RING * QKV * 4));
  SENKOU_CK(cudaMalloc(&log, (size_t)TMAX * NVH * LOGW * 4)); SENKOU_CK(cudaMalloc(&out, (size_t)N * VD * 4));
  SENKOU_CK(cudaMalloc(&cb, (size_t)N * QKV * 4)); SENKOU_CK(cudaMalloc(&gb, (size_t)N * NVH * 2 * 4)); SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  // nb 個をまとめて（chunks の長さで分けて）から、残りを 1 トークンずつ
  auto run = [&](std::vector<int> chunks) {
    SENKOU_CK(cudaMemset(S, 0, (size_t)NVH * DS * DS * 4)); SENKOU_CK(cudaMemset(ring, 0, (size_t)GDN_RING * QKV * 4));
    int p = 0;
    for (int c : chunks) {
      k_pf_gdn_prep<<<c, 512>>>(dqkv + (size_t)p * QKV, ring, dcw, dab + (size_t)p * 2 * NVH, ddt, dsa, p, cb, gb);
      k_pf_gdn_rec<<<NVH, 512>>>(S, cb, gb, dz + (size_t)p * VD, dnw, c, out + (size_t)p * VD);
      k_pf_gdn_ring<<<64, 256>>>(dqkv + (size_t)p * QKV, p, c, ring);
      p += c;
    }
    const int pb = p;
    for (; p <= N; p++) {  // p == N は最後の確定だけ（入力は 0）
      GdnArgs a{};
      a.S = S; a.ring = ring; a.z = dz + (size_t)std::min(p, N - 1) * VD; a.ab = dab + (size_t)std::min(p, N - 1) * 2 * NVH; a.conv_w = dcw; a.dt = ddt; a.ssm_a = dsa;
      a.norm_w = dnw; a.log = log; a.out = p < N ? out + (size_t)p * VD : cb;
      if (p < N) SENKOU_CK(cudaMemcpy(ring + (size_t)(p & 15) * QKV, dqkv + (size_t)p * QKV, QKV * 4, cudaMemcpyDeviceToDevice));
      Round R{p, p > pb ? 1 : 0, {0, 0}};
      SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
      k_gdn<1><<<NVH, 512>>>(a, dR);
    }
    SENKOU_CK(cudaDeviceSynchronize());
    return std::make_pair(host_copy(out, (size_t)N * VD), host_copy(S, (size_t)NVH * DS * DS));
  };
  auto ref = run({});
  auto b1 = run({NB});
  auto b2 = run({20, NB - 20});
  const int d1 = m8_ndiff(b1.first, ref.first) + m8_ndiff(b1.second, ref.second), d2 = m8_ndiff(b2.first, ref.first) + m8_ndiff(b2.second, ref.second);
  const double e = std::max({m8_rel(b1.first, ref.first), m8_rel(b2.first, ref.first), m8_rel(b1.second, ref.second), m8_rel(b2.second, ref.second)});
  report("m8b gdn batch", d1 == 0 && d2 == 0, "%d tokens (batch %d in 1 / 2 chunks, then k_gdn T=1): %d / %d values differ bitwise (max rel %.2e) in outputs + committed S",
         N, NB, d1, d2, e);
  for (float* p : {dcw, ddt, dsa, dnw, dqkv, dz, dab, S, ring, log, out, cb, gb}) cudaFree(p);
  cudaFree(dR);
}
// FA: k_pf_attn（因果 + QSA のビット）vs k_attn（decode、同じ qbuf / 一覧）
static void test_m8b_attn() {
  Rng rng(84);
  const int ctx = 33600;  // 33000 位置を超える場合: タイルのビット表が 32 語を超え、一覧を 2 回に分けて作る
  AttnCache C{};
  std::vector<float> Kc((size_t)ctx * NKV * HD), Vc((size_t)ctx * NKV * HD), IP((size_t)(ctx / IDX_CR + 1) * IDX_D);
  for (auto& v : Kc) v = rng.gauss();
  for (auto& v : Vc) v = rng.gauss();
  for (auto& v : IP) v = rng.gauss();
  C.K = dev_copy(Kc); C.V = dev_copy(Vc); C.IP = dev_copy(IP); C.IK = nullptr; C.ctx = ctx;
  smem_prepare((const void*)k_idx_select, (ctx / IDX_CR + 1) * 4, "k_idx_select");
  smem_prepare((const void*)k_pf_attn, FA_SMEM, "k_pf_attn");
  const int mw = (ctx / IDX_CR) / 32 + 2;
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  double worst = 0; int nqsa = 0;
  const int cases[][2] = {{0, 100}, {1990, 130}, {2900, 70}, {37, 5}, {2048, 552}, {1500, 1100}};
  for (auto& cs : cases) {
    const int p0 = cs[0], n = cs[1];
    std::vector<float> q((size_t)n * NH * HD), qf((size_t)n * NH * 2 * HD), iq((size_t)n * IDX_H * IDX_D);
    for (auto& v : q) v = rng.gauss();
    for (auto& v : qf) v = rng.gauss();
    for (auto& v : iq) v = rng.gauss();
    float *dq = dev_copy(q), *dqf = dev_copy(qf), *diq = dev_copy(iq), *o1, *o2;
    int *lst, *cnt; uint32_t* selm;
    SENKOU_CK(cudaMalloc(&o1, (size_t)n * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)n * NH * HD * 4));
    SENKOU_CK(cudaMalloc(&lst, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&cnt, n * 4)); SENKOU_CK(cudaMalloc(&selm, (size_t)n * mw * 4));
    Round R{p0, 0, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
    k_idx_select<<<n, 1024, (ctx / IDX_CR + 1) * 4>>>(diq, C.IP, lst, cnt, dR);
    k_attn_t<false><<<dim3(NH, n), 256>>>(dq, dqf, C, lst, cnt, o1, dR, n);
    k_pf_qsa_mask<<<n, 256>>>(lst, cnt, mw, selm);
    k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM>>>(dq, dqf, C, cnt, selm, mw, o2, dR, n);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<int> ch = host_copy(cnt, n);
    for (int v : ch) nqsa += v >= 0;
    worst = std::max(worst, m8_rel(host_copy(o2, (size_t)n * NH * HD), host_copy(o1, (size_t)n * NH * HD)));
    for (void* p : {(void*)dq, (void*)dqf, (void*)diq, (void*)o1, (void*)o2, (void*)lst, (void*)cnt, (void*)selm}) cudaFree(p);
  }
  // MTP の層（indexer なし = cnt null）
  {
    const int p0 = 500, n = 45;
    std::vector<float> q((size_t)n * NH * HD), qf((size_t)n * NH * 2 * HD);
    for (auto& v : q) v = rng.gauss();
    for (auto& v : qf) v = rng.gauss();
    float *dq = dev_copy(q), *dqf = dev_copy(qf), *o1, *o2;
    SENKOU_CK(cudaMalloc(&o1, (size_t)n * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)n * NH * HD * 4));
    Round R{p0, 0, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
    k_attn_t<false><<<dim3(NH, n), 256>>>(dq, dqf, C, nullptr, nullptr, o1, dR, n);
    k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM>>>(dq, dqf, C, nullptr, nullptr, mw, o2, dR, n);
    SENKOU_CK(cudaDeviceSynchronize());
    worst = std::max(worst, m8_rel(host_copy(o2, (size_t)n * NH * HD), host_copy(o1, (size_t)n * NH * HD)));
    cudaFree(dq); cudaFree(dqf); cudaFree(o1); cudaFree(o2);
  }
  report("m8b attn batch (causal + QSA)", worst < 1e-5 && nqsa > 0, "7 cases (p0 0 / 1990 / 2900 / 37 / 2048 n 552 / 1500 n 1100 / mtp 500), %d query rows use QSA: max rel %.2e vs k_attn", nqsa, worst);
  cudaFree((void*)C.K); cudaFree((void*)C.V); cudaFree((void*)C.IP); cudaFree(dR);
}
// MoE: k_pf_route + 数え上げ + k_pf_gu / k_pf_dn + 共有（GEMM）+ k_pf_moe_comb vs decode（k_moe_sched + launch_moe、T = 1）
static void test_m8b_moe_one(uint32_t GU, uint32_t DN, uint64_t seed, bool tc = false) {
  Rng rng(seed);
  std::vector<void*> keep;
  const int NE_USE = 64, n = 29;
  MoeW w{};
  w.gate = upload(repack(GU, rand_blocks(GU, (int64_t)NE_USE * FF, E, rng, 0.05f).data(), (int64_t)NE_USE * FF, E), keep);
  w.up = upload(repack(GU, rand_blocks(GU, (int64_t)NE_USE * FF, E, rng, 0.05f).data(), (int64_t)NE_USE * FF, E), keep);
  w.down = upload(repack(DN, rand_blocks(DN, (int64_t)NE_USE * E, FF, rng, 0.1f).data(), (int64_t)NE_USE * E, FF), keep);
  const uint32_t SF = GU == GT_BF16 ? GT_BF16 : GT_Q8_0;  // 0060: HF の MTP は共有エキスパートも BF16（moe down の組 BF16/BF16）
  w.sgate = upload(repack(SF, rand_blocks(SF, FF, E, rng, 0.05f).data(), FF, E), keep);
  w.sup = upload(repack(SF, rand_blocks(SF, FF, E, rng, 0.05f).data(), FF, E), keep);
  w.sdown = upload(repack(SF, rand_blocks(SF, E, FF, rng, 0.1f).data(), E, FF), keep);
  std::vector<float> lg((size_t)n * NEXP), x((size_t)n * E), shg(n), inj(n * HC), res((size_t)n * HCD);
  for (int t = 0; t < n; t++)
    for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = e < NE_USE ? rng.gauss() * 2.f + (e < 3 ? 6.f : 0.f) : -30.f + rng.sym();  // 0..2 は全トークン（タイル 8 を超える）
  for (auto& v : x) v = rng.gauss();
  for (auto& v : shg) v = rng.gauss();
  for (auto& v : inj) v = rng.gauss();
  for (auto& v : res) v = rng.gauss();
  float *dlg = dev_copy(lg), *dx = dev_copy(x), *dshg = dev_copy(shg), *dinj = dev_copy(inj), *dres = dev_copy(res), *dres2 = dev_copy(res);
  MoeSched* dS; SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
  float *dh, *dgsh, *dush, *dpart;
  SENKOU_CK(cudaMalloc(&dh, (size_t)(TMAX * TOPK + 1) * TMAX * FF * 4)); SENKOU_CK(cudaMalloc(&dgsh, (size_t)n * FF * 4)); SENKOU_CK(cudaMalloc(&dush, (size_t)n * FF * 4));
  SENKOU_CK(cudaMalloc(&dpart, (size_t)n * (TOPK + 1) * E * 4));
  for (int t = 0; t < n; t++) {
    k_moe_sched<<<1, NEXP>>>(dlg + (size_t)t * NEXP, dS, 1);
    moe_run(1, w, dS, dx + (size_t)t * E, dh, dgsh, dush, dpart, dshg + t, dinj + t * HC, dres + (size_t)t * HCD, keep);
  }
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> ref = host_copy(dres, (size_t)n * HCD);
  int *sel_e, *ecnt, *eoff, *ecur, *elist, *items; float *sel_w, *hb, *hsh;
  SENKOU_CK(cudaMalloc(&items, pf_items_max(n) * 4));
  SENKOU_CK(cudaMalloc(&sel_e, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&sel_w, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&ecnt, NEXP * 4)); SENKOU_CK(cudaMalloc(&eoff, (NEXP + 1) * 4));
  SENKOU_CK(cudaMalloc(&ecur, NEXP * 4)); SENKOU_CK(cudaMalloc(&elist, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&hb, (size_t)n * TOPK * FF * 4)); SENKOU_CK(cudaMalloc(&hsh, (size_t)n * FF * 4));
  PfGemm g; g.init(0); g.alloc((size_t)4 << 20, (size_t)n * E);
  SENKOU_CK(cudaMemset(ecnt, 0, NEXP * 4));
  k_pf_route<<<(n + 7) / 8, 256>>>(dlg, n, sel_e, sel_w, ecnt);
  k_pf_scan<<<1, NEXP>>>(ecnt, eoff, ecur, items);
  k_pf_fill<<<(n * TOPK + 255) / 256, 256>>>(sel_e, n * TOPK, ecur, elist);
  launch_pf_gu(w, ecnt, eoff, elist, items, n, dx, hb, 0, tc);
  launch_pf_dn(w, ecnt, eoff, elist, items, n, hb, dpart, 0, tc);
  g.run({{&w.sgate, dgsh, FF}, {&w.sup, dush, FF}}, dx, E, E, n, 0);
  k_pf_silu_mul<<<64, 256>>>(dgsh, dush, n * FF, hsh);
  g.run({{&w.sdown, dpart + (size_t)TOPK * E, (TOPK + 1) * E}}, hsh, FF, FF, n, 0);
  k_pf_moe_comb<<<256, 256>>>(sel_w, dpart, dshg, dinj, dres2, n);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> got = host_copy(dres2, (size_t)n * HCD);
  int maxc = 0; { std::vector<int> c = host_copy(ecnt, NEXP); for (int v : c) maxc = std::max(maxc, v); }
  double m = 0, mx = 0;
  for (size_t i = 0; i < got.size(); i++) { m = std::max(m, (double)fabsf(got[i] - ref[i])); mx = std::max(mx, (double)fabsf(ref[i] - res[i])); }
  char nm[80]; snprintf(nm, sizeof nm, "m8b moe batch%s %s/%s", tc ? " tc" : "", fmt_name(fmt_of_ggml(GU)), fmt_name(fmt_of_ggml(DN)));
  // tc: x・重みを fp16 に丸める（相対 2^-11 程度）。fp32 の経路は並べ替えの丸めだけ
  report(nm, m / (mx + 1e-30) < (tc ? 3e-3 : 1e-5), "n=%d (busiest expert %d tokens): max |batch - decode| / max moe delta %.2e", n, maxc, m / (mx + 1e-30));
  g.release();
  for (void* p : keep) cudaFree(p);
  for (void* p : {(void*)dlg, (void*)dx, (void*)dshg, (void*)dinj, (void*)dres, (void*)dres2, (void*)dS, (void*)dh, (void*)dgsh, (void*)dush, (void*)dpart, (void*)sel_e,
                  (void*)sel_w, (void*)ecnt, (void*)eoff, (void*)ecur, (void*)elist, (void*)hb, (void*)hsh, (void*)items}) cudaFree(p);
}
static void test_m8b_moe() {
  test_m8b_moe_one(GT_IQ3_XXS, GT_Q5_0, 85);
  test_m8b_moe_one(GT_IQ4_XS, GT_IQ4_NL, 86);
  test_m8b_moe_one(GT_IQ2_S, GT_Q2_0, 87);
  test_m8b_moe_one(GT_Q8_0, GT_Q8_0, 88);
  test_m8b_moe_one(GT_IQ3_XXS, GT_Q5_0, 85, true);
  test_m8b_moe_one(GT_IQ4_XS, GT_IQ4_NL, 86, true);
  test_m8b_moe_one(GT_IQ2_S, GT_Q2_0, 87, true);
  test_m8b_moe_one(GT_Q8_0, GT_Q8_0, 88, true);
#ifdef SENKOU_ARCH_35B
  test_m8b_moe_one(GT_IQ4_XS, GT_Q4_K, 186);  // 0059
  test_m8b_moe_one(GT_Q5_K, GT_Q5_K, 187);
  test_m8b_moe_one(GT_IQ4_XS, GT_Q4_K, 186, true);
  test_m8b_moe_one(GT_Q5_K, GT_Q5_K, 187, true);
  test_m8b_moe_one(GT_NVFP4, GT_NVFP4, 188);  // 0060: RadixArk の routed experts
  test_m8b_moe_one(GT_BF16, GT_BF16, 189);    // HF の MTP の experts
  test_m8b_moe_one(GT_NVFP4, GT_NVFP4, 188, true);
  test_m8b_moe_one(GT_BF16, GT_BF16, 189, true);
#endif
}
// PLE: k_ple を T = n で 1 回 vs T = 1 を n 回（ring の引き継ぎ）
static void test_m8b_ple() {
  Rng rng(89);
  const int n = 40, p0 = 7;
  std::vector<float> key((size_t)n * HCD), val((size_t)n * E), res((size_t)n * HCD), nk(HCD), nq(HCD), nc(HCD), cw((size_t)PLE_K * HCD), ring0((size_t)PLE_RING * HCD);
  for (auto* v : {&key, &val, &res, &cw, &ring0}) for (auto& x : *v) x = rng.gauss();
  for (auto* v : {&nk, &nq, &nc}) for (auto& x : *v) x = 1.f + 0.1f * rng.sym();
  float *dk = dev_copy(key), *dv = dev_copy(val), *dnk = dev_copy(nk), *dnq = dev_copy(nq), *dnc = dev_copy(nc), *dcw = dev_copy(cw);
  float *r1 = dev_copy(res), *r2 = dev_copy(res), *g1 = dev_copy(ring0), *g2 = dev_copy(ring0);
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  Round R{p0, 0, {0, 0}};
  SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
  k_ple<<<HC, 1024>>>(PleArgs{dk, dv, dnk, dnq, dnc, dcw, g1, r1}, dR, n);
  for (int t = 0; t < n; t++) {
    Round Rt{p0 + t, 0, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &Rt, sizeof Rt, cudaMemcpyHostToDevice));
    k_ple<<<HC, 1024>>>(PleArgs{dk + (size_t)t * HCD, dv + (size_t)t * E, dnk, dnq, dnc, dcw, g2, r2 + (size_t)t * HCD}, dR, 1);
  }
  SENKOU_CK(cudaDeviceSynchronize());
  const int d = m8_ndiff(host_copy(r1, (size_t)n * HCD), host_copy(r2, (size_t)n * HCD)) + m8_ndiff(host_copy(g1, (size_t)PLE_RING * HCD), host_copy(g2, (size_t)PLE_RING * HCD));
  report("m8b ple batch", d == 0, "T=%d once vs T=1 x %d (p0 %d): %d values differ bitwise (res + ring)", n, n, p0, d);
  for (float* p : {dk, dv, dnk, dnq, dnc, dcw, r1, r2, g1, g2}) cudaFree(p);
  cudaFree(dR);
}

static void test_m7_misc() {
  Rng rng(73);
  const int rows = 1000, K = 2560;
  std::vector<float> x((size_t)rows * K); for (auto& v : x) v = rng.gauss();
  Packed A = quantize_q4f(x.data(), rows, K), B = q4f_alloc(rows, K);
  for (int r0 = 0; r0 < rows; r0 += 256) { const int r1 = std::min(rows, r0 + 256); quantize_q4f_rows_at(x.data() + (size_t)r0 * K, r0, r1, K, B); }
  const bool same = A.q == B.q && A.d == B.d;
  std::vector<uint8_t> q8a = quantize_q8_0_ggml(x.data(), rows, K), q8b;
  for (int r0 = 0; r0 < rows; r0 += 256) { const int r1 = std::min(rows, r0 + 256); auto p = quantize_q8_0_ggml(x.data() + (size_t)r0 * K, r1 - r0, K); q8b.insert(q8b.end(), p.begin(), p.end()); }
  // 1 bit 表の行数 100 に対して K = min(128, 100) = 100 の選択: 候補は 0..99 をちょうど 1 回ずつ
  const int hr = 100, kk = std::min(128, hr);
  std::vector<float> sc(hr); for (auto& v : sc) v = rng.gauss();
  float* dsc = dev_copy(sc); int* dcand; uint32_t* dtk; int* dti;
  SENKOU_CK(cudaMalloc(&dcand, (kk + 1) * 4)); SENKOU_CK(cudaMalloc(&dtk, TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&dti, TOPK_WS * 4));
  launch_topk(dsc, hr, kk, kk, nullptr, 1, dtk, dti, dcand, 0);
  std::vector<int> c = host_copy(dcand, kk); std::sort(c.begin(), c.end());
  bool all = true; for (int i = 0; i < kk; i++) all &= c[i] == i;
  report("m7 chunked conversion, head k = min(approx, rows)", same && q8a == q8b && all, "q4f chunked == whole %d, q8_0 chunked == whole %d, top-%d of %d rows valid %d",
         (int)same, (int)(q8a == q8b), kk, hr, (int)all);
  cudaFree(dsc); cudaFree(dcand); cudaFree(dtk); cudaFree(dti);
}

// ---------------------------------------------------------------- 8B 修正の境界
// #1: --pf-chunk 1 の共有エキスパート。gsh [1][FF] の直後に ush があり ldy = FF。gate と up を 1 本に重ねてはいけない（重ねた行数 > ldy）
static void test_m8c_merge_ldy() {
  Rng rng(83);
  const int K = 2560, R = FF;
  std::vector<void*> keep;
  QW wg = upload(repack(GT_Q8_0, rand_blocks(GT_Q8_0, R, K, rng, 0.05f).data(), R, K), keep);
  QW wu = upload(repack(GT_Q8_0, rand_blocks(GT_Q8_0, R, K, rng, 0.05f).data(), R, K), keep);
  for (int n : {1, 3}) {
    std::vector<float> X((size_t)n * K); for (auto& v : X) v = rng.gauss();
    float* dX = dev_copy(X);
    // PfBufs と同じ並び: gsh [n][FF] のすぐ後ろ（n = 1 なら 640 float = 2560 B で 256 B 境界）に ush
    size_t off = 0; PfBufs::bump<float>(nullptr, off, (size_t)n * FF);
    const size_t ush_off = ((off + 255) & ~(size_t)255) / 4;  // PfBufs::bump と同じ 256 B 境界
    float* buf; SENKOU_CK(cudaMalloc(&buf, (ush_off + (size_t)n * FF) * 4));
    float *g_ref, *u_ref; SENKOU_CK(cudaMalloc(&g_ref, (size_t)n * FF * 4)); SENKOU_CK(cudaMalloc(&u_ref, (size_t)n * FF * 4));
    for (bool f16 : {false, true}) {
      PfGemm g; g.fp16 = f16; g.init(0); g.alloc((size_t)8 << 20, (size_t)n * K);
      g.run({{&wg, buf, FF}, {&wu, buf + ush_off, FF}}, dX, K, K, n, 0);
      g.run({{&wg, g_ref, FF}}, dX, K, K, n, 0);
      g.run({{&wu, u_ref, FF}}, dX, K, K, n, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      std::vector<float> gb = host_copy(buf, (size_t)n * FF), ub = host_copy(buf + ush_off, (size_t)n * FF);
      const int dg = m8_ndiff(gb, host_copy(g_ref, (size_t)n * FF)), du = m8_ndiff(ub, host_copy(u_ref, (size_t)n * FF));
      char nm[64]; snprintf(nm, sizeof nm, "m8c merge ldy n=%d %s", n, f16 ? "fp16" : "fp32");
      report(nm, dg == 0 && du == 0, "gate+up adjacent (ush = gsh + %zu, ldy %d): %d / %d values differ from separate GEMMs", ush_off, FF, dg, du);
    }
    cudaFree(buf); cudaFree(g_ref); cudaFree(u_ref); cudaFree(dX);
  }
  for (void* q : keep) cudaFree(q);
}
// #9: fp16 の GEMM の入力が 65504 を超えても NaN にならない（重みの 0 の列 × 大きい x）
static void test_m8c_fp16_sat() {
  Rng rng(84);
  const int K = 256, R = 64, n = 4;
  std::vector<float> Wf((size_t)R * K);
  for (auto& v : Wf) v = rng.gauss() * 0.01f;
  for (int r = 0; r < R; r++) Wf[(size_t)r * K + 7] = 0.f;  // 列 7 は全部 0
  std::vector<uint8_t> wb(Wf.size() * 4); memcpy(wb.data(), Wf.data(), wb.size());
  std::vector<void*> keep;
  QW w = upload(repack(GT_F32, wb.data(), R, K), keep);
  std::vector<float> X((size_t)n * K); for (auto& v : X) v = rng.gauss();
  X[7] = 1e6f; X[K + 7] = -3e5f; X[2 * K + 7] = INFINITY; X[3 * K + 7] = 7e4f;
  float* dX = dev_copy(X); float* dy; SENKOU_CK(cudaMalloc(&dy, (size_t)n * R * 4));
  PfGemm g; g.fp16 = true; g.init(0); g.alloc((size_t)1 << 20, (size_t)n * K);
  g.run({{&w, dy, R}}, dX, K, K, n, 0);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> y = host_copy(dy, (size_t)n * R);
  int nonfin = 0; for (float v : y) nonfin += !std::isfinite(v);
  // 変換そのもの: 飽和して ±65504
  __half* h16; SENKOU_CK(cudaMalloc(&h16, (size_t)n * K * 2));
  k_pf_to16<<<4, 256>>>(dX, K, K, n, h16);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<__half> hh((size_t)n * K); SENKOU_CK(cudaMemcpy(hh.data(), h16, hh.size() * 2, cudaMemcpyDeviceToHost));
  const float a0 = __half2float(hh[7]), a1 = __half2float(hh[K + 7]), a2 = __half2float(hh[2 * K + 7]), a3 = __half2float(hh[3 * K + 7]);
  const bool sat = a0 == 65504.f && a1 == -65504.f && a2 == 65504.f && a3 == 65504.f;
  report("m8c fp16 saturate", nonfin == 0 && sat, "x {1e6, -3e5, inf, 7e4} x zero column: %d non-finite outputs; to16 -> %g %g %g %g", nonfin, a0, a1, a2, a3);
  cudaFree(h16); cudaFree(dX); cudaFree(dy);
  for (void* q : keep) cudaFree(q);
}
// #10: 2 bit 表のスケール d が fp16 の範囲を超える塊（|w| ~ 1e6）、Inf / NaN を含む塊でも d は有限、点数も有限
static void test_m8c_head2_dmax() {
  const int rows = 8, K = E, NB = K / H2_BLK;
  Rng rng(85);
  std::vector<float> w((size_t)rows * K);
  for (auto& v : w) v = rng.gauss() * 0.02f;
  for (int i = 0; i < H2_BLK; i++) w[i] = rng.gauss() * 1e6f;        // 行 0 の塊 0: d ~ 3e5 > 65504
  for (int i = 0; i < H2_BLK; i++) w[(size_t)K + 64 + i] = 3e9f;       // 行 1 の塊 1: さらに大きい
  w[(size_t)2 * K + 5] = INFINITY;                                     // 行 2 の塊 0: Inf
  w[(size_t)3 * K + 130] = NAN;                                        // 行 3 の塊 2: NaN
  float* dw = dev_copy(w);
  uint4* dqs; __half* dd; SENKOU_CK(cudaMalloc(&dqs, (size_t)rows * NB * 16)); SENKOU_CK(cudaMalloc(&dd, (size_t)rows * NB * 2));
  k_head2_build<<<64, 256>>>(dw, rows, K, dqs, dd);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<__half> d((size_t)rows * NB); SENKOU_CK(cudaMemcpy(d.data(), dd, d.size() * 2, cudaMemcpyDeviceToHost));
  int nonfin = 0; float dmax = 0.f;
  for (auto& x : d) { const float f = __half2float(x); nonfin += !std::isfinite(f); dmax = std::max(dmax, f); }
  float dh0 = 0.f; uint8_t q[H2_BLK]; head2_quant_block_host(w.data(), q, dh0);
  const bool host_ok = std::isfinite(dh0) && dh0 == __half2float(d[0]);
  std::vector<float> x((size_t)K); for (auto& v : x) v = rng.gauss();
  float* dx = dev_copy(x); float* dsc; SENKOU_CK(cudaMalloc(&dsc, rows * 4));
  Head2 h{rows, K, NB, dqs, dd};
  launch_head2_score(1, h, dx, K, nullptr, dsc, 0);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> sc = host_copy(dsc, rows);
  int scnf = 0; for (float v : sc) scnf += !std::isfinite(v);
  report("m8c head2 d clamp", nonfin == 0 && dmax <= 65504.f && __half2float(d[0]) == 65504.f && host_ok && scnf == 0,
         "|w| 1e6 / 3e9 / inf / nan blocks: %d non-finite d (max %g, block0 %g, host %g), %d non-finite scores", nonfin, dmax, __half2float(d[0]), dh0, scnf);
  cudaFree(dw); cudaFree(dqs); cudaFree(dd); cudaFree(dx); cudaFree(dsc);
}
// #13 / #14: PfBufs の大きさだけの layout（ポインタを作らない）と、PfGemm の破棄（ハンドルと作業域を放す。2 回呼んでも良い）
static void test_m8c_lifetime() {
  PfBufs P;
  const size_t sz = P.layout(nullptr, 7, 8192);
  const bool null_ok = P.res == nullptr && P.xin == nullptr && P.selm == nullptr && sz > 0;
  P.alloc(7, 8192);
  const bool alloc_ok = P.base != nullptr && P.size == sz && (uint8_t*)P.xin > P.base && (uint8_t*)P.xin < P.base + P.size;
  P.release();
  size_t f0 = 0, f1 = 0, f2 = 0, tot = 0;
  SENKOU_CK(cudaDeviceSynchronize());
  SENKOU_CK(cudaMemGetInfo(&f0, &tot));
  bool destroyed = false;
  for (int it = 0; it < 20; it++) {
    PfGemm g; g.fp16 = true; g.init(0); g.alloc((size_t)16 << 20, (size_t)1 << 20);
    if (it == 0) { g.destroy(); destroyed = g.h == nullptr && g.wbuf == nullptr && g.xh == nullptr && g.ws == nullptr; g.destroy(); }
  }  // 残りの 19 回はデストラクタで
  SENKOU_CK(cudaDeviceSynchronize());
  SENKOU_CK(cudaMemGetInfo(&f1, &tot));
  { PfGemm g; g.init(0); }  // ハンドルだけ
  SENKOU_CK(cudaMemGetInfo(&f2, &tot));
  const double leak = ((double)f0 - (double)f1) / 1e6;  // 1 回あたり 32 + 2 + 16 MB を 20 回。放していなければ ~1 GB
  report("m8c lifetime", null_ok && alloc_ok && destroyed && leak < 256.0, "layout(nullptr) size %zu B, alloc ok %d, destroy() clears %d, free mem change after 20 PfGemm %.1f MB",
         sz, (int)alloc_ok, (int)destroyed, leak);
}

// ---------------------------------------------------------------- M9: 高速モードのテンソルコア経路（基準は M8 の fp32 の経路）
static double m9_relrms(const std::vector<float>& a, const std::vector<float>& b, bool* finite = nullptr) {
  double num = 0, den = 0; bool ok = true;
  for (size_t i = 0; i < a.size(); i++) { if (!std::isfinite(a[i])) ok = false; const double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
  if (finite) *finite = ok;
  return sqrt(num / (den + 1e-30));
}
// MoE: k_pf_route + k_t8_scan + fill + k_t8_quant + k_t8_moe（gu → H int8 → dn）+ 共有 + k_moe_comb16 vs fp32 の SIMT（launch_pf_gu / dn）+ k_pf_moe_comb
// dn_scale: down の rand_blocks の大きさ（0069: IQ4_XS の d·(ls−32)·127 は 0.1 だと |part| が 1e6 を超え、fp16 の part が飽和する）
static void test_m9_moe_one(uint32_t GU, uint32_t DN, uint64_t seed, int n, int ww, float dn_scale = 0.1f) {
  Rng rng(seed);
  std::vector<void*> keep;
  const int NE_USE = 64;
  MoeW w{};
  w.gate = upload(repack(GU, rand_blocks(GU, (int64_t)NE_USE * FF, E, rng, 0.05f).data(), (int64_t)NE_USE * FF, E), keep);
  w.up = upload(repack(GU, rand_blocks(GU, (int64_t)NE_USE * FF, E, rng, 0.05f).data(), (int64_t)NE_USE * FF, E), keep);
  if (DN) w.down = upload(repack(DN, rand_blocks(DN, (int64_t)NE_USE * E, FF, rng, dn_scale).data(), (int64_t)NE_USE * E, FF), keep);
  else { std::vector<float> wd((size_t)NE_USE * E * FF); for (auto& v : wd) v = rng.gauss() * 0.03f; w.down = upload(quantize_q4f(wd.data(), (int64_t)NE_USE * E, FF), keep); }
  w.sgate = upload(repack(GT_Q8_0, rand_blocks(GT_Q8_0, FF, E, rng, 0.05f).data(), FF, E), keep);
  w.sup = upload(repack(GT_Q8_0, rand_blocks(GT_Q8_0, FF, E, rng, 0.05f).data(), FF, E), keep);
  w.sdown = upload(repack(GT_Q8_0, rand_blocks(GT_Q8_0, E, FF, rng, 0.1f).data(), E, FF), keep);
  std::vector<float> lg((size_t)n * NEXP), x((size_t)n * E), shg(n), inj(n * HC), res((size_t)n * HCD);
  for (int t = 0; t < n; t++)
    for (int e = 0; e < NEXP; e++) lg[(size_t)t * NEXP + e] = e < NE_USE ? rng.gauss() * 2.f + (e < 3 ? 6.f : 0.f) : -30.f + rng.sym();
  for (auto& v : x) v = rng.gauss();
  for (auto& v : shg) v = rng.gauss();
  for (auto& v : inj) v = rng.gauss();
  for (auto& v : res) v = rng.gauss();
  float *dlg = dev_copy(lg), *dx = dev_copy(x), *dshg = dev_copy(shg), *dinj = dev_copy(inj), *dres = dev_copy(res), *dres2 = dev_copy(res);
  int *sel_e, *ecnt, *eoff, *ecur, *elist, *items; float *sel_w, *hb, *hsh, *dgsh, *dush, *dpart, *dpart2, *ysh; uint8_t *xa, *hq; __half* hsh16;
  SENKOU_CK(cudaMalloc(&items, pf_items_max(n) * 4));
  SENKOU_CK(cudaMalloc(&sel_e, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&sel_w, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&ecnt, NEXP * 4)); SENKOU_CK(cudaMalloc(&eoff, (NEXP + 1) * 4));
  SENKOU_CK(cudaMalloc(&ecur, NEXP * 4)); SENKOU_CK(cudaMalloc(&elist, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&hb, (size_t)n * TOPK * FF * 4)); SENKOU_CK(cudaMalloc(&hsh, (size_t)n * FF * 4));
  SENKOU_CK(cudaMalloc(&dgsh, (size_t)n * FF * 4)); SENKOU_CK(cudaMalloc(&dush, (size_t)n * FF * 4)); SENKOU_CK(cudaMalloc(&dpart, (size_t)n * (TOPK + 1) * E * 4));
  SENKOU_CK(cudaMalloc(&dpart2, (size_t)n * TOPK * E * 4)); SENKOU_CK(cudaMalloc(&ysh, (size_t)n * E * 4)); SENKOU_CK(cudaMalloc(&hsh16, (size_t)n * FF * 2));
  SENKOU_CK(cudaMalloc(&xa, (size_t)n * (E / 64) * T8_AB)); SENKOU_CK(cudaMalloc(&hq, (size_t)n * TOPK * (FF / 64) * T8_AB));
  // 基準: fp32 の SIMT
  PfGemm g; g.init(0); g.alloc((size_t)4 << 20, (size_t)n * E);
  SENKOU_CK(cudaMemset(ecnt, 0, NEXP * 4));
  k_pf_route<<<(n + 7) / 8, 256>>>(dlg, n, sel_e, sel_w, ecnt);
  k_pf_scan<<<1, NEXP>>>(ecnt, eoff, ecur, items);
  k_pf_fill<<<(n * TOPK + 255) / 256, 256>>>(sel_e, n * TOPK, ecur, elist);
  launch_pf_gu(w, ecnt, eoff, elist, items, n, dx, hb, 0, false);
  launch_pf_dn(w, ecnt, eoff, elist, items, n, hb, dpart, 0, false);
  g.run({{&w.sgate, dgsh, FF}, {&w.sup, dush, FF}}, dx, E, E, n, 0);
  k_pf_silu_mul<<<64, 256>>>(dgsh, dush, n * FF, hsh);
  g.run({{&w.sdown, dpart + (size_t)TOPK * E, (TOPK + 1) * E}}, hsh, FF, FF, n, 0);
  k_pf_moe_comb<<<256, 256>>>(sel_w, dpart, dshg, dinj, dres, n);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> pref = host_copy(dpart, (size_t)n * (TOPK + 1) * E), rref = host_copy(dres, (size_t)n * HCD);
  // M9
  PfGemm g16; g16.fp16 = true; g16.init(0); g16.alloc((size_t)8 << 20, (size_t)n * E);
  SENKOU_CK(cudaMemset(ecnt, 0, NEXP * 4));
  k_pf_route<<<(n + 7) / 8, 256>>>(dlg, n, sel_e, sel_w, ecnt);
  int *eoff2, *ecur2, *items2;  // エンジンと同じ: down は TR 128 の表を別に
  SENKOU_CK(cudaMalloc(&eoff2, (NEXP + 1) * 4)); SENKOU_CK(cudaMalloc(&ecur2, NEXP * 4)); SENKOU_CK(cudaMalloc(&items2, pf_items_max(n) * 4));
  t8_tables(ww, ecnt, sel_e, n, eoff, ecur, items, eoff2, ecur2, items2, elist, 0);
  k_t8_quant<<<(n * (E / 64) + 7) / 8, 256>>>(dx, E, E, n, xa);
  launch_t8_gu(w, ecnt, eoff, elist, items, t8_items_max(n * TOPK, t8_tr(ww)), xa, hq, ww, 0);
  launch_t8_dn(w, ecnt, eoff2, elist, items2, t8_items_max(n * TOPK, t8_tr(2)), hq, (__half*)dpart2, 2, 0);
  g16.run({{&w.sgate, dgsh, FF}, {&w.sup, dush, FF}}, dx, E, E, n, 0);
  k_silu_mul16<<<64, 256>>>(dgsh, dush, n * FF, hsh16);
  g16.run16({{&w.sdown, ysh, E}}, hsh16, FF, n, 0);
  k_moe_comb16<<<256, 256>>>(sel_w, (const __half*)dpart2, ysh, dshg, dinj, dres2, n);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<float> p2((size_t)n * TOPK * E), r2 = host_copy(dres2, (size_t)n * HCD);
  {
    std::vector<__half> h16(p2.size());
    SENKOU_CK(cudaMemcpy(h16.data(), dpart2, h16.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < p2.size(); i++) p2[i] = __half2float(h16[i]);
  }
  std::vector<float> a, b;  // 振り分けたエキスパートの出力（part の TOPK 枠）
  for (int t = 0; t < n; t++)
    for (int k = 0; k < TOPK; k++)
      for (int r = 0; r < E; r++) { a.push_back(p2[((size_t)t * TOPK + k) * E + r]); b.push_back(pref[((size_t)t * (TOPK + 1) + k) * E + r]); }
  bool fin1 = true, fin2 = true;
  const double ep = m9_relrms(a, b, &fin1);
  std::vector<float> d1(rref.size()), d2(rref.size());
  for (size_t i = 0; i < rref.size(); i++) { d1[i] = r2[i] - res[i]; d2[i] = rref[i] - res[i]; }
  const double er = m9_relrms(d1, d2, &fin2);
  int maxc = 0; { std::vector<int> c = host_copy(ecnt, NEXP); for (int v : c) maxc = std::max(maxc, v); }
  char nm[96]; snprintf(nm, sizeof nm, "m9 moe int8 tc %s/%s ww %d", fmt_name(fmt_of_ggml(GU)), DN ? fmt_name(fmt_of_ggml(DN)) : "Q4F", ww);
  // 活性化（x と H）を 32 要素ごとに int8 にする誤差（それぞれ相対 RMS 0.5% 前後）
  report(nm, fin1 && fin2 && ep < 2.5e-2 && er < 2.5e-2, "n=%d (busiest expert %d tokens, tile %d): expert outputs rel RMS %.2e, moe delta rel RMS %.2e vs fp32 SIMT", n, maxc,
         t8_tr(ww), ep, er);
  g.release(); g16.release();
  for (void* p : keep) cudaFree(p);
  for (void* p : {(void*)dlg, (void*)dx, (void*)dshg, (void*)dinj, (void*)dres, (void*)dres2, (void*)hb, (void*)hsh, (void*)dgsh, (void*)dush, (void*)dpart, (void*)dpart2, (void*)eoff2, (void*)ecur2, (void*)items2,
                  (void*)ysh, (void*)hsh16, (void*)xa, (void*)hq, (void*)sel_e, (void*)sel_w, (void*)ecnt, (void*)eoff, (void*)ecur, (void*)elist, (void*)items}) cudaFree(p);
}
static void test_m9_moe() {
  test_m9_moe_one(GT_IQ3_XXS, GT_Q5_0, 91, 600, 2);
  test_m9_moe_one(GT_IQ3_XXS, GT_Q5_0, 91, 600, 4);
  test_m9_moe_one(GT_IQ4_XS, GT_IQ4_NL, 92, 300, 4);
  test_m9_moe_one(GT_IQ2_S, GT_Q2_0, 93, 300, 2);
  test_m9_moe_one(GT_Q8_0, GT_Q8_0, 94, 37, 4);
  test_m9_moe_one(GT_IQ4_XS, GT_IQ4_NL, 95, 1, 4);
  test_m9_moe_one(GT_IQ3_XXS, 0, 96, 200, 4);  // down Q4F（高速モードの --exp-down-q4）
#ifdef SENKOU_ARCH_35B
  test_m9_moe_one(GT_IQ4_XS, GT_Q4_K, 196, 600, 2);  // 0059: down Q4_K（DecI は副ブロックごとに int8 へ量子化し直す）
  test_m9_moe_one(GT_IQ4_XS, GT_Q4_K, 197, 300, 4);
  test_m9_moe_one(GT_Q5_K, GT_Q5_K, 198, 200, 4);    // 内蔵 MTP
  test_m9_moe_one(GT_NVFP4, GT_NVFP4, 199, 600, 2);  // 0060: NVFP4（int8 は 2e、倍率は 16 要素ごと）
  test_m9_moe_one(GT_NVFP4, GT_NVFP4, 200, 300, 4);
  test_m9_moe_one(GT_BF16, GT_BF16, 201, 200, 4);    // HF の MTP（BF16 を 16 要素ごとに int8 へ）
#endif
  // 活性化の int8 化: 大きい値・inf・NaN でも符号と倍率が有限
  {
    const int n = 2;
    std::vector<float> x((size_t)n * E, 0.5f);
    x[3] = 1e30f; x[70] = INFINITY; x[100] = NAN; x[E + 5] = -7e4f; x[E + 64] = 0.f;
    float* dx = dev_copy(x); uint8_t* xa; SENKOU_CK(cudaMalloc(&xa, (size_t)n * (E / 64) * T8_AB));
    k_t8_quant<<<(n * (E / 64) + 7) / 8, 256>>>(dx, E, E, n, xa);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<uint8_t> h = host_copy(xa, (size_t)n * (E / 64) * T8_AB);
    bool ok = true;
    for (int b = 0; b < n * (E / 64); b++) { float2 d; memcpy(&d, &h[(size_t)b * T8_AB + 64], 8); if (!std::isfinite(d.x) || !std::isfinite(d.y)) ok = false; }
    const int8_t c3 = (int8_t)h[3];
    report("m9 t8 quant saturate", ok && c3 == 127, "1e30 / inf / NaN / -7e4: block scales finite %d, code of 1e30 = %d", (int)ok, (int)c3);
    cudaFree(dx); cudaFree(xa);
  }
}
// FA: k_fa16 vs k_pf_attn（fp32、同じ QSA のビット）
static void test_m9_attn() {
  Rng rng(97);
  const int ctx = 33600;  // 33000 位置を超える場合: タイルのビット表が 32 語を超え、一覧を 2 回に分けて作る
  AttnCache C{};
  std::vector<float> Kc((size_t)ctx * NKV * HD), Vc((size_t)ctx * NKV * HD), IP((size_t)(ctx / IDX_CR + 1) * IDX_D);
  for (auto& v : Kc) v = rng.gauss();
  for (auto& v : Vc) v = rng.gauss();
  for (auto& v : IP) v = rng.gauss();
  C.K = dev_copy(Kc); C.V = dev_copy(Vc); C.IP = dev_copy(IP); C.IK = nullptr; C.ctx = ctx;
  smem_prepare((const void*)k_idx_select, (ctx / IDX_CR + 1) * 4, "k_idx_select");
  smem_prepare((const void*)k_pf_attn, FA_SMEM, "k_pf_attn");
  __half* Kh; SENKOU_CK(cudaMalloc(&Kh, (size_t)2 * ctx * NKV * HD * 2));
  __half* Vh = Kh + (size_t)ctx * NKV * HD;
  k_kv_to16<<<1024, 256>>>(C.K, C.V, 0, ctx, Kh, Vh);
  const int mw = (ctx / IDX_CR) / 32 + 2;
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  double worst = 0; int nqsa = 0; bool fin = true;
  const int cases[][3] = {{0, 100, 1}, {1990, 130, 1}, {2900, 70, 1}, {37, 5, 1}, {2048, 552, 1}, {1500, 1100, 1}, {500, 45, 0}, {0, 300, 0},
                          {12000, 200, 1}, {33400, 130, 1}, {33300, 70, 0}};
  for (auto& cs : cases) {
    const int p0 = cs[0], n = cs[1], idx = cs[2];
    std::vector<float> q((size_t)n * NH * HD), qf((size_t)n * NH * 2 * HD), iq((size_t)n * IDX_H * IDX_D);
    for (auto& v : q) v = rng.gauss() * 0.7f;
    for (auto& v : qf) v = rng.gauss();
    for (auto& v : iq) v = rng.gauss();
    float *dq = dev_copy(q), *dqf = dev_copy(qf), *diq = dev_copy(iq), *o1, *o2;
    int *lst, *cnt; uint32_t* selm;
    SENKOU_CK(cudaMalloc(&o1, (size_t)n * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)n * NH * HD * 4));
    SENKOU_CK(cudaMalloc(&lst, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&cnt, n * 4)); SENKOU_CK(cudaMalloc(&selm, (size_t)n * mw * 4));
    Round R{p0, 0, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
    if (idx) {
      k_idx_select<<<n, 1024, (ctx / IDX_CR + 1) * 4>>>(diq, C.IP, lst, cnt, dR);
      k_pf_qsa_mask<<<n, 256>>>(lst, cnt, mw, selm);
    }
    k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM>>>(dq, dqf, C, idx ? cnt : nullptr, selm, mw, o1, dR, n);
    launch_fa16(dq, dqf, Kh, Vh, idx ? cnt : nullptr, selm, mw, o2, dR, n, ctx, 0);
    SENKOU_CK(cudaDeviceSynchronize());
    if (idx) { std::vector<int> ch = host_copy(cnt, n); for (int v : ch) nqsa += v >= 0; }
    bool f = true;
    worst = std::max(worst, m9_relrms(host_copy(o2, (size_t)n * NH * HD), host_copy(o1, (size_t)n * NH * HD), &f));
    fin = fin && f;
    for (void* p : {(void*)dq, (void*)dqf, (void*)diq, (void*)o1, (void*)o2, (void*)lst, (void*)cnt, (void*)selm}) cudaFree(p);
  }
  report("m9 attn fp16 tc (causal + QSA)", fin && worst < 5e-3 && nqsa > 0, "11 cases (3 without indexer, up to 33530 positions), %d query rows use QSA: max rel RMS %.2e vs k_pf_attn (fp32)", nqsa, worst);
  cudaFree((void*)C.K); cudaFree((void*)C.V); cudaFree((void*)C.IP); cudaFree(dR); cudaFree(Kh);
}
// indexer: k_idx_score16 + k_idx_sel16 vs k_idx_select（fp32）。点数の相対誤差と、選んだ塊の一致率
static void test_m9_idx() {
  Rng rng(98);
  const int ctx = 12000;
  std::vector<float> IP((size_t)(ctx / IDX_CR + 1) * IDX_D);
  for (auto& v : IP) v = rng.gauss() * 0.3f;
  float* dIP = dev_copy(IP);
  smem_prepare((const void*)k_idx_select, (ctx / IDX_CR + 1) * 4, "k_idx_select");
  smem_prepare((const void*)k_idx_sel16, (ctx / IDX_CR + 1) * 4, "k_idx_sel16");
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  long same = 0, tot = 0; double emax = 0; int nq = 0;
  const int cases[][2] = {{1900, 300}, {5000, 200}, {11000, 130}, {100, 70}};
  for (auto& cs : cases) {
    const int p0 = cs[0], n = cs[1];
    std::vector<float> iq((size_t)n * IDX_H * IDX_D);
    for (auto& v : iq) v = rng.gauss();
    const int ldsc = (ctx / IDX_CR + 4) & ~3;
    float *diq = dev_copy(iq), *sc; int *l1, *c1, *l2, *c2;
    SENKOU_CK(cudaMalloc(&sc, (size_t)n * ldsc * 4)); SENKOU_CK(cudaMalloc(&l1, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&l2, (size_t)n * IDX_LST * 4));
    SENKOU_CK(cudaMalloc(&c1, n * 4)); SENKOU_CK(cudaMalloc(&c2, n * 4));
    Round R{p0, 0, {0, 0}};
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
    k_idx_select<<<n, 1024, (ctx / IDX_CR + 1) * 4>>>(diq, dIP, l1, c1, dR);
    k_idx_score16<<<(n + IX_QT - 1) / IX_QT, 256>>>(diq, dIP, sc, ldsc, dR, n);
    k_idx_sel16<<<n, 1024, (ctx / IDX_CR + 1) * 4>>>(sc, ldsc, l2, c2, dR);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<int> h1 = host_copy(l1, (size_t)n * IDX_LST), h2 = host_copy(l2, (size_t)n * IDX_LST), n1 = host_copy(c1, n), n2 = host_copy(c2, n);
    std::vector<float> hs = host_copy(sc, (size_t)n * ldsc);
    for (int t = 0; t < n; t++) {
      if (n1[t] != n2[t]) { same = -1000000; continue; }
      if (n1[t] < 0) continue;
      nq++;
      std::vector<int> a(h1.begin() + (size_t)t * IDX_LST, h1.begin() + (size_t)t * IDX_LST + IDX_NB * IDX_CR);
      std::vector<int> b(h2.begin() + (size_t)t * IDX_LST, h2.begin() + (size_t)t * IDX_LST + IDX_NB * IDX_CR);
      std::vector<int> isect; std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(isect));
      same += isect.size() / IDX_CR; tot += IDX_NB;
      // CPU の点数（数個の塊）
      const int q = p0 + t, nb = (q + 1) / IDX_CR;
      for (int bb : {0, nb / 2, nb - 1}) {
        double ref = 0;
        for (int h = 0; h < IDX_H; h++) { double d = 0; for (int k = 0; k < IDX_D; k++) d += (double)iq[((size_t)t * IDX_H + h) * IDX_D + k] * IP[(size_t)bb * IDX_D + k]; ref += std::max(d, 0.0); }
        emax = std::max(emax, fabs(hs[(size_t)t * ldsc + bb] - ref) / (fabs(ref) + 1.0));
      }
    }
    for (void* p : {(void*)diq, (void*)sc, (void*)l1, (void*)l2, (void*)c1, (void*)c2}) cudaFree(p);
  }
  const double agree = tot > 0 ? (double)same / tot : 0;
  report("m9 qsa indexer fp16 tc (shared keys)", agree > 0.97 && emax < 2e-2 && nq > 0, "%d query rows with QSA: selected blocks agree %.4f with k_idx_select, score max err %.2e (vs fp64 CPU, |ref|+1)", nq, agree, emax);
  cudaFree(dIP); cudaFree(dR);
}
// GDN: k_gdn_rec16 + k_gdn_norm16 vs k_pf_gdn_rec（fp32、同じ prep）。出力と確定した S
static void test_m9_gdn() {
  Rng rng(99);
  const int N = 300;
  std::vector<float> cw((size_t)QKV * 4), dt(NVH), sa(NVH), nw(DS);
  for (auto& v : cw) v = rng.sym() * 0.5f;
  for (auto& v : dt) v = rng.sym();
  for (auto& v : sa) v = -expf(rng.sym());
  for (auto& v : nw) v = 1.f + 0.1f * rng.sym();
  std::vector<float> qkv((size_t)N * QKV), z((size_t)N * VD), ab((size_t)N * 2 * NVH), S0((size_t)NVH * DS * DS);
  for (auto& v : qkv) v = rng.gauss();
  for (auto& v : z) v = rng.gauss();
  for (auto& v : ab) v = rng.gauss();
  for (auto& v : S0) v = rng.gauss() * 0.1f;
  float *dcw = dev_copy(cw), *ddt = dev_copy(dt), *dsa = dev_copy(sa), *dnw = dev_copy(nw), *dqkv = dev_copy(qkv), *dz = dev_copy(z), *dab = dev_copy(ab);
  float *S1 = dev_copy(S0), *S2 = dev_copy(S0), *ring, *cb, *gb, *o1, *o2, *oraw;
  SENKOU_CK(cudaMalloc(&ring, (size_t)GDN_RING * QKV * 4)); SENKOU_CK(cudaMemset(ring, 0, (size_t)GDN_RING * QKV * 4));
  SENKOU_CK(cudaMalloc(&cb, (size_t)N * QKV * 4)); SENKOU_CK(cudaMalloc(&gb, (size_t)N * NVH * 2 * 4));
  SENKOU_CK(cudaMalloc(&o1, (size_t)N * VD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)N * VD * 4)); SENKOU_CK(cudaMalloc(&oraw, (size_t)N * VD * 4));
  k_pf_gdn_prep<<<N, 512>>>(dqkv, ring, dcw, dab, ddt, dsa, 0, cb, gb);
  k_pf_gdn_rec<<<NVH, 512>>>(S1, cb, gb, dz, dnw, N, o1);
  launch_gdn_rec16(S2, cb, gb, N, oraw, 0);
  k_gdn_norm16<<<(N * NVH + 7) / 8, 256>>>(oraw, dz, dnw, N, o2);
  SENKOU_CK(cudaDeviceSynchronize());
  bool f1 = true, f2 = true;
  const double eo = m9_relrms(host_copy(o2, (size_t)N * VD), host_copy(o1, (size_t)N * VD), &f1);
  const double es = m9_relrms(host_copy(S2, S0.size()), host_copy(S1, S0.size()), &f2);
  report("m9 gdn rec (row per 4 threads)", f1 && f2 && eo < 1e-4 && es < 1e-4, "%d tokens: outputs rel RMS %.2e, committed S rel RMS %.2e vs k_pf_gdn_rec", N, eo, es);
  for (float* p : {dcw, ddt, dsa, dnw, dqkv, dz, dab, S1, S2, ring, cb, gb, o1, o2, oraw}) cudaFree(p);
}
// M9 修正 #2 / #4 / #5 の端の場合
// gate/up の int8 化（k_t8_moe の H）だけを回して、hq [n·TOPK][FF/64][T8_AB] を返す。xa は先に byte で埋める（cp.async の末尾・無効な行の検査用）
static std::vector<uint8_t> m9fix_gu(const MoeW& w, const std::vector<float>& lg, const std::vector<float>& x, int n, int ww, int fill) {
  float *dlg = dev_copy(lg), *dx = dev_copy(x), *sel_w;
  int *sel_e, *ecnt, *eoff, *ecur, *elist, *items, *eoff2, *ecur2, *items2; uint8_t *xa, *hq;
  SENKOU_CK(cudaMalloc(&items, pf_items_max(n) * 4)); SENKOU_CK(cudaMalloc(&items2, pf_items_max(n) * 4));
  SENKOU_CK(cudaMalloc(&sel_e, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&sel_w, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&ecnt, NEXP * 4)); SENKOU_CK(cudaMalloc(&eoff, (NEXP + 1) * 4));
  SENKOU_CK(cudaMalloc(&ecur, NEXP * 4)); SENKOU_CK(cudaMalloc(&eoff2, (NEXP + 1) * 4)); SENKOU_CK(cudaMalloc(&ecur2, NEXP * 4)); SENKOU_CK(cudaMalloc(&elist, n * TOPK * 4));
  SENKOU_CK(cudaMalloc(&xa, (size_t)n * (E / 64) * T8_AB)); SENKOU_CK(cudaMalloc(&hq, (size_t)n * TOPK * (FF / 64) * T8_AB));
  SENKOU_CK(cudaMemset(xa, fill, (size_t)n * (E / 64) * T8_AB)); SENKOU_CK(cudaMemset(hq, 0, (size_t)n * TOPK * (FF / 64) * T8_AB));
  SENKOU_CK(cudaMemset(ecnt, 0, NEXP * 4));
  k_pf_route<<<(n + 7) / 8, 256>>>(dlg, n, sel_e, sel_w, ecnt);
  t8_tables(ww, ecnt, sel_e, n, eoff, ecur, items, eoff2, ecur2, items2, elist, 0);
  k_t8_quant<<<(n * (E / 64) + 7) / 8, 256>>>(dx, E, E, n, xa);
  launch_t8_gu(w, ecnt, eoff, elist, items, t8_items_max(n * TOPK, t8_tr(ww)), xa, hq, ww, 0);
  SENKOU_CK(cudaDeviceSynchronize());
  std::vector<uint8_t> h = host_copy(hq, (size_t)n * TOPK * (FF / 64) * T8_AB);
  for (void* p : {(void*)dlg, (void*)dx, (void*)sel_w, (void*)sel_e, (void*)ecnt, (void*)eoff, (void*)ecur, (void*)elist, (void*)items, (void*)eoff2, (void*)ecur2,
                  (void*)items2, (void*)xa, (void*)hq}) cudaFree(p);
  return h;
}
static void test_m9_fix() {
  // #5a: 入力の int8 化。x と x·1e-37（amax ≈ 3e-37 < 127 / FLT_MAX で、前の 127 / amax は Inf）の符号が一致し、倍率が有限
  {
    Rng rng(301);
    const int n = 3, nb = n * (E / 64);
    std::vector<float> x((size_t)n * E), xs(x.size());
    for (auto& v : x) v = rng.gauss();
    for (int i = 0; i < 64; i++) x[(size_t)E + i] = 0.f;  // 全部 0 のブロック
    x[(size_t)E + 64] = 1.f;                              // 1 個だけ 0 でないブロック（他は 0 → 0·Inf の NaN だった）
    for (int i = 65; i < 128; i++) x[(size_t)E + i] = 0.f;
    for (size_t i = 0; i < x.size(); i++) xs[i] = x[i] * 1e-37f;
    // 手で置くブロック（行 2 の先頭）: 前半 amax = 2^-123（≈ 9.4e-38）、値 −2^-124 → −63.5 → −64。後半 amax = 2^-124 → −127。i % 3 == 0 は 0
    const float A = ldexpf(1.f, -123), B = ldexpf(1.f, -124);
    for (int i = 0; i < 64; i++) xs[(size_t)2 * E + i] = i == 0 ? A : (i % 3 == 0) ? 0.f : -B;
    std::vector<std::vector<uint8_t>> h;
    for (const auto* v : {&x, &xs}) {
      float* dx = dev_copy(*v); uint8_t* xa; SENKOU_CK(cudaMalloc(&xa, (size_t)nb * T8_AB));
      k_t8_quant<<<(nb + 7) / 8, 256>>>(dx, E, E, n, xa);
      SENKOU_CK(cudaDeviceSynchronize());
      h.push_back(host_copy(xa, (size_t)nb * T8_AB));
      cudaFree(dx); cudaFree(xa);
    }
    bool fin = true; int big = 0;
    for (int b = 0; b < nb; b++) {
      float2 d; memcpy(&d, &h[1][(size_t)b * T8_AB + 64], 8);
      if (!std::isfinite(d.x) || !std::isfinite(d.y)) fin = false;
      if (b == 2 * (E / 64)) continue;  // 手で置いたブロック（下で見る）
      for (int i = 0; i < 64; i++) big += std::abs((int)(int8_t)h[0][(size_t)b * T8_AB + i] - (int)(int8_t)h[1][(size_t)b * T8_AB + i]) > 1;
    }
    const uint8_t* t = &h[1][(size_t)2 * (E / 64) * T8_AB];
    int cok = (int8_t)t[0] == 127;
    for (int i = 1; i < 64; i++) cok += (int8_t)t[i] == ((i % 3 == 0) ? 0 : i < 32 ? -64 : -127);
    report("m9fix quant tiny amax (input)", fin && big == 0 && cok == 64, "x·1e-37: scales finite %d, codes off by >1 vs x: %d, amax=2^-123 block codes ok %d/64",
           (int)fin, big, cok);
  }
  // #5b / #2: gate/up の int8 化（H）。x を 1e-15 と 1e-21 に縮めると H の amax は 4e-26 と 4e-38（silu は線形域）で、符号はほぼ同じ・倍率は有限。
  // xa を 0x00 と 0xFF で先に埋めても H が同じ（cp.async は無効な行・末尾の空きを読まず 0 で埋める）
  {
    Rng rng(302);
    std::vector<void*> keep;
    const int NE_USE = 16, n = 75;  // 75·TOPK はタイルの倍数でない（無効な行がある）
    MoeW w{};
    w.gate = upload(repack(GT_IQ4_XS, rand_blocks(GT_IQ4_XS, (int64_t)NE_USE * FF, E, rng, 0.05f).data(), (int64_t)NE_USE * FF, E), keep);
    w.up = upload(repack(GT_IQ4_XS, rand_blocks(GT_IQ4_XS, (int64_t)NE_USE * FF, E, rng, 0.05f).data(), (int64_t)NE_USE * FF, E), keep);
    std::vector<float> lg((size_t)n * NEXP), x((size_t)n * E), x1(x.size()), x2(x.size());
    for (int t = 0; t < n; t++)
      for (int e = 0; e < NEXP; e++) lg[(size_t)t * NEXP + e] = e < NE_USE ? rng.gauss() * 2.f : -30.f + rng.sym();
    for (auto& v : x) v = rng.gauss();
    for (size_t i = 0; i < x.size(); i++) { x1[i] = x[i] * 1e-15f; x2[i] = x[i] * 1e-21f; }
    const std::vector<uint8_t> h1 = m9fix_gu(w, lg, x1, n, 4, 0x00), h2 = m9fix_gu(w, lg, x2, n, 4, 0x00), h3 = m9fix_gu(w, lg, x2, n, 4, 0xFF);
    const size_t nbk = (size_t)n * TOPK * (FF / 64);
    bool fin = true; int big = 0; long tot = 0; float smax = 0.f;
    for (size_t b = 0; b < nbk; b++) {
      float2 d; memcpy(&d, &h2[b * T8_AB + 64], 8);
      if (!std::isfinite(d.x) || !std::isfinite(d.y)) fin = false;
      smax = std::max(smax, std::max(d.x, d.y));
      for (int i = 0; i < 64; i++) { big += std::abs((int)(int8_t)h1[b * T8_AB + i] - (int)(int8_t)h2[b * T8_AB + i]) > 2; tot++; }
    }
    const bool same = memcmp(h2.data(), h3.data(), h2.size()) == 0;
    // smax·127 = 最大の amax。< 127 / FLT_MAX（3.7e-37）なら前の 127 / amax が Inf になる領域を通っている
    report("m9fix quant tiny amax (gate/up H)", fin && big * 1000L < tot && smax * 127.f < 3.7e-37f && smax > 0.f,
           "H tiny: scales finite %d, max amax %.2e, codes off by >2 vs x·1e-15 run: %d/%ld", (int)fin, smax * 127.f, big, tot);
    report("m9fix cp.async tail / invalid rows", same, "H identical with act buffer pre-filled 0x00 vs 0xFF: %d (n=%d, %d slots)", (int)same, n, n * TOPK);
    for (void* p : keep) cudaFree(p);
  }
  // #4: GDN の減衰の順。最初のトークンで eg = 0（g = −200）、S0 = 3e38・k > 0 → 前は S·k が Inf で Inf·0 = NaN。
  // eg = 0 なら S0 は消えるので、S0 = 0 の出力と同じになる
  {
    Rng rng(303);
    const int N = 40;
    std::vector<float> cb((size_t)N * QKV), gb((size_t)N * NVH * 2), S0((size_t)NVH * DS * DS, 3e38f), Sz(S0.size(), 0.f);
    for (auto& v : cb) v = rng.gauss() * 0.1f;
    for (int i = 0; i < QKV; i++) cb[i] = 0.5f + fabsf(rng.gauss());  // t = 0 は正の値（S·k = Σ 3e38·k が Inf になる）
    for (int t = 0; t < N; t++)
      for (int h = 0; h < NVH; h++) { gb[((size_t)t * NVH + h) * 2] = t == 0 ? -200.f : -0.1f * rng.uni(); gb[((size_t)t * NVH + h) * 2 + 1] = 0.5f; }
    float *dcb = dev_copy(cb), *dgb = dev_copy(gb), *S1 = dev_copy(S0), *S2 = dev_copy(Sz), *o1, *o2;
    SENKOU_CK(cudaMalloc(&o1, (size_t)N * VD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)N * VD * 4));
    launch_gdn_rec16(S1, dcb, dgb, N, o1, 0);
    launch_gdn_rec16(S2, dcb, dgb, N, o2, 0);
    SENKOU_CK(cudaDeviceSynchronize());
    const std::vector<float> a = host_copy(o1, (size_t)N * VD), b = host_copy(o2, (size_t)N * VD), sa = host_copy(S1, S0.size()), sb = host_copy(S2, S0.size());
    bool fin = true; int nd = 0;
    for (float v : a) fin = fin && std::isfinite(v);
    for (float v : sa) fin = fin && std::isfinite(v);
    for (size_t i = 0; i < a.size(); i++) nd += memcmp(&a[i], &b[i], 4) != 0;
    for (size_t i = 0; i < sa.size(); i++) nd += memcmp(&sa[i], &sb[i], 4) != 0;
    report("m9fix gdn decay before S.k", fin && nd == 0, "S0 = 3e38, eg = 0 at t=0: outputs/S finite %d, values differing from S0 = 0: %d", (int)fin, nd);
    for (float* p : {dcb, dgb, S1, S2, o1, o2}) cudaFree(p);
  }
}
// HC: k_hc_norm16 + run16 + k_hc_act16 + run16（fp16 出力）+ k_hc_mix16 vs M8 の fp32（k_pf_hc_norm + run + act + run + mix）
static void test_m9_hc() {
  Rng rng(100);
  std::vector<void*> keep;
  const int n = 157;
  std::vector<float> wd((size_t)LR * HCD); for (auto& v : wd) v = rng.gauss() * 0.02f;
  QW qd = upload(quantize_q4f(wd.data(), LR, HCD), keep);
  std::vector<float> wu((size_t)HCD * LR); for (auto& v : wu) v = rng.gauss() * 0.05f;
  QW qu = upload(quantize_q4f(wu.data(), HCD, LR), keep);
  std::vector<float> Wi((size_t)HC * HCD), wn(HCD), res((size_t)n * HCD);
  for (auto& v : Wi) v = rng.gauss() * 0.01f;
  for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
  for (auto& v : res) v = rng.gauss() * 3.f;
  std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
  QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
  float *dwn = dev_copy(wn), *dres = dev_copy(res), *xn, *gate, *hcp, *lo, *inj, *mix, *rs, *hcp2, *inj2, *mix2;
  __half *xh, *gate16, *lo16, *mix16;
  SENKOU_CK(cudaMalloc(&xn, (size_t)n * HCD * 4)); SENKOU_CK(cudaMalloc(&gate, (size_t)n * HCD * 4)); SENKOU_CK(cudaMalloc(&hcp, (size_t)n * (LR + HC) * 4));
  SENKOU_CK(cudaMalloc(&lo, (size_t)n * LR * 4)); SENKOU_CK(cudaMalloc(&inj, n * HC * 4)); SENKOU_CK(cudaMalloc(&mix, (size_t)n * E * 4));
  SENKOU_CK(cudaMalloc(&rs, n * HC * 4)); SENKOU_CK(cudaMalloc(&hcp2, (size_t)n * (LR + HC) * 4)); SENKOU_CK(cudaMalloc(&inj2, n * HC * 4)); SENKOU_CK(cudaMalloc(&mix2, (size_t)n * E * 4));
  SENKOU_CK(cudaMalloc(&xh, (size_t)n * HCD * 2)); SENKOU_CK(cudaMalloc(&gate16, (size_t)n * HCD * 2)); SENKOU_CK(cudaMalloc(&lo16, (size_t)n * LR * 2)); SENKOU_CK(cudaMalloc(&mix16, (size_t)n * E * 2));
  PfGemm g; g.init(0); g.alloc((size_t)8 << 20, (size_t)n * HCD);
  k_pf_hc_norm<<<dim3(HC, n), 256>>>(dres, dwn, xn);
  g.run({{&qd, hcp, LR + HC}, {&qi, hcp + LR, LR + HC}}, xn, HCD, HCD, n, 0);
  k_pf_hc_act<<<64, 256>>>(hcp, n, lo, inj);
  g.run({{&qu, gate, HCD}}, lo, LR, LR, n, 0);
  k_pf_hc_mix<<<256, 256>>>(xn, gate, n, mix);
  PfGemm g16; g16.fp16 = true; g16.init(0); g16.alloc((size_t)16 << 20, (size_t)n * HCD);
  k_hc_norm16<<<dim3(HC, n), 256>>>(dres, dwn, rs, xh);
  g16.run16({{&qd, hcp2, LR + HC}, {&qi, hcp2 + LR, LR + HC}}, xh, HCD, n, 0);
  k_hc_act16<<<64, 256>>>(hcp2, n, lo16, inj2);
  g16.run16({{&qu, (float*)gate16, HCD}}, lo16, LR, n, 0, true);
  k_hc_mix16<<<256, 256>>>(xh, gate16, n, mix2, mix16);
  SENKOU_CK(cudaDeviceSynchronize());
  bool f1 = true, f2 = true;
  const double em = m9_relrms(host_copy(mix2, (size_t)n * E), host_copy(mix, (size_t)n * E), &f1);
  const double ei = m9_relrms(host_copy(inj2, (size_t)n * HC), host_copy(inj, (size_t)n * HC), &f2);
  report("m9 hc fused fp16", f1 && f2 && em < 5e-3 && ei < 5e-3, "n=%d: mixed rel RMS %.2e, inject rel RMS %.2e vs M8 fp32 hc", n, em, ei);
  g.release(); g16.release();
  for (void* p : keep) cudaFree(p);
  for (void* p : {(void*)dwn, (void*)dres, (void*)xn, (void*)gate, (void*)hcp, (void*)lo, (void*)inj, (void*)mix, (void*)rs, (void*)hcp2, (void*)inj2, (void*)mix2,
                  (void*)xh, (void*)gate16, (void*)lo16, (void*)mix16}) cudaFree(p);
}
// ---------------------------------------------------------------- 0059: Qwen4-35B-A3B の新しい形式（Q4_K / Q5_K / F16）と合わせたテンソルの切り出し
// ggml-quants.c の dequantize_row_q4_K / q5_K / get_scale_min_k4 をそのまま写した CPU 参照（ggml の ggml-quants.c）。quants.cuh の
// ref_dequant_row とは別に書く（同じ誤りを両方に入れない）。FMA で縮めない（ggml の CPU 版と同じ丸め）
static void m59_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
  else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}
__attribute__((optimize("fp-contract=off"))) static void m59_deq_k(uint32_t type, const uint8_t* x, int k, float* y) {
  const int bs = type == GT_Q4_K ? 144 : 176;
  for (int i = 0; i < k / 256; i++) {
    const uint8_t* b = x + (size_t)i * bs;
    uint16_t h0, h1; memcpy(&h0, b, 2); memcpy(&h1, b + 2, 2);
    const float d = h2f(h0), mn = h2f(h1);
    const uint8_t* scales = b + 4;
    const uint8_t* ql = type == GT_Q4_K ? b + 16 : b + 48;
    const uint8_t* qh = b + 16;  // Q5_K だけ
    int is = 0; uint8_t sc, m, u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      m59_scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = mn * m;
      m59_scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = mn * m;
      if (type == GT_Q4_K) {
        for (int l = 0; l < 32; ++l) *y++ = d1 * (ql[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (ql[l] >> 4) - m2;
      } else {
        for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      }
      ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
  }
}
// 1) Q4_K / Q5_K: CPU の 2 つの参照と GPU の展開がビット単位で同じ、GEMV（T = 1..8）が fp64 の CPU と合う。F16: 読み込みで厳密な F32
static void test_m59_kquant() {
  Rng rng(590);
  for (uint32_t ty : {GT_Q4_K, GT_Q5_K}) {
    for (int K : {E, 512, 256}) {  // 35B の down は K = FF = 512
      std::vector<void*> keep;
      const int rows = 96;
      auto blk = rand_blocks(ty, rows, K, rng);
      const size_t rb = ggml_row_bytes(ty, K);
      std::vector<float> W((size_t)rows * K), Wg((size_t)rows * K);
      int cpu_diff = 0;
      for (int r = 0; r < rows; r++) {
        ref_dequant_row(ty, blk.data() + r * rb, K, W.data() + (size_t)r * K);
        m59_deq_k(ty, blk.data() + r * rb, K, Wg.data() + (size_t)r * K);
      }
      cpu_diff = (int)(memcmp(W.data(), Wg.data(), W.size() * 4) != 0);
      Packed P = repack(ty, blk.data(), rows, K);
      QW w = upload(P, keep);
      float* dy; SENKOU_CK(cudaMalloc(&dy, W.size() * 4)); keep.push_back(dy);
      k_dequant_rows<<<rows, 128>>>(w, rows, dy);
      SENKOU_CK(cudaDeviceSynchronize());
      const bool gpu_exact = memcmp(host_copy(dy, W.size()).data(), W.data(), W.size() * 4) == 0;
      double worst = 0;
      for (int T = 1; T <= 8; T++) {
        std::vector<float> X((size_t)T * K); for (auto& v : X) v = rng.gauss();
        float* dx = dev_copy(X); keep.push_back(dx);
        float* dout; SENKOU_CK(cudaMalloc(&dout, (size_t)T * rows * 4)); keep.push_back(dout);
        Seg sg{}; sg.w = w; sg.y = dout; sg.ldy = rows; sg.op = OP_STORE;
        SegList L = make_seglist({sg}); keep.push_back(L.d);
#ifdef SENKOU_ARCH_35B
        launch_gemv(T, L, dx, K, K, nullptr, 0);
        SENKOU_CK(cudaDeviceSynchronize());
        worst = std::max(worst, rel_err(W, X, host_copy(dout, (size_t)T * rows), rows, K, T));
#else
        (void)L;  // 125B のバイナリは Q4_K / Q5_K の GEMV を実体化しない（展開だけを確かめる）
#endif
      }
      char nm[64]; snprintf(nm, sizeof nm, "m59 %s K=%d", ty == GT_Q4_K ? "Q4_K" : "Q5_K", K);
      report(nm, cpu_diff == 0 && gpu_exact && worst < 1e-4,
             "dequant vs ggml-literal CPU %s, GPU bit-exact %s, gemv T=1..8 max rel err %.2e, %.3f bpw (ggml %.3f)", cpu_diff ? "DIFF" : "same",
             gpu_exact ? "yes" : "NO", worst, 8.0 * P.bytes() / ((double)rows * K), 8.0 * rb / K);
      for (void* p : keep) cudaFree(p);
    }
  }
  {  // F16 → F32（ple_conv1d）。値は fp16 の値そのもの
    const int rows = 4, K = 8 * PLE_DIM;
    auto blk = rand_blocks(GT_F16, rows, K, rng);
    Packed P = repack(GT_F16, blk.data(), rows, K);
    int bad = P.fmt != FMT_F32;
    for (int i = 0; i < rows * K && !bad; i++) {
      uint16_t h; memcpy(&h, blk.data() + 2 * i, 2);
      float f; memcpy(&f, P.q.data() + (size_t)(i / K) * P.q_rs + 4 * (i % K), 4);
      const float hv = h2f(h);
      bad += memcmp(&f, &hv, 4) != 0;
    }
    report("m59 F16 -> F32 at load", bad == 0, "%d x %d: format %s, %d mismatches vs half->float", rows, K, fmt_name(P.fmt), bad);
  }
}
// 2) 合わせたテンソル: Weights::mat_rows（エンジンの読み込みと同じ関数）で行の範囲を切り出し、TO_F32 で inject を値どおりに
static void test_m59_split() {
  Rng rng(591);
  struct C { const char* name; uint32_t ty; int K, a, b; Conv cb; } cs[] = {
    {"blk.0.attn_qkv_gate.weight", GT_Q5_K, E, QKV, VD, AS_IS}, {"blk.0.ssm_beta_alpha.weight", GT_Q8_0, E, NVH, NVH, AS_IS},
    {"blk.3.hc_attn_down_inject.weight", GT_Q8_0, HCD, LR, HC, TO_F32}, {"blk.40.hc_ffn_down_inject.weight", GT_Q5_K, HCD, LR, HC, TO_F32},
  };
  int bad = 0; std::string info;
  for (auto& c : cs) {
    const int rows = c.a + c.b;
    auto blk = rand_blocks(c.ty, rows, c.K, rng);
    const size_t rb = ggml_row_bytes(c.ty, c.K);
    gguf::File g;
    gguf::Tensor t; t.name = c.name; t.ne[0] = c.K; t.ne[1] = rows; t.nd = 2; t.type = c.ty; t.data = blk.data(); t.nbytes = rb * rows;
    g.tensors[t.name] = t;
    Weights Wt; Wt.A.dry = true;
    Wt.mat_rows(g, c.name, c.K, rows, 0, c.a, Weights::FM_GEMV); Wt.mat_rows(g, c.name, c.K, rows, c.a, c.b, Weights::FM_GEMV, c.cb);
    const size_t need = Wt.A.off + 1024;
    Wt.A = Arena{}; Wt.A.dry = false; Wt.A.size = need; SENKOU_CK(cudaMalloc((void**)&Wt.A.base, need));
    QW qa = Wt.mat_rows(g, c.name, c.K, rows, 0, c.a, Weights::FM_GEMV);
    QW qb = Wt.mat_rows(g, c.name, c.K, rows, c.a, c.b, Weights::FM_GEMV, c.cb);
    std::vector<float> want((size_t)rows * c.K);
    for (int r = 0; r < rows; r++) ref_dequant_row(c.ty, blk.data() + r * rb, c.K, want.data() + (size_t)r * c.K);
    float* dy; SENKOU_CK(cudaMalloc(&dy, want.size() * 4));
    k_dequant_rows<<<std::min(c.a, 1024), 128>>>(qa, c.a, dy);
    k_dequant_rows<<<c.b, 128>>>(qb, c.b, dy + (size_t)c.a * c.K);
    SENKOU_CK(cudaDeviceSynchronize());
    const int d = memcmp(host_copy(dy, want.size()).data(), want.data(), want.size() * 4) != 0;
    const bool fmt_ok = qa.fmt == fmt_of_ggml(c.ty) && qb.fmt == (c.cb == TO_F32 ? FMT_F32 : fmt_of_ggml(c.ty)) && qa.rows == c.a && qb.rows == c.b;
    bad += d || !fmt_ok;
    char x[160]; snprintf(x, sizeof x, " %s[%d|%d %s/%s]%s", strchr(c.name + 4, '.') + 1, c.a, c.b, fmt_name(qa.fmt), fmt_name(qb.fmt), d || !fmt_ok ? "NG" : "");
    info += x;
    cudaFree(dy); cudaFree(Wt.A.base);
  }
  report("m59 fused tensor split (mat_rows)", bad == 0, "bit-exact rows:%s", info.c_str());
}
#ifdef SENKOU_ARCH_35B
// 3) 35B で使う 2 形式の組（T = 1..8、fp64 の CPU と）: GDN の proj（Q5_K + Q8_0、--dense-q4 なら Q4F + Q8_0）、PLE（BF16 + BF16）、
// 内蔵 MTP（Q5_K + BF16 の indexer、Q5_K、F32 のルーター + Q5_K の共有 gate/up）
struct GemvPairCase { const char* n; uint32_t a, b; int K, ra, rb; bool q4a; };
static void gemv_pair_check(const char* tag, const GemvPairCase* pcs, int npc, Rng& rng);
static void test_m59_pairs() {
  Rng rng(592);
  const GemvPairCase pcs[] = {
    {"Q5_K+Q8_0 (gdn proj)", GT_Q5_K, GT_Q8_0, E, 300, 64, false}, {"Q4F+Q8_0 (gdn proj q4)", 0, GT_Q8_0, E, 300, 64, true},
    {"BF16+BF16 (ple)", GT_BF16, GT_BF16, E, 260, 0, false}, {"Q5_K+BF16 (mtp attn)", GT_Q5_K, GT_BF16, E, 300, 160, false},
    {"Q5_K+F32", GT_Q5_K, GT_F32, E, 200, 4, false}, {"F32+Q5_K (mtp router)", GT_F32, GT_Q5_K, E, 257, 128, false},
    {"Q5_K (mtp out)", GT_Q5_K, GT_Q5_K, VD, 200, 0, false}, {"Q4_K", GT_Q4_K, GT_Q4_K, FF, 300, 0, false},
    // 0060: RadixArk の BF16（--dense-q8 の router_sh = BF16 のルーター + Q8_0 の共有 gate/up、Q8_0 + BF16 の gdn proj）
    {"BF16+Q8_0 (hf router_sh q8)", GT_BF16, GT_Q8_0, E, 257, 128, false}, {"Q8_0+BF16 (hf gdn proj q8)", GT_Q8_0, GT_BF16, E, 300, 64, false},
  };
  gemv_pair_check("m59", pcs, (int)std::size(pcs), rng);
}
// 2 つの形式を 1 本の SegList にした GEMV（T = 1..8）を CPU（fp64）と比べる。組が gemv_pair_supported でなければ FAIL
static void gemv_pair_check(const char* tag, const GemvPairCase* pcs, int npc, Rng& rng) {
  for (int ip = 0; ip < npc; ip++) {
    const GemvPairCase& pc = pcs[ip];
    std::vector<void*> keep;
    std::vector<float> Wa((size_t)pc.ra * pc.K), Wb((size_t)pc.rb * pc.K);
    QW wa{}, wb{};
    if (pc.q4a) {
      std::vector<float> src(Wa.size()); for (auto& v : src) v = rng.gauss() * 0.02f;
      Packed P = quantize_q4f(src.data(), pc.ra, pc.K); wa = upload(P, keep);
      for (int r = 0; r < pc.ra; r++) ref_dequant_q4f_row(P, r, Wa.data() + (size_t)r * pc.K);
    } else {
      auto ba = rand_blocks(pc.a, pc.ra, pc.K, rng); wa = upload(repack(pc.a, ba.data(), pc.ra, pc.K), keep);
      for (int r = 0; r < pc.ra; r++) ref_dequant_row(pc.a, ba.data() + r * ggml_row_bytes(pc.a, pc.K), pc.K, Wa.data() + (size_t)r * pc.K);
    }
    if (pc.rb) {
      auto bb = rand_blocks(pc.b, pc.rb, pc.K, rng); wb = upload(repack(pc.b, bb.data(), pc.rb, pc.K), keep);
      for (int r = 0; r < pc.rb; r++) ref_dequant_row(pc.b, bb.data() + r * ggml_row_bytes(pc.b, pc.K), pc.K, Wb.data() + (size_t)r * pc.K);
    }
    const int rows = pc.ra + pc.rb;
    std::vector<float> W(Wa); W.insert(W.end(), Wb.begin(), Wb.end());
    double worst = 0;
    bool sup = gemv_pair_supported(wa.fmt, pc.rb ? wb.fmt : wa.fmt);
    for (int T = 1; T <= 8 && sup; T++) {
      std::vector<float> X((size_t)T * pc.K); for (auto& v : X) v = rng.gauss();
      float* dx = dev_copy(X); keep.push_back(dx);
      float* dout; SENKOU_CK(cudaMalloc(&dout, (size_t)T * rows * 4)); keep.push_back(dout);
      SENKOU_CK(cudaMemset(dout, 0xFF, (size_t)T * rows * 4));
      Seg s0{}; s0.w = wa; s0.y = dout; s0.ldy = rows; s0.op = OP_STORE;
      Seg s1{}; s1.w = wb; s1.y = dout + pc.ra; s1.ldy = rows; s1.op = OP_STORE;
      SegList L = pc.rb ? make_seglist({s0, s1}) : make_seglist({s0}); keep.push_back(L.d);
      launch_gemv(T, L, dx, pc.K, pc.K, nullptr, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      worst = std::max(worst, rel_err(W, X, host_copy(dout, (size_t)T * rows), rows, pc.K, T));
    }
    char nm[96]; snprintf(nm, sizeof nm, "%s gemv pair %s", tag, pc.n);
    report(nm, sup && worst < 1e-4, "K=%d rows %d+%d, supported %s, T=1..8 max rel err %.2e vs CPU (fp64)", pc.K, pc.ra, pc.rb, sup ? "yes" : "NO", worst);
    for (void* p : keep) cudaFree(p);
  }
}
// 4) hc（35B: 本体は down Q8_0 + inject F32・up Q6_K、内蔵 MTP は down Q5_K + inject F32・up Q5_K）。hc_pre + hc_mix の mixed を fp64 の CPU と
static void test_m59_hc_one(uint32_t DT, uint32_t UT, uint64_t seed, const char* tag = "m59") {
  Rng rng(seed);
  std::vector<void*> keep;
  auto bd = rand_blocks(DT, LR, HCD, rng, 0.5f), bu = rand_blocks(UT, HCD, LR, rng, 1.f);
  std::vector<float> Wd((size_t)LR * HCD), Wu((size_t)HCD * LR), Wi((size_t)HC * HCD), wn(HCD);
  for (int r = 0; r < LR; r++) ref_dequant_row(DT, bd.data() + r * ggml_row_bytes(DT, HCD), HCD, &Wd[(size_t)r * HCD]);
  for (int r = 0; r < HCD; r++) ref_dequant_row(UT, bu.data() + r * ggml_row_bytes(UT, LR), LR, &Wu[(size_t)r * LR]);
  for (auto& v : Wi) v = rng.gauss() * 0.01f;
  for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
  QW qd = upload(repack(DT, bd.data(), LR, HCD), keep), qu = upload(repack(UT, bu.data(), HCD, LR), keep);
  std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
  QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
  float* dwn = dev_copy(wn); keep.push_back(dwn);
  float *dres, *drs, *dlo, *dinj, *dmix;
  SENKOU_CK(cudaMalloc(&dres, (size_t)TMAX * HCD * 4)); SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4));
  SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4));
  for (void* p : {(void*)dres, (void*)drs, (void*)dlo, (void*)dinj, (void*)dmix}) keep.push_back(p);
  double worst_mix = 0, worst_inj = 0;
  const bool sup = hc_pre_pair_supported(qd.fmt, FMT_F32) && hc_up_supported(qu.fmt);
  for (int T = 1; T <= 8 && sup; T++) {
    std::vector<float> res((size_t)T * HCD); for (auto& v : res) v = rng.gauss() * 3.f;
    SENKOU_CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    Seg s0{}, s1{};
    s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
    s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
    SegList pre = make_seglist({s0, s1}); keep.push_back(pre.d);
    hc_run(T, pre, dres, dwn, drs, qu, dlo, dinj, dmix);
    SENKOU_CK(cudaDeviceSynchronize());
    std::vector<float> mixg = host_copy(dmix, (size_t)T * E), injg = host_copy(dinj, (size_t)T * HC);
    for (int t = 0; t < T; t++) {
      std::vector<float> xn(HCD), lo(LR), gate(HCD);
      for (int c = 0; c < HC; c++) {
        double ss = 0; for (int n = 0; n < E; n++) ss += (double)res[(size_t)t * HCD + c * E + n] * res[(size_t)t * HCD + c * E + n];
        const float sc2 = 1.0f / sqrtf((float)(ss / E) + EPS);
        for (int n = 0; n < E; n++) xn[c * E + n] = (res[(size_t)t * HCD + c * E + n] * sc2) * wn[c * E + n];
      }
      for (int r = 0; r < LR; r++) { double s = 0; for (int k = 0; k < HCD; k++) s += (double)Wd[(size_t)r * HCD + k] * xn[k];
                                     const float v = (float)s * 0.25f; lo[r] = v / (1.f + expf(-v)); }
      for (int r = 0; r < HC; r++) { double s = 0, a = 0; for (int k = 0; k < HCD; k++) { s += (double)Wi[(size_t)r * HCD + k] * xn[k]; a += fabs((double)Wi[(size_t)r * HCD + k] * xn[k]); }
                                     worst_inj = std::max(worst_inj, fabs(s - injg[t * HC + r]) / (a + 1e-30)); }
      for (int r = 0; r < HCD; r++) { double s = 0; for (int k = 0; k < LR; k++) s += (double)Wu[(size_t)r * LR + k] * lo[k]; gate[r] = (float)s; }
      for (int n = 0; n < E; n++) {
        float m = 0.f;
        for (int c = 0; c < HC; c++) m = c == 0 ? xn[n] / (1.f + expf(-gate[n])) : m + xn[c * E + n] / (1.f + expf(-gate[c * E + n]));
        double l1 = 0; for (int c = 0; c < HC; c++) l1 += fabs(xn[c * E + n]) * 0.25;
        worst_mix = std::max(worst_mix, (double)fabsf(m * 0.25f - mixg[(size_t)t * E + n]) / (l1 + 1e-30));
      }
    }
  }
  char nm[96]; snprintf(nm, sizeof nm, "%s hc down %s + inject F32, up %s", tag, fmt_name(qd.fmt), fmt_name(qu.fmt));
  report(nm, sup && worst_mix < 1e-4 && worst_inj < 1e-5, "T=1..8 mixed max err / L1 %.2e, inject %.2e vs CPU (fp64)", worst_mix, worst_inj);
  for (void* p : keep) cudaFree(p);
}
static void test_m59_hc() {
  test_m59_hc_one(GT_Q8_0, GT_Q6_K, 593);
  test_m59_hc_one(GT_Q5_K, GT_Q5_K, 594);
}
// 0067: S = 1 の hc（k_hc_pre_s / k_hc_mix_s。--exact でないときの既定）。1) CPU（fp64）と T = 1..8（0068 Phase 3A で T ≤ 8 が新しいカーネル）、
// 2) 前のカーネルと直接（inject F32 4 行 / inject なし = 出力層の hc の形、T = 1..8、mixed / lo / inject / rs）、3) CUDA Graph の中で 20 回同じ値、
// 4) 行ごとに T = 1 とビット単位で同じ
// 0068 Phase 3A 調べる用: 0067 / Phase 2 の k_hc_pre_s（T ≤ 4）の写し。今の k_hc_pre_s と出力（part・rs）がビット単位で同じか
template <int F, int T>
__global__ void __launch_bounds__(HCS_NW * 32) k_hc_pre_s_p2(const HcPreArgs a) {
  constexpr int NT = HCS_NW * 32, LD4 = E / 4, NQ = LD4 / NT;
  constexpr int RB = F == FMT_BF16 ? E * 2 : E;  // ストリーム 1 本ぶんの行の q のバイト
  constexpr int NJ = RB / 512;                   // レーンの 16 B の読みの数
  static_assert(LD4 % NT == 0 && RB % 512 == 0 && (E * 4) % 512 == 0 && T <= 4, "k_hc_pre_s_p2 の形");
  __shared__ float4 xs[T * LD4];
  __shared__ float red[HCS_NW][T];
  __shared__ float rsv[T];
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
  // 前処理: res のストリーム c を読み、二乗和 → 倍率 rs → (x·rs)·wn を共有メモリへ（式は前と同じ、足す順だけ違う）
  const float* res = a.res + (size_t)c * E;
  float4 v[T][NQ], wn4[NQ];
#pragma unroll
  for (int b = 0; b < NQ; b++) {
    const int q = threadIdx.x + NT * b;
    wn4[b] = ldg4f(a.wn + (size_t)c * E + 4 * q);
#pragma unroll
    for (int t = 0; t < T; t++) v[t][b] = *(const float4*)(res + (size_t)t * HCD + 4 * q);
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
    float ss = 0.f;
#pragma unroll
    for (int b = 0; b < NQ; b++) ss += v[t][b].x * v[t][b].x + v[t][b].y * v[t][b].y + v[t][b].z * v[t][b].z + v[t][b].w * v[t][b].w;
    ss = warp_sum(ss);
    if (lane == 0) red[wid][t] = ss;
  }
  __syncthreads();
  if (threadIdx.x < T) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < HCS_NW; i++) s += red[i][threadIdx.x];
    const float rr = 1.0f / sqrtf(s / (float)E + EPS);
    rsv[threadIdx.x] = rr;
    if (blockIdx.x == 0 && a.rs_out) a.rs_out[threadIdx.x * HC + c] = rr;
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < NQ; b++) {
    const int q = threadIdx.x + NT * b;
    const float4 wn = wn4[b];
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float s = rsv[t];
      const float4 x = v[t][b];
      xs[t * LD4 + hcs_sw(q)] = make_float4((x.x * s) * wn.x, (x.y * s) * wn.y, (x.z * s) * wn.z, (x.w * s) * wn.w);
    }
  }
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
  if (f1) {
    constexpr int QPJ = F == FMT_BF16 ? 2 : 4;  // 16 B の要素の float4 の数
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int q0 = QPJ * (lane + 32 * j);
#pragma unroll
      for (int t = 0; t < T; t++) hcs_dot16<F>(wv[j], F == FMT_Q8_0 ? dq[j] : 0.f, xs + t * LD4, q0, acc[t]);
    }
  } else {  // F32 の inject（1 命令 512 B = float4 32 個）
    const float* p = (const float*)(w.q + r * (size_t)w.q_rs) + (size_t)c * E + 4 * lane;
    constexpr int NJF = E / 128;
#pragma unroll 4
    for (int j = 0; j < NJF; j++) {
      const float4 wf = ldg4f(p + 128 * j);
#pragma unroll
      for (int t = 0; t < T; t++) {
        const float4 x = xs[t * LD4 + hcs_sw(lane + 32 * j)];
        float s = acc[t];
        s = fmaf(wf.x, x.x, s); s = fmaf(wf.y, x.y, s); s = fmaf(wf.z, x.z, s); s = fmaf(wf.w, x.w, s);
        acc[t] = s;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = warp_sum(acc[t]);
  if (ok && lane < T) {
    float o = acc[0];
#pragma unroll
    for (int t = 1; t < T; t++) if (lane == t) o = acc[t];
    a.part[((size_t)c * TMAX + lane) * HC_PART_LD + gr] = o;
  }
}
static void test_hcps_p2() {
  for (uint32_t ty : {GT_BF16, GT_Q8_0}) {
    Rng rng(691 + ty);
    std::vector<void*> keep;
    auto bd = rand_blocks(ty, LR, HCD, rng, 0.5f);
    QW qd = upload(repack(ty, bd.data(), LR, HCD), keep);
    std::vector<float> Wi((size_t)HC * HCD), wn(HCD), res((size_t)TMAX * HCD);
    for (auto& v : Wi) v = rng.gauss() * 0.01f;
    for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
    for (auto& v : res) v = rng.gauss() * 3.f;
    std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
    QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
    float* dwn = dev_copy(wn); keep.push_back(dwn);
    float* dres = dev_copy(res); keep.push_back(dres);
    const size_t np = (size_t)HC * TMAX * HC_PART_LD;
    float *drs, *dpart; SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dpart, np * 4)); keep.push_back(drs); keep.push_back(dpart);
    Seg s0{}, s1{};
    s0.w = qd; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC; s1.w = qi; s1.op = OP_STORE;
    SegList pre = make_seglist({s0, s1}); keep.push_back(pre.d);
    HcPreArgs a{pre.d, pre.n, pre.rows, pre.split, dres, dwn, drs, dpart};
    const dim3 grid((pre.rows + HCS_NW - 1) / HCS_NW, HC);
    int diffs = 0, n = 0;
    for (int T = 1; T <= 4; T++) {
      std::vector<float> o[2];
      for (int v = 0; v < 2; v++) {
        SENKOU_CK(cudaMemset(dpart, 0, np * 4)); SENKOU_CK(cudaMemset(drs, 0, TMAX * HC * 4));
#define SENKOU_HP2(TV) if (T == TV) { if (ty == GT_BF16) { if (v) k_hc_pre_s<FMT_BF16, TV><<<grid, HCS_NW * 32>>>(a); else k_hc_pre_s_p2<FMT_BF16, TV><<<grid, HCS_NW * 32>>>(a); } \
                                  else { if (v) k_hc_pre_s<FMT_Q8_0, TV><<<grid, HCS_NW * 32>>>(a); else k_hc_pre_s_p2<FMT_Q8_0, TV><<<grid, HCS_NW * 32>>>(a); } }
        SENKOU_HP2(1) SENKOU_HP2(2) SENKOU_HP2(3) SENKOU_HP2(4)
#undef SENKOU_HP2
        SENKOU_CK(cudaDeviceSynchronize());
        o[v] = host_copy(dpart, np); auto r = host_copy(drs, (size_t)TMAX * HC); o[v].insert(o[v].end(), r.begin(), r.end());
      }
      for (size_t k = 0; k < o[0].size(); k++) { n++; diffs += memcmp(&o[0][k], &o[1][k], 4) != 0; }
    }
    char nm[96]; snprintf(nm, sizeof nm, "hcps_p2 %s k_hc_pre_s == 0067 (T=1..4)", ty == GT_BF16 ? "BF16" : "Q8_0");
    report(nm, diffs == 0, "%d / %d values differ bitwise", diffs, n);
    for (void* p : keep) cudaFree(p);
  }
}
static void test_m67_hc() {
  const int sv = hc_s_flag();
  hc_s_flag() = 1;
  hcps_tmax_now() = 8;  // 0068 Phase 3A: decode のラウンドと同じ（T = 5..8 も k_hc_pre_s）
  test_m59_hc_one(GT_BF16, GT_BF16, 671, "m67 hc_s");
  test_m59_hc_one(GT_Q8_0, GT_Q8_0, 672, "m67 hc_s");
  for (uint32_t ty : {GT_BF16, GT_Q8_0}) {
    Rng rng(673 + ty);
    std::vector<void*> keep;
    auto bd = rand_blocks(ty, LR, HCD, rng, 0.5f), bu = rand_blocks(ty, HCD, LR, rng, 1.f);
    QW qd = upload(repack(ty, bd.data(), LR, HCD), keep), qu = upload(repack(ty, bu.data(), HCD, LR), keep);
    std::vector<float> Wi((size_t)HC * HCD), wn(HCD), res((size_t)TMAX * HCD);
    for (auto& v : Wi) v = rng.gauss() * 0.01f;
    for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
    for (auto& v : res) v = rng.gauss() * 3.f;
    std::vector<uint8_t> wib(Wi.size() * 4); memcpy(wib.data(), Wi.data(), wib.size());
    QW qi = upload(repack(GT_F32, wib.data(), HC, HCD), keep);
    float* dwn = dev_copy(wn); keep.push_back(dwn);
    float* dres = dev_copy(res); keep.push_back(dres);
    float *drs, *dlo, *dinj, *dmix;
    SENKOU_CK(cudaMalloc(&drs, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dlo, TMAX * LR * 4)); SENKOU_CK(cudaMalloc(&dinj, TMAX * HC * 4)); SENKOU_CK(cudaMalloc(&dmix, (size_t)TMAX * E * 4));
    for (void* p : {(void*)drs, (void*)dlo, (void*)dinj, (void*)dmix}) keep.push_back(p);
    double worst = 0; int ngd = 0, nrow = 0, nrow_bad = 0, n_rs = 0, n_rs_bad = 0;
    for (int inj = 0; inj < 2; inj++) {
      Seg s0{}, s1{};
      s0.w = qd; s0.y = dlo; s0.ldy = LR; s0.op = OP_SILU_SCALE; s0.alpha = 1.0f / HC;
      s1.w = qi; s1.y = dinj; s1.ldy = HC; s1.op = OP_STORE;
      SegList pre = inj ? make_seglist({s0, s1}) : make_seglist({s0}); keep.push_back(pre.d);
      for (int T = 1; T <= 8; T++) {  // 0068 Phase 3A: T ≤ 8
        auto run = [&](int flag, int TT = 0, int t0 = 0) {
          if (!TT) TT = T;
          hc_s_flag() = flag;
          SENKOU_CK(cudaMemset(dinj, 0, TMAX * HC * 4));
          hc_run(TT, pre, dres + (size_t)t0 * HCD, dwn, drs, qu, dlo, dinj, dmix);
          SENKOU_CK(cudaDeviceSynchronize());
          std::vector<float> o = host_copy(dmix, (size_t)TT * E), l = host_copy(dlo, (size_t)TT * LR), i = host_copy(dinj, (size_t)TT * HC), r = host_copy(drs, (size_t)TT * HC);
          o.insert(o.end(), l.begin(), l.end()); o.insert(o.end(), i.begin(), i.end()); o.insert(o.end(), r.begin(), r.end());
          return o;
        };
        const auto a = run(0), b = run(1);
        double mx = 0, md = 0;
        for (size_t k = 0; k < a.size(); k++) { mx = std::max(mx, (double)fabsf(a[k])); md = std::max(md, (double)fabsf(a[k] - b[k])); }
        worst = std::max(worst, md / (mx + 1e-30));
        // 5) 0068 Phase 3A: BF16 の k_hc_mix_s2（reduce-scatter）を全 T で使ったときと、k_hc_mix_s / k_hc_mix_sc とがビット単位で同じ
        if (ty == GT_BF16) {
          const int kf = hcms_rs_flag();
          hcms_rs_flag() = 1; const auto x2 = run(1);
          hcms_rs_flag() = 99; const auto x0 = run(1);
          hcms_rs_flag() = kf;
          n_rs++; n_rs_bad += memcmp(x2.data(), x0.data(), x0.size() * 4) != 0;
        }
        // 4) 0068 Phase 3A: 行 t の値（mixed / lo / inject / rs）が T = 1 で行 t だけを回したときとビット単位で同じ（投機の T で列が変わらない）
        for (int t = 0; t < T; t++) {
          const auto one = run(1, 1, t);
          const size_t offs[4] = {0, (size_t)T * E, (size_t)T * (E + LR), (size_t)T * (E + LR + HC)}, n1[4] = {(size_t)E, (size_t)LR, (size_t)HC, (size_t)HC};
          size_t o1 = 0; bool same = true;
          for (int q = 0; q < 4; q++) { same &= memcmp(b.data() + offs[q] + (size_t)t * n1[q], one.data() + o1, n1[q] * 4) == 0; o1 += n1[q]; }
          nrow++; nrow_bad += !same;
        }
        // 3) グラフの中で 20 回（同じ値）
        hc_s_flag() = 1;
        cudaStream_t st; SENKOU_CK(cudaStreamCreate(&st));
        cudaGraph_t g; cudaGraphExec_t ge;
        SENKOU_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_hc_pre(T, pre, dres, dwn, drs, g_hpart, st);
        launch_hc_mix(T, qu, pre, g_hpart, dlo, dinj, dres, drs, dwn, dmix, st);
        SENKOU_CK(cudaStreamEndCapture(st, &g));
        SENKOU_CK(cudaGraphInstantiate(&ge, g, 0));
        for (int it = 0; it < 20; it++) {
          SENKOU_CK(cudaMemset(dmix, 0, (size_t)TMAX * E * 4));
          SENKOU_CK(cudaGraphLaunch(ge, st)); SENKOU_CK(cudaStreamSynchronize(st));
          const std::vector<float> m = host_copy(dmix, (size_t)T * E);
          if (memcmp(m.data(), b.data(), m.size() * 4) != 0) ngd++;
        }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
      }
    }
    char nm[96]; snprintf(nm, sizeof nm, "m67 hc_s %s == previous hc (rounding)", ty == GT_BF16 ? "BF16" : "Q8_0");
    report(nm, worst < 2e-6 && ngd == 0 && nrow_bad == 0 && n_rs_bad == 0,
           "inject F32 / none x T=1..8: max |diff| / max |value| %.2e, graph x20 diffs %d, rows != T=1 run %d/%d, mix_s2 != mix_s/sc %d/%d",
           worst, ngd, nrow_bad, nrow, n_rs_bad, n_rs);
    for (void* p : keep) cudaFree(p);
  }
  hc_s_flag() = sv;
  hcps_tmax_now() = 4;
}
#endif
// ---------------------------------------------------------------- 0060: RadixArk NVFP4 / HF BF16 / FP8 PLE
// 1) FP8-E4M3 と E2M1 の値: CPU（fp8e4m3_f、表）と GPU（fp8e4m3_dev、e2m1_lut4）を、仕様の式から直接作った値と全符号で比べる
__global__ void k_m60_codes(float* f8, float* f8h, float* e2) {
  const int b = threadIdx.x;
  f8[b] = fp8e4m3_dev((uint32_t)b);
  f8h[b] = fp8e4m3_dev((uint32_t)b, 0x1p119f);
  if (b < 16) e2[b] = (float)((int)byte_of(e2m1_lut4((uint32_t)b), 0) - 128) * 0.5f;
}
static void test_m60_codes() {
  float *d1, *d2, *d3;
  SENKOU_CK(cudaMalloc(&d1, 256 * 4)); SENKOU_CK(cudaMalloc(&d2, 256 * 4)); SENKOU_CK(cudaMalloc(&d3, 16 * 4));
  k_m60_codes<<<1, 256>>>(d1, d2, d3);
  SENKOU_CK(cudaDeviceSynchronize());
  const auto g1 = host_copy(d1, 256), g2 = host_copy(d2, 256), g3 = host_copy(d3, 16);
  int bad = 0, n = 0, nan_bad = 0;
  for (int b = 0; b < 256; b++) {
    if ((b & 0x7F) == 0x7F) {  // Codex #8: NaN の 2 符号は CPU も GPU も NaN（前は GPU が 480 を返していた）
      nan_bad += !(std::isnan(fp8e4m3_f((uint8_t)b)) && std::isnan(g1[b]) && std::isnan(g2[b]) && hf::fp8_is_nan((uint8_t)b));
      continue;
    }
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const double v = (s ? -1.0 : 1.0) * (e == 0 ? m / 8.0 * pow(2.0, -6) : (1.0 + m / 8.0) * pow(2.0, e - 7));  // OCP E4M3: bias 7、非正規数 2^-6·m/8
    const float c = fp8e4m3_f((uint8_t)b);
    bad += (double)c != v || g1[b] != c || (double)g2[b] != v * 0.5;
    n++;
  }
  int bad2 = 0;
  const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  for (int q = 0; q < 16; q++) bad2 += fabs(e2m1_f(q)) != mag[q & 7] || (q >= 8 && q != 8 && e2m1_f(q) >= 0) || g3[q] != (q & 8 ? -mag[q & 7] : mag[q & 7]);
  report("m60 FP8-E4M3 / E2M1 codes", bad == 0 && bad2 == 0 && nan_bad == 0, "%d fp8 codes (CPU, GPU, GPU x0.5) %d mismatches; NaN 0x7F/0xFF not NaN: %d; 16 e2m1 codes %d mismatches; 448 = %g, min sub = %g",
         n, bad, nan_bad, bad2, fp8e4m3_f(0x7E), fp8e4m3_f(0x01));
  cudaFree(d1); cudaFree(d2); cudaFree(d3);
}
// 2) NVFP4 の展開: ref_dequant_row と、HF の並び（U8 [N, K/2]、F8 [N, K/16]、scale2）から仕様どおりに書いた値がビット単位で同じ。
//    GPU の展開（Dec<FMT_NVFP4>）も同じ。DecI（int8 の 2e と 16 要素ごとの倍率）の積が値と合う
__global__ void k_m60_deci(QW w, int rows, float* y) {
  const int r = blockIdx.x, c = threadIdx.x;  // 1 スレッド = 1 チャンク
  if (c >= w.K / 32) return;
  Dec<FMT_NVFP4> d; d.load(w, (size_t)r, c);
  for (int g = 0; g < 4; g++) {
    uint32_t w0, w1; DecI<FMT_NVFP4>::get(d, g, w0, w1, tabs_global());
    const float sc = DecI<FMT_NVFP4>::sc(d, g >> 1);
    for (int k = 0; k < 4; k++) {
      y[(size_t)r * w.K + c * 32 + g * 8 + k] = (float)(int8_t)byte_of(w0, k) * sc;
      y[(size_t)r * w.K + c * 32 + g * 8 + 4 + k] = (float)(int8_t)byte_of(w1, k) * sc;
    }
  }
}
__attribute__((optimize("fp-contract=off"))) static float m60_lit(const uint8_t* w, const uint8_t* sc, float s2, int k) {
  static const float t[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  const int nib = (w[k / 2] >> (4 * (k % 2))) & 15;
  const uint8_t b = sc[k / 16];
  const int e = (b >> 3) & 15, m = b & 7;
  const float f = (float)((b >> 7) ? -1.0 : 1.0) * (float)(e == 0 ? ldexp((double)m, -9) : ldexp(8.0 + m, e - 10));
  const float a = t[nib] * f;
  return a * s2;
}
static void test_m60_nvfp4() {
  Rng rng(600);
  for (int K : {E, 512, 256}) {
    std::vector<void*> keep;
    const int rows = 96;
    // HF の並びで作り、hf::Builder と同じ詰め方（スーパーブロックごとに qs 128 | sc 16、行末に scale2）で行にする
    std::vector<uint8_t> W8((size_t)rows * K / 2), S8((size_t)rows * K / 16);
    for (auto& b : W8) b = (uint8_t)rng.u32();
    for (auto& b : S8) { b = (uint8_t)rng.u32(); if ((b & 0x7F) == 0x7F) b ^= 1; }  // NaN 以外の全符号・非正規数を含む
    std::vector<float> s2(rows); for (auto& v : s2) v = 1e-3f * (0.5f + rng.uni());
    const size_t rb = ggml_row_bytes(GT_NVFP4, K);
    std::vector<uint8_t> blk(rb * rows);
    for (int r = 0; r < rows; r++) {
      for (int b = 0; b < K / 256; b++) {
        memcpy(&blk[r * rb + b * 144], &W8[(size_t)r * K / 2 + b * 128], 128);
        memcpy(&blk[r * rb + b * 144 + 128], &S8[(size_t)r * K / 16 + b * 16], 16);
      }
      memcpy(&blk[r * rb + (K / 256) * 144], &s2[r], 4);
    }
    std::vector<float> W((size_t)rows * K), L((size_t)rows * K);
    for (int r = 0; r < rows; r++) {
      ref_dequant_row(GT_NVFP4, &blk[r * rb], K, &W[(size_t)r * K]);
      for (int k = 0; k < K; k++) L[(size_t)r * K + k] = m60_lit(&W8[(size_t)r * K / 2], &S8[(size_t)r * K / 16], s2[r], k);
    }
    const bool cpu_same = memcmp(W.data(), L.data(), W.size() * 4) == 0;
    Packed P = repack(GT_NVFP4, blk.data(), rows, K);
    QW w = upload(P, keep);
    float* dy; SENKOU_CK(cudaMalloc(&dy, W.size() * 4)); keep.push_back(dy);
    k_dequant_rows<<<rows, 128>>>(w, rows, dy);
    SENKOU_CK(cudaDeviceSynchronize());
    // ±0 だけは別扱い（E2M1 の符号 8 と FP8 の 0x80 は −0。GPU の表は +0 を返す。値としては同じで、内積も変わらない）
    int nbits = 0, nszero = 0;
    {
      const auto yg = host_copy(dy, W.size());
      for (size_t i = 0; i < W.size(); i++) {
        if (memcmp(&yg[i], &W[i], 4) == 0) continue;
        if (yg[i] == 0.f && W[i] == 0.f) nszero++; else nbits++;
      }
    }
    const bool gpu_exact = nbits == 0;
    k_m60_deci<<<rows, K / 32>>>(w, rows, dy);
    SENKOU_CK(cudaDeviceSynchronize());
    const auto yi = host_copy(dy, W.size());
    double di = 0;
    for (size_t i = 0; i < W.size(); i++) di = std::max(di, (double)fabsf(yi[i] - W[i]) / (fabsf(W[i]) + 1e-30f) * (W[i] != 0.f));
    int zero_bad = 0; for (size_t i = 0; i < W.size(); i++) zero_bad += (W[i] == 0.f) != (yi[i] == 0.f);
    char nm[64]; snprintf(nm, sizeof nm, "m60 NVFP4 K=%d", K);
    report(nm, cpu_same && gpu_exact && di < 1e-6 && zero_bad == 0, "CPU vs spec literal %s, GPU bit-exact %s (%d differ, %d are -0 vs +0), int8 2e x scale rel err %.1e, %.3f bpw (q %d B/row + scale2)",
           cpu_same ? "same" : "DIFF", gpu_exact ? "yes" : "NO", nbits, nszero, di, 8.0 * P.bytes() / ((double)rows * K), P.q_rs);
    for (void* p : keep) cudaFree(p);
  }
}
// 3) hf::Builder の組み立て（合成の safetensors のテンソル。値の生のビットで比べる）:
//    GDN の v ヘッドの並べ替え（GGUF の [p][k][d] = HF の [k][p][d]、p < NVH/NKH、k < NKH）、norm の +1（linear_attn.norm は +1 しない）、
//    ssm_a = −exp(A_log)、index_qk_proj の分割、mtp の gate_up の分割と eh_proj の連結、NVFP4 の行の詰め方
static void test_m60_builder() {
  const int Es = 8;  // 行の長さ（小さく）
  const int NKs = NKH, NVs = NVH, PP = NVs / NKs, hd = DS;
  std::deque<std::vector<uint8_t>> mem;
  gguf::File f;
  hf::Model& S = hf::attach(f);  // Codex #4: モデルごとの状態（f と一緒に放す）
  Rng rng(601);
  auto put = [&](const std::string& n, const char* dt, std::vector<int64_t> sh, size_t esz) -> std::vector<uint8_t>& {
    int64_t ne = 1; for (auto d : sh) ne *= d;
    mem.emplace_back((size_t)ne * esz);
    auto& v = mem.back();
    for (auto& b : v) b = (uint8_t)rng.u32();
    if (std::string(dt) == "BF16") for (size_t i = 0; i < v.size(); i += 2) v[i + 1] &= 0x3F;  // 有限で小さな値（指数を抑える）
    hf::sts::Tensor t; t.name = n; t.dtype = dt; t.shape = sh; t.data = v.data(); t.bytes = v.size();
    S.S.t[n] = t;
    return v;
  };
  const std::string h = "t.layers.0.";
  const int64_t QKc = 2LL * NKs * hd, QKVc = QKc + (int64_t)NVs * hd, VDc = (int64_t)NVs * hd;
  auto& qkv = put(h + "linear_attn.in_proj_qkv.weight", "BF16", {QKVc, Es}, 2);
  auto& z = put(h + "linear_attn.in_proj_z.weight", "BF16", {VDc, Es}, 2);
  auto& bb = put(h + "linear_attn.in_proj_b.weight", "BF16", {NVs, Es}, 2);
  auto& aa = put(h + "linear_attn.in_proj_a.weight", "BF16", {NVs, Es}, 2);
  auto& op = put(h + "linear_attn.out_proj.weight", "BF16", {Es, VDc}, 2);
  auto& cv = put(h + "linear_attn.conv1d.weight", "BF16", {QKVc, 1, 4}, 2);
  auto& dt = put(h + "linear_attn.dt_bias", "BF16", {NVs}, 2);
  auto& al = put(h + "linear_attn.A_log", "BF16", {NVs}, 2);
  auto& nn = put(h + "linear_attn.norm.weight", "BF16", {hd}, 2);
  hf::Builder B{f, S.S, NKs, NVs, hd, hd};
  B.gdn("blk.0.", h, Es);
  std::vector<uint8_t> keep;
  auto bytes = [&](const char* n) { keep.clear(); const uint8_t* p = hf::data_of(f.t(n), keep); return std::vector<uint8_t>(p, p + f.t(n).nbytes); };
  // HF の v ヘッド番号（[k][p] の並び）を GGUF の位置（[p][k]）から
  std::vector<int> hfh(NVs);
  for (int p = 0; p < PP; p++) for (int k = 0; k < NKs; k++) hfh[p * NKs + k] = k * PP + p;
  int bad = 0;
  auto row_eq = [&](const std::vector<uint8_t>& g, int64_t gr, const std::vector<uint8_t>& src, int64_t sr, int64_t rl) { return memcmp(&g[gr * rl], &src[sr * rl], rl) == 0; };
  { auto g = bytes("blk.0.attn_qkv.weight");
    for (int64_t r = 0; r < QKc; r++) bad += !row_eq(g, r, qkv, r, Es * 2);
    for (int j = 0; j < NVs; j++) for (int d = 0; d < hd; d++) bad += !row_eq(g, QKc + j * hd + d, qkv, QKc + hfh[j] * hd + d, Es * 2); }
  { auto g = bytes("blk.0.attn_gate.weight"); for (int j = 0; j < NVs; j++) for (int d = 0; d < hd; d++) bad += !row_eq(g, j * hd + d, z, hfh[j] * hd + d, Es * 2); }
  { auto g = bytes("blk.0.ssm_beta.weight"); for (int j = 0; j < NVs; j++) bad += !row_eq(g, j, bb, hfh[j], Es * 2); }
  { auto g = bytes("blk.0.ssm_alpha.weight"); for (int j = 0; j < NVs; j++) bad += !row_eq(g, j, aa, hfh[j], Es * 2); }
  { auto g = bytes("blk.0.ssm_out.weight");
    for (int r = 0; r < Es; r++) for (int j = 0; j < NVs; j++) bad += memcmp(&g[((size_t)r * VDc + j * hd) * 2], &op[((size_t)r * VDc + hfh[j] * hd) * 2], hd * 2) != 0; }
  { auto g = bytes("blk.0.ssm_conv1d.weight");
    for (int64_t c = 0; c < QKc; c++) bad += !row_eq(g, c, cv, c, 8);
    for (int j = 0; j < NVs; j++) for (int d = 0; d < hd; d++) bad += !row_eq(g, QKc + j * hd + d, cv, QKc + hfh[j] * hd + d, 8); }
  int bad_v = 0;
  { auto g = bytes("blk.0.ssm_dt.bias"); for (int j = 0; j < NVs; j++) bad_v += ((float*)g.data())[j] != hf::bf(dt.data(), hfh[j]); }
  { auto g = bytes("blk.0.ssm_a"); for (int j = 0; j < NVs; j++) bad_v += ((float*)g.data())[j] != -expf(hf::bf(al.data(), hfh[j])); }
  { auto g = bytes("blk.0.ssm_norm.weight"); for (int i = 0; i < hd; i++) bad_v += ((float*)g.data())[i] != hf::bf(nn.data(), i); }
  // norm の +1、index_qk_proj の分割（attn）
  const std::string ha = "t.layers.3.";
  auto& qn = put(ha + "self_attn.q_norm.weight", "BF16", {HD}, 2);
  put(ha + "self_attn.k_norm.weight", "BF16", {HD}, 2);
  for (const char* x : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
    const bool o = !strcmp(x, "o_proj");
    put(ha + "self_attn." + x + ".weight", "BF16", o ? std::vector<int64_t>{Es, (int64_t)NH * HD} : std::vector<int64_t>{!strcmp(x, "q_proj") ? (int64_t)NH * 2 * HD : (int64_t)NKV * HD, Es}, 2);
  }
  auto& iqk = put(ha + "self_attn.indexer.index_qk_proj.weight", "BF16", {(IDX_H + 1) * IDX_D, Es}, 2);
  put(ha + "self_attn.indexer.q_layernorm.weight", "BF16", {IDX_D}, 2);
  put(ha + "self_attn.indexer.k_layernorm.weight", "BF16", {IDX_D}, 2);
  B.attn("blk.3.", ha, Es, NH, NKV, HD, IDX_H, IDX_D);
  { auto g = bytes("blk.3.attn_q_norm.weight"); for (int i = 0; i < HD; i++) bad_v += ((float*)g.data())[i] != 1.0f + hf::bf(qn.data(), i); }
  { auto g = bytes("blk.3.indexer.q_proj.weight"); bad += memcmp(g.data(), iqk.data(), (size_t)IDX_H * IDX_D * Es * 2) != 0; }
  { auto g = bytes("blk.3.indexer.k_proj.weight"); bad += memcmp(g.data(), &iqk[(size_t)IDX_H * IDX_D * Es * 2], (size_t)IDX_D * Es * 2) != 0; }
  // MTP: gate_up の分割、eh_proj の連結
  const int NEs = 4, FFs = 3;
  auto& gu = put("m.experts.gate_up_proj", "BF16", {NEs, 2 * FFs, Es}, 2);
  put("m.experts.down_proj", "BF16", {NEs, Es, FFs}, 2);
  B.mtp_experts("blk.9.", "m.experts.", NEs, FFs, Es);
  { auto g = bytes("blk.9.ffn_gate_exps.weight"), u = bytes("blk.9.ffn_up_exps.weight");
    for (int e = 0; e < NEs; e++) for (int r = 0; r < FFs; r++) { bad += !row_eq(g, e * FFs + r, gu, e * 2 * FFs + r, Es * 2); bad += !row_eq(u, e * FFs + r, gu, e * 2 * FFs + FFs + r, Es * 2); } }
  auto& fe = put("m.fc_embedding.weight", "BF16", {Es, Es}, 2);
  auto& fh = put("m.fc_hidden.weight", "BF16", {Es, Es}, 2);
  B.eh_proj("blk.9.nextn.eh_proj.weight", "m.fc_embedding.weight", "m.fc_hidden.weight", Es);
  { auto g = bytes("blk.9.nextn.eh_proj.weight");
    for (int r = 0; r < Es; r++) { bad += memcmp(&g[(size_t)r * 4 * Es], &fe[(size_t)r * 2 * Es], Es * 2) != 0; bad += memcmp(&g[(size_t)r * 4 * Es + 2 * Es], &fh[(size_t)r * 2 * Es], Es * 2) != 0; } }
  // NVFP4 の experts（K = 512、N = 5 行、エキスパート 3 個）: ref_dequant_row の値 = 仕様の式
  int bad_q = 0;
  {
    const int NEq = 3, N = 5, K = 512;
    std::vector<std::vector<uint8_t>*> w8(NEq), s8(NEq); std::vector<float> s2(NEq);
    for (int e = 0; e < NEq; e++) {
      const std::string p = "q.mlp.experts." + std::to_string(e) + ".down_proj.";
      w8[e] = &put(p + "weight", "U8", {N, K / 2}, 1);
      s8[e] = &put(p + "weight_scale", "F8_E4M3", {N, K / 16}, 1);
      for (auto& b : *s8[e]) if ((b & 0x7F) == 0x7F) b ^= 1;
      s2[e] = 1e-3f * (e + 1);
      memcpy(put(p + "weight_scale_2", "F32", {}, 4).data(), &s2[e], 4);
    }
    B.nvfp4_exps("blk.9.ffn_down_exps.weight", "q.", "down", NEq, N, K);
    auto g = bytes("blk.9.ffn_down_exps.weight");
    const size_t rb = ggml_row_bytes(GT_NVFP4, K);
    std::vector<float> y(K);
    for (int e = 0; e < NEq; e++)
      for (int n = 0; n < N; n++) {
        ref_dequant_row(GT_NVFP4, &g[((size_t)e * N + n) * rb], K, y.data());
        for (int k = 0; k < K; k++) { const float v = m60_lit(&(*w8[e])[(size_t)n * K / 2], &(*s8[e])[(size_t)n * K / 16], s2[e], k); bad_q += memcmp(&y[k], &v, 4) != 0; }
      }
  }
  report("m60 HF builder (perm/+1/split/concat)", bad == 0 && bad_v == 0 && bad_q == 0,
         "GDN v-head perm + qkv/z/a/b/out/conv, index_qk split, gate_up split, eh_proj concat: %d row mismatches; norm+1 / dt / -exp(A_log): %d; NVFP4 rows: %d", bad, bad_v, bad_q);
}
// 4) FP8 PLE: hf::PleFp8 の表（lut[b] = fp8(b)·scale）が fp32 で厳密（fp8 · scale を fp64 で計算した値と同じ）、行の引き方（シャード r / rows_per）
static void test_m60_ple() {
  hf::PleFp8 T;
  T.scale = 0.005126953125f;  // RadixArk の weight_scale（21 / 4096）
  T.dim = 4; T.rows_per = 3;
  std::vector<std::vector<uint8_t>> parts(3, std::vector<uint8_t>(12));
  for (int s = 0; s < 3; s++) { for (int i = 0; i < 12; i++) parts[s][i] = (uint8_t)(s * 16 + i); T.parts.push_back(parts[s].data()); }
  for (int i = 0; i < 256; i++) T.lut[i] = fp8e4m3_f((uint8_t)i) * T.scale;
  int bad = 0;
  for (int b = 0; b < 256; b++) { if ((b & 0x7F) == 0x7F) continue; bad += (double)T.lut[b] != (double)fp8e4m3_f((uint8_t)b) * (double)T.scale; }
  int bad_r = 0;
  for (int r = 0; r < 9; r++) bad_r += T.row(r) != parts[r / 3].data() + (r % 3) * 4;
  report("m60 FP8 PLE table", bad == 0 && bad_r == 0, "lut = fp8*scale exact in fp32: %d mismatches; row -> shard r / rows_per: %d", bad, bad_r);
}
// 0060: 追加トークンの CONTROL の判定（llama.cpp の does_token_look_special と同じ。GGUF は fim 6 個も CONTROL）
static void test_m60_vocab() {
  const char* yes[] = {"<|im_end|>", "<|fim_prefix|>", "<|file_sep|>", "<pad>", "<unused3>", "<\xef\xbd\x9c" "a\xef\xbd\x9c>"};
  const char* no[] = {"<think>", "</think>", "<tool_call>", "<|im_end", "im_end|>", "<|", "abc"};
  int bad = 0;
  for (auto s : yes) bad += !hf::looks_special(s);
  for (auto s : no) bad += hf::looks_special(s);
  report("m60 vocab control rule", bad == 0, "%d mismatches of %zu cases", bad, std::size(yes) + std::size(no));
}
static void test_m60() {
  test_m60_vocab();
  test_m60_codes();
  test_m60_nvfp4();
  test_m60_builder();
  test_m60_ple();
#ifdef SENKOU_ARCH_35B
  test_moe_one(GT_NVFP4, GT_NVFP4, GT_BF16, GT_BF16, true, 602, false);  // RadixArk の本体（routed NVFP4、共有 BF16）
  test_moe_one(GT_BF16, GT_BF16, GT_BF16, GT_BF16, true, 603, false);    // HF の MTP（全部 BF16）
  test_moe_one(GT_NVFP4, GT_NVFP4, GT_Q8_0, GT_Q8_0, true, 605, false);  // --dense-q8（共有エキスパートが Q8_0）
  test_m59_hc_one(GT_BF16, GT_BF16, 604);                                // hc（down BF16 + inject F32、up BF16）
#endif
}
// ---------------------------------------------------------------- 0069: 公式 FP8 / BF16 と Unsloth の全グレード
namespace cdx { static int child(const std::function<void()>& fn); }
// FP8-E4M3 の値を仕様の式から（符号 1、指数 4（bias 7）、仮数 3。指数 0 は非正規数 m·2^-9。0x7F / 0xFF は NaN で呼ばない）
static double m69_e4m3(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  const double v = e == 0 ? m * ldexp(1.0, -9) : (1.0 + m / 8.0) * ldexp(1.0, e - 7);
  return s ? -v : v;
}
// 1) 参照のデコード（ref_dequant_row）を仕様の式と比べる。FP8_B128: 値 = fp8 · 倍率（fp32 の積 1 回）。
//    Q5_1（ggml の dequantize_row_q5_1）: 要素 j（< 16）は qs[j] の下位 4 bit + qh の bit j、要素 j + 16 は qs[j] の上位 4 bit + qh の bit j + 16、値 = x·d + m
static void test_m69_ref() {
  Rng rng(6901);
  int bad8 = 0, bad8lut = 0;
  for (int b = 0; b < 256; b++) { if ((b & 0x7F) == 0x7F) continue; bad8lut += (double)fp8e4m3_f((uint8_t)b) != m69_e4m3((uint8_t)b); }
  {
    const int K = 512, rows = 7;
    auto blk = rand_blocks(GT_FP8_B128, rows, K, rng);
    std::vector<float> y(K);
    for (int r = 0; r < rows; r++) {
      const uint8_t* R = blk.data() + (size_t)r * ggml_row_bytes(GT_FP8_B128, K);
      ref_dequant_row(GT_FP8_B128, R, K, y.data());
      for (int k = 0; k < K; k++) {
        float s; memcpy(&s, R + (k / 128) * 132 + 128, 4);
        const float v = (float)m69_e4m3(R[(k / 128) * 132 + k % 128]) * s;
        bad8 += memcmp(&v, &y[k], 4) != 0;
      }
    }
  }
  int bad5 = 0;
  {
    const int K = 256, rows = 9;
    auto blk = rand_blocks(GT_Q5_1, rows, K, rng);
    std::vector<float> y(K);
    for (int r = 0; r < rows; r++) {
      const uint8_t* R = blk.data() + (size_t)r * ggml_row_bytes(GT_Q5_1, K);
      ref_dequant_row(GT_Q5_1, R, K, y.data());
      for (int k = 0; k < K; k++) {
        const uint8_t* B = R + (k / 32) * 24;
        const int j = k % 32;
        uint16_t dh, mh; memcpy(&dh, B, 2); memcpy(&mh, B + 2, 2);
        uint32_t qh; memcpy(&qh, B + 4, 4);
        const int lo = j < 16 ? (B[8 + j] & 15) : (B[8 + j - 16] >> 4);
        const int x = lo | (int)(((qh >> j) & 1) << 4);
        const double v = (double)x * (double)h2f(dh) + (double)h2f(mh);  // 積は fp32 で厳密（5 bit × fp16 の 11 bit）、和の丸めは 1 回
        bad5 += (double)y[k] != (double)(float)v;
      }
    }
  }
  report("m69 ref dequant FP8_B128 / Q5_1", bad8 == 0 && bad8lut == 0 && bad5 == 0,
         "e4m3 lut vs spec %d, FP8_B128 rows vs fp8*scale %d, Q5_1 rows vs ggml spec %d mismatches", bad8lut, bad8, bad5);
}
// 2) FP8_B128 の GPU のデコード（Dec::get8）が参照とビット単位で同じ、GEMV（T = 1, 4, 8）が CPU（fp64）と一致
#ifdef SENKOU_ARCH_35B
static void test_m69_fp8_gemv() {
  Rng rng(6902);
  for (int K : {2048, 512}) {
    const int rows = 300;
    std::vector<void*> keep;
    auto blk = rand_blocks(GT_FP8_B128, rows, K, rng);
    const size_t rb = ggml_row_bytes(GT_FP8_B128, K);
    std::vector<float> W((size_t)rows * K);
    for (int r = 0; r < rows; r++) ref_dequant_row(GT_FP8_B128, blk.data() + r * rb, K, W.data() + (size_t)r * K);
    Packed P = repack(GT_FP8_B128, blk.data(), rows, K);
    QW w = upload(P, keep);
    float* dy; SENKOU_CK(cudaMalloc(&dy, W.size() * 4)); keep.push_back(dy);
    k_dequant_rows<<<std::min(rows, 1024), 128>>>(w, rows, dy);
    SENKOU_CK(cudaDeviceSynchronize());
    const bool bitexact = memcmp(host_copy(dy, W.size()).data(), W.data(), W.size() * 4) == 0;
    double worst = 0;
    for (int T : {1, 4, 8}) {
      std::vector<float> X((size_t)T * K); for (auto& v : X) v = rng.gauss();
      float* dx = dev_copy(X); keep.push_back(dx);
      float* dout; SENKOU_CK(cudaMalloc(&dout, (size_t)T * rows * 4)); keep.push_back(dout);
      Seg s{}; s.w = w; s.y = dout; s.ldy = rows; s.op = OP_STORE;
      SegList L = make_seglist({s}); keep.push_back(L.d);
      launch_gemv(T, L, dx, K, K, nullptr, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      worst = std::max(worst, rel_err(W, X, host_copy(dout, (size_t)T * rows), rows, K, T));
    }
    char nm[64]; snprintf(nm, sizeof nm, "m69 gemv FP8_B128 K=%d", K);
    report(nm, worst < 1e-4 && bitexact && P.q_rs % 16 == 0, "T=1,4,8 max rel err %.2e, dequant bit-exact %s, row q %d B + scale %d x fp32, %.3f bpw", worst,
           bitexact ? "yes" : "NO", P.q_rs, P.d_rs / 2, 8.0 * (P.q_rs + P.aux_rs + 2.0 * P.d_rs) / K);
    for (void* p : keep) cudaFree(p);
  }
}
#endif
// 3) PLE: BF16 の表（PleFp8 の esz = 2）の行の引き方と値、weight_scale（F32 [1] / BF16 [1]）の読み込み
static void test_m69_ple() {
  hf::PleFp8 T;
  T.dim = 4; T.rows_per = 3; T.esz = 2; T.scale = 1.f;
  std::vector<std::vector<uint8_t>> parts(3, std::vector<uint8_t>(3 * 4 * 2));
  Rng rng(6903);
  for (int s = 0; s < 3; s++) { for (auto& b : parts[s]) b = (uint8_t)rng.u32(); for (size_t i = 1; i < parts[s].size(); i += 2) parts[s][i] &= 0x3F; T.parts.push_back(parts[s].data()); }
  int bad_r = 0;
  for (int r = 0; r < 9; r++) bad_r += T.row(r) != parts[r / 3].data() + (r % 3) * 8;
  bad_r += T.row_bytes() != 8;
  // 大きい表（1 シャード 2^20 行）の行の値 = bf16 のまま（PleTable::embed の BF16 の経路が読む形）
  int bad_v = 0;
  {
    hf::PleFp8 one; one.dim = 4; one.rows_per = 1 << 20; one.esz = 2;
    std::vector<uint8_t> big((size_t)one.rows_per * 8);
    for (size_t i = 0; i < big.size(); i += 2) { const float x = 0.25f * (float)((i / 2) % 13) - 1.5f; uint32_t u; memcpy(&u, &x, 4); const uint16_t h = (uint16_t)(u >> 16); memcpy(&big[i], &h, 2); }
    one.parts.push_back(big.data());
    for (int64_t r : {0LL, 5LL, 777LL, (long long)one.rows_per - 1}) {
      const uint8_t* p = one.row(r);
      for (int i = 0; i < 4; i++) { const float v = bf2f(rd16(p + 2 * i)); const float ex = 0.25f * (float)((r * 4 + i) % 13) - 1.5f; bad_v += v != ex; }
    }
  }
  auto mk = [](const char* dt, std::vector<int64_t> sh, const void* d, size_t n) { hf::sts::Tensor t; t.name = "x.weight_scale"; t.dtype = dt; t.shape = sh; t.data = (const uint8_t*)d; t.bytes = n; return t; };
  const float f32v = 0.005126953125f; const uint16_t bf16v = 0x3C00;  // bf16 0x3C00 = 2^-7 = 0.0078125
  int bad_s = 0;
  bad_s += hf::read_scalar_scale(mk("F32", {1}, &f32v, 4)) != f32v;
  bad_s += hf::read_scalar_scale(mk("BF16", {1}, &bf16v, 2)) != 0.0078125f;
  // 形・型が違えば止まる（子プロセスで）
  const int rc1 = cdx::child([&]() { const float x[2] = {1.f, 2.f}; hf::read_scalar_scale(mk("F32", {2}, x, 8)); });
  const int rc2 = cdx::child([&]() { const uint8_t x = 0x38; hf::read_scalar_scale(mk("F8_E4M3", {1}, &x, 1)); });
  report("m69 PLE BF16 table / scalar scale", bad_r == 0 && bad_v == 0 && bad_s == 0 && rc1 != 0 && rc2 != 0,
         "row -> shard / bytes %d, bf16 values %d, scale F32/BF16 %d mismatches; bad shape / dtype exit %d / %d", bad_r, bad_v, bad_s, rc1, rc2);
}
// 4) HF の routed experts の判別と組み立て: 公式 FP8（エキスパートごと、weight_scale_inv [N/128, K/128]）→ GT_FP8_B128 の行の値 =
//    fp8 · scale_inv[n/128][k/128]。公式 BF16（experts.gate_up_proj の融合 3D）→ gate = 行 0..FF−1、up = FF..2FF−1
static void test_m69_builder() {
  std::deque<std::vector<uint8_t>> mem;
  gguf::File f;
  hf::Model& S = hf::attach(f);
  Rng rng(6904);
  auto put = [&](const std::string& n, const char* dt, std::vector<int64_t> sh, size_t esz) -> std::vector<uint8_t>& {
    int64_t ne = 1; for (auto d : sh) ne *= d;
    mem.emplace_back((size_t)ne * esz);
    auto& v = mem.back();
    for (auto& b : v) b = (uint8_t)rng.u32();
    if (std::string(dt) == "BF16") for (size_t i = 0; i < v.size(); i += 2) v[i + 1] &= 0x3F;
    if (std::string(dt) == "F8_E4M3") for (auto& b : v) if ((b & 0x7F) == 0x7F) b ^= 1;
    if (std::string(dt) == "F32") for (size_t i = 0; i < v.size(); i += 4) { const float x = 1e-3f * (1.f + rng.uni()); memcpy(&v[i], &x, 4); }
    hf::sts::Tensor t; t.name = n; t.dtype = dt; t.shape = sh; t.data = v.data(); t.bytes = v.size();
    S.S.t[n] = t;
    return v;
  };
  hf::Builder B{f, S.S, NKH, NVH, DS, DS};
  std::vector<uint8_t> keep;
  auto bytes = [&](const char* n) { keep.clear(); const uint8_t* p = hf::data_of(f.t(n), keep); return std::vector<uint8_t>(p, p + f.t(n).nbytes); };
  int bad = 0;
  const int NEs = 3, FFs = 256, Es = 384;  // 128 の倍数（FP8 の 128×128 のブロック）、行のブロックは 2〜3 個
  std::vector<std::vector<uint8_t>*> w[3], si[3];
  const char* proj[3] = {"gate", "up", "down"};
  for (int e = 0; e < NEs; e++)
    for (int p = 0; p < 3; p++) {
      const int64_t N = p == 2 ? Es : FFs, K = p == 2 ? FFs : Es;
      const std::string pre = "f.mlp.experts." + std::to_string(e) + "." + proj[p] + "_proj.";
      w[p].push_back(&put(pre + "weight", "F8_E4M3", {N, K}, 1));
      si[p].push_back(&put(pre + "weight_scale_inv", "F32", {N / 128, K / 128}, 4));
    }
  const char* fmt8 = B.routed_experts("blk.5.", "f.", NEs, FFs, Es);
  const char* gn[3] = {"blk.5.ffn_gate_exps.weight", "blk.5.ffn_up_exps.weight", "blk.5.ffn_down_exps.weight"};
  for (int p = 0; p < 3; p++) {
    const int64_t N = p == 2 ? Es : FFs, K = p == 2 ? FFs : Es;
    bad += f.t(gn[p]).type != GT_FP8_B128;
    auto g = bytes(gn[p]);
    const size_t rb = ggml_row_bytes(GT_FP8_B128, (int)K);
    std::vector<float> y(K);
    for (int e = 0; e < NEs; e++)
      for (int64_t n = 0; n < N; n++) {
        ref_dequant_row(GT_FP8_B128, &g[((size_t)e * N + n) * rb], (int)K, y.data());
        for (int64_t k = 0; k < K; k++) {
          float s; memcpy(&s, &(*si[p][e])[((size_t)(n / 128) * (K / 128) + k / 128) * 4], 4);
          const float v = (float)m69_e4m3((*w[p][e])[(size_t)n * K + k]) * s;
          bad += memcmp(&v, &y[k], 4) != 0;
        }
      }
  }
  // BF16 の融合（公式 BF16 の本体と MTP、RadixArk の MTP）
  auto& gu = put("b.mlp.experts.gate_up_proj", "BF16", {NEs, 2 * FFs, Es}, 2);
  put("b.mlp.experts.down_proj", "BF16", {NEs, Es, FFs}, 2);
  const char* fmtb = B.routed_experts("blk.6.", "b.", NEs, FFs, Es);
  int bad_b = 0;
  { auto g = bytes("blk.6.ffn_gate_exps.weight"), u = bytes("blk.6.ffn_up_exps.weight");
    for (int e = 0; e < NEs; e++) for (int r = 0; r < FFs; r++) {
      bad_b += memcmp(&g[((size_t)e * FFs + r) * Es * 2], &gu[((size_t)e * 2 * FFs + r) * Es * 2], Es * 2) != 0;
      bad_b += memcmp(&u[((size_t)e * FFs + r) * Es * 2], &gu[((size_t)e * 2 * FFs + FFs + r) * Es * 2], Es * 2) != 0; } }
  // FP8 の NaN の重みは止まる
  const int rc = cdx::child([&]() {
    (*w[0][1])[77] = 0x7F;
    hf::Builder B2{f, S.S, NKH, NVH, DS, DS};
    B2.routed_experts("blk.7.", "f.", NEs, FFs, Es);
    std::vector<uint8_t> k2; hf::data_of(f.t("blk.7.ffn_gate_exps.weight"), k2);
  });
  report("m69 HF routed experts (FP8 per-expert / BF16 fused)", bad == 0 && bad_b == 0 && !strcmp(fmt8, "FP8_B128") && !strcmp(fmtb, "BF16") && rc != 0,
         "FP8 rows vs fp8*scale_inv[n/128][k/128]: %d mismatches (%s); BF16 gate_up split: %d (%s); NaN weight exit %d", bad, fmt8, bad_b, fmtb, rc);
}
static void test_m69() {
  test_m69_ref();
  test_m69_ple();
  test_m69_builder();
#ifdef SENKOU_ARCH_35B
  test_m69_fp8_gemv();  // FP8_B128 の GEMV は 35B のビルドだけ（125B の gemv_dispatch には無い）
  {
    Rng rng(6905);
    const GemvPairCase pcs[] = {
      {"Q6_K+Q8_0 (UD-Q5_K_M qkv_gate + beta/alpha)", GT_Q6_K, GT_Q8_0, E, 300, 64, false},
      {"Q4_K+Q8_0", GT_Q4_K, GT_Q8_0, E, 300, 64, false}, {"Q4_K+BF16", GT_Q4_K, GT_BF16, E, 300, 160, false},
      {"F32+BF16 (Q8_K_XL / BF16 router_sh)", GT_F32, GT_BF16, E, 257, 128, false},
      {"Q6_K+Q6_K (UD-Q5_K_* mtp)", GT_Q6_K, GT_Q6_K, E, 300, 160, false}, {"F32+Q6_K (UD-Q5_K_* mtp router)", GT_F32, GT_Q6_K, E, 257, 128, false},
    };
    gemv_pair_check("m69", pcs, (int)std::size(pcs), rng);
  }
  // decode の MoE（CPU の fp32 参照）: routed / 共有の組はグレードの実際の組
  test_moe_one(GT_FP8_B128, GT_FP8_B128, GT_BF16, GT_BF16, true, 6910, false);  // 公式 FP8（共有 BF16）
  test_moe_one(GT_FP8_B128, GT_FP8_B128, GT_Q8_0, GT_Q8_0, true, 6911, false);  // 公式 FP8 + --dense-q8
  test_moe_one(GT_Q4_K, GT_Q5_K, GT_Q8_0, GT_Q8_0, true, 6912, false);          // UD-IQ4_NL〜UD-Q5_K_S の Q4_K の層
  test_moe_one(GT_Q6_K, GT_Q6_K, GT_Q8_0, GT_Q8_0, true, 6913, false);          // UD-Q5_K_XL〜UD-Q6_K_XL
  test_moe_one(GT_Q6_K, GT_Q6_K, GT_Q6_K, GT_Q6_K, true, 6914, false);          // UD-Q5_K_* の内蔵 MTP
  test_moe_one(GT_Q8_0, GT_Q8_0, GT_BF16, GT_BF16, true, 6915, false);          // UD-Q8_K_XL
  test_moe_one(GT_IQ4_XS, GT_Q6_K, GT_Q8_0, GT_Q8_0, true, 6916, false);        // UD-Q5_K_S の IQ4_XS の層（down Q6_K）
  test_moe_one(GT_BF16, GT_BF16, GT_Q8_0, GT_Q8_0, true, 6917, false);          // BF16 + --dense-q8
  test_moe_one(GT_IQ4_XS, GT_IQ4_XS, GT_Q8_0, GT_Q8_0, true, 6918, false);      // down IQ4_XS
  test_moe_one(GT_Q5_K, GT_Q6_K, GT_Q8_0, 0, true, 6919, false);                // 共有の down が Q4F（.senkoucal）
  // prefill（SIMT fp32 / tc fp16 と decode の一致、t8 int8 と fp32 SIMT）
  for (auto pr : {std::pair<uint32_t, uint32_t>{GT_Q4_K, GT_Q6_K}, {GT_Q6_K, GT_Q6_K}, {GT_FP8_B128, GT_FP8_B128}, {GT_IQ4_XS, GT_IQ4_XS}, {GT_Q4_K, GT_Q5_K}}) {
    test_m8b_moe_one(pr.first, pr.second, 6920 + pr.first, false);
    test_m8b_moe_one(pr.first, pr.second, 6920 + pr.first, true);
    const float dns = pr.second == GT_IQ4_XS ? 0.1f / 256 : 0.1f;  // IQ4_XS の down: 実モデル並みの |w| に（0.1 のままだと fp16 の part が飽和）
    test_m9_moe_one(pr.first, pr.second, 6940 + pr.first, 300, 4, dns);
    test_m9_moe_one(pr.first, pr.second, 6960 + pr.first, 600, 2, dns);
  }
  // hc（UD-Q5_K_* の内蔵 MTP: down Q6_K + inject F32、up Q6_K。Q4_K は将来のグレード用）
  test_m59_hc_one(GT_Q6_K, GT_Q6_K, 6980, "m69");
  test_m59_hc_one(GT_Q4_K, GT_Q4_K, 6981, "m69");
  test_m59_hc_one(GT_Q8_0, GT_Q4_K, 6982, "m69");
#endif
}
static void test_m59() {
  test_m59_kquant();
  test_m59_split();
#ifdef SENKOU_ARCH_35B
  test_m59_pairs();
  test_m59_hc();
#endif
}

// ---------------------------------------------------------------- 0061: Q3F（3.25 bpw）
static void test_m61_codec() {
  Rng rng(6101);
  // (a) 符号・u8・s から詰めて CPU の式で戻すと、要素ごとに (s·u8)·L[q] と同じ（ビット面の並び q3f_bit の確認）
  {
    const int K = 640, nc = K / 32;
    std::vector<uint8_t> codes(K), u8(nc), q(12 * nc), aux(nc); uint16_t d[2];
    int bad = 0;
    for (int it = 0; it < 200; it++) {
      for (auto& c : codes) c = (uint8_t)(rng.u32() & 7);
      for (auto& u : u8) u = (uint8_t)(1 + rng.u32() % 255);
      const float sr = 1e-6f * (0.1f + rng.uni());
      pack_q3f_row(codes.data(), u8.data(), sr, K, q.data(), aux.data(), d);
      std::vector<float> y(K), y2(K);
      ref_dequant_q3f_row(q.data(), aux.data(), d, K, y.data());
      std::vector<uint8_t> row(ggml_row_bytes(GT_Q3F, K));
      memcpy(row.data(), q.data(), q.size()); memcpy(row.data() + q.size(), aux.data(), nc); memcpy(row.data() + 13 * nc, &sr, 4);
      ref_dequant_row(GT_Q3F, row.data(), K, y2.data());
      for (int i = 0; i < K; i++) {
        const float want = q3f_val(sr, u8[i / 32], codes[i]);
        bad += memcmp(&y[i], &want, 4) != 0 || memcmp(&y2[i], &want, 4) != 0;
      }
    }
    report("m61 q3f pack/unpack", bad == 0, "200 rows x 640: %d mismatches (planes, u8, row fp32; ref_dequant_row(GT_Q3F) same)", bad);
  }
  // (b) RTN（quantize_q3f）の誤差: ガウスで相対二乗誤差 < 0.035（q3exp の 0.026 付近）、Q4F の 4 倍以内
  {
    const int rows = 64, K = 2560;
    std::vector<float> x((size_t)rows * K); for (auto& v : x) v = rng.gauss() * 0.02f;
    Packed P = quantize_q3f(x.data(), rows, K), P4 = quantize_q4f(x.data(), rows, K);
    double e3 = 0, e4 = 0, s2 = 0; std::vector<float> y(K), y4(K);
    for (int r = 0; r < rows; r++) {
      ref_dequant_q3f_row(P.q.data() + (size_t)r * P.q_rs, P.aux.data() + (size_t)r * P.aux_rs, P.d.data() + (size_t)r * P.d_rs, K, y.data());
      ref_dequant_q4f_row(P4, r, y4.data());
      for (int i = 0; i < K; i++) { const double v = x[(size_t)r * K + i]; e3 += (y[i] - v) * (y[i] - v); e4 += (y4[i] - v) * (y4[i] - v); s2 += v * v; }
    }
    report("m61 q3f rtn error", e3 / s2 < 0.035 && e3 / e4 < 4.5, "gaussian rel mse Q3F %.4f, Q4F %.4f (ratio %.2f), %.3f bpw", e3 / s2, e4 / s2, e3 / e4,
           8.0 * (P.q_rs + P.aux_rs + 2.0 * P.d_rs) / K);
  }
  // (c) GPU のデコード（Dec<FMT_Q3F>）が CPU の式とビット単位で同じ、gemv（T = 1, 4, 8）が fp64 の内積と合う
  for (int K : {640, 2560}) {
    std::vector<void*> keep;
    const int rows = 200;
    auto blk = rand_blocks(GT_Q3F, rows, K, rng, 0.5f);
    std::vector<float> W((size_t)rows * K);
    const size_t rb = ggml_row_bytes(GT_Q3F, K);
    for (int r = 0; r < rows; r++) ref_dequant_row(GT_Q3F, blk.data() + r * rb, K, W.data() + (size_t)r * K);
    Packed P = repack(GT_Q3F, blk.data(), rows, K);
    QW w = upload(P, keep);
    float* dy; SENKOU_CK(cudaMalloc(&dy, W.size() * 4)); keep.push_back(dy);
    k_dequant_rows<<<rows, 128>>>(w, rows, dy);
    SENKOU_CK(cudaDeviceSynchronize());
    const std::vector<float> Wg = host_copy(dy, W.size());
    int nb = 0; for (size_t i = 0; i < W.size(); i++) nb += memcmp(&Wg[i], &W[i], 4) != 0 && !(Wg[i] == 0.f && W[i] == 0.f);
    double worst = 0;
    for (int T : {1, 4, 8}) {
      std::vector<float> X((size_t)T * K); for (auto& v : X) v = rng.gauss();
      float* dx = dev_copy(X); keep.push_back(dx);
      float* dout; SENKOU_CK(cudaMalloc(&dout, (size_t)T * rows * 4)); keep.push_back(dout);
      Seg sg{}; sg.w = w; sg.y = dout; sg.ldy = rows; sg.op = OP_STORE;
      SegList L = make_seglist({sg}); keep.push_back(L.d);
      launch_gemv(T, L, dx, K, K, nullptr, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      worst = std::max(worst, rel_err(W, X, host_copy(dout, (size_t)T * rows), rows, K, T));
    }
    char nm[64]; snprintf(nm, sizeof nm, "m61 q3f dequant+gemv K=%d", K);
    report(nm, nb == 0 && worst < 1e-4 && P.q_rs % 4 == 0, "GPU vs CPU %d bit diffs; gemv T=1,4,8 max rel err %.2e; row %d+%d+%d B = %.3f bpw", nb, worst, P.q_rs, P.aux_rs,
           2 * P.d_rs, 8.0 * (P.q_rs + P.aux_rs + 2.0 * P.d_rs) / K);
    for (void* p : keep) cudaFree(p);
  }
}
static void test_m61() {
  test_m61_codec();
  test_moe_one(GT_Q3F, GT_Q3F, GT_Q6_K, GT_Q8_0, true, 6111, false);    // 全部 Q3F の routed、共有は GGUF のまま
  test_moe_one(GT_IQ3_XXS, GT_Q3F, GT_Q6_K, 0, true, 6112, false);      // 実モデルの組: IQ3_XXS の gate/up + Q3F の down + Q4F の共有 down
  test_moe_one(GT_Q3F, GT_Q3F, GT_Q6_K, 0, true, 6113, false);          // IQ4_XS の層: Q3F の gate/up/down + Q4F の共有 down
  test_m8b_moe_one(GT_Q3F, GT_Q3F, 6114);
  test_m8b_moe_one(GT_Q3F, GT_Q3F, 6114, true);
  test_m8b_moe_one(GT_IQ3_XXS, GT_Q3F, 6115);
  test_m8b_moe_one(GT_IQ3_XXS, GT_Q3F, 6115, true);
  for (int ww : {2, 4}) { test_m9_moe_one(GT_Q3F, GT_Q3F, 6116, 29, ww); test_m9_moe_one(GT_Q3F, GT_Q3F, 6117, 300, ww); }
}

// ---------------------------------------------------------------- Codex レビュー（f0fb443..c5d4e17）の 14 件の修正
namespace cdx {
// 子プロセスで fn を走らせ、0 = 戻った、1 = exit(1)、それ以外 = シグナルなど（-signal）
static int child(const std::function<void()>& fn) {
  fflush(stdout); fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    const int dn = open("/dev/null", O_WRONLY); if (dn >= 0) dup2(dn, 2);
    fn();
    _exit(0);
  }
  int st = 0; waitpid(pid, &st, 0);
  return WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
}
static std::string tmp_write(const std::vector<uint8_t>& b) {
  char path[] = "/tmp/senkou_test_st_XXXXXX";
  const int fd = mkstemp(path);
  if (fd < 0) return "";
  if (!b.empty() && write(fd, b.data(), b.size()) != (ssize_t)b.size()) { close(fd); return ""; }
  close(fd);
  return path;
}
// safetensors のバイト列: 8 B のヘッダ長（hlen < 0 なら JSON の長さ）+ JSON + data_len B のデータ
static std::vector<uint8_t> st_file(const std::string& json, size_t data_len, int64_t hlen = -1) {
  std::vector<uint8_t> b(8);
  const uint64_t h = hlen < 0 ? json.size() : (uint64_t)hlen;
  memcpy(b.data(), &h, 8);
  b.insert(b.end(), json.begin(), json.end());
  b.resize(b.size() + data_len, 0);
  return b;
}
static int st_open(const std::vector<uint8_t>& bytes) {
  const std::string path = tmp_write(bytes);
  if (path.empty()) return -100;
  const int r = child([&]() { hf::sts::File S; S.add(path); });
  unlink(path.c_str());
  return r;
}
static hf::JV js(const std::string& t) { hf::JParser P{t.data(), t.data() + t.size(), "test"}; return P.val(); }
// 0 = Keep、1 = Q8、2 = Q4
static int dense_of(const std::vector<std::string>& args, bool hf_dir) {
  Dense d = Dense::Keep;
  for (const std::string& x : expand_preset_list(args, hf_dir)) dense_flag(x, d);
  return (int)d;
}
__global__ void k_bf16_i8(QW w, uint32_t* out, float* sc) {  // 1 チャンク（32 要素）の DecI<FMT_BF16>
  Dec<FMT_BF16> d; d.load(w, 0, 0);
  for (int g = 0; g < 4; g++) DecI<FMT_BF16>::get(d, g, out[2 * g], out[2 * g + 1], tabs_global());
  sc[0] = DecI<FMT_BF16>::sc(d, 0); sc[1] = DecI<FMT_BF16>::sc(d, 1);
}
__global__ void k_q127(const float* v, const float* am, int n, int* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = q127i_dev(v[i], am[i]);
}
}  // namespace cdx

// #1 safetensors: 切れた・壊れたヘッダ / data_offsets を子プロセスで開き、範囲外を読まずに exit(1)
static void test_cdx_safetensors() {
  using namespace cdx;
  const std::string ok_t = R"({"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"__metadata__":{"format":"pt"}})";
  auto one = [](const char* dt, const char* sh, const char* of) { return std::string(R"({"a":{"dtype":")") + dt + R"(","shape":)" + sh + R"(,"data_offsets":)" + of + "}}"; };
  int bad = 0; std::string fails;
  auto expect = [&](const char* nm, const std::vector<uint8_t>& b, int want) {
    const int r = st_open(b);
    if (r != want) { bad++; char x[96]; snprintf(x, sizeof x, " %s(got %d)", nm, r); fails += x; }
  };
  expect("valid", st_file(ok_t, 12), 0);
  expect("valid-padded", st_file(ok_t + "   ", 12), 0);
  expect("too-small", std::vector<uint8_t>(5, 0), 1);
  expect("hlen-past-end", st_file(ok_t, 12, (int64_t)ok_t.size() + 1000), 1);
  expect("hlen-huge", st_file(ok_t, 12, (int64_t)1 << 62), 1);
  expect("truncated-data", st_file(ok_t, 8), 1);
  expect("offsets-1", st_file(one("BF16", "[2,3]", "[0]"), 12), 1);
  expect("offsets-3", st_file(one("BF16", "[2,3]", "[0,12,12]"), 12), 1);
  expect("off0>off1", st_file(one("BF16", "[2,3]", "[12,0]"), 12), 1);
  expect("off-past-data", st_file(one("BF16", "[2,3]", "[4,16]"), 12), 1);
  expect("size-mismatch", st_file(one("BF16", "[2,3]", "[0,10]"), 12), 1);
  expect("neg-offset", st_file(one("BF16", "[2,3]", "[-1,11]"), 12), 1);
  expect("frac-shape", st_file(one("U8", "[1.5]", "[0,1]"), 12), 1);
  expect("elems-overflow", st_file(one("U8", "[4294967296,4294967296]", "[0,0]"), 12), 1);
  expect("unknown-dtype", st_file(one("Q9", "[2]", "[0,2]"), 12), 1);
  expect("no-offsets", st_file(R"({"a":{"dtype":"BF16","shape":[2]}})", 12), 1);
  expect("unterminated", st_file(R"({"a":{"dtype":"BF16")", 12), 1);
  expect("deep-nesting", st_file("{\"__metadata__\":" + std::string(200, '[') + std::string(200, ']') + "}", 0), 1);
  expect("trailing", st_file(ok_t + "x", 12), 1);
  expect("duplicate", st_file(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 1), 1);
  // 正しいファイルの中身: data が 8 + hlen + off0 を指す
  bool ptr_ok = false;
  {
    const auto b = st_file(R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"y":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", 8);
    hf::sts::File S; S.add_bytes(b.data(), b.size(), "mem");
    ptr_ok = S.has("x") && S.get("x").data == b.data() + b.size() - 4 && S.get("x").bytes == 4 && S.get("y").data == b.data() + b.size() - 8;
  }
  report("cdx#1 safetensors bounds", bad == 0 && ptr_ok, "20 files (2 valid, 18 corrupt): %d unexpected%s; data pointers %s", bad, fails.c_str(), ptr_ok ? "ok" : "NG");
}
// #2 GGUF: Q4_K / Q5_K のデータの長さを確かめる。senkou の中だけの型の印（0x10001 ..）はファイルでは弾く
static void test_cdx_gguf() {
  using namespace m7g;
  int bad = 0; std::string fails;
  auto expect = [&](const char* nm, const std::vector<uint8_t>& b, int want) {
    const int r = try_open(b);
    if (r != want) { bad++; char x[96]; snprintf(x, sizeof x, " %s(got %d)", nm, r); fails += x; }
  };
  expect("q4k-valid", build({{"a", {256, 2}, 12, 0}}, 32, 288), 0);
  expect("q4k-truncated", build({{"a", {256, 2}, 12, 0}}, 32, 256), 1);
  expect("q5k-valid", build({{"a", {256, 2}, 13, 0}}, 32, 352), 0);
  expect("q5k-truncated", build({{"a", {256, 2}, 13, 0}}, 32, 300), 1);
  expect("q4k-block", build({{"a", {128, 2}, 12, 0}}, 32, 512), 1);
  expect("tag-nvfp4", build({{"a", {256, 1}, GT_NVFP4, 0}}, 32, 512), 1);
  expect("tag-q3f", build({{"a", {32, 1}, GT_Q3F, 0}}, 32, 512), 1);
  expect("tag-fp8ple", build({{"a", {32, 1}, hf::GT_FP8_PLE, 0}}, 32, 512), 1);
  int qk = 0, bb = 0;
  const bool tab = gguf::type_block(GT_Q4_K, qk, bb) && qk == 256 && bb == 144 && gguf::type_block(GT_Q5_K, qk, bb) && qk == 256 && bb == 176;
  report("cdx#2 gguf Q4_K/Q5_K sizes, tags", bad == 0 && tab, "8 files: %d unexpected%s; table Q4_K 144 B / Q5_K 176 B per 256: %s", bad, fails.c_str(), tab ? "ok" : "NG");
}
// #8 / #9 NVFP4 の読み込み: FP8 の NaN の倍率を弾く、scale2 の上限（2^116）を超えるものを弾く。上限の scale2 と最大の FP8 で、
// 全 0 のグループの int8 の経路（DecI）と float の経路（Dec）が NaN を出さない
static void test_cdx_nvfp4_load() {
  using namespace cdx;
  const int NEq = 2, N = 3, K = 256;
  auto run = [&](uint8_t nan_byte, float s2) {
    return child([&]() {
      std::deque<std::vector<uint8_t>> mem;
      gguf::File f; hf::Model& M = hf::attach(f);
      auto put = [&](const std::string& n, const char* dt, std::vector<int64_t> sh, size_t bytes) -> std::vector<uint8_t>& {
        mem.emplace_back(bytes, 0x22);
        hf::sts::Tensor t; t.name = n; t.dtype = dt; t.shape = sh; t.data = mem.back().data(); t.bytes = bytes;
        M.S.t[n] = t;
        return mem.back();
      };
      for (int e = 0; e < NEq; e++) {
        const std::string p = "q.mlp.experts." + std::to_string(e) + ".down_proj.";
        put(p + "weight", "U8", {N, K / 2}, (size_t)N * K / 2);
        auto& sc = put(p + "weight_scale", "F8_E4M3", {N, K / 16}, (size_t)N * K / 16);
        if (e == 1) sc[5] = nan_byte;
        memcpy(put(p + "weight_scale_2", "F32", {}, 4).data(), &s2, 4);
      }
      hf::Builder B{f, M.S, NKH, NVH, DS, DS};
      B.nvfp4_exps("blk.0.ffn_down_exps.weight", "q.", "down", NEq, N, K);
      std::vector<uint8_t> keep;
      hf::data_of(f.t("blk.0.ffn_down_exps.weight"), keep);
    });
  };
  const int r_ok = run(0x7E, 1e-3f), r_nan1 = run(0x7F, 1e-3f), r_nan2 = run(0xFF, 1e-3f), r_big = run(0x7E, 0x1p117f), r_inf = run(0x7E, INFINITY), r_edge = run(0x7E, 0x1p116f);
  const bool ld = r_ok == 0 && r_nan1 == 1 && r_nan2 == 1 && r_big == 1 && r_inf == 1 && r_edge == 0;
  // GPU: 上限の scale2、倍率 448（0x7E / 0xFE）、ニブルは全 0 と最大（6）の行
  std::vector<void*> keep;
  const int rows = 2;
  const size_t rb = ggml_row_bytes(GT_NVFP4, K);
  std::vector<uint8_t> blk(rb * rows, 0);
  const float s2 = 0x1p116f;
  for (int r = 0; r < rows; r++) {
    for (int j = 0; j < 128; j++) blk[r * rb + j] = r == 0 ? 0x00 : 0x77;  // 行 0: 全 0、行 1: 全 6
    for (int j = 0; j < 16; j++) blk[r * rb + 128 + j] = (j & 1) ? 0xFE : 0x7E;
    memcpy(&blk[r * rb + 144], &s2, 4);
  }
  QW w = upload(repack(GT_NVFP4, blk.data(), rows, K), keep);
  float* dy; SENKOU_CK(cudaMalloc(&dy, (size_t)rows * K * 4)); keep.push_back(dy);
  int nonfinite = 0, zero_bad = 0;
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 0) k_m60_deci<<<rows, K / 32>>>(w, rows, dy); else k_dequant_rows<<<rows, 128>>>(w, rows, dy);
    SENKOU_CK(cudaDeviceSynchronize());
    const auto y = host_copy(dy, (size_t)rows * K);
    for (int i = 0; i < rows * K; i++) { nonfinite += !std::isfinite(y[i]); zero_bad += i < K && y[i] != 0.f; }
  }
  for (void* p : keep) cudaFree(p);
  report("cdx#8/#9 NVFP4 NaN scale / scale2 bound", ld && nonfinite == 0 && zero_bad == 0,
         "load: ok %d, NaN 0x7F %d, NaN 0xFF %d, scale2 2^117 %d, inf %d, 2^116 %d (want 0 1 1 1 1 0); GPU at scale2 2^116: %d non-finite, %d nonzero in the all-zero row",
         r_ok, r_nan1, r_nan2, r_big, r_inf, r_edge, nonfinite, zero_bad);
}
// #10 小さな amax（1e-37 など。127 / amax が Inf）: BF16 の重みの int8 化（DecI<FMT_BF16>）と --gu-i8 の活性化（q127i_dev）
static void test_cdx_tiny_amax() {
  using namespace cdx;
  std::vector<void*> keep;
  // BF16 の 32 要素（16 要素ずつ別の amax）。前半の amax 1e-37、後半の amax 3e-38
  std::vector<float> v(32);
  for (int i = 0; i < 16; i++) v[i] = (i % 4 == 0) ? 0.f : 1e-37f * ((i % 4) - 2) * 0.5f;  // 0, -0.5a, 0, 0.5a, ...
  v[3] = 1e-37f; v[7] = -1e-37f;
  for (int i = 16; i < 32; i++) v[i] = (i & 1) ? 0.f : 3e-38f * ((i % 3) == 0 ? 1.f : -0.25f);
  std::vector<uint8_t> raw(64);
  std::vector<float> vb(32);
  for (int i = 0; i < 32; i++) { uint32_t u; memcpy(&u, &v[i], 4); const uint16_t h = (uint16_t)(u >> 16); memcpy(&raw[2 * i], &h, 2); vb[i] = bf2f(h); }
  QW w = upload(repack(GT_BF16, raw.data(), 1, 32), keep);
  uint32_t* dq; float* ds; SENKOU_CK(cudaMalloc(&dq, 8 * 4)); SENKOU_CK(cudaMalloc(&ds, 2 * 4)); keep.push_back(dq); keep.push_back(ds);
  cdx::k_bf16_i8<<<1, 1>>>(w, dq, ds);
  SENKOU_CK(cudaDeviceSynchronize());
  const auto q = host_copy(dq, 8);
  int bad_b = 0;
  for (int h = 0; h < 2; h++) {
    float am = 0; for (int i = 16 * h; i < 16 * h + 16; i++) am = std::max(am, fabsf(vb[i]));
    for (int i = 16 * h; i < 16 * h + 16; i++) {
      const float k = am < 0x1p-100f ? 0x1p100f : 1.f, inv = 127.0f / (am * k);  // q127_prep と同じ式（値の正しさは下の |want − (v/am)·127| ≤ 0.5 で）
      const int want = std::max(-127, std::min(127, (int)lrintf((vb[i] * k) * inv)));
      bad_b += fabsf((float)want - (vb[i] / am) * 127.0f) > 0.5001f;
      const int got = (int)(int8_t)((q[i / 4] >> (8 * (i % 4))) & 0xFF);
      bad_b += got != want;
    }
  }
  // 活性化: q127i_dev（gu_quant_x / k_t8_quant と同じ式）
  // 2^-123（≈ 9.4e-38）: 127 / amax = 127·2^123 > FLT_MAX で Inf。比は 2 冪で厳密（0.5 → 63.5 → 最近接偶数の 64）
  const std::vector<float> xs = {0.f, 0x1p-123f, -0x1p-123f, 0x1p-124f, 0.f, 1.f, -0.5f, 0.f, 0x1p-130f, 0.f};
  const std::vector<float> am = {0x1p-123f, 0x1p-123f, 0x1p-123f, 0x1p-123f, 0.f, 1.f, 1.f, 1e-45f, 0x1p-130f, 0x1p-130f};
  float* dx = dev_copy(xs); float* da = dev_copy(am); int* dout; SENKOU_CK(cudaMalloc(&dout, xs.size() * 4));
  keep.push_back(dx); keep.push_back(da); keep.push_back(dout);
  cdx::k_q127<<<1, 32>>>(dx, da, (int)xs.size(), dout);
  SENKOU_CK(cudaDeviceSynchronize());
  const auto qo = host_copy(dout, xs.size());
  const int want[] = {0, 127, -127, 64, 0, 127, -64, 0, 127, 0};
  int bad_a = 0; for (size_t i = 0; i < xs.size(); i++) bad_a += qo[i] != want[i];
  for (void* p : keep) cudaFree(p);
  report("cdx#10 tiny amax int8 quantize", bad_b == 0 && bad_a == 0, "BF16 DecI (amax 1e-37 / 3e-38): %d of 32 codes wrong; activation q127 (amax 2^-123, 2^-130, 1e-45, 0): %d of %zu wrong",
         bad_b, bad_a, xs.size());
}
// #11 BF16 → Q8_0（--dense-q8）: 32 要素の最大 / 127 が fp16 を超えるブロックを見つける（2^24 と 0 → 倍率 Inf → 0·Inf = NaN だった）
static void test_cdx_q8_guard() {
  int bad = 0;
  bad += !q8_0_scale_ok(0.f) || !q8_0_scale_ok(1.f) || !q8_0_scale_ok(65504.f * 127.f);
  bad += q8_0_scale_ok(16777216.f) || q8_0_scale_ok(INFINITY) || q8_0_scale_ok(NAN) || q8_0_scale_ok(65520.f * 127.f * 1.0001f);
  std::vector<float> x(64, 0.f);
  x[3] = 0.25f; x[40] = -1.5f;
  bool ok1 = false, ok2 = true;
  quantize_q8_0_ggml(x.data(), 1, 64, &ok1);
  x[33] = 16777216.f;  // 2 番目のブロック: 2^24 と 0
  const auto q = quantize_q8_0_ggml(x.data(), 1, 64, &ok2);
  const bool inf_scale = (rd16(q.data() + 34) & 0x7c00) == 0x7c00;  // 止めなければ倍率は Inf だった
  report("cdx#11 Q8_0 fp16 scale guard", bad == 0 && ok1 && !ok2 && inf_scale, "scale_ok cases %d wrong; normal block ok %s, 2^24 + zeros flagged %s (scale would be Inf: %s)", bad,
         ok1 ? "yes" : "NO", !ok2 ? "yes" : "NO", inf_scale ? "yes" : "no");
}
// #14 dense の精度は後ろに書いた方（--preset fast --dense-q8 は Q8_0。前は Q4F が勝っていた）
static void test_cdx_dense_last() {
  using namespace cdx;
  int bad = 0; std::string fails;
  for (int hf_dir = 0; hf_dir < 2; hf_dir++) {
    auto expect = [&](const char* nm, const std::vector<std::string>& a, int want) {
      const int d = dense_of(a, hf_dir != 0);
      if (d != want) { bad++; char x[96]; snprintf(x, sizeof x, " %s/hf%d(got %d)", nm, hf_dir, d); fails += x; }
    };
    expect("fast", {"--preset", "fast"}, 2);
    expect("fast+q8", {"--preset", "fast", "--dense-q8"}, 1);
    expect("q8+fast", {"--dense-q8", "--preset", "fast"}, 1);
    expect("q4,q8", {"--dense-q4", "--dense-q8"}, 1);
    expect("q8,q4", {"--dense-q8", "--dense-q4"}, 2);
    expect("none", {"--n", "8"}, 0);
    expect("exact", {"--preset", "exact"}, 0);
  }
  report("cdx#14 dense precision last wins", bad == 0, "14 cases (GGUF / HF presets): %d wrong%s", bad, fails.c_str());
}
// #6 mrope_section（無ければ [11, 11, 10, 0]、全 0・負・小数・5 個以上は弾く）、#7 indexer_compress_ratio（0 か 4 だけ）、
// #5 PLE の行番号が INT32_MAX を超えても負にならない
static void test_cdx_config() {
  using namespace cdx;
  int bad = 0; std::string fails;
  auto sec = [&](const char* nm, const hf::JV* v, std::vector<double> want, bool ok) {
    std::vector<double> got; std::string err;
    const bool r = hf::mrope_sections(v, got, err);
    if (r != ok || (ok && got != want)) { bad++; fails += std::string(" ") + nm; }
  };
  sec("absent", nullptr, {11, 11, 10, 0}, true);
  { const hf::JV v = js("null"); sec("null", &v, {11, 11, 10, 0}, true); }
  { const hf::JV v = js("[11,11,10]"); sec("3", &v, {11, 11, 10, 0}, true); }
  { const hf::JV v = js("[16,8,8,0]"); sec("4", &v, {16, 8, 8, 0}, true); }
  for (const char* t : {"[0,0,0]", "[]", "[-1,11,10]", "[1.5,11,10]", "[1,2,3,4,5]", "\"x\"", "[\"a\"]", "[1e9]"}) { const hf::JV v = js(t); sec(t, &v, {}, false); }
  int bad_cr = 0;
  bad_cr += !hf::compress_ratio_ok(0) || !hf::compress_ratio_ok(4);
  for (double r : {1.0, 2.0, 8.0, 4.5, -4.0, 16.0}) bad_cr += hf::compress_ratio_ok(r);
  // PLE: offset 40 億（> INT32_MAX）
  PleHash H;
  H.n_gram = 2; H.per_gram = 1; H.n_heads = 1; H.eos = 7;
  H.mult[0] = 23703573157769ull; H.mult[1] = 20109073645365ull;
  H.offs[0] = 4000000000u; H.vocab[0] = 1000003;
  int bad_ple = 0;
  std::vector<int> seq(200); for (int i = 0; i < 200; i++) seq[i] = 1000 + 37 * i;
  for (int t = 0; t < 200; t++) {
    int64_t rows[32]; ple_rows(H, seq.data(), t, rows);
    bad_ple += rows[0] < 4000000000ll || rows[0] >= 4000000000ll + 1000003;
  }
  report("cdx#5/#6/#7 config + PLE rows", bad == 0 && bad_cr == 0 && bad_ple == 0, "mrope_section 12 cases: %d wrong%s; compress_ratio 8 cases: %d wrong; PLE rows > INT32_MAX: %d of 200 out of range",
         bad, fails.c_str(), bad_cr, bad_ple);
}
static void test_cdx() {
  test_cdx_safetensors();
  test_cdx_gguf();
  test_cdx_nvfp4_load();
  test_cdx_tiny_amax();
  test_cdx_q8_guard();
  test_cdx_dense_last();
  test_cdx_config();
}

// ---------------------------------------------------------------- Codex レビュー 2（c5d4e17..bd8fe33）の修正
namespace cdx2 {
// 正しい .senkoucal（Q3F K=64 × 2 行 + Q4F K=32 × 1 行）。mod で壊してから並べる
struct CalImg { cal::Header h{}; std::vector<cal::Entry> e; std::vector<uint8_t> payload; };
static CalImg cal_valid() {
  CalImg c;
  c.payload.assign(320, 0);
  {  // Q3F: q 48 B @0、aux 4 B @64、d 8 B @128
    std::vector<float> x(2 * 64);
    for (int i = 0; i < 128; i++) x[i] = 0.01f * (float)((i * 37) % 23 - 11);
    Packed P = quantize_q3f(x.data(), 2, 64);
    memcpy(&c.payload[0], P.q.data(), 48); memcpy(&c.payload[64], P.aux.data(), 4); memcpy(&c.payload[128], P.d.data(), 8);
    std::vector<float> y(64); ref_dequant_q3f_row(P.q.data(), P.aux.data(), P.d.data(), 64, y.data());
    double s = 0; for (float v : y) s += v;
    cal::Entry e{}; snprintf(e.name, sizeof e.name, "blk.0.ffn_down_exps.weight");
    e.src = 0; e.fmt = FMT_Q3F; e.K = 64; e.q_rs = 24; e.aux_rs = 2; e.d_rs = 2; e.r0 = 0; e.nr = 2; e.q_off = 0; e.aux_off = 64; e.d_off = 128; e.chk = (float)s;
    c.e.push_back(e);
  }
  {  // Q4F: q 16 B @192、d 2 B @256
    for (int j = 0; j < 16; j++) c.payload[192 + j] = (uint8_t)(0x98 + j);
    const uint16_t dh = f2h(0.5f); memcpy(&c.payload[256], &dh, 2);
    cal::Entry e{}; snprintf(e.name, sizeof e.name, "blk.0.attn_qkv.weight");
    e.src = 1; e.fmt = FMT_Q4F; e.K = 32; e.q_rs = 16; e.aux_rs = 0; e.d_rs = 1; e.r0 = 0; e.nr = 1; e.q_off = 192; e.aux_off = 0; e.d_off = 256;
    c.e.push_back(e);
  }
  memcpy(c.h.magic, "SNKCAL01", 8); c.h.version = cal::VERSION; c.h.n = 2;
  c.h.payload_off = 256; c.h.payload_bytes = c.payload.size(); c.h.index_off = 256 + c.payload.size();
  return c;
}
static std::vector<uint8_t> cal_bytes(const CalImg& c) {
  std::vector<uint8_t> b(256 + c.payload.size() + c.e.size() * 128);
  memcpy(b.data(), &c.h, 256); memcpy(b.data() + 256, c.payload.data(), c.payload.size());
  memcpy(b.data() + 256 + c.payload.size(), c.e.data(), c.e.size() * 128);
  return b;
}
}  // namespace cdx2
// #1 / #2 .senkoucal の索引の範囲（桁あふれ）、形式、行の大きさ、行の範囲、64 B 境界。#3 開いた fd は置き換えの後も元のファイルを読む
static void test_cdx2_calfile() {
  using namespace cdx2;
  int bad = 0, n = 0; std::string fails;
  auto expect = [&](const char* nm, const std::function<void(CalImg&)>& mod, int want) {
    CalImg c = cal_valid(); mod(c);
    const std::string path = cdx::tmp_write(cal_bytes(c));
    const int r = cdx::child([&]() { cal::File f; f.open(path); });
    unlink(path.c_str());
    n++;
    if (r != want) { bad++; char x[96]; snprintf(x, sizeof x, " %s(got %d)", nm, r); fails += x; }
  };
  const uint64_t BIG = ~0ull;
  expect("valid", [](CalImg&) {}, 0);
  expect("index-wrap", [&](CalImg& c) { c.h.index_off = BIG - 64; }, 1);
  expect("payload-wrap", [&](CalImg& c) { c.h.payload_bytes = BIG - 100; }, 1);
  expect("payload-off-unaligned", [&](CalImg& c) { c.h.payload_off = 257; c.h.payload_bytes = 100; }, 1);
  expect("q-off-wrap", [&](CalImg& c) { c.e[0].q_off = BIG - 16; }, 1);
  expect("d-off-wrap", [&](CalImg& c) { c.e[0].d_off = BIG - 1; }, 1);
  expect("rows-bytes-overflow", [&](CalImg& c) { c.e[0].nr = (int64_t)1 << 62; }, 1);
  expect("nr-over-int32", [&](CalImg& c) { c.e[0].nr = (int64_t)1 << 31; }, 1);
  expect("r0+nr-overflow", [&](CalImg& c) { c.e[0].r0 = INT64_MAX; }, 1);
  expect("r0-negative", [&](CalImg& c) { c.e[0].r0 = -1; }, 1);
  expect("fmt-99", [&](CalImg& c) { c.e[0].fmt = 99; }, 1);
  expect("fmt-neg", [&](CalImg& c) { c.e[0].fmt = -1; }, 1);
  expect("fmt-iq4xs", [&](CalImg& c) { c.e[0].fmt = FMT_IQ4_XS; }, 1);
  expect("fmt-q4f-strides", [&](CalImg& c) { c.e[0].fmt = FMT_Q4F; }, 1);  // Q3F の行の大きさのまま Q4F と名乗る
  expect("q-stride", [&](CalImg& c) { c.e[0].q_rs = 25; }, 1);
  expect("d-stride", [&](CalImg& c) { c.e[1].d_rs = 2; }, 1);
  expect("K-not-32", [&](CalImg& c) { c.e[0].K = 48; }, 1);
  expect("K-zero", [&](CalImg& c) { c.e[1].K = 0; c.e[1].q_rs = 0; c.e[1].d_rs = 0; }, 1);
  expect("q-off-unaligned", [&](CalImg& c) { c.e[0].q_off = 32; }, 1);
  expect("aux-off-unaligned", [&](CalImg& c) { c.e[0].aux_off = 72; }, 1);
  expect("src-2", [&](CalImg& c) { c.e[1].src = 2; }, 1);
  expect("duplicate", [&](CalImg& c) { c.e[1] = c.e[0]; }, 1);
  // #3: 開いた後でパスを別のファイルに置き換えても、fd（CalUpload が pread で読むもの）は元のファイルの本体を読む
  bool fd_ok = false;
  {
    CalImg c = cal_valid();
    const std::string path = cdx::tmp_write(cal_bytes(c));
    cal::File f; f.open(path);
    std::vector<uint8_t> other(cal_bytes(c).size(), 0xAB);
    const std::string p2 = cdx::tmp_write(other);
    const bool moved = rename(p2.c_str(), path.c_str()) == 0;
    uint8_t got[48];
    const ssize_t r = pread(f.fd, got, 48, (off_t)(f.h.payload_off + f.ent[0].q_off));
    fd_ok = moved && r == 48 && memcmp(got, c.payload.data(), 48) == 0 && memcmp(got, f.q(f.ent[0]), 48) == 0;
    unlink(path.c_str());
  }
  report("cdx2#1/#2/#3 .senkoucal bounds, fmt, strides, fd", bad == 0 && fd_ok, "%d files (1 valid, %d corrupt): %d unexpected%s; fd reads the validated inode after replace: %s", n, n - 1, bad,
         fails.c_str(), fd_ok ? "ok" : "NG");
}
// #7 全 0 の Q3F の行: RTN（quantize_q3f）で s = 0、CPU と GPU の値がちょうど +0.0f（前は −14）。普通の行は変わらない
static void test_cdx2_q3f_zero() {
  const int K = 256, rows = 3;
  std::vector<float> x((size_t)rows * K);
  Rng rng(6202);
  for (auto& v : x) v = rng.gauss() * 0.02f;
  for (int i = 0; i < K; i++) x[K + i] = 0.f;  // 行 1 は全 0
  Packed P = quantize_q3f(x.data(), rows, K);
  std::vector<float> y((size_t)rows * K);
  for (int r = 0; r < rows; r++) ref_dequant_q3f_row(P.q.data() + (size_t)r * P.q_rs, P.aux.data() + (size_t)r * P.aux_rs, P.d.data() + (size_t)r * P.d_rs, K, y.data() + (size_t)r * K);
  int cpu_bad = 0; for (int i = 0; i < K; i++) { const float z = 0.f; cpu_bad += memcmp(&y[K + i], &z, 4) != 0; }
  const float s1 = q3f_srow(P.d.data() + P.d_rs);
  std::vector<void*> keep;
  QW w = upload(P, keep);
  float* dy; SENKOU_CK(cudaMalloc(&dy, y.size() * 4)); keep.push_back(dy);
  k_dequant_rows<<<rows, 128>>>(w, rows, dy);
  SENKOU_CK(cudaDeviceSynchronize());
  const auto g = host_copy(dy, y.size());
  int gpu_bad = 0, other_bad = 0;
  for (int i = 0; i < K; i++) { const float z = 0.f; gpu_bad += memcmp(&g[K + i], &z, 4) != 0; }
  double e = 0, s2 = 0;
  for (int r : {0, 2}) for (int i = 0; i < K; i++) { const size_t k = (size_t)r * K + i; other_bad += memcmp(&g[k], &y[k], 4) != 0; e += (y[k] - x[k]) * (y[k] - x[k]); s2 += x[k] * x[k]; }
  for (void* p : keep) cudaFree(p);
  report("cdx2#7 Q3F all-zero row", cpu_bad == 0 && gpu_bad == 0 && s1 == 0.f && other_bad == 0 && e / s2 < 0.035,
         "zero row: s %g, CPU %d / GPU %d of %d not +0.0f; other rows GPU vs CPU %d bit diffs, rel mse %.4f", s1, cpu_bad, gpu_bad, K, other_bad, e / s2);
}
// #8 行 0 の照合: Inf / NaN の和や chk は通さない
static void test_cdx2_chk() {
  int bad = 0;
  bad += !cal::chk_ok(1.0, 1.0f) || !cal::chk_ok(100.0, 100.05f) || !cal::chk_ok(0.0, 0.0f);
  bad += cal::chk_ok(1.0, 1.1f) || cal::chk_ok(INFINITY, INFINITY) || cal::chk_ok(-INFINITY, -INFINITY) || cal::chk_ok(INFINITY, 1.f) || cal::chk_ok(1.0, INFINITY);
  bad += cal::chk_ok(NAN, 1.f) || cal::chk_ok(1.0, NAN) || cal::chk_ok(NAN, NAN);
  report("cdx2#8 row-0 checksum finite", bad == 0, "12 cases (Inf vs Inf, NaN, finite): %d wrong", bad);
}
static void test_cdx2() {
  test_cdx2_calfile();
  test_cdx2_q3f_zero();
  test_cdx2_chk();
}

// ================================================================ 0062: serve（まとめた decode、prefix cache、mincore）
// 行 t のスロット slot[t]（互いに違う）、位置 pos[t]
static void b62_rows(int T, Rng& rng, int NS, std::vector<int>& slot, std::vector<int>& pos, int pmin, int pmax) {
  std::vector<int> perm(NS);
  for (int i = 0; i < NS; i++) perm[i] = i;
  for (int i = NS - 1; i > 0; i--) std::swap(perm[i], perm[rng.u32() % (uint32_t)(i + 1)]);
  slot.assign(perm.begin(), perm.begin() + T);
  pos.resize(T);
  for (int t = 0; t < T; t++) pos[t] = pmin + (int)(rng.u32() % (uint32_t)(pmax - pmin));
}
// k_ple_b（T 行、行ごとのスロットのリング）≡ k_ple（T = 1 を行ごとに、そのスロットのリング）
static void test_b62_ple() {
  Rng rng(620);
  const int NS = 8;
  std::vector<float> nk(HCD), nq(HCD), nc(HCD), cw((size_t)PLE_K * HCD);
  for (auto* v : {&nk, &nq, &nc}) for (auto& x : *v) x = 1.f + 0.1f * rng.sym();
  for (auto& x : cw) x = rng.gauss();
  float *dnk = dev_copy(nk), *dnq = dev_copy(nq), *dnc = dev_copy(nc), *dcw = dev_copy(cw);
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  int bad = 0, rows = 0;
  for (int T : {1, 2, 3, 4, 8})
    for (int rep = 0; rep < 3; rep++) {
      std::vector<int> slot, pos; b62_rows(T, rng, NS, slot, pos, 0, 5000);
      if (rep == 0) pos[0] = 0;
      std::vector<float> key((size_t)T * HCD), val((size_t)T * E), res((size_t)T * HCD), ring((size_t)NS * PLE_RING * HCD);
      for (auto* v : {&key, &val, &res, &ring}) for (auto& x : *v) x = rng.gauss();
      float *dk = dev_copy(key), *dv = dev_copy(val), *r1 = dev_copy(res), *r2 = dev_copy(res), *g1 = dev_copy(ring), *g2 = dev_copy(ring);
      int *ds = dev_copy(slot), *dp = dev_copy(pos);
      k_ple_b<<<dim3(HC, T), 1024>>>(PleArgs{dk, dv, dnk, dnq, dnc, dcw, g1, r1}, (size_t)PLE_RING * HCD, BRows{ds, dp});
      for (int t = 0; t < T; t++) {
        Round R{pos[t], 0, {0, 0}};
        SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
        k_ple<<<HC, 1024>>>(PleArgs{dk + (size_t)t * HCD, dv + (size_t)t * E, dnk, dnq, dnc, dcw, g2 + (size_t)slot[t] * PLE_RING * HCD, r2 + (size_t)t * HCD}, dR, 1);
      }
      SENKOU_CK(cudaDeviceSynchronize());
      bad += m8_ndiff(host_copy(r1, res.size()), host_copy(r2, res.size())) + m8_ndiff(host_copy(g1, ring.size()), host_copy(g2, ring.size()));
      rows += T;
      for (void* p : {(void*)dk, (void*)dv, (void*)r1, (void*)r2, (void*)g1, (void*)g2, (void*)ds, (void*)dp}) cudaFree(p);
    }
  report("b62 ple batch == S=1", bad == 0, "T = 1,2,3,4,8 x 3 (%d rows, 8 slots): %d values differ bitwise (res + all rings)", rows, bad);
  for (float* p : {dnk, dnq, dnc, dcw}) cudaFree(p);
  cudaFree(dR);
}
// k_gdn_b（qkv から ring へ写し、スロットの n_pend 件を当て、今のトークンまで S に書き戻す）≡ k_gdn<1>（ring に qkv を置いて 1 回、
// もう 1 回 n_pend = 1 で今のトークンを確定）。出力・S・ring をビット単位で比べる
static void test_b62_gdn() {
  Rng rng(621);
  const int NS = 8;
  std::vector<float> cw((size_t)QKV * 4), dt(NVH), sa(NVH), nw(DS);
  for (auto& v : cw) v = rng.sym() * 0.5f;
  for (auto& v : dt) v = rng.sym();
  for (auto& v : sa) v = -expf(rng.sym());
  for (auto& v : nw) v = 1.f + 0.1f * rng.sym();
  float *dcw = dev_copy(cw), *ddt = dev_copy(dt), *dsa = dev_copy(sa), *dnw = dev_copy(nw);
  const size_t sS = (size_t)NVH * DS * DS, sRing = (size_t)GDN_RING * QKV, sLog = (size_t)TMAX * NVH * LOGW;
  Round* dR1; SENKOU_CK(cudaMalloc(&dR1, sizeof(Round)));
  int bad_o = 0, bad_s = 0, bad_r = 0, rows = 0, npend = 0;
  for (int T : {1, 2, 4, 8})
    for (int rep = 0; rep < 2; rep++) {
      std::vector<int> slot, pos; b62_rows(T, rng, NS, slot, pos, 3, 3000);
      std::vector<float> S0((size_t)NS * sS), ring((size_t)NS * sRing), lg((size_t)NS * sLog), qkv((size_t)T * QKV), z((size_t)T * VD), ab((size_t)T * 2 * NVH);
      for (auto& v : S0) v = rng.gauss() * 0.1f;
      for (auto* v : {&ring, &qkv, &z, &ab}) for (auto& x : *v) x = rng.gauss();
      for (size_t i = 0; i < lg.size(); i++) {
        const size_t w = i % LOGW;
        lg[i] = w < 2 * DS ? rng.gauss() * 0.1f : (w == 2 * DS ? -fabsf(rng.gauss()) * 0.2f : rng.uni());
      }
      std::vector<Round> Rs(NS);
      for (int s = 0; s < NS; s++) Rs[s] = Round{0, (int)(rng.u32() % 4), {0, 0}};
      for (int t = 0; t < T; t++) { Rs[slot[t]].p0 = pos[t]; npend += Rs[slot[t]].n_pend; }
      float *S1 = dev_copy(S0), *S2 = dev_copy(S0), *g1 = dev_copy(ring), *g2 = dev_copy(ring), *l1 = dev_copy(lg), *l2 = dev_copy(lg);
      float *dq = dev_copy(qkv), *dz = dev_copy(z), *dab = dev_copy(ab), *o1, *o2, *oscr;
      SENKOU_CK(cudaMalloc(&o1, (size_t)T * VD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)T * VD * 4)); SENKOU_CK(cudaMalloc(&oscr, (size_t)VD * 4));
      Round* dRs = dev_copy(Rs);
      int *ds = dev_copy(slot), *dp = dev_copy(pos);
      k_gdn_b<<<dim3(NVH, T), 512>>>(GdnArgsB{S1, sS, g1, sRing, l1, sLog, dRs, dq, dz, dab, dcw, ddt, dsa, dnw, o1}, BRows{ds, dp});
      for (int t = 0; t < T; t++) {
        const int s = slot[t];
        float *Sx = S2 + s * sS, *gx = g2 + s * sRing, *lx = l2 + s * sLog;
        SENKOU_CK(cudaMemcpy(gx + (size_t)(pos[t] & (GDN_RING - 1)) * QKV, dq + (size_t)t * QKV, QKV * 4, cudaMemcpyDeviceToDevice));
        Round R = Rs[s];
        SENKOU_CK(cudaMemcpy(dR1, &R, sizeof R, cudaMemcpyHostToDevice));
        k_gdn<1><<<NVH, 512>>>(GdnArgs{Sx, gx, dz + (size_t)t * VD, dab + (size_t)t * 2 * NVH, dcw, ddt, dsa, dnw, lx, o2 + (size_t)t * VD}, dR1);
        // 今のトークンを確定する（次の位置の 1 回の頭で n_pend = 1 を当てる。出力は捨てる。ring は読むだけ）
        Round R2{pos[t] + 1, 1, {0, 0}};
        SENKOU_CK(cudaMemcpy(dR1, &R2, sizeof R2, cudaMemcpyHostToDevice));
        k_gdn<1><<<NVH, 512>>>(GdnArgs{Sx, gx, dz + (size_t)t * VD, dab + (size_t)t * 2 * NVH, dcw, ddt, dsa, dnw, lx, oscr}, dR1);
      }
      SENKOU_CK(cudaDeviceSynchronize());
      bad_o += m8_ndiff(host_copy(o1, (size_t)T * VD), host_copy(o2, (size_t)T * VD));
      std::vector<float> a1 = host_copy(S1, S0.size()), a2 = host_copy(S2, S0.size());
      for (int t = 0; t < T; t++) bad_s += m8_ndiff(std::vector<float>(a1.begin() + slot[t] * sS, a1.begin() + (slot[t] + 1) * sS), std::vector<float>(a2.begin() + slot[t] * sS, a2.begin() + (slot[t] + 1) * sS));
      // 行のないスロットの S は触らない
      for (int s = 0; s < NS; s++) if (std::find(slot.begin(), slot.end(), s) == slot.end())
        bad_s += m8_ndiff(std::vector<float>(a1.begin() + s * sS, a1.begin() + (s + 1) * sS), std::vector<float>(S0.begin() + s * sS, S0.begin() + (s + 1) * sS));
      bad_r += m8_ndiff(host_copy(g1, ring.size()), host_copy(g2, ring.size()));
      rows += T;
      for (void* p : {(void*)S1, (void*)S2, (void*)g1, (void*)g2, (void*)l1, (void*)l2, (void*)dq, (void*)dz, (void*)dab, (void*)o1, (void*)o2, (void*)oscr, (void*)dRs, (void*)ds, (void*)dp}) cudaFree(p);
    }
  report("b62 gdn batch == S=1", bad_o == 0 && bad_s == 0 && bad_r == 0, "T = 1,2,4,8 x 2 (%d rows, %d pending log entries applied): differ bitwise out %d, S %d, ring %d",
         rows, npend, bad_o, bad_s, bad_r);
  for (float* p : {dcw, ddt, dsa, dnw}) cudaFree(p);
  cudaFree(dR1);
}
// k_attn_prep_b + k_idx_select_b + k_attn_b ≡ k_attn_prep / k_idx_select / k_attn（T = 1 を行ごとに、そのスロットのキャッシュ）
static void test_b62_attn() {
  Rng rng(622);
  const int NS = 8, ctx = 4096;
  const size_t sK = (size_t)ctx * NKV * HD, sIK = (size_t)ctx * IDX_D, sIP = (size_t)(ctx / IDX_CR + 1) * IDX_D;
  std::vector<float> qn(HD), kn(HD), iqn(IDX_D), ikn(IDX_D);
  for (auto* v : {&qn, &kn, &iqn, &ikn}) for (auto& x : *v) x = 1.f + 0.1f * rng.sym();
  AttnW w{dev_copy(qn), dev_copy(kn), dev_copy(iqn), dev_copy(ikn)};
  RopeP rp{}; rp.sec[0] = 11; rp.sec[1] = 11; rp.sec[2] = 10; rp.sec[3] = 0; rp.theta_scale = powf(1e7f, -2.0f / ROT);
  smem_prepare((const void*)k_idx_select, (ctx / IDX_CR + 1) * 4, "k_idx_select");
  smem_prepare((const void*)k_idx_select_b, (ctx / IDX_CR + 1) * 4, "k_idx_select_b");
  std::vector<float> K((size_t)NS * sK), V((size_t)NS * sK), IK((size_t)NS * sIK), IP((size_t)NS * sIP);
  for (auto* v : {&K, &V, &IK, &IP}) for (auto& x : *v) x = rng.gauss() * 0.5f;
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  int bad = 0, rows = 0, nqsa = 0;
  for (int use_idx : {1, 0})
    for (int T : {1, 2, 4, 8})
      for (int rep = 0; rep < 2; rep++) {
        std::vector<int> slot, pos; b62_rows(T, rng, NS, slot, pos, 1, ctx - 64);
        if (rep == 0) { pos[0] = 2051 + 4 * (T % 3); if (T > 1) pos[1] = 7; }  // QSA が効く最初の位置の近く（塊の境目）と、短い文脈
        float *K1 = dev_copy(K), *V1 = dev_copy(V), *IK1 = dev_copy(IK), *IP1 = dev_copy(IP);
        float *K2 = dev_copy(K), *V2 = dev_copy(V), *IK2 = dev_copy(IK), *IP2 = dev_copy(IP);
        std::vector<float> qf((size_t)T * NH * 2 * HD), kv((size_t)T * 2 * NKV * HD), ix((size_t)T * (IDX_H + 1) * IDX_D);
        for (auto* v : {&qf, &kv, &ix}) for (auto& x : *v) x = rng.gauss();
        float *dqf = dev_copy(qf), *dkv = dev_copy(kv), *dix = dev_copy(ix);
        float *qb1, *qb2, *iq1, *iq2, *o1, *o2; int *l1, *l2, *c1, *c2;
        SENKOU_CK(cudaMalloc(&qb1, (size_t)T * NH * HD * 4)); SENKOU_CK(cudaMalloc(&qb2, (size_t)T * NH * HD * 4));
        SENKOU_CK(cudaMalloc(&iq1, (size_t)T * IDX_H * IDX_D * 4)); SENKOU_CK(cudaMalloc(&iq2, (size_t)T * IDX_H * IDX_D * 4));
        SENKOU_CK(cudaMalloc(&o1, (size_t)T * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)T * NH * HD * 4));
        SENKOU_CK(cudaMalloc(&l1, (size_t)T * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&l2, (size_t)T * IDX_LST * 4));
        SENKOU_CK(cudaMalloc(&c1, T * 4)); SENKOU_CK(cudaMalloc(&c2, T * 4));
        int *ds = dev_copy(slot), *dp = dev_copy(pos);
        const BRows B{ds, dp};
        const AttnCacheB CB{K1, V1, IK1, IP1, sK, sIK, sIP, ctx};
        k_attn_prep_b<<<dim3(NH + NKV + IDX_H + 1, T), 256>>>(dqf, dkv, dix, w, CB, qb1, iq1, B, rp, use_idx);
        if (use_idx) k_idx_select_b<<<T, 1024, (ctx / IDX_CR + 1) * 4>>>(iq1, CB, l1, c1, B);
        k_attn_b_t<false><<<dim3(NH, T), 256>>>(qb1, dqf, CB, use_idx ? l1 : nullptr, use_idx ? c1 : nullptr, o1, B);
        for (int t = 0; t < T; t++) {
          const int s = slot[t];
          AttnCache C{K2 + s * sK, V2 + s * sK, IK2 + s * sIK, IP2 + s * sIP, ctx};
          Round R{pos[t], 0, {0, 0}};
          SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
          k_attn_prep<<<dim3(NH + NKV + IDX_H + 1, 1), 256>>>(dqf + (size_t)t * NH * 2 * HD, dkv + (size_t)t * 2 * NKV * HD, dix + (size_t)t * (IDX_H + 1) * IDX_D, w, C,
                                                             qb2 + (size_t)t * NH * HD, iq2 + (size_t)t * IDX_H * IDX_D, dR, rp, 1, use_idx);
          if (use_idx) k_idx_select<<<1, 1024, (ctx / IDX_CR + 1) * 4>>>(iq2 + (size_t)t * IDX_H * IDX_D, C.IP, l2 + (size_t)t * IDX_LST, c2 + t, dR);
          k_attn_t<false><<<dim3(NH, 1), 256>>>(qb2 + (size_t)t * NH * HD, dqf + (size_t)t * NH * 2 * HD, C, use_idx ? l2 + (size_t)t * IDX_LST : nullptr,
                                       use_idx ? c2 + t : nullptr, o2 + (size_t)t * NH * HD, dR, 1);
        }
        SENKOU_CK(cudaDeviceSynchronize());
        bad += m8_ndiff(host_copy(o1, (size_t)T * NH * HD), host_copy(o2, (size_t)T * NH * HD));
        bad += m8_ndiff(host_copy(qb1, (size_t)T * NH * HD), host_copy(qb2, (size_t)T * NH * HD));
        bad += m8_ndiff(host_copy(K1, K.size()), host_copy(K2, K.size())) + m8_ndiff(host_copy(V1, V.size()), host_copy(V2, V.size()));
        bad += m8_ndiff(host_copy(IK1, IK.size()), host_copy(IK2, IK.size())) + m8_ndiff(host_copy(IP1, IP.size()), host_copy(IP2, IP.size()));
        if (use_idx) {
          std::vector<int> n1 = host_copy(c1, T), n2 = host_copy(c2, T), h1 = host_copy(l1, (size_t)T * IDX_LST), h2 = host_copy(l2, (size_t)T * IDX_LST);
          for (int t = 0; t < T; t++) {
            if (n1[t] != n2[t]) { bad++; continue; }
            if (n1[t] < 0) continue;
            nqsa++;
            for (int i = 0; i < IDX_NB * IDX_CR; i++) bad += h1[(size_t)t * IDX_LST + i] != h2[(size_t)t * IDX_LST + i];
          }
        }
        rows += T;
        for (void* p : {(void*)K1, (void*)V1, (void*)IK1, (void*)IP1, (void*)K2, (void*)V2, (void*)IK2, (void*)IP2, (void*)dqf, (void*)dkv, (void*)dix, (void*)qb1, (void*)qb2,
                        (void*)iq1, (void*)iq2, (void*)o1, (void*)o2, (void*)l1, (void*)l2, (void*)c1, (void*)c2, (void*)ds, (void*)dp}) cudaFree(p);
      }
  report("b62 attn batch == S=1", bad == 0 && nqsa > 0, "indexer on/off x T = 1,2,4,8 x 2 (%d rows, %d with QSA, 8 slots, ctx %d): %d values differ (out, q, K/V/IK/IP of all slots, QSA list)",
         rows, nqsa, ctx, bad);
  cudaFree((void*)w.q_norm); cudaFree((void*)w.k_norm); cudaFree((void*)w.iq_norm); cudaFree((void*)w.ik_norm); cudaFree(dR);
}
// MoE top-p の indep（まとめた decode）: 各行の選択と重みが、その行だけを T = 1 で回したときと同じ（ほかの行の核に引きずられない）
static void test_b62_moe_indep() {
  Rng rng(623);
  float* dlog; MoeSched* dS; SENKOU_CK(cudaMalloc(&dlog, TMAX * NEXP * 4)); SENKOU_CK(cudaMalloc(&dS, sizeof(MoeSched)));
  int bad = 0, cases = 0, coupled = 0;
  for (int rep = 0; rep < 10; rep++)
    for (int T = 2; T <= TMAX; T++) {
      std::vector<float> lg((size_t)T * NEXP), base(NEXP);
      for (auto& v : base) v = rng.gauss() * 2.f;
      for (int t = 0; t < T; t++) for (int e = 0; e < NEXP; e++) lg[t * NEXP + e] = base[e] + rng.gauss() * 1.5f;
      SENKOU_CK(cudaMemcpy(dlog, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
      const float tau = 0.6f + 0.05f * (rep % 4);
      MoeTopP P{tau, tau, 4, 1}, Pc{tau, tau, 4, 0};
      MoeSched A, Cc, B;
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T, P); SENKOU_CK(cudaMemcpy(&A, dS, sizeof A, cudaMemcpyDeviceToHost));
      k_moe_sched<<<1, NEXP>>>(dlog, dS, T, Pc); SENKOU_CK(cudaMemcpy(&Cc, dS, sizeof Cc, cudaMemcpyDeviceToHost));
      for (int t = 0; t < T; t++) {
        k_moe_sched<<<1, NEXP>>>(dlog + (size_t)t * NEXP, dS, 1, P); SENKOU_CK(cudaMemcpy(&B, dS, sizeof B, cudaMemcpyDeviceToHost));
        for (int k = 0; k < TOPK; k++) {
          const int ua = A.sel_u[t * TOPK + k], ub = B.sel_u[k];
          if ((ua < 0) != (ub < 0)) { bad++; continue; }
          if (memcmp(&A.sel_w[t * TOPK + k], &B.sel_w[k], 4) != 0) bad++;
          if (ua >= 0 && (A.ue[ua] != B.ue[ub] || !((A.umask[ua] >> t) & 1))) bad++;
          const int uc = Cc.sel_u[t * TOPK + k];
          coupled += (uc < 0) != (ua < 0) || memcmp(&Cc.sel_w[t * TOPK + k], &A.sel_w[t * TOPK + k], 4) != 0;
        }
      }
      cases++;
    }
  report("b62 moe top-p indep rows", bad == 0 && coupled > 0, "%d cases (T = 2..%d, tau 0.6..0.75): %d (row, k) differ from the row alone (coupled mode differs in %d)", cases, TMAX, bad, coupled);
  cudaFree(dlog); cudaFree(dS);
}
// prefix cache: O_DIRECT の書き読み（4 KiB 揃え）、壊れたファイル・印違い・切れたファイルを使わないこと、RAM → SSD → RAM の段の移り、起動し直したときの目録
static void b62_rmdir(const std::string& dir) {  // 試験が作ったフォルダの中身（*.senkoupfx と書きかけ）だけを消す
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string nm = e->d_name;
      if (nm == "." || nm == "..") continue;
      unlink((dir + "/" + nm).c_str());
    }
    closedir(d);
  }
  rmdir(dir.c_str());
}
static void test_b62_prefix() {
  namespace P = senkou::pfx;
  const char* env = getenv("SENKOU_TEST_SSD_DIR");
  const std::string root = env && *env ? env : "/tmp/senkou_ssd_test";
  const std::string dir = root + "/b62-" + std::to_string(getpid());
  P::mkdir_p(dir);
  if (!P::direct_supported(dir)) {
    report("b62 prefix cache O_DIRECT", true, "SKIPPED: O_DIRECT not supported in %s (set SENKOU_TEST_SSD_DIR to an NVMe folder)", dir.c_str());
    b62_rmdir(dir);
    return;
  }
  Rng rng(624);
  const uint64_t sig = 0x1234567890abcdefull;
  auto mk = [&](int n, size_t pay, uint32_t seed) {
    std::vector<int> tok(n); for (auto& v : tok) v = (int)(rng.u32() % 248000u);
    auto b = P::make_blob(tok.data(), n, pay, sig);
    Rng r2(seed); for (size_t i = 0; i < pay; i++) b->payload()[i] = (uint8_t)r2.u32();
    P::seal(*b);
    return std::make_pair(tok, std::move(b));
  };
  int bad = 0;
  std::string why;
  // 1) 揃えと往復
  auto [tA, bA] = mk(1024, (size_t)3 * 1048576 + 123, 1);
  const P::Header hA = bA->hdr();
  bad += ((uintptr_t)bA->p % P::ALIGN) != 0 || hA.total_bytes % P::ALIGN != 0 || hA.payload_off % P::ALIGN != 0 || hA.tok_off % P::ALIGN != 0;
  const std::string fA = dir + "/a.senkoupfx";
  bad += !P::write_direct(fA, *bA, &why);
  struct stat st{}; stat(fA.c_str(), &st);
  bad += (size_t)st.st_size != hA.total_bytes || st.st_size % P::ALIGN != 0;
  {
    auto r = P::read_direct(fA, sig, &why);
    bad += !r || memcmp(r->p, bA->p, hA.total_bytes) != 0;
  }
  int rejected = 0;
  // 2) 印違い
  { std::string e; auto r = P::read_direct(fA, sig ^ 1, &e); rejected += !r && e.find("signature") != std::string::npos; }
  // 3) 本体の 1 バイトを変える / トークンを変える / 切る / magic を壊す（書くのは O_DIRECT でない普通の pwrite）
  auto corrupt = [&](size_t off, int mode) {
    const std::string f = dir + "/bad.senkoupfx";
    P::write_direct(f, *bA, nullptr);
    const int fd = open(f.c_str(), O_RDWR);
    bool io = fd >= 0;
    if (io && mode == 0) { uint8_t x = 0; io = pread(fd, &x, 1, (off_t)off) == 1; x ^= 0x40; io = io && pwrite(fd, &x, 1, (off_t)off) == 1; }
    else if (io) io = ftruncate(fd, (off_t)(hA.total_bytes - P::ALIGN)) == 0;
    if (fd >= 0) close(fd);
    if (!io) { unlink(f.c_str()); return std::string("IO FAILED"); }
    std::string e; auto r = P::read_direct(f, sig, &e);
    unlink(f.c_str());
    return !r ? e : std::string("ACCEPTED");
  };
  const std::string e1 = corrupt(hA.payload_off + 777777, 0), e2 = corrupt(hA.tok_off + 40, 0), e3 = corrupt(0, 1), e4 = corrupt(2, 0);
  rejected += e1.find("checksum") != std::string::npos;
  rejected += e2.find("checksum") != std::string::npos || e2.find("key") != std::string::npos;
  rejected += e3.find("size") != std::string::npos;
  rejected += e4.find("magic") != std::string::npos;
  unlink(fA.c_str());
  // 4) 段の移り: RAM に 1 件しか入らない → 2 件目で 1 件目が SSD へ → 引くと SSD で当たり、RAM へ上がり、次は RAM で当たる
  auto [tB, bB] = mk(1536, (size_t)2 * 1048576, 2);
  std::vector<uint8_t> payA(bA->payload(), bA->payload() + (size_t)3 * 1048576 + 123), payB(bB->payload(), bB->payload() + (size_t)2 * 1048576);
  int tiers_ok = 0;
  {
    P::Cache c; c.sig = sig; c.ram_cap = hA.total_bytes + 4096; c.ssd_cap = (size_t)64 << 20; c.ssd_dir = dir; c.verbose = false;
    c.open_ssd();
    c.put(std::move(bA));
    c.put(std::move(bB));  // A を追い出して SSD へ
    tiers_ok += c.ram_entries() == 1 && c.ssd_entries() == 1 && c.st.spilled == 1;
    std::vector<int> qa = tA; qa.push_back(5); qa.push_back(6);  // A の 1024 トークン + 続き
    const P::Blob* got = nullptr; int tier = 0;
    P::Hit hit;  // SSD の一時の塊はここが持つ（Codex 0062 #14）
    auto lk = [&](const std::vector<int>& q, int mx) { hit = c.lookup(q, 512, mx); got = hit.blob; tier = hit.tier; return hit.L; };
    int L = lk(qa, (int)qa.size() - 1);
    tiers_ok += L == 1024 && tier == 2 && got && memcmp(got->payload(), payA.data(), payA.size()) == 0;
    L = lk(qa, (int)qa.size() - 1);
    tiers_ok += L == 1024 && tier == 1 && got && memcmp(got->payload(), payA.data(), payA.size()) == 0;
    // 前の半分（512）だけ同じ列: 1024 の塊は使わない（キーはトークン列の全体）
    std::vector<int> qh(tA.begin(), tA.begin() + 600);
    L = lk(qh, 599);
    tiers_ok += L == 0;
    c.flush_to_ssd();  // RAM にある分も書く（B と、上がった A。A はもう SSD にある）
    tiers_ok += c.ssd_entries() == 2;
  }
  // 5) 起動し直し: 目録を作り直して SSD で当たる。印の違う Cache は使わない
  {
    P::Cache c; c.sig = sig; c.ram_cap = (size_t)64 << 20; c.ssd_cap = (size_t)64 << 20; c.ssd_dir = dir; c.verbose = false;
    c.open_ssd();
    std::vector<int> qb = tB; qb.push_back(1);
    P::Hit hit = c.lookup(qb, 512, (int)qb.size() - 1);
    const P::Blob* got = hit.blob; const int tier = hit.tier, L = hit.L;
    tiers_ok += c.ssd_entries() == 2 && L == 1536 && tier == 2 && got && memcmp(got->payload(), payB.data(), payB.size()) == 0;
    P::Cache d; d.sig = sig ^ 7; d.ram_cap = (size_t)64 << 20; d.ssd_cap = (size_t)64 << 20; d.ssd_dir = dir; d.verbose = false;
    d.open_ssd();
    tiers_ok += d.ssd_entries() == 0 && d.lookup(qb, 512, (int)qb.size() - 1).L == 0;
  }
  b62_rmdir(dir);
  report("b62 prefix cache O_DIRECT", bad == 0 && rejected == 5 && tiers_ok == 7,
         "round trip + 4 KiB alignment %s; rejected %d/5 (sig, payload byte [%s], token [%s], truncated [%s], magic [%s]); tiers %d/7", bad ? "BAD" : "ok",
         rejected, e1.c_str(), e2.c_str(), e3.c_str(), e4.c_str(), tiers_ok);
}
// mincore の補助: 触ったページ → 1、触っていない匿名ページ → 0、マップのない場所 → −1（呼び手は madvise に戻す）
static void test_b62_mincore() {
  const size_t n = (size_t)1 << 20;
  std::vector<uint8_t> a(n, 1);
  const int r1 = pages_resident(a.data(), n);
  uint8_t* m = (uint8_t*)mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  const int r2 = pages_resident(m, n);
  m[0] = 1;
  const int r3 = pages_resident(m, 4096), r4 = pages_resident(m, n);
  memset(m, 2, n);
  const int r5 = pages_resident(m + 100, n - 200);
  munmap(m, n);
  const int r6 = pages_resident(m, n);
  report("b62 mincore helper", r1 == 1 && r2 == 0 && r3 == 1 && r4 == 0 && r5 == 1 && r6 == -1,
         "touched %d, untouched anon %d, first page %d / rest %d, all touched (unaligned) %d, unmapped %d (want 1 0 1 0 1 -1)", r1, r2, r3, r4, r5, r6);
}
static void test_b62() {
  test_b62_ple();
  test_b62_gdn();
  test_b62_attn();
  test_b62_moe_indep();
  test_b62_prefix();
  test_b62_mincore();
}

// ---------------------------------------------------------------- cdx3: Codex 0062（a9422df..b765ed9）の修正
// prefix cache: ヘッダの溢れ（#5）・本体の大きさ（#6）
static void test_cdx3_header() {
  namespace P = senkou::pfx;
  const uint64_t sig = 0x5151;
  std::vector<int> tok(700); for (int i = 0; i < 700; i++) tok[i] = i * 3 + 1;
  auto b = P::make_blob(tok.data(), 700, 12345, sig);
  for (size_t i = 0; i < 12345; i++) b->payload()[i] = (uint8_t)i;
  P::seal(*b);
  const P::Header h0 = b->hdr();
  int ok = 0, n = 0;
  auto rej = [&](P::Header h, uint64_t fb, const char* want_why) {
    const char* why = ""; n++;
    const bool r = P::header_ok(h, sig, fb, &why);
    ok += !r && strstr(why, want_why) != nullptr;
  };
  { const char* why = ""; n++; ok += P::header_ok(h0, sig, h0.total_bytes, &why); }
  { P::Header h = h0; h.payload_bytes = UINT64_MAX - 100; rej(h, h0.total_bytes, "layout"); }
  // payload_off + payload_bytes が 2^64 を回って 4096 になり、total_bytes = 4096 のファイルと一致する（前は通り、チェックサムが範囲外を読んだ）
  { P::Header h = h0; h.payload_bytes = 0 - h.payload_off + 4096; h.total_bytes = 4096; rej(h, 4096, "layout"); }
  { P::Header h = h0; h.n_tok = 0xFFFFFFFFu; rej(h, h0.total_bytes, "n_tok"); }
  { P::Header h = h0; h.n_tok = 0; rej(h, h0.total_bytes, "n_tok"); }
  { P::Header h = h0; h.payload_off = UINT64_MAX - 10; rej(h, h0.total_bytes, "layout"); }
  { P::Header h = h0; h.total_bytes = UINT64_MAX & ~(uint64_t)4095; rej(h, h.total_bytes, "layout"); }
  rej(h0, h0.total_bytes + 4096, "size");
  rej(h0, 0, "size");  // 0 でも比べる（前は 0 なら比べなかった）
  report("cdx3 #5 prefix header overflow", ok == n, "%d/%d headers judged correctly (wrapped payload / n_tok / offsets / size)", ok, n);
  // #6: 本体の大きさがモデルの値と違う塊（チェックサムは正しい）
  auto want = [](uint32_t nt) -> uint64_t { return (uint64_t)nt * 20; };  // 700 → 14000（塊は 12345）
  auto want_ok = [](uint32_t) -> uint64_t { return 12345; };
  const char* w1 = ""; const char* w2 = "";
  const bool r1 = P::blob_ok(*b, sig, &w1, want), r2 = P::blob_ok(*b, sig, &w2, want_ok);
  report("cdx3 #6 short payload rejected", !r1 && strstr(w1, "payload size") && r2, "want 14000 B: %s (%s); want 12345 B: %s", r1 ? "ACCEPTED" : "rejected", w1, r2 ? "ok" : w2);
}
// prefix cache の I/O: symlink（#9）、EINTR・短い転送・I/O の失敗（#13）、--prefix-ram-mb 0（#14）
static int g_cdx3_pr_mode = 0, g_cdx3_pr_calls = 0;
static ssize_t cdx3_pread(int fd, void* b, size_t n, off_t off) {
  g_cdx3_pr_calls++;
  if (g_cdx3_pr_mode == 1) {  // 1 回おきに EINTR、成功は 8 KiB まで（揃った短い転送）
    if (g_cdx3_pr_calls % 2 == 1) { errno = EINTR; return -1; }
    return ::pread(fd, b, std::min<size_t>(n, 8192), off);
  }
  if (g_cdx3_pr_mode == 2 && n > 4096) { errno = EIO; return -1; }  // ヘッダ（4 KiB）は読めて本体が I/O の失敗
  if (g_cdx3_pr_mode == 3 && n > 4096) { const ssize_t r = ::pread(fd, b, n, off); return r > 100 ? 100 : r; }  // 本体の揃わない短い転送
  return ::pread(fd, b, n, off);
}
static void test_cdx3_io() {
  namespace P = senkou::pfx;
  const char* env = getenv("SENKOU_TEST_SSD_DIR");
  const std::string root = env && *env ? env : "/tmp/senkou_ssd_test";
  P::mkdir_p(root);
  const std::string dir = root + "/cdx3-" + std::to_string(getpid());
  P::mkdir_p(dir);
  if (!P::direct_supported(dir)) {
    report("cdx3 prefix cache I/O", true, "SKIPPED: O_DIRECT not supported in %s (set SENKOU_TEST_SSD_DIR to an NVMe folder)", dir.c_str());
    b62_rmdir(dir);
    return;
  }
  const uint64_t sig = 0x7777;
  const size_t pay = (size_t)256 << 10;
  auto payload_of = [pay](uint32_t) -> uint64_t { return pay; };
  std::vector<int> tok(1024); for (int i = 0; i < 1024; i++) tok[i] = 1000 + i;
  auto mk = [&]() { auto b = P::make_blob(tok.data(), 1024, pay, sig); for (size_t i = 0; i < pay; i++) b->payload()[i] = (uint8_t)(i * 7); P::seal(*b); return b; };
  std::vector<int> q = tok; q.push_back(1); q.push_back(2);
  // ---- #9 symlink
  int sym_ok = 0;
  const std::string victim = root + "/cdx3-victim-" + std::to_string(getpid());
  { FILE* f = fopen(victim.c_str(), "w"); if (f) { fputs("KEEP", f); fclose(f); } }
  auto victim_intact = [&]() { FILE* f = fopen(victim.c_str(), "r"); char b[16] = {}; if (!f) return false; size_t r = fread(b, 1, 15, f); fclose(f); return r == 4 && strcmp(b, "KEEP") == 0; };
  // a) 前の版の予測できる一時ファイル名を victim への symlink にしておいても、書き込みは victim を変えない
  const std::string fa = dir + "/a.senkoupfx";
  const std::string old_tmp = fa + ".tmp." + std::to_string(getpid());
  int sl1 = symlink(victim.c_str(), old_tmp.c_str());
  { auto b = mk(); std::string e; sym_ok += P::write_direct(fa, *b, &e) && victim_intact(); }
  struct stat st{};
  sym_ok += sl1 == 0 && lstat(old_tmp.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
  // b) 塊の名前の symlink は読まない（ELOOP → BAD）
  const std::string fl = dir + "/1111111111111111.senkoupfx";
  int sl2 = symlink(fa.c_str(), fl.c_str());
  { std::string e; P::Rd rs = P::Rd::OK; auto r = P::read_direct(fl, sig, &e, payload_of, &rs); sym_ok += sl2 == 0 && !r && rs == P::Rd::BAD; }
  // c) symlink のフォルダと group が書けるフォルダは使わない
  const std::string dlink = root + "/cdx3-dirlink-" + std::to_string(getpid());
  int sl3 = symlink(dir.c_str(), dlink.c_str());
  std::string why;
  { const int fd = P::open_dir_safe(dlink, &why); sym_ok += sl3 == 0 && fd < 0; if (fd >= 0) close(fd); }
  const std::string gw = root + "/cdx3-gw-" + std::to_string(getpid());
  mkdir(gw.c_str(), 0700); chmod(gw.c_str(), 0770);
  { const int fd = P::open_dir_safe(gw, &why); sym_ok += fd < 0 && why.find("group") != std::string::npos; if (fd >= 0) close(fd); }
  rmdir(gw.c_str());
  { P::Cache c; c.sig = sig; c.ram_cap = 0; c.ssd_cap = (size_t)64 << 20; c.ssd_dir = dlink; c.verbose = false; c.payload_of = payload_of;
    c.open_ssd(); sym_ok += c.ssd_dir.empty(); }
  // 目録は symlink を拾わない（a.senkoupfx の 1 件だけ）
  { P::Cache c; c.sig = sig; c.ram_cap = 0; c.ssd_cap = (size_t)64 << 20; c.ssd_dir = dir; c.verbose = false; c.payload_of = payload_of;
    c.open_ssd(); sym_ok += c.ssd_entries() == 1; }
  unlink(fl.c_str()); unlink(old_tmp.c_str()); unlink(dlink.c_str());
  sym_ok += victim_intact();
  unlink(victim.c_str());
  report("cdx3 #9 prefix cache symlinks", sym_ok == 8, "%d/8 (old tmp name symlink not followed, entry symlink rejected, symlinked / group-writable dir refused, catalog skips links)", sym_ok);
  // ---- #13 EINTR / 短い転送 / I/O の失敗。#14 --prefix-ram-mb 0
  int io_ok = 0;
  P::pread_fn() = cdx3_pread;
  {
    g_cdx3_pr_mode = 1; g_cdx3_pr_calls = 0;
    std::string e; P::Rd rs = P::Rd::BAD; auto r = P::read_direct(fa, sig, &e, payload_of, &rs);
    auto ref = mk();
    io_ok += r && rs == P::Rd::OK && memcmp(r->p, ref->p, ref->hdr().total_bytes) == 0 && g_cdx3_pr_calls > 40;
  }
  unlink(fa.c_str());
  long live0 = 0;
  {
    P::Cache c; c.sig = sig; c.ram_cap = 0; c.ssd_cap = (size_t)64 << 20; c.ssd_dir = dir; c.verbose = false; c.payload_of = payload_of;
    c.open_ssd();
    c.put(mk());  // RAM 0 → そのまま SSD へ
    io_ok += c.ram_entries() == 0 && c.ram_used == 0 && c.ssd_entries() == 1;
    const std::string f = dir + "/" + [&] { char nm[64]; snprintf(nm, sizeof nm, "%016llx.senkoupfx", (unsigned long long)P::prefix_key(tok.data(), 1024, sig)); return std::string(nm); }();
    // I/O の失敗（本体）・揃わない短い転送: 当たらないが、ファイルも目録も残る
    for (int mode : {2, 3}) {
      g_cdx3_pr_mode = mode;
      P::Hit h = c.lookup(q, 512, (int)q.size() - 1);
      io_ok += h.L == 0 && c.ssd_entries() == 1 && stat(f.c_str(), &st) == 0;
    }
    io_ok += c.st.ssd_io_err == 2 && c.st.ssd_bad == 0;
    // 治ったら当たる。RAM に入れないので呼び手が持ち、放せば残らない（#14）
    g_cdx3_pr_mode = 0;
    live0 = P::Blob::n_live();
    {
      P::Hit h = c.lookup(q, 512, (int)q.size() - 1);
      auto ref = mk();
      io_ok += h.L == 1024 && h.tier == 2 && h.owned && h.blob == h.owned.get() && memcmp(h.blob->payload(), ref->payload(), pay) == 0 && c.ram_used == 0;
      io_ok += P::Blob::n_live() == live0 + 2;  // h.owned と ref
      h.owned.reset();
      io_ok += P::Blob::n_live() == live0 + 1;  // ref だけ
    }
    io_ok += P::Blob::n_live() == live0;
    // 本当に壊れたら（本体の 1 バイト）消す
    { const int fd = open(f.c_str(), O_RDWR); uint8_t x = 0; bool w = fd >= 0 && pread(fd, &x, 1, 4096 * 2 + 100) == 1; x ^= 1; w = w && pwrite(fd, &x, 1, 4096 * 2 + 100) == 1; if (fd >= 0) close(fd);
      P::Hit h = c.lookup(q, 512, (int)q.size() - 1);
      io_ok += w && h.L == 0 && c.st.ssd_bad == 1 && c.ssd_entries() == 0 && stat(f.c_str(), &st) != 0; }
  }
  P::pread_fn() = ::pread;
  report("cdx3 #13/#14 prefix cache reads", io_ok == 10, "%d/10 (EINTR + short aligned reads, EIO / short unaligned keep the file, ram-mb 0 hit owned by caller and freed, corrupt file unlinked)", io_ok);
  b62_rmdir(dir);
}
// #15 小さな temperature のサンプリング
static void test_cdx3_sample() {
  using serve::sample_cands;
  int bad = 0, n = 0;
  const int ids[5] = {7, 3, 9, 4, 5};
  const float lg[5] = {10.f, 9.99f, -5.f, NAN, INFINITY};
  for (float t : {1e-6f, 1e-30f, 1e-38f, 1e-45f})
    for (double u : {0.0, 0.5, 0.999999}) { n++; bad += sample_cands(ids, lg, 5, t, 0, 1.f, 0.f, u) != 7; }
  // 同点（temperature 1e-40）: 番号の小さい方が先、u で半々
  const int ti[2] = {2, 1}; const float tl[2] = {5.f, 5.f};
  n += 2; bad += sample_cands(ti, tl, 2, 1e-40f, 0, 1.f, 0.f, 0.25) != 1; bad += sample_cands(ti, tl, 2, 1e-40f, 0, 1.f, 0.f, 0.75) != 2;
  // 有限の候補がない → ids[0]
  const float nf[2] = {NAN, INFINITY};
  n++; bad += sample_cands(ti, nf, 2, 0.7f, 0, 1.f, 0.f, 0.3) != 2;
  // 極端な logit（差が float を超える）
  const float big[2] = {3e38f, -3e38f};
  n++; bad += sample_cands(ti, big, 2, 1.f, 0, 1.f, 0.f, 0.999) != 2;
  // 普通の temperature: logit {0, ln 3} → 1/4・3/4
  const float l2[2] = {0.f, logf(3.f)};
  int c3 = 0; for (int i = 0; i < 1000; i++) c3 += sample_cands(ti, l2, 2, 1.f, 0, 1.f, 0.f, (i + 0.5) / 1000.0) == 1;
  n++; bad += std::abs(c3 - 750) > 2;
  report("cdx3 #15 tiny temperature sampling", bad == 0, "%d/%d cases wrong (temps 1e-6..1e-45 pick the max, ties, non-finite, 3e38 logits, 1:3 split %d/1000)", bad, n, c3);
}
// #16 整数の欄（int64 / uint64 をそのまま）
static void test_cdx3_json() {
  using serve::J;
  int bad = 0, n = 0;
  auto parse = [](const char* s, J& j) { return serve::parse_json(s, j); };  // parse_json は j を空にしてから読む
  J j;
  n++; bad += !parse("{\"seed\":18446744073709551615,\"a\":9007199254740993,\"b\":-9223372036854775808,\"c\":1.0,\"d\":1e3,\"e\":9223372036854775808,\"f\":-1}", j);
  uint64_t u = 0; int64_t i = 0;
  n++; bad += !(j.get("seed")->u64(&u) && u == 18446744073709551615ull);
  n++; bad += j.get("seed")->i64(&i);  // int64 を超える
  n++; bad += !(j.get("a")->i64(&i) && i == 9007199254740993ll);  // 2^53 + 1（double では 2^53 に丸まる）
  n++; bad += !(j.get("b")->i64(&i) && i == INT64_MIN);
  n++; bad += j.get("c")->i64(&i) || j.get("d")->i64(&i) || j.get("c")->u64(&u);  // 小数点・指数は整数でない
  n++; bad += j.get("e")->i64(&i) || !(j.get("e")->u64(&u) && u == 9223372036854775808ull);
  n++; bad += !(j.get("f")->i64(&i) && i == -1) || j.get("f")->u64(&u);
  J k;
  n++; bad += parse("{\"x\":01}", k) || parse("{\"x\":-}", k) || parse("{\"x\":1.}", k) || parse("{\"x\":.5}", k) || parse("{\"x\":1e}", k);
  n++; bad += !parse("{\"x\":-0.5e-3}", k) || std::fabs(k.get("x")->n + 0.5e-3) > 1e-12;
  n++; bad += !(parse("{\"x\":-99999999999999999999}", k) && !k.get("x")->i64(&i));
  // id の返し
  J h1, h2, h3, h4;
  parse("{\"op\":\"health\",\"id\":\"abc\\\"d\"}", h1); parse("{\"op\":\"health\",\"id\":12345678901234567890}", h2); parse("{\"op\":\"health\",\"id\":1.5}", h3); parse("{\"op\":\"health\"}", h4);
  n++; bad += serve::id_echo(h1) != ",\"id\":\"abc\\\"d\"" || serve::id_echo(h2) != ",\"id\":12345678901234567890" || serve::id_echo(h3) != "" || serve::id_echo(h4) != "";
  report("cdx3 #16 exact integer JSON fields", bad == 0, "%d/%d checks failed (uint64 seed, 2^53+1, INT64_MIN, 1.0 / 1e3 not integers, range, grammar, id echo)", bad, n);
}
// #3 #4 #8 #10 ソケット（生きているリスナー・ソケットでないパス・conn_id・遅い接続・長すぎる行）
static int cdx3_connect(const std::string& p) {
  const int c = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_un sa{}; sa.sun_family = AF_UNIX; memcpy(sa.sun_path, p.c_str(), p.size() + 1);
  if (connect(c, (sockaddr*)&sa, sizeof sa) != 0) { close(c); return -1; }
  return c;
}
static void cdx3_sendall(int fd, const std::string& s) { size_t o = 0; while (o < s.size()) { const ssize_t w = ::send(fd, s.data() + o, s.size() - o, MSG_NOSIGNAL); if (w <= 0) return; o += (size_t)w; } }
// 相手が閉じるか timeout まで読む。*closed に閉じたか
static std::string cdx3_read(int fd, int timeout_ms, bool* closed = nullptr) {
  std::string o; if (closed) *closed = false;
  const auto t0 = std::chrono::steady_clock::now();
  while (true) {
    const int left = timeout_ms - (int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    if (left <= 0) break;
    pollfd p{fd, POLLIN, 0};
    if (poll(&p, 1, left) <= 0) break;
    char b[4096]; const ssize_t r = recv(fd, b, sizeof b, 0);
    if (r <= 0) { if (closed) *closed = true; break; }
    o.append(b, (size_t)r);
    if (!closed && o.find('\n') != std::string::npos) break;
  }
  return o;
}
static bool cdx3_pop(serve::Ipc& ip, serve::Msg& m, bool want_disc, uint64_t conn = 0) {
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) {
    if (!ip.pop(m, 100)) continue;
    if (m.disconnect == want_disc && (conn == 0 || m.conn == conn)) return true;
  }
  return false;
}
static void test_cdx3_ipc() {
  const std::string sd = "/tmp/senkou_cdx3_" + std::to_string(getpid());
  mkdir(sd.c_str(), 0700);
  int ok = 0, n = 0;
  std::string why;
  // ソケットでないパスは消さずに断る
  const std::string fr = sd + "/regular";
  { FILE* f = fopen(fr.c_str(), "w"); if (f) { fputs("data", f); fclose(f); } }
  { serve::Ipc ip; n++; struct stat st{}; ok += !ip.start(fr) && stat(fr.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size == 4; }
  // 生きているリスナーは断る（そのリスナーはそのまま使える）
  const std::string fl = sd + "/live.sock";
  const int L = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  { sockaddr_un sa{}; sa.sun_family = AF_UNIX; memcpy(sa.sun_path, fl.c_str(), fl.size() + 1); bind(L, (sockaddr*)&sa, sizeof sa); listen(L, 4); }
  { serve::Ipc ip; n++; const bool started = ip.start(fl); const int c = cdx3_connect(fl); ok += !started && c >= 0; if (c >= 0) close(c); }
  close(L);  // ファイルは残る = 止まった残り
  // 止まった残りは消して使う
  serve::Ipc ip;
  ip.lim.max_out = 65536; ip.lim.max_line = 1024;
  n++; ok += ip.start(fl);
  // conn_id: A を閉じた後に B（同じ fd の番号になりうる）へ、A 宛ては届かない
  serve::Msg m;
  const int A = cdx3_connect(fl);
  cdx3_sendall(A, "{\"op\":\"health\",\"id\":1}\n");
  const bool gA = cdx3_pop(ip, m, false); const uint64_t ca = m.conn;
  close(A);
  const bool dA = cdx3_pop(ip, m, true, ca);
  const int B = cdx3_connect(fl);
  cdx3_sendall(B, "{\"op\":\"health\",\"id\":2}\n");
  const bool gB = cdx3_pop(ip, m, false); const uint64_t cb = m.conn;
  const bool sa = ip.send(ca, "{\"to\":\"A\"}"), sb = ip.send(cb, "{\"to\":\"B\"}");
  const std::string rb = cdx3_read(B, 1000);
  n++; ok += gA && dA && gB && ca != cb && !sa && sb && rb == "{\"to\":\"B\"}\n";
  // 遅い（読まない）接続: send は待たずに false になり、切られる
  const int C = cdx3_connect(fl);
  { int sz = 4096; setsockopt(C, SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz); }
  cdx3_sendall(C, "{\"op\":\"health\"}\n");
  const bool gC = cdx3_pop(ip, m, false); const uint64_t cc = m.conn;
  const std::string line(4000, 'x');
  const auto t0 = std::chrono::steady_clock::now();
  int sent = 0; bool refused = false;
  for (int i = 0; i < 1024 && !refused; i++) { if (ip.send(cc, line)) sent++; else refused = true; }
  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool dC = cdx3_pop(ip, m, true, cc);
  n++; ok += gC && refused && el < 1.0 && dC && ip.n_slow_dropped.load() == 1;
  close(C);
  // 長すぎる行: error を返して切る
  const int D = cdx3_connect(fl);
  cdx3_sendall(D, std::string(4096, 'a'));
  bool closed = false;
  const std::string rd = cdx3_read(D, 2000, &closed);
  n++; ok += rd.find("line too long") != std::string::npos && closed;
  close(D); close(B);
  // 終わり: 自分のソケットは消す
  ip.shutdown();
  { struct stat st{}; n++; ok += lstat(fl.c_str(), &st) != 0; }
  // 置き換えられたパスは消さない
  const std::string f4 = sd + "/four.sock";
  {
    serve::Ipc ip4; const bool s4 = ip4.start(f4);
    unlink(f4.c_str());
    FILE* f = fopen(f4.c_str(), "w"); if (f) { fputs("other", f); fclose(f); }
    ip4.shutdown();
    struct stat st{}; n++; ok += s4 && stat(f4.c_str(), &st) == 0 && S_ISREG(st.st_mode);
  }
  unlink(f4.c_str()); unlink(fr.c_str()); rmdir(sd.c_str());
  report("cdx3 #3/#4/#8/#10 ipc sockets", ok == n, "%d/%d (non-socket path kept, live listener refused, stale reused, conn_id after close, slow client dropped in %.3f s after %d lines, long line closed, own socket unlinked, replaced path kept)",
         ok, n, el, sent);
}
static void test_cdx3() {
  test_cdx3_header();
  test_cdx3_io();
  test_cdx3_sample();
  test_cdx3_json();
  test_cdx3_ipc();
}


#ifdef SENKOU_ARCH_35B
// 0067 wave2: (1) k_head1_mma（int8 mma、n ≤ 32）の点数が k_head1_score（8 行ずつ）とビット単位で同じ。行数は 16 の倍数でない。
// (2) 行モードの HC（k_hc_dn_r + k_hc_dn_fin + k_hc_upmix_r）を前の行モード（k_hc_dn16<true,2> の split 32 + fin + k_hc_upmix16<true>）と比べる
// 0068 Phase 3A: topk2（gmax の下限で絞る 2 起動）が前の 2 段（k_topk_a / k_topk_b）と同じ候補（集合と並び）を返す。
// 行 248,320 / 20,011 / 3,000、KTOP 64 / 128 / 256 / 1024、T 1..8、点数は連続値 / 粗く量子化（同点が多い）/ 全部同じ（候補が溢れて行全体から）、extra あり
static void test_topk2() {
  Rng rng(683);
  int ncase = 0, nbad = 0;
  for (int rows : {248320, 20011, 3000}) {
    float* ds; int *c0, *c1, *dex; uint32_t* bk; int* bi;
    SENKOU_CK(cudaMalloc(&ds, (size_t)TMAX * rows * 4)); SENKOU_CK(cudaMalloc(&c0, TMAX * 1025 * 4)); SENKOU_CK(cudaMalloc(&c1, TMAX * 1025 * 4));
    SENKOU_CK(cudaMalloc(&bk, (size_t)TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&bi, (size_t)TMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&dex, TMAX * 4));
    { std::vector<int> ex(TMAX); for (int i = 0; i < TMAX; i++) ex[i] = 1000 + i; SENKOU_CK(cudaMemcpy(dex, ex.data(), TMAX * 4, cudaMemcpyHostToDevice)); }
    for (int mode = 0; mode < 3; mode++) {
      std::vector<float> sc((size_t)TMAX * rows);
      for (auto& v : sc) v = mode == 0 ? rng.gauss() * 3.f : mode == 1 ? std::round(rng.gauss() * 4.f) * 0.25f : 1.5f;
      SENKOU_CK(cudaMemcpy(ds, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
      for (int ktop : {64, 128, 256, 1024}) {
        if (ktop > rows) continue;
        for (int T : {1, 3, 4, 5, 8}) {
          for (int ext = 0; ext < 2; ext++) {
            const int nc = ktop + ext;
            const int sv = topk2_flag();
            SENKOU_CK(cudaMemset(c0, 0xff, TMAX * 1025 * 4)); SENKOU_CK(cudaMemset(c1, 0xfe, TMAX * 1025 * 4));
            topk2_flag() = 0; launch_topk(ds, rows, ktop, nc, ext ? dex : nullptr, T, bk, bi, c0, 0);
            topk2_flag() = 1; launch_topk(ds, rows, ktop, nc, ext ? dex : nullptr, T, bk, bi, c1, 0);
            topk2_flag() = sv;
            SENKOU_CK(cudaDeviceSynchronize());
            const auto a = host_copy(c0, (size_t)T * nc), b = host_copy(c1, (size_t)T * nc);
            ncase++; nbad += memcmp(a.data(), b.data(), a.size() * 4) != 0;
          }
        }
      }
    }
    cudaFree(ds); cudaFree(c0); cudaFree(c1); cudaFree(bk); cudaFree(bi); cudaFree(dex);
  }
  report("topk2 == topk (2 stage)", nbad == 0, "%d cases (rows 248320/20011/3000 x continuous/coarse ties/all equal x ktop 64..1024 x T x extra): %d differ", ncase, nbad);
}
static void test_w2() {
  Rng rng(672);
  {
    const int rows = 20011, K = E;
    std::vector<float> W((size_t)rows * K);
    for (auto& v : W) v = rng.gauss();
    std::vector<uint32_t> bits; std::vector<float> sc;
    build_head1_host(W.data(), rows, K, bits, sc);
    Head1 h{rows, K, K / 32, dev_copy(bits), dev_copy(sc)};
    float *dx, *s0, *s1, *sct; int8_t* xq; int* sqt;
    SENKOU_CK(cudaMalloc(&dx, (size_t)32 * K * 4)); SENKOU_CK(cudaMalloc(&s0, (size_t)32 * rows * 4)); SENKOU_CK(cudaMalloc(&s1, (size_t)32 * rows * 4));
    SENKOU_CK(cudaMalloc(&xq, (size_t)32 * K)); SENKOU_CK(cudaMalloc(&sct, 32 * 4)); SENKOU_CK(cudaMalloc(&sqt, 32 * 4));
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32}) {  // 0068 Phase 3A: 1..8（S = 1 の検証と DFlash2 の出力層で n ≥ 3 に使う）
      std::vector<float> x((size_t)n * K);
      for (int t = 0; t < n; t++) { const float a = t == 3 ? 0.f : (0.1f + 3.f * rng.uni()); for (int k = 0; k < K; k++) x[(size_t)t * K + k] = rng.gauss() * a; }
      SENKOU_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
      SENKOU_CK(cudaMemset(s0, 0xff, (size_t)32 * rows * 4)); SENKOU_CK(cudaMemset(s1, 0xfe, (size_t)32 * rows * 4));
      for (int c0 = 0; c0 < n; c0 += TMAX) launch_head1_score(std::min(TMAX, n - c0), h, dx + (size_t)c0 * K, K, nullptr, s0 + (size_t)c0 * rows, 0);
      launch_head1_mma(h, dx, K, n, xq, sct, sqt, s1, 0);
      SENKOU_CK(cudaDeviceSynchronize());
      const std::vector<float> a = host_copy(s0, (size_t)n * rows), b = host_copy(s1, (size_t)n * rows);
      const int nd = (int)std::count_if(a.begin(), a.end(), [&, i = 0](float) mutable { const size_t j = i++; return memcmp(&a[j], &b[j], 4) != 0; });
      report("w2 head1_mma", nd == 0, "rows %d, n %d: %d of %zu scores differ bitwise from k_head1_score", rows, n, nd, a.size());
    }
    cudaFree(dx); cudaFree(s0); cudaFree(s1); cudaFree(xq); cudaFree(sct); cudaFree(sqt); cudaFree((void*)h.bits); cudaFree((void*)h.scale);
  }
  {
    std::vector<__half> wd((size_t)HD_N * HCD), wu((size_t)HCD * LR);
    for (auto& v : wd) v = __float2half(rng.gauss() * 0.02f);
    for (auto& v : wu) v = __float2half(rng.gauss() * 0.05f);
    std::vector<float> wn(HCD);
    for (auto& v : wn) v = 1.f + 0.2f * rng.sym();
    __half *dWd = dev_copy(wd), *dWu = dev_copy(wu);
    float* dwn = dev_copy(wn);
    for (int n : {3, 16, 32, 45}) {
      std::vector<__half> xh((size_t)n * HCD);
      for (auto& v : xh) v = __float2half(rng.gauss());
      __half* dxh = dev_copy(xh);
      float *part, *inj0, *inj1, *m0, *m1, *rs; __half *lo0, *lo1, *h0, *h1;
      SENKOU_CK(cudaMalloc(&part, (size_t)HD_SPLIT * n * HD_N * 4)); SENKOU_CK(cudaMalloc(&inj0, n * HC * 4)); SENKOU_CK(cudaMalloc(&inj1, n * HC * 4));
      SENKOU_CK(cudaMalloc(&m0, (size_t)n * E * 4)); SENKOU_CK(cudaMalloc(&m1, (size_t)n * E * 4)); SENKOU_CK(cudaMalloc(&rs, n * HC * 4));
      SENKOU_CK(cudaMalloc(&lo0, (size_t)n * LR * 2)); SENKOU_CK(cudaMalloc(&lo1, (size_t)n * LR * 2)); SENKOU_CK(cudaMalloc(&h0, (size_t)n * E * 2)); SENKOU_CK(cudaMalloc(&h1, (size_t)n * E * 2));
      smem_prepare((const void*)k_hc_upmix16<true>, HU_SMEM, "k_hc_upmix16 xh");
      k_hc_dn16<true, 2><<<dim3(1, HD_SPLIT), 256>>>(nullptr, dxh, dwn, dWd, n, rs, lo0, inj0, part);
      k_hc_dn_fin<<<(n * HD_N + 255) / 256, 256>>>(part, HD_SPLIT, n, lo0, inj0);
      k_hc_upmix16<true><<<dim3(1, E / HU_KW), 256, HU_SMEM>>>(lo0, dWu, nullptr, dxh, nullptr, dwn, n, m0, h0);
      switch ((n + 7) / 8) {
        case 1: hc_rows_go<1>(dxh, dWd, dWu, n, lo1, inj1, m1, h1, part, 0); break;
        case 2: hc_rows_go<2>(dxh, dWd, dWu, n, lo1, inj1, m1, h1, part, 0); break;
        case 4: hc_rows_go<4>(dxh, dWd, dWu, n, lo1, inj1, m1, h1, part, 0); break;
        default: hc_rows_go<6>(dxh, dWd, dWu, n, lo1, inj1, m1, h1, part, 0); break;
      }
      SENKOU_CK(cudaDeviceSynchronize());
      const double em = m8_rel(host_copy(m1, (size_t)n * E), host_copy(m0, (size_t)n * E)), ei = m8_rel(host_copy(inj1, n * HC), host_copy(inj0, n * HC));
      const std::vector<__half> l0 = host_copy(lo0, (size_t)n * LR), l1 = host_copy(lo1, (size_t)n * LR);
      double el = 0, ml = 0;
      for (size_t i = 0; i < l0.size(); i++) { el = std::max(el, (double)fabsf(__half2float(l0[i]) - __half2float(l1[i]))); ml = std::max(ml, (double)fabsf(__half2float(l0[i]))); }
      report("w2 hc rows", em < 2e-3 && ei < 1e-5 && el / ml < 2e-3, "n %d: mixed rel %.2e, inject rel %.2e, lo16 max diff / max %.2e vs k_hc_dn16 split + k_hc_upmix16", n, em, ei, el / ml);
      cudaFree(dxh); cudaFree(part); cudaFree(inj0); cudaFree(inj1); cudaFree(m0); cudaFree(m1); cudaFree(rs); cudaFree(lo0); cudaFree(lo1); cudaFree(h0); cudaFree(h1);
    }
    cudaFree(dWd); cudaFree(dWu); cudaFree(dwn);
  }
  {  // 0067 wave2: k_moe16w の共有メモリの形（詰め物なし + 塊の入れ替え）が前の形（PAD）とビット一致すること。n 3 / 16 / 32、偏りのある選び方
    auto rnv = [&](int64_t rows, int K) {
      const int ng = K / 256, rb = ng * 144;
      std::vector<uint8_t> q((size_t)rows * rb);
      for (auto& b : q) b = (uint8_t)rng.u32();
      for (int64_t row = 0; row < rows; row++) for (int gi = 0; gi < ng; gi++) for (int j = 0; j < 16; j++) q[(size_t)row * rb + gi * 144 + 128 + j] = (uint8_t)(0x30 + (rng.u32() % 16));
      std::vector<float> d(rows); for (auto& v : d) v = 1e-3f * (0.5f + rng.uni());
      QW w{}; w.fmt = FMT_NVFP4; w.K = K; w.rows = (int)rows; w.q_rs = rb; w.q = dev_copy(q); w.d = (const __half*)dev_copy(d);
      return w;
    };
    MoeW mw{}; mw.gate = rnv((int64_t)NEXP * FF, E); mw.up = rnv((int64_t)NEXP * FF, E); mw.down = rnv((int64_t)NEXP * E, FF);
    smem_prepare((const void*)k_moe16w<true>, MWCfg<true>::SMEM, "k_moe16w"); smem_prepare((const void*)k_moe16w<false>, MWCfg<false>::SMEM, "k_moe16w");
    smem_prepare((const void*)k_moe16w<true, true>, MWCfg<true, true>::SMEM, "k_moe16w pad"); smem_prepare((const void*)k_moe16w<false, true>, MWCfg<false, true>::SMEM, "k_moe16w pad");
    for (int n : {3, 16, 32}) {
      std::vector<int> sel((size_t)n * TOPK), cnt(NEXP, 0);
      for (int t = 0; t < n; t++) {
        std::vector<bool> used(NEXP, false);
        for (int k = 0; k < TOPK; k++) { int e; do { e = (int)(NEXP * powf(rng.uni(), 2.5f)) % NEXP; } while (used[e]); used[e] = true; sel[(size_t)t * TOPK + k] = e; cnt[e]++; }
      }
      int ni = 0; for (int c : cnt) ni += (c + MS_TR - 1) / MS_TR;
      const int im = t8_items_max(n * TOPK, MS_TR);
      int* d_sel = dev_copy(sel); int* d_cnt = dev_copy(cnt);
      int *eoff, *ecur, *items, *elist, *rec;
      SENKOU_CK(cudaMalloc(&eoff, (NEXP + 1) * 4)); SENKOU_CK(cudaMalloc(&ecur, NEXP * 4)); SENKOU_CK(cudaMalloc(&items, im * 4)); SENKOU_CK(cudaMalloc(&elist, n * TOPK * 4)); SENKOU_CK(cudaMalloc(&rec, (size_t)im * MW_REC * 4));
      std::vector<__half> xh((size_t)n * E); for (auto& v : xh) v = __float2half(rng.gauss());
      __half* x16 = dev_copy(xh); __half *h0, *h1, *p0, *p1;
      SENKOU_CK(cudaMalloc(&h0, (size_t)n * TOPK * FF * 2)); SENKOU_CK(cudaMalloc(&h1, (size_t)n * TOPK * FF * 2)); SENKOU_CK(cudaMalloc(&p0, (size_t)n * TOPK * E * 2)); SENKOU_CK(cudaMalloc(&p1, (size_t)n * TOPK * E * 2));
      SENKOU_CK(cudaMemset(h0, 0, (size_t)n * TOPK * FF * 2)); SENKOU_CK(cudaMemset(h1, 0, (size_t)n * TOPK * FF * 2));
      SENKOU_CK(cudaMemset(p0, 0, (size_t)n * TOPK * E * 2)); SENKOU_CK(cudaMemset(p1, 0, (size_t)n * TOPK * E * 2));
      k_t8_scan<MS_TR><<<1, NEXP>>>(d_cnt, eoff, ecur, items);
      k_pf_fill<<<(n * TOPK + 255) / 256, 256>>>(d_sel, n * TOPK, ecur, elist);
      k_moe_rec<<<im, MS_TR>>>(d_cnt, eoff, elist, items, rec);
      k_moe16w<true, true><<<dim3(2 * FF / 128, im), 256, MWCfg<true, true>::SMEM>>>(mw, eoff, rec, x16, h0);
      k_moe16w<false, true><<<dim3(E / 128, im), 256, MWCfg<false, true>::SMEM>>>(mw, eoff, rec, h0, p0);
      k_moe16w<true><<<dim3(2 * FF / 128, im), 256, MWCfg<true>::SMEM>>>(mw, eoff, rec, x16, h1);
      k_moe16w<false><<<dim3(E / 128, im), 256, MWCfg<false>::SMEM>>>(mw, eoff, rec, h1, p1);
      SENKOU_CK(cudaDeviceSynchronize());
      const std::vector<__half> a0 = host_copy(h0, (size_t)n * TOPK * FF), a1 = host_copy(h1, (size_t)n * TOPK * FF), b0 = host_copy(p0, (size_t)n * TOPK * E), b1 = host_copy(p1, (size_t)n * TOPK * E);
      size_t dh = 0, dp = 0, nz = 0;
      for (size_t i = 0; i < a0.size(); i++) { dh += memcmp(&a0[i], &a1[i], 2) != 0; nz += __half2float(a0[i]) != 0.f; }
      for (size_t i = 0; i < b0.size(); i++) dp += memcmp(&b0[i], &b1[i], 2) != 0;
      report("w2 moe16w smem", dh == 0 && dp == 0 && nz > a0.size() / 2, "n %d (items %d): gu %zu of %zu differ, dn %zu of %zu differ bitwise from the padded layout (%zu nonzero h)", n, ni, dh, a0.size(), dp,
             b0.size(), nz);
      cudaFree(d_sel); cudaFree(d_cnt); cudaFree(eoff); cudaFree(ecur); cudaFree(items); cudaFree(elist); cudaFree(rec); cudaFree(x16); cudaFree(h0); cudaFree(h1); cudaFree(p0); cudaFree(p1);
    }
  }
}
// 0067 wave3: prefill の高速化がビット一致すること
//  - k_moe16r（gate/up の重みを 1 スレッド 1 行・64 B ずつ）と k_moe16<GU, 0, 256>
//  - k_gdn_rec16 の TPB 2 と 1（出力と最後の S）、k_gdn_norm16h と k_gdn_norm16 + k_pf_to16
//  - k_fa16g の fp16 の出力（out16）と fp32 の出力 + k_pf_to16
//  - WorkPool（submit / wait を繰り返して、どの仕事も 1 回ずつ）
static void test_w3() {
  Rng rng(673);
  {
    auto rnv = [&](int64_t rows, int K) {
      const int ng = K / 256, rb = ng * 144;
      std::vector<uint8_t> q((size_t)rows * rb);
      for (auto& b : q) b = (uint8_t)rng.u32();
      for (int64_t row = 0; row < rows; row++) for (int gi = 0; gi < ng; gi++) for (int j = 0; j < 16; j++) q[(size_t)row * rb + gi * 144 + 128 + j] = (uint8_t)(0x30 + (rng.u32() % 16));
      std::vector<float> d(rows); for (auto& v : d) v = 1e-3f * (0.5f + rng.uni());
      QW w{}; w.fmt = FMT_NVFP4; w.K = K; w.rows = (int)rows; w.q_rs = rb; w.q = dev_copy(q); w.d = (const __half*)dev_copy(d);
      return w;
    };
    MoeW mw{}; mw.gate = rnv((int64_t)NEXP * FF, E); mw.up = rnv((int64_t)NEXP * FF, E);
    constexpr int SM = 2 * (256 + M16_TR) * M16_KS * 2;
    smem_prepare((const void*)k_moe16<true, 0, 256>, SM, "k_moe16"); smem_prepare((const void*)k_moe16r, SM, "k_moe16r");
    for (int n : {5, 300, 2048}) {
      std::vector<int> sel((size_t)n * TOPK), cnt(NEXP, 0);
      for (int t = 0; t < n; t++) {
        std::vector<bool> used(NEXP, false);
        for (int k = 0; k < TOPK; k++) { int e; do { e = (int)(NEXP * powf(rng.uni(), 2.5f)) % NEXP; } while (used[e]); used[e] = true; sel[(size_t)t * TOPK + k] = e; cnt[e]++; }
      }
      const int im = t8_items_max(n * TOPK, M16_TR);
      int* d_sel = dev_copy(sel); int* d_cnt = dev_copy(cnt);
      int *eoff, *ecur, *items, *elist;
      SENKOU_CK(cudaMalloc(&eoff, (NEXP + 1) * 4)); SENKOU_CK(cudaMalloc(&ecur, NEXP * 4)); SENKOU_CK(cudaMalloc(&items, im * 4)); SENKOU_CK(cudaMalloc(&elist, n * TOPK * 4));
      std::vector<__half> xh((size_t)n * E); for (auto& v : xh) v = __float2half(rng.gauss());
      __half* x16 = dev_copy(xh); __half *h0, *h1;
      SENKOU_CK(cudaMalloc(&h0, (size_t)n * TOPK * FF * 2)); SENKOU_CK(cudaMalloc(&h1, (size_t)n * TOPK * FF * 2));
      SENKOU_CK(cudaMemset(h0, 0, (size_t)n * TOPK * FF * 2)); SENKOU_CK(cudaMemset(h1, 0xff, (size_t)n * TOPK * FF * 2));
      k_t8_scan<M16_TR><<<1, NEXP>>>(d_cnt, eoff, ecur, items);
      k_pf_fill<<<(n * TOPK + 255) / 256, 256>>>(d_sel, n * TOPK, ecur, elist);
      k_moe16<true, 0, 256><<<dim3(2 * FF / 256, im), 256, SM>>>(mw, d_cnt, eoff, elist, items, x16, h0);
      k_moe16r<<<dim3(2 * FF / 256, im), 256, SM>>>(mw, d_cnt, eoff, elist, items, x16, h1);
      SENKOU_CK(cudaDeviceSynchronize());
      const std::vector<__half> a0 = host_copy(h0, (size_t)n * TOPK * FF), a1 = host_copy(h1, (size_t)n * TOPK * FF);
      size_t dh = 0, nz = 0;
      for (size_t i = 0; i < a0.size(); i++) { dh += memcmp(&a0[i], &a1[i], 2) != 0; nz += __half2float(a0[i]) != 0.f; }
      report("w3 moe16r", dh == 0 && nz > a0.size() / 2, "n %d: gate/up %zu of %zu differ bitwise from k_moe16 (%zu nonzero)", n, dh, a0.size(), nz);
      cudaFree(d_sel); cudaFree(d_cnt); cudaFree(eoff); cudaFree(ecur); cudaFree(items); cudaFree(elist); cudaFree(x16); cudaFree(h0); cudaFree(h1);
    }
    cudaFree((void*)mw.gate.q); cudaFree((void*)mw.gate.d); cudaFree((void*)mw.up.q); cudaFree((void*)mw.up.d);
  }
  for (int n : {1, 37, 1000}) {  // GDN
    std::vector<float> S0((size_t)NVH * DS * DS), cb((size_t)n * QKV), gb((size_t)n * NVH * 2), z((size_t)n * VD), nw(DS);
    for (auto& v : S0) v = 0.1f * rng.gauss();
    for (auto& v : cb) v = 0.2f * rng.gauss();
    for (size_t i = 0; i < gb.size(); i += 2) { gb[i] = -0.1f * rng.uni(); gb[i + 1] = rng.uni(); }
    for (auto& v : z) v = rng.gauss();
    for (auto& v : nw) v = 1.f + 0.1f * rng.gauss();
    float *S1 = dev_copy(S0), *S2 = dev_copy(S0), *dcb = dev_copy(cb), *dgb = dev_copy(gb), *dz = dev_copy(z), *dnw = dev_copy(nw), *o1, *o2, *go;
    SENKOU_CK(cudaMalloc(&o1, (size_t)n * VD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)n * VD * 4)); SENKOU_CK(cudaMalloc(&go, (size_t)n * VD * 4));
    __half *h1, *h2; SENKOU_CK(cudaMalloc(&h1, (size_t)n * VD * 2)); SENKOU_CK(cudaMalloc(&h2, (size_t)n * VD * 2));
    k_gdn_rec16<GDN16_RB, GDN16_RPT, 1><<<dim3(NVH, DS / GDN16_RB), GDN16_RB / GDN16_RPT * 4>>>(S1, dcb, dgb, n, o1);
    k_gdn_rec16<GDN16_RB, GDN16_RPT, 2><<<dim3(NVH, DS / GDN16_RB), GDN16_RB / GDN16_RPT * 4>>>(S2, dcb, dgb, n, o2);
    k_gdn_norm16<<<(unsigned)(((size_t)n * NVH + 7) / 8), 256>>>(o1, dz, dnw, n, go);
    k_pf_to16<<<64, 256>>>(go, VD, VD, n, h1);
    k_gdn_norm16h<<<(unsigned)(((size_t)n * NVH + 7) / 8), 256>>>(o1, dz, dnw, n, h2);
    SENKOU_CK(cudaDeviceSynchronize());
    const auto a1 = host_copy(S1, S0.size()), a2 = host_copy(S2, S0.size()), b1 = host_copy(o1, (size_t)n * VD), b2 = host_copy(o2, (size_t)n * VD);
    const auto c1 = host_copy(h1, (size_t)n * VD), c2 = host_copy(h2, (size_t)n * VD);
    const bool sameS = !memcmp(a1.data(), a2.data(), a1.size() * 4), sameO = !memcmp(b1.data(), b2.data(), b1.size() * 4);
    const bool sameH = !memcmp(c1.data(), c2.data(), c1.size() * 2);
    report("w3 gdn tpb2 / norm16h", sameS && sameO && sameH, "n %d: S %s, o %s (k_gdn_rec16 TPB 2 vs 1), norm16h %s (vs norm16 + k_pf_to16)", n, sameS ? "same" : "DIFF",
           sameO ? "same" : "DIFF", sameH ? "same" : "DIFF");
    for (float* p : {S1, S2, dcb, dgb, dz, dnw, o1, o2, go}) cudaFree(p);
    cudaFree(h1); cudaFree(h2);
  }
  for (int n : {9, 77}) {  // k_fa16g（全部見る行 cnt = −1、位置 0..n−1）
    std::vector<float> q((size_t)n * NH * HD), qf((size_t)n * NH * 2 * HD);
    for (auto& v : q) v = rng.gauss();
    for (auto& v : qf) v = rng.gauss();
    std::vector<__half> kv((size_t)2 * n * NKV * HD);
    for (auto& v : kv) v = __float2half(rng.gauss());
    std::vector<int> cnt(n, -1);
    float *dq = dev_copy(q), *dqf = dev_copy(qf), *out;
    __half* dkv = dev_copy(kv); int* dcnt = dev_copy(cnt);
    int *gl, *gc; uint32_t* selm; Round* R;
    SENKOU_CK(cudaMalloc(&gl, fg_list_elems(n) * 4)); SENKOU_CK(cudaMalloc(&gc, fg_cnt_elems(n) * 4)); SENKOU_CK(cudaMalloc(&selm, (size_t)n * 4)); SENKOU_CK(cudaMalloc(&R, sizeof(Round)));
    SENKOU_CK(cudaMemset(selm, 0, (size_t)n * 4)); SENKOU_CK(cudaMemset(R, 0, sizeof(Round)));
    SENKOU_CK(cudaMalloc(&out, (size_t)n * NH * HD * 4));
    __half *h1, *h2; SENKOU_CK(cudaMalloc(&h1, (size_t)n * NH * HD * 2)); SENKOU_CK(cudaMalloc(&h2, (size_t)n * NH * HD * 2));
    launch_fa16g(dq, dqf, dkv, dkv + (size_t)n * NKV * HD, dcnt, selm, 1, gl, gc, out, R, n, 0);
    k_pf_to16<<<64, 256>>>(out, NH * HD, NH * HD, n, h1);
    launch_fa16g(dq, dqf, dkv, dkv + (size_t)n * NKV * HD, dcnt, selm, 1, gl, gc, out, R, n, 0, h2);
    SENKOU_CK(cudaDeviceSynchronize());
    const auto c1 = host_copy(h1, (size_t)n * NH * HD), c2 = host_copy(h2, (size_t)n * NH * HD);
    const bool same = !memcmp(c1.data(), c2.data(), c1.size() * 2);
    size_t nz = 0; for (auto& v : c1) nz += __half2float(v) != 0.f;
    report("w3 fa16g out16", same && nz > c1.size() / 2, "n %d: fp16 output %s as fp32 + k_pf_to16 (%zu nonzero)", n, same ? "bit-identical" : "DIFFERS", nz);
    cudaFree(dq); cudaFree(dqf); cudaFree(dkv); cudaFree(dcnt); cudaFree(gl); cudaFree(gc); cudaFree(selm); cudaFree(R); cudaFree(out); cudaFree(h1); cudaFree(h2);
  }
  {  // WorkPool
    WorkPool pool; pool.start(5);
    std::vector<int> hit(37);
    bool ok = true;
    for (int r = 0; r < 200; r++) {
      const int nw = 1 + r % 37;
      std::fill(hit.begin(), hit.end(), 0);
      pool.submit([&](int k) { __atomic_fetch_add(&hit[k], 1, __ATOMIC_RELAXED); }, nw);
      pool.wait();
      for (int k = 0; k < 37; k++) ok = ok && hit[k] == (k < nw ? 1 : 0);
    }
    report("w3 workpool", ok, "200 rounds of submit / wait (1..37 items on 5 threads): every item ran once");
  }
}
#endif
#ifdef SENKOU_ARCH_35B
// ---------------------------------------------------------------- 0067 wave4
//  - --kv-fp16: k_attn_prep_b / k_idx_select_b / k_attn_b（非対称のスロット: 最後のスロットだけ長い）≡ S = 1 の k_attn_prep / k_attn（同じ fp16 のキャッシュ）、
//    書いた K / V は fp32 の経路の値の fp16（飽和・丸め）とビット一致、出力は fp32 のキャッシュとの差が小さい
//  - k_pf_attn が fp16 のキャッシュを読む（kv_ld4）≡ k_attn（fp16）
//  - k_fa16g の Q = 8 / 4 / 2 が fp16 のキャッシュを直接読み、k_pf_attn（fp16）と一致（Q どうしも）
static std::vector<__half> w4_to_half(const std::vector<float>& v) {
  std::vector<__half> h(v.size());
  for (size_t i = 0; i < v.size(); i++) h[i] = __float2half_rn(std::min(std::max(v[i], -65504.f), 65504.f));
  return h;
}

// 0068 Phase 3B: k_hc_upmix16x / k_hc_dn16x が前の k_hc_upmix16<true> / k_hc_dn16<true, 2> とビット単位で同じ。
// k_idx_fsc + k_idx_sel4 の一覧が k_idx_score16h + k_idx_sel3 と同じ（候補の書き直しの経路と同点の多い点数を含む）
static void test_p3b() {
  Rng rng(3311);
  {  // HC
    std::vector<__half> Wd((size_t)HD_N * HCD), Wu((size_t)HCD * LR);
    for (auto& v : Wd) v = __float2half(0.02f * rng.gauss());
    for (auto& v : Wu) v = __float2half(0.05f * rng.gauss());
    __half *dWd = dev_copy(Wd), *dWu = dev_copy(Wu);
    smem_prepare((const void*)k_hc_upmix16<true>, HU_SMEM, "k_hc_upmix16"); smem_prepare((const void*)k_hc_upmix16x, HU_SMEM, "k_hc_upmix16x");
    for (int n : {1, 64, 100, 1000, 4133}) {
      std::vector<__half> xh((size_t)n * HCD), lo((size_t)n * LR);
      for (auto& v : xh) v = __float2half(rng.gauss());
      for (auto& v : lo) v = __float2half(rng.gauss());
      __half *dxh = dev_copy(xh), *dlo = dev_copy(lo), *l0, *l1, *l2, *h0, *h1, *h2;
      float *i0, *i1, *i2, *m0, *m1;
      const size_t NL = (size_t)n * LR, NE = (size_t)n * E;
      for (__half** p : {&l0, &l1, &l2}) SENKOU_CK(cudaMalloc(p, NL * 2));
      for (__half** p : {&h0, &h1, &h2}) SENKOU_CK(cudaMalloc(p, NE * 2));
      for (float** p : {&i0, &i1, &i2}) SENKOU_CK(cudaMalloc(p, (size_t)n * HC * 4));
      SENKOU_CK(cudaMalloc(&m0, NE * 4)); SENKOU_CK(cudaMalloc(&m1, NE * 4));
      SENKOU_CK(cudaMemset(l1, 0xff, NL * 2)); SENKOU_CK(cudaMemset(l2, 0x7f, NL * 2)); SENKOU_CK(cudaMemset(m1, 0xff, NE * 4)); SENKOU_CK(cudaMemset(h1, 0xff, NE * 2));
      const int nb = (n + HD_TT - 1) / HD_TT;
      k_hc_dn16<true, 2><<<nb, 256>>>(nullptr, dxh, nullptr, dWd, n, nullptr, l0, i0, nullptr);
      k_hc_dn16x<4><<<nb, 256>>>(dxh, dWd, n, l1, i1);
      k_hc_dn16x<8><<<nb, 256>>>(dxh, dWd, n, l2, i2);
      k_hc_upmix16<true><<<dim3(nb, E / HU_KW), 256, HU_SMEM>>>(dlo, dWu, nullptr, dxh, nullptr, nullptr, n, m0, h0);
      k_hc_upmix16x<<<dim3(nb, E / HU_KW), 256, HU_SMEM>>>(dlo, dWu, dxh, n, m1, h1);
      k_hc_upmix16x<<<dim3(nb, E / HU_KW), 256, HU_SMEM>>>(dlo, dWu, dxh, n, nullptr, h2);
      SENKOU_CK(cudaDeviceSynchronize());
      auto beq = [](const auto& a, const auto& b) { return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0; };
      const bool dn_ok = beq(host_copy(l0, NL), host_copy(l1, NL)) && beq(host_copy(l0, NL), host_copy(l2, NL)) &&
                         beq(host_copy(i0, (size_t)n * HC), host_copy(i1, (size_t)n * HC)) && beq(host_copy(i0, (size_t)n * HC), host_copy(i2, (size_t)n * HC));
      const std::vector<__half> a16 = host_copy(h0, NE);
      const bool up_ok = beq(a16, host_copy(h1, NE)) && beq(a16, host_copy(h2, NE)) && beq(host_copy(m0, NE), host_copy(m1, NE));
      size_t nz = 0; for (const __half& v : a16) nz += __half2float(v) != 0.f;
      report("p3b hc dn16x", dn_ok, "n %d: lo16 / inj of k_hc_dn16x<4>/<8> bitwise equal to k_hc_dn16<true, 2>", n);
      report("p3b hc upmix16x", up_ok && nz > NE / 2, "n %d: mixed (fp32) and mixed16 bitwise equal to k_hc_upmix16<true> (%zu / %zu nonzero)", n, nz, NE);
      for (void* p : {(void*)dxh, (void*)dlo, (void*)l0, (void*)l1, (void*)l2, (void*)h0, (void*)h1, (void*)h2, (void*)i0, (void*)i1, (void*)i2, (void*)m0, (void*)m1}) cudaFree(p);
    }
    cudaFree(dWd); cudaFree(dWu);
  }
  {  // QSA の選択
    const int ctx = 48000, ldsc = (ctx / IDX_CR + 4) & ~3, nbk = ctx / IDX_CR + IX_KT;
    smem_prepare((const void*)k_idx_sel3, sel3_smem(ldsc), "k_idx_sel3");
    smem_prepare((const void*)k_idx_sel4, sel3_smem(ldsc), "k_idx_sel4");
    Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
    // 種類: 0 ふつう、1 同点が多い（値を粗く）、2 クエリの一部を 0（点数が全部 0 → 候補が多すぎて書き直し）、3 鍵の一部だけ大きい（局所に偏る）
    const int cases[][3] = {{40000, 200, 0}, {20000, 130, 1}, {9000, 100, 0}, {1900, 300, 0}, {30000, 150, 2}, {44000, 140, 3}, {16000, 96, 1}};
    long rows = 0, bad = 0, fb = 0;
    for (auto& cs : cases) {
      const int p0 = cs[0], n = cs[1], kind = cs[2];
      std::vector<float> IP((size_t)nbk * IDX_D), iq((size_t)n * IDX_H * IDX_D);
      for (auto& v : IP) v = kind == 1 ? 0.25f * (float)((int)(rng.u32() % 3) - 1) : rng.gauss() * 0.3f;
      for (auto& v : iq) v = kind == 1 ? 0.5f * (float)((int)(rng.u32() % 3) - 1) : rng.gauss();
      if (kind == 2) for (int t = 0; t < n; t += 3) for (int i = 0; i < IDX_H * IDX_D; i++) iq[(size_t)t * IDX_H * IDX_D + i] = 0.f;
      if (kind == 3) for (int b = 0; b < nbk; b++) if (b % 997 < 40) for (int k = 0; k < IDX_D; k++) IP[(size_t)b * IDX_D + k] *= 4.f;
      float *dIP = dev_copy(IP), *diq = dev_copy(iq), *sa, *sb; __half* iph; int *la, *ca, *lb, *cb;
      SENKOU_CK(cudaMalloc(&iph, IP.size() * 2));
      const int nbm = (p0 + n) / IDX_CR;
      k_ip_to16<<<256, 256>>>(dIP, nbm, iph);
      const int rows_g = 64;  // 点数の領域を 64 行ずつ使い回す（エンジンの sc_rows と同じ形）
      SENKOU_CK(cudaMalloc(&sa, (size_t)rows_g * ldsc * 4)); SENKOU_CK(cudaMalloc(&sb, (size_t)rows_g * ldsc * 4));
      SENKOU_CK(cudaMalloc(&la, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&lb, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&ca, n * 4)); SENKOU_CK(cudaMalloc(&cb, n * 4));
      SENKOU_CK(cudaMemset(lb, 0xff, (size_t)n * IDX_LST * 4));
      Round R{p0, 0, {0, 0}};
      SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
      std::vector<int> cn;
      for (int r0 = 0; r0 < n; r0 += rows_g) {
        const int m = std::min(rows_g, n - r0);
        k_idx_score16h<<<(m + IX_QT - 1) / IX_QT, 256>>>(diq, iph, sa, ldsc, dR, m, r0);
        k_idx_sel3<<<m, SEL2_T, sel3_smem(ldsc)>>>(sa, ldsc, la, ca, dR, nullptr, r0);
        k_idx_fsc<<<(m + IX_QT - 1) / IX_QT, 256>>>(diq, iph, sb, ldsc, dR, m, r0);
        k_idx_sel4<<<m, SEL2_T, sel3_smem(ldsc)>>>(sb, ldsc, lb, cb, dR, r0);
        SENKOU_CK(cudaDeviceSynchronize());
        for (int i = 0; i < m; i++) { int v; SENKOU_CK(cudaMemcpy(&v, sb + (size_t)i * ldsc + ldsc - 1, 4, cudaMemcpyDeviceToHost)); cn.push_back(v); }
      }
      const std::vector<int> ha = host_copy(la, (size_t)n * IDX_LST), hb = host_copy(lb, (size_t)n * IDX_LST), na = host_copy(ca, n), nb2 = host_copy(cb, n);
      long b1 = 0, f1 = 0, s1 = 0;
      for (int t = 0; t < n; t++) {
        if (na[t] >= 0) { s1++; f1 += cn[t] == -2; }
        if (na[t] != nb2[t]) { b1++; continue; }
        if (na[t] > 0 && memcmp(&ha[(size_t)t * IDX_LST], &hb[(size_t)t * IDX_LST], (size_t)na[t] * 4) != 0) b1++;
      }
      rows += n; bad += b1; fb += f1;
      report("p3b idx fsc+sel4", b1 == 0 && s1 > 0, "p0 %d n %d kind %d: %ld / %d lists differ from score16h+sel3 (%ld rows select, %ld rewritten)", p0, n, kind, b1, n, s1, f1);
      for (void* p : {(void*)dIP, (void*)diq, (void*)sa, (void*)sb, (void*)iph, (void*)la, (void*)lb, (void*)ca, (void*)cb}) cudaFree(p);
    }
    report("p3b idx rewrite path", fb > 0, "rewritten rows %ld of %ld (the rewrite path is exercised)", fb, rows);
    cudaFree(dR);
  }
}
static void test_w4() {
  Rng rng(674);
  {  // まとめた decode（非対称のスロット）≡ S = 1、fp16 と fp32
    const int NS = 4, cs = 2304, cl = 4096;  // スロット 0..2 は 2304 位置、スロット 3 は 4096 位置
    const size_t sK = (size_t)cs * NKV * HD, sIK = (size_t)cs * IDX_D, sIP = (size_t)(cs / IDX_CR + 1) * IDX_D;
    const size_t nK = (NS - 1) * sK + (size_t)cl * NKV * HD, nIK = (NS - 1) * sIK + (size_t)cl * IDX_D, nIP = (NS - 1) * sIP + (size_t)(cl / IDX_CR + 1) * IDX_D;
    std::vector<float> qn(HD), kn(HD), iqn(IDX_D), ikn(IDX_D);
    for (auto* v : {&qn, &kn, &iqn, &ikn}) for (auto& x : *v) x = 1.f + 0.1f * rng.sym();
    AttnW w{dev_copy(qn), dev_copy(kn), dev_copy(iqn), dev_copy(ikn)};
    RopeP rp{}; rp.sec[0] = 11; rp.sec[1] = 11; rp.sec[2] = 10; rp.sec[3] = 0; rp.theta_scale = powf(1e7f, -2.0f / ROT);
    smem_prepare((const void*)k_idx_select, (cl / IDX_CR + 1) * 4, "k_idx_select");
    smem_prepare((const void*)k_idx_select_b, (cl / IDX_CR + 1) * 4, "k_idx_select_b");
    std::vector<float> K(nK), V(nK), IK(nIK), IP(nIP);
    for (auto* v : {&K, &V, &IK, &IP}) for (auto& x : *v) x = rng.gauss() * 0.5f;
    const std::vector<__half> Kh = w4_to_half(K), Vh = w4_to_half(V);
    Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
    int bad = 0, badw = 0, rows = 0, nqsa = 0; double rel = 0;
    for (int use_idx : {1, 0})
      for (int T : {1, 2, 4}) {
        std::vector<int> slot, pos; b62_rows(T, rng, NS, slot, pos, 1, cs - 64);
        for (int t = 0; t < T; t++) if (slot[t] == NS - 1) pos[t] = cl - 40 - t;  // 長いスロットは短いスロットの上限を超えた位置
        if (T > 1 && slot[0] != NS - 1) pos[0] = 2051;
        // 1: まとめた（fp16）、2: S = 1（fp16）、3: S = 1（fp32）
        float *K1 = (float*)dev_copy(Kh), *V1 = (float*)dev_copy(Vh), *K2 = (float*)dev_copy(Kh), *V2 = (float*)dev_copy(Vh), *K3 = dev_copy(K), *V3 = dev_copy(V);
        float *IK1 = dev_copy(IK), *IP1 = dev_copy(IP), *IK2 = dev_copy(IK), *IP2 = dev_copy(IP), *IK3 = dev_copy(IK), *IP3 = dev_copy(IP);
        std::vector<float> qf((size_t)T * NH * 2 * HD), kv((size_t)T * 2 * NKV * HD), ix((size_t)T * (IDX_H + 1) * IDX_D);
        for (auto* v : {&qf, &kv, &ix}) for (auto& x : *v) x = rng.gauss();
        float *dqf = dev_copy(qf), *dkv = dev_copy(kv), *dix = dev_copy(ix);
        float *qb, *iq, *o1, *o2, *o3; int *l, *c;
        SENKOU_CK(cudaMalloc(&qb, (size_t)T * NH * HD * 4)); SENKOU_CK(cudaMalloc(&iq, (size_t)T * IDX_H * IDX_D * 4));
        SENKOU_CK(cudaMalloc(&o1, (size_t)T * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)T * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o3, (size_t)T * NH * HD * 4));
        SENKOU_CK(cudaMalloc(&l, (size_t)T * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&c, T * 4));
        int *ds = dev_copy(slot), *dp = dev_copy(pos);
        const BRows B{ds, dp};
        const AttnCacheB CB{K1, V1, IK1, IP1, sK, sIK, sIP, cs, 1};
        k_attn_prep_b<<<dim3(NH + NKV + IDX_H + 1, T), 256>>>(dqf, dkv, dix, w, CB, qb, iq, B, rp, use_idx);
        if (use_idx) k_idx_select_b<<<T, 1024, (cl / IDX_CR + 1) * 4>>>(iq, CB, l, c, B);
        k_attn_b_t<true><<<dim3(NH, T), 256>>>(qb, dqf, CB, use_idx ? l : nullptr, use_idx ? c : nullptr, o1, B);
        std::vector<int> ch(T, -1);
        if (use_idx) { SENKOU_CK(cudaDeviceSynchronize()); ch = host_copy(c, T); }
        for (int t = 0; t < T; t++) {
          nqsa += ch[t] >= 0;
          const int s = slot[t];
          for (int k = 0; k < 2; k++) {
            const AttnCacheB CBk{k ? K3 : K2, k ? V3 : V2, k ? IK3 : IK2, k ? IP3 : IP2, sK, sIK, sIP, cs, k ? 0 : 1};
            const AttnCache C = CBk.at(s);
            Round R{pos[t], 0, {0, 0}};
            SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
            float* qb2; float* iq2; SENKOU_CK(cudaMalloc(&qb2, (size_t)NH * HD * 4)); SENKOU_CK(cudaMalloc(&iq2, (size_t)IDX_H * IDX_D * 4));
            k_attn_prep<<<dim3(NH + NKV + IDX_H + 1, 1), 256>>>(dqf + (size_t)t * NH * 2 * HD, dkv + (size_t)t * 2 * NKV * HD, dix + (size_t)t * (IDX_H + 1) * IDX_D, w, C,
                                                               qb2, iq2, dR, rp, 1, use_idx);
            // 一覧はまとめた方のもの（fp32 / fp16 で IP は同じ。選びの一致は b62 の試験）
            if (k) k_attn_t<false><<<dim3(NH, 1), 256>>>(qb2, dqf + (size_t)t * NH * 2 * HD, C, use_idx ? l + (size_t)t * IDX_LST : nullptr, use_idx ? c + t : nullptr,
                                                         o3 + (size_t)t * NH * HD, dR, 1);
            else k_attn_t<true><<<dim3(NH, 1), 256>>>(qb2, dqf + (size_t)t * NH * 2 * HD, C, use_idx ? l + (size_t)t * IDX_LST : nullptr, use_idx ? c + t : nullptr,
                                                      o2 + (size_t)t * NH * HD, dR, 1);
            SENKOU_CK(cudaDeviceSynchronize()); cudaFree(qb2); cudaFree(iq2);
          }
        }
        SENKOU_CK(cudaDeviceSynchronize());
        const auto h1 = host_copy(o1, (size_t)T * NH * HD), h2 = host_copy(o2, (size_t)T * NH * HD), h3 = host_copy(o3, (size_t)T * NH * HD);
        bad += m8_ndiff(h1, h2);
        rel = std::max(rel, m8_rel(h2, h3));
        // 書いた K / V: fp16 の 2 つは同じ、fp32 の経路の値を fp16 にしたものとも同じ
        const auto k1 = host_copy((__half*)K1, nK), k2 = host_copy((__half*)K2, nK), v1 = host_copy((__half*)V1, nK), v2 = host_copy((__half*)V2, nK);
        bad += memcmp(k1.data(), k2.data(), nK * 2) != 0; bad += memcmp(v1.data(), v2.data(), nK * 2) != 0;
        const auto k3 = w4_to_half(host_copy(K3, nK)), v3 = w4_to_half(host_copy(V3, nK));
        badw += memcmp(k1.data(), k3.data(), nK * 2) != 0; badw += memcmp(v1.data(), v3.data(), nK * 2) != 0;
        rows += T;
        for (void* p : {(void*)K1, (void*)V1, (void*)K2, (void*)V2, (void*)K3, (void*)V3, (void*)IK1, (void*)IP1, (void*)IK2, (void*)IP2, (void*)IK3, (void*)IP3, (void*)dqf,
                        (void*)dkv, (void*)dix, (void*)qb, (void*)iq, (void*)o1, (void*)o2, (void*)o3, (void*)l, (void*)c, (void*)ds, (void*)dp}) cudaFree(p);
      }
    report("w4 kv16 batch (long last slot) == S=1", bad == 0 && badw == 0 && nqsa > 0 && rel < 5e-3,
           "%d rows (%d with QSA), slots 3 x %d + 1 x %d: %d differ (out / K / V), K/V vs fp16(fp32 path) %d differ, fp16 vs fp32 cache max rel %.2e", rows, nqsa, cs, cl, bad, badw, rel);
    cudaFree(dR);
  }
  {  // k_pf_attn（fp16 のキャッシュ）≡ k_attn（fp16）、k_fa16g Q = 8 / 4 / 2 ≡ k_pf_attn（fp16）
    const int ctx = 12288;
    std::vector<float> Kc((size_t)ctx * NKV * HD), Vc((size_t)ctx * NKV * HD), IP((size_t)(ctx / IDX_CR + 1) * IDX_D);
    for (auto& v : Kc) v = rng.gauss();
    for (auto& v : Vc) v = rng.gauss();
    for (auto& v : IP) v = rng.gauss();
    AttnCache C{};
    C.K = (float*)dev_copy(w4_to_half(Kc)); C.V = (float*)dev_copy(w4_to_half(Vc)); C.IP = dev_copy(IP); C.IK = nullptr; C.ctx = ctx; C.kv16 = 1;
    smem_prepare((const void*)k_idx_select, (ctx / IDX_CR + 1) * 4, "k_idx_select");
    smem_prepare((const void*)k_pf_attn, FA_SMEM, "k_pf_attn");
    const int mw = (ctx / IDX_CR) / 32 + 2;
    Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
    double w_pa = 0, w_q[3] = {0, 0, 0}, w_qq[3] = {0, 0, 0}; int nqsa = 0;
    const int cases[][2] = {{0, 100}, {1990, 130}, {2048, 552}, {9000, 777}, {11000, 61}};
    for (auto& cs : cases) {
      const int p0 = cs[0], n = cs[1];
      std::vector<float> q((size_t)n * NH * HD), qf((size_t)n * NH * 2 * HD), iq((size_t)n * IDX_H * IDX_D);
      for (auto& v : q) v = rng.gauss();
      for (auto& v : qf) v = rng.gauss();
      for (auto& v : iq) v = rng.gauss();
      float *dq = dev_copy(q), *dqf = dev_copy(qf), *diq = dev_copy(iq), *o1, *o2, *o3;
      int *lst, *cnt, *gl, *gc; uint32_t* selm;
      SENKOU_CK(cudaMalloc(&o1, (size_t)n * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o2, (size_t)n * NH * HD * 4)); SENKOU_CK(cudaMalloc(&o3, (size_t)n * NH * HD * 4));
      SENKOU_CK(cudaMalloc(&lst, (size_t)n * IDX_LST * 4)); SENKOU_CK(cudaMalloc(&cnt, n * 4)); SENKOU_CK(cudaMalloc(&selm, (size_t)n * mw * 4));
      SENKOU_CK(cudaMalloc(&gl, fg_list_elems(n) * 4)); SENKOU_CK(cudaMalloc(&gc, fg_cnt_elems(n) * 4));
      Round R{p0, 0, {0, 0}};
      SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
      k_idx_select<<<n, 1024, (ctx / IDX_CR + 1) * 4>>>(diq, C.IP, lst, cnt, dR);
      k_attn_t<true><<<dim3(NH, n), 256>>>(dq, dqf, C, lst, cnt, o1, dR, n);
      k_pf_qsa_mask<<<n, 256>>>(lst, cnt, mw, selm);
      k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM>>>(dq, dqf, C, cnt, selm, mw, o2, dR, n);
      SENKOU_CK(cudaDeviceSynchronize());
      for (int v : host_copy(cnt, n)) nqsa += v >= 0;
      const auto h1 = host_copy(o1, (size_t)n * NH * HD), h2 = host_copy(o2, (size_t)n * NH * HD);
      w_pa = std::max(w_pa, m8_rel(h2, h1));
      std::vector<float> h8;
      const int qs[3] = {8, 4, 2};
      for (int k = 0; k < 3; k++) {
        SENKOU_CK(cudaMemset(o3, 0, (size_t)n * NH * HD * 4));
        launch_fa16g(dq, dqf, (const __half*)C.K, (const __half*)C.V, cnt, selm, mw, gl, gc, o3, dR, n, 0, nullptr, qs[k]);
        SENKOU_CK(cudaDeviceSynchronize());
        const auto h3 = host_copy(o3, (size_t)n * NH * HD);
        w_q[k] = std::max(w_q[k], m8_rel(h3, h1));
        if (k == 0) h8 = h3; else w_qq[k] = std::max(w_qq[k], m8_rel(h3, h8));
      }
      for (void* p : {(void*)dq, (void*)dqf, (void*)diq, (void*)o1, (void*)o2, (void*)o3, (void*)lst, (void*)cnt, (void*)selm, (void*)gl, (void*)gc}) cudaFree(p);
    }
    report("w4 kv16 k_pf_attn == k_attn", w_pa < 1e-5 && nqsa > 0, "5 cases (ctx %d, %d QSA rows): max rel %.2e", ctx, nqsa, w_pa);
    report("w4 fa16g Q 8/4/2 on fp16 cache", w_q[0] < 4e-3 && w_q[1] < 4e-3 && w_q[2] < 4e-3 && w_qq[1] < 2e-3 && w_qq[2] < 2e-3,
           "vs k_attn (fp16 KV, fp32 math): Q8 %.2e Q4 %.2e Q2 %.2e; vs Q8: Q4 %.2e Q2 %.2e", w_q[0], w_q[1], w_q[2], w_qq[1], w_qq[2]);
    cudaFree((void*)C.K); cudaFree((void*)C.V); cudaFree((void*)C.IP); cudaFree(dR);
  }
}
#endif
// ---------------------------------------------------------------- 0068 Phase 2: DFlash2 のカーネル（CPU の参照と）
static double df_rope_angle(int pos, int j) { return (double)pos * exp(-2.0 * (double)j / (double)df::HD * log(df::THETA)); }
static void df_norm_rope_cpu(const float* x, const float* w, int pos, float* y) {
  double ss = 0; for (int d = 0; d < df::HD; d++) ss += (double)x[d] * x[d];
  const float sc = 1.f / sqrtf((float)(ss / df::HD) + df::EPS);
  float v[df::HD]; for (int d = 0; d < df::HD; d++) v[d] = x[d] * sc * w[d];
  for (int d = 0; d < df::HD; d++) {
    const double a = df_rope_angle(pos, d & 63);
    const float c = (float)cos(a), s = (float)sin(a);
    y[d] = d < 64 ? v[d] * c - v[d + 64] * s : v[d] * c + v[d - 64] * s;
  }
}
static double maxrel(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, m = 0; for (size_t i = 0; i < a.size(); i++) { d = std::max(d, (double)fabs(a[i] - b[i])); m = std::max(m, (double)fabs(b[i])); }
  return m > 0 ? d / m : d;
}
static void test_df_conv() {
  Rng r(681);
  const int n = 8;
  std::vector<float> x((size_t)n * df::H), co((size_t)n * 512), base(2 * 2 * df::H), h0((size_t)n * df::H);
  for (auto& v : x) v = r.gauss(); for (auto& v : co) v = r.sym(); for (auto& v : base) v = r.sym(); for (auto& v : h0) v = r.gauss();
  float *dx = dev_copy(x), *dc = dev_copy(co), *db = dev_copy(base), *dy = dev_copy(h0);
  double worst = 0;
  for (int side = 0; side < 2; side++) for (int add = 0; add < 2; add++) {
    SENKOU_CK(cudaMemcpy(dy, h0.data(), h0.size() * 4, cudaMemcpyHostToDevice));
    k_df_conv<<<n, 256>>>(dx, dc, side, db + side * 2 * df::H, dy, add);
    std::vector<float> got = host_copy(dy, h0.size()), ref(h0.size());
    for (int i = 0; i < n; i++) for (int c = 0; c < df::H; c++) {
      const int g = c / 16; const float* b = base.data() + side * 2 * df::H;
      float v = (b[c] + co[i * 512 + side * 256 + g]) * x[(size_t)i * df::H + c];
      if (i > 0) v += (b[df::H + c] + co[i * 512 + side * 256 + 128 + g]) * x[(size_t)(i - 1) * df::H + c];
      ref[(size_t)i * df::H + c] = add ? h0[(size_t)i * df::H + c] + v : v;
    }
    worst = std::max(worst, maxrel(got, ref));
  }
  report("df conv (2 taps, group 16, side 0/1, add)", worst < 1e-6, "max rel %.2e", worst);
  cudaFree(dx); cudaFree(dc); cudaFree(db); cudaFree(dy);
}
// ctx の追記: 採用した行（t ≤ a）だけを位置 p0 − (a + 1) + t の欄へ（環の境界をまたぐ位置）。rope は 1M 近い位置でも double の角と一致
static void test_df_commit() {
  Rng r(682);
  const int T = 6;
  std::vector<float> kvt((size_t)T * df::L * 512), knw((size_t)df::L * df::HD);
  for (auto& v : kvt) v = r.gauss(); for (auto& v : knw) v = 0.5f + r.uni();
  float* dkvt = dev_copy(kvt); float* dkn = dev_copy(knw);
  DfKnorm kn{}; for (int l = 0; l < df::L; l++) kn.w[l] = dkn + l * df::HD;
  const size_t RS = (size_t)df::L * df::WIN * df::NKV * df::HD;
  float *dK, *dV; SENKOU_CK(cudaMalloc(&dK, RS * 4)); SENKOU_CK(cudaMalloc(&dV, RS * 4));
  Round* dR; Ctl* dctl; SENKOU_CK(cudaMalloc(&dR, sizeof(Round))); SENKOU_CK(cudaMalloc(&dctl, sizeof(Ctl)));
  int bad = 0; double worst = 0;
  for (int base_pos : {2045, 1048000}) {
    const int a = 3;  // 行 0..3 を採用
    SENKOU_CK(cudaMemset(dK, 0, RS * 4)); SENKOU_CK(cudaMemset(dV, 0, RS * 4));
    Round R{}; R.p0 = base_pos + a + 1; Ctl c{}; c.a = a;
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dctl, &c, sizeof c, cudaMemcpyHostToDevice));
    k_df_commit<<<dim3(df::L * df::NKV, T), 128>>>(dkvt, kn, dK, dV, dctl, dR, 0);
    std::vector<float> K = host_copy(dK, RS), V = host_copy(dV, RS);
    std::vector<char> touched(df::WIN, 0);
    for (int t = 0; t <= a; t++) {
      const int pos = base_pos + t, slot = pos & (df::WIN - 1); touched[slot] = 1;
      for (int l = 0; l < df::L; l++) for (int h = 0; h < df::NKV; h++) {
        float y[df::HD]; df_norm_rope_cpu(kvt.data() + ((size_t)t * df::L + l) * 512 + h * df::HD, knw.data() + l * df::HD, pos, y);
        const size_t o = (((size_t)l * df::WIN + slot) * df::NKV + h) * df::HD;
        for (int d = 0; d < df::HD; d++) {
          worst = std::max(worst, (double)fabs(K[o + d] - y[d]));
          if (V[o + d] != kvt[((size_t)t * df::L + l) * 512 + 256 + h * df::HD + d]) bad++;
        }
      }
    }
    for (int slot = 0; slot < df::WIN; slot++) if (!touched[slot]) for (int l = 0; l < df::L; l++) for (int i = 0; i < df::NKV * df::HD; i++)
      if (K[((size_t)l * df::WIN + slot) * df::NKV * df::HD + i] != 0.f) { bad++; break; }
  }
  report("df ctx commit (accepted rows only, ring wrap, 1M rope)", bad == 0 && worst < 2e-5, "%d bad, max |dK| %.2e", bad, worst);
  cudaFree(dkvt); cudaFree(dkn); cudaFree(dK); cudaFree(dV); cudaFree(dR); cudaFree(dctl);
}
// attention: 行 i は ctx の j ∈ [max(lo, s+i−2047), s)（環の欄 j & 2047）とブロックの行 ≤ i（causal）
static void test_df_attn() {
  Rng r(683);
  const int n = 8;
  const size_t RS = (size_t)df::WIN * df::NKV * df::HD;
  std::vector<float> q((size_t)n * df::H), kb((size_t)n * 256), vb((size_t)n * 256), K(RS), V(RS);
  for (auto& v : q) v = r.gauss(); for (auto& v : kb) v = r.gauss(); for (auto& v : vb) v = r.gauss(); for (auto& v : K) v = r.gauss(); for (auto& v : V) v = r.gauss();
  float *dq = dev_copy(q), *dkb = dev_copy(kb), *dvb = dev_copy(vb), *dK = dev_copy(K), *dV = dev_copy(V), *dout; SENKOU_CK(cudaMalloc(&dout, q.size() * 4));
  Round* dR; int* dlo; SENKOU_CK(cudaMalloc(&dR, sizeof(Round))); SENKOU_CK(cudaMalloc(&dlo, 4));
  double worst = 0;
  struct C { int s, lo; };
  for (C cs : {C{0, 0}, C{5, 0}, C{300, 0}, C{3000, 0}, C{3000, 2990}, C{700, 650}}) {
    Round R{}; R.p0 = cs.s;
    SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dlo, &cs.lo, 4, cudaMemcpyHostToDevice));
    k_df_attn<<<dim3(df::NH, n), 256>>>(dq, dkb, dvb, dK, dV, dR, dlo, dout);
    std::vector<float> got = host_copy(dout, q.size()), ref(q.size());
    for (int i = 0; i < n; i++) for (int h = 0; h < df::NH; h++) {
      const int kvh = h / 8, pos = cs.s + i, j0 = std::min(cs.s, std::max(cs.lo, pos - 2047));
      std::vector<double> sc; std::vector<const float*> vv;
      for (int j = j0; j < cs.s; j++) {
        const float* k = K.data() + ((size_t)(j & 2047) * 2 + kvh) * 128; double d = 0;
        for (int e = 0; e < 128; e++) d += (double)q[(size_t)i * df::H + h * 128 + e] * k[e];
        sc.push_back(d / sqrt(128.0)); vv.push_back(V.data() + ((size_t)(j & 2047) * 2 + kvh) * 128);
      }
      for (int ib = 0; ib <= i; ib++) {
        const float* k = kb.data() + (size_t)ib * 256 + kvh * 128; double d = 0;
        for (int e = 0; e < 128; e++) d += (double)q[(size_t)i * df::H + h * 128 + e] * k[e];
        sc.push_back(d / sqrt(128.0)); vv.push_back(vb.data() + (size_t)ib * 256 + kvh * 128);
      }
      double m = -1e300; for (double x : sc) m = std::max(m, x);
      double z = 0; for (double x : sc) z += exp(x - m);
      for (int e = 0; e < 128; e++) { double o = 0; for (size_t k = 0; k < sc.size(); k++) o += exp(sc[k] - m) / z * vv[k][e]; ref[(size_t)i * df::H + h * 128 + e] = (float)o; }
    }
    worst = std::max(worst, maxrel(got, ref));
  }
  report("df attn (window 2048, ring, lo, causal block)", worst < 1e-5, "max rel %.2e", worst);
  cudaFree(dq); cudaFree(dkb); cudaFree(dvb); cudaFree(dK); cudaFree(dV); cudaFree(dout); cudaFree(dR); cudaFree(dlo);
}
// q / k の norm + rope（位置 R->p0 + 行）
static void test_df_qk() {
  Rng r(684);
  const int n = 8;
  std::vector<float> q((size_t)n * df::H), k((size_t)n * 256), qn(128), kn(128);
  for (auto& v : q) v = r.gauss(); for (auto& v : k) v = r.gauss(); for (auto& v : qn) v = 0.5f + r.uni(); for (auto& v : kn) v = 0.5f + r.uni();
  float *dq = dev_copy(q), *dk = dev_copy(k), *dqn = dev_copy(qn), *dkn = dev_copy(kn);
  Round* dR; SENKOU_CK(cudaMalloc(&dR, sizeof(Round)));
  Round R{}; R.p0 = 999990; SENKOU_CK(cudaMemcpy(dR, &R, sizeof R, cudaMemcpyHostToDevice));
  k_df_qk<<<dim3(df::NH + df::NKV, n), 128>>>(dq, dk, dqn, dkn, dR);
  std::vector<float> gq = host_copy(dq, q.size()), gk = host_copy(dk, k.size());
  double worst = 0;
  for (int i = 0; i < n; i++) {
    for (int h = 0; h < 16; h++) { float y[128]; df_norm_rope_cpu(q.data() + (size_t)i * df::H + h * 128, qn.data(), R.p0 + i, y); for (int d = 0; d < 128; d++) worst = std::max(worst, (double)fabs(gq[(size_t)i * df::H + h * 128 + d] - y[d])); }
    for (int h = 0; h < 2; h++) { float y[128]; df_norm_rope_cpu(k.data() + (size_t)i * 256 + h * 128, kn.data(), R.p0 + i, y); for (int d = 0; d < 128; d++) worst = std::max(worst, (double)fabs(gk[(size_t)i * 256 + h * 128 + d] - y[d])); }
  }
  report("df q/k norm + neox rope (pos ~1M)", worst < 2e-5, "max |d| %.2e", worst);
  cudaFree(dq); cudaFree(dk); cudaFree(dqn); cudaFree(dkn); cudaFree(dR);
}
// top-16（同点は番号の小さい方）と格子の greedy（段 0 を固定するハイブリッドも）
static void test_df_select() {
  Rng r(685);
  const int E = 7, nc = 128, Vv = 4096;
  std::vector<float> vals((size_t)E * nc); std::vector<int> cand((size_t)E * nc);
  for (int e = 0; e < E; e++) for (int j = 0; j < nc; j++) { vals[(size_t)e * nc + j] = (float)(int)(r.sym() * 20); cand[(size_t)e * nc + j] = (int)(r.u32() % Vv); }
  float* dv = dev_copy(vals); int* dc = dev_copy(cand);
  int* dc16; float* du16; SENKOU_CK(cudaMalloc(&dc16, E * 16 * 4)); SENKOU_CK(cudaMalloc(&du16, E * 16 * 4));
  k_df_top16<<<E, 32>>>(dv, dc, nc, dc16, du16);
  std::vector<int> c16 = host_copy(dc16, (size_t)E * 16); std::vector<float> u16 = host_copy(du16, (size_t)E * 16);
  int bad = 0;
  for (int e = 0; e < E; e++) {
    std::vector<std::pair<float, int>> v; for (int j = 0; j < nc; j++) v.push_back({vals[(size_t)e * nc + j], cand[(size_t)e * nc + j]});
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (int k = 0; k < 16; k++) if (c16[e * 16 + k] != v[k].second || u16[e * 16 + k] != v[k].first) bad++;
  }
  report("df top-16 of 128 (ties by token id)", bad == 0, "%d mismatches", bad);
  // 格子
  std::vector<float> hp((size_t)E * df::RK); for (auto& x : hp) x = r.gauss();
  std::vector<__nv_bfloat16> A((size_t)Vv * df::RK), B((size_t)Vv * df::RK);
  for (auto& x : A) x = __float2bfloat16(r.gauss() * 0.3f); for (auto& x : B) x = __float2bfloat16(r.gauss() * 0.3f);
  float* dhp = dev_copy(hp); __nv_bfloat16 *dA = dev_copy(A), *dB = dev_copy(B);
  int* dtok; Ctl* dctl; SENKOU_CK(cudaMalloc(&dtok, TMAX * 4)); SENKOU_CK(cudaMalloc(&dctl, sizeof(Ctl)));
  for (int forced = 0; forced < 2; forced++) {
    int tk0[TMAX] = {123, 777}; Ctl c0{}; c0.conf[0] = 0.6f; c0.cum[0] = 0.6f;
    SENKOU_CK(cudaMemcpy(dtok, tk0, sizeof tk0, cudaMemcpyHostToDevice)); SENKOU_CK(cudaMemcpy(dctl, &c0, sizeof c0, cudaMemcpyHostToDevice));
    k_df_select<<<1, 512>>>(dc16, du16, dhp, dA, dB, E, forced, dtok, dctl);
    std::vector<int> tk = host_copy(dtok, TMAX); Ctl c; SENKOU_CK(cudaMemcpy(&c, dctl, sizeof c, cudaMemcpyDeviceToHost));
    int prev = forced ? 777 : 123; double cum = forced ? 0.6 : 1.0; int b2 = 0; double wc = 0;
    for (int e = forced; e < E; e++) {
      double sc[16];
      for (int k = 0; k < 16; k++) {
        double d = 0; const int cw = c16[e * 16 + k];
        for (int q = 0; q < df::RK; q++) d += (double)__bfloat162float(A[(size_t)prev * df::RK + q]) * hp[(size_t)e * df::RK + q] * __bfloat162float(B[(size_t)cw * df::RK + q]);
        sc[k] = u16[e * 16 + k] + d;
      }
      int bi = 0; for (int k = 1; k < 16; k++) if (sc[k] > sc[bi]) bi = k;
      double z = 0; for (int k = 0; k < 16; k++) z += exp(sc[k] - sc[bi]);
      cum *= 1.0 / z;
      if (tk[1 + e] != c16[e * 16 + bi]) b2++;
      wc = std::max({wc, fabs(c.conf[e] - 1.0 / z), fabs(c.cum[e] - cum)});
      prev = c16[e * 16 + bi];
    }
    if (forced && (tk[1] != 777 || c.conf[0] != 0.6f)) b2++;
    report(forced ? "df lattice greedy (hybrid A, d1 forced)" : "df lattice greedy (DFlash2 only)", b2 == 0 && wc < 1e-4, "%d token mismatches, max |d conf| %.2e", b2, wc);
  }
  cudaFree(dv); cudaFree(dc); cudaFree(dc16); cudaFree(du16); cudaFree(dhp); cudaFree(dA); cudaFree(dB); cudaFree(dtok); cudaFree(dctl);
}
// 0068 ゲート（DfGate）: DF 段のラウンドから skip 段の速さを見積もって選ぶ。DF 段のほうが速い題では DF 段にとどまり（skip は時間を測る SW
// ラウンドだけ）、skip 段のほうが速い題では skip 段を選ぶ（DF 段は最初と、GP ごとの試しだけ）。段を替えた直後の 1 ラウンドは数えない
static void test_df_gate() {
  // DF 段: nd 3、採用 a、出る a + 1、時間 ms_df。skip 段: nd 1、出る 2（d1 を採用）、時間 18 ms。替えた直後は極端な値（数えないはず）
  auto sim = [](int a_df, double ms_df, int n) {
    DfGate g; g.reset(true);
    int prev = 0;
    for (int i = 0; i < n; i++) {
      const int m = g.mode;
      const bool first = m != prev;
      if (m == 0) g.observe(first ? 100 : a_df + 1, first ? 1.0 : ms_df, 3, a_df);
      else g.observe(first ? 100 : 2, first ? 1.0 : 18.0, 1, 1);
      prev = m;
    }
    return g;
  };
  const DfGate A = sim(2, 24.0, 500);   // DF 3/24 = 0.125 > skip 2/18 = 0.111
  const DfGate B = sim(1, 21.0, 500);   // DF 2/21 = 0.095 < skip 0.111
  DfGate off; off.reset(false); off.observe(10, 1.0, 1, 1);
  const bool ok_a = A.skip_rounds == DfGate::SW && A.mode == 0 && std::fabs(A.rate_df() - 3.0 / 24) < 1e-9 && std::fabs(A.rate_skip() - 2.0 / 18) < 1e-9;
  const long df_b = B.rounds - B.skip_rounds, lim_b = DfGate::GW + (500 / (DfGate::GP + DfGate::GW) + 1) * DfGate::GW;
  const bool ok_b = B.mode == 1 && df_b <= lim_b;
  const bool ok_off = !off.skip() && off.rounds == 0;
  report("df gate", ok_a && ok_b && ok_off, "DF faster: %ld/500 skip rounds (rate DF %.4f skip %.4f), skip faster: %ld/500 DF rounds (limit %ld)",
         A.skip_rounds, A.rate_df(), A.rate_skip(), df_b, lim_b);
}
static void test_df() { test_df_conv(); test_df_commit(); test_df_attn(); test_df_qk(); test_df_select(); test_df_gate(); }

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  if (only == "bench") { bench_all(); return 0; }
  auto want = [&](const char* n) { return only.empty() || std::string(n).find(only) != std::string::npos; };
  if (want("gemv")) test_gemv();
  if (want("gdn")) test_gdn();
  if (want("hc")) test_hc();
  if (want("rope")) test_rope();
  if (want("ple")) test_ple_hash();
  if (want("moe")) test_moe();
  if (want("q4f")) test_q4f_tcons();
  if (want("head")) for (int k : {64, 128, 256, 1024}) test_head1(k);
  if (want("head2")) for (int k : {16, 32, 64, 128}) test_head2(k);
  if (want("m5h1w")) test_m5_head1w();
  if (want("m5hc")) test_m5_hcfused();
  if (want("m5topp")) test_m5_topp();
  if (want("m5rep")) test_m5_eps_rep();
  if (want("m7gguf")) test_m7_gguf();
  if (want("m7ban")) test_m7_accept_ban();
  if (want("m7lse")) test_m7_cand_lse();
  if (want("m7tail")) test_m7_tail_topp();
  if (want("m7coop")) test_m7_smem_coop();
  if (want("m7misc")) test_m7_misc();
  if (want("m8bsplitk")) test_m8b_splitk();
  if (want("m8bdense")) test_m8b_dense();
  if (want("q8g")) test_q8g();
  if (want("m8bhc")) test_m8b_hc();
  if (want("m8bgdn")) test_m8b_gdn();
  if (want("m8battn")) test_m8b_attn();
  if (want("m8bmoe")) test_m8b_moe();
  if (want("m8bple")) test_m8b_ple();
  if (want("m8cmerge")) test_m8c_merge_ldy();
  if (want("m8csat")) test_m8c_fp16_sat();
  if (want("m8chead2")) test_m8c_head2_dmax();
  if (want("m8clife")) test_m8c_lifetime();
  if (want("m9moe")) test_m9_moe();
  if (want("m9attn")) test_m9_attn();
  if (want("m9idx")) test_m9_idx();
  if (want("m9gdn")) test_m9_gdn();
  if (want("m9hc")) test_m9_hc();
  if (want("m9fix")) test_m9_fix();
  if (want("m59")) test_m59();
  if (want("m60")) test_m60();
  if (want("m69")) test_m69();
#ifdef SENKOU_ARCH_35B
  if (want("m67")) test_m67_hc();
  if (want("w2")) test_w2();
  if (want("topk2")) test_topk2();
  if (want("hcps_p2")) test_hcps_p2();
  if (want("w3")) test_w3();
  if (want("w4")) test_w4();
  if (want("p3b")) test_p3b();
#endif
  if (want("m61")) test_m61();
  if (want("cdx")) test_cdx();
  if (want("cdx2")) test_cdx2();
  if (want("b62")) test_b62();
  if (want("cdx3")) test_cdx3();
  if (want("df")) test_df();
  printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL PASS", g_fail);
  return g_fail ? 1 : 0;
}
