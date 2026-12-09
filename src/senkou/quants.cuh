// senkou: 量子化形式（UD-IQ4_XS + 共有 MTP に含まれる全型 + 高速モード用の Q4F / HEAD_1BIT）。
//
// 参照: ggml の ggml/src/ggml-common.h（ブロックの形と表）、ggml-quants.c（dequantize_row_*）。
// CPU の参照デコード（ref_dequant_row）は ggml の式をそのまま写したもの。GPU のデコードも同じ式・同じ演算順で
// 重みの値を作る（d * sc を先に掛けてから q を掛ける、など）ので、重みの値は ggml と同じ float になる。
//
// SOA 配置（読み込み時の並べ替え。値もビット表現も変えない）:
//   形式      q（16 B 単位、パディングなし）            aux（行ごと）              d（fp16、行ごと）
//   F32       K×4 B                                    -                          -
//   BF16      K×2 B                                    -                          -
//   Q8_0      32 B/ブロック（qs）                      -                          1/ブロック
//   Q6_K      192 B/ブロック（ql 128 | qh 64）          16 B/ブロック（scales）    1/ブロック
//   Q5_0      16 B/ブロック（qs）                      4 B/ブロック（qh）          1/ブロック
//   Q2_0      16 B/ブロック（qs、64 要素）              -                          1/ブロック
//   IQ4_NL    16 B/ブロック（qs）                      -                          1/ブロック
//   IQ4_XS    128 B/ブロック（qs）                     8 B/ブロック（ls 6 bit を 1 B ずつ） 1/ブロック
//   IQ3_XXS   96 B/ブロック（grid 番号 64 | scale+sign 32） -                     1/ブロック
//   IQ2_S     80 B/ブロック（qs 32 | signs 32 | qh 8 | scales 8） -               1/ブロック
//   Q4F       16 B/32 要素（ニブル）                   -                          1/32 要素（4.5 bpw）
//   Q4_K      128 B/ブロック（qs）                      16 B/ブロック（sc[8] | m[8]、6 bit を 1 B ずつ） 2/ブロック（d, dmin）
//   Q5_K      160 B/ブロック（qs 128 | qh 32）          16 B/ブロック（sc[8] | m[8]）  2/ブロック（d, dmin）
//   NVFP4     144 B/256 要素（qs 128 | sc 16: E2M1 のニブル + FP8-E4M3 の 16 要素ごとの倍率） -  2/行（fp32 の scale2 を fp16 2 個ぶんの欄に）
//   （0060: RadixArk の NVFP4（ModelOpt）。値 = (E2M1·FP8) · scale2（積 E2M1·FP8 は fp32 で厳密、scale2 を掛けるところで 1 回だけ丸める）
//   （0059: Qwen4-35B-A3B。Q4_K / Q5_K の値は d·sc と dmin·m を先に掛け、(d·sc)·q − dmin·m を FMA なしで（ggml の式、numpy の参照と同じ丸め）。
//     F16 は読み込みで F32 に（fp16 → fp32 は厳密）
// 各領域の先頭は 64 B 境界、行の長さはすべて 16 B の倍数（uint4 で読める）。
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace senkou {

// ---------------------------------------------------------------- 表（ggml-common.h の原文）
#define SENKOU_TABLE_BEGIN(type, name, size) static const type name[size] = {
#define SENKOU_TABLE_END() };
#include "iq_tables.inc"
#undef SENKOU_TABLE_BEGIN
// GPU の写し（グローバル）。__constant__ はレーンごとに番号が違うと読み出しが直列になる（32 本で最大 32 回）ので使わない。
// 速さの要るカーネルは表を共有メモリに写して引く（IQ3_XXS 1 KB、IQ2_S 8 KB）。IQ4 の 16 値と ksigns はレジスタの演算で作る
#define SENKOU_TABLE_BEGIN(type, name, size) static __device__ type d_##name[size] = {
#include "iq_tables.inc"
#undef SENKOU_TABLE_BEGIN
#undef SENKOU_TABLE_END

// ---------------------------------------------------------------- ggml の型番号
enum GgmlType : uint32_t {
  GT_F32 = 0, GT_F16 = 1, GT_Q5_0 = 6, GT_Q5_1 = 7, GT_Q8_0 = 8, GT_Q4_K = 12, GT_Q5_K = 13, GT_Q6_K = 14, GT_IQ3_XXS = 18, GT_IQ4_NL = 20,
  GT_IQ2_S = 22, GT_IQ4_XS = 23, GT_BF16 = 30, GT_Q2_0 = 42,
  // 0060: ggml にない、HF の safetensors から読み込みで組み立てる行の形（senkou の中だけ）。
  // NVFP4 の行 = [K/256 個の (qs 128 B | sc 16 B)] + fp32 の scale2（4 B）。qs のバイト j は要素 2j（下位）と 2j+1（上位）
  GT_NVFP4 = 0x10001,
  // 0061: Q3F の行（senkou の中だけ。試験と RTN の変換で使う）= [ビット面 12·K/32 B | u8 の倍率 K/32 B] + fp32 の s（4 B）。SOA の行と同じ並び
  GT_Q3F = 0x10002,
  // 0069: 公式 FP8（Qwen/Qwen4-35B-A3B-FP8）の 128×128 ブロック FP8 を行ごとに自己完結させた形（senkou の中だけ）。
  // 行 = K/128 個の [F8_E4M3 128 B | fp32 の倍率 4 B]（132 B / 128 要素）。値 = fp8 · 倍率（HF の weight_scale_inv。DeepSeek-V3 の weight_dequant と同じ乗算）
  GT_FP8_B128 = 0x10004,
};

// senkou の GPU 上の形式
enum Fmt : int {
  FMT_F32 = 0, FMT_BF16, FMT_Q8_0, FMT_Q6_K, FMT_Q5_0, FMT_Q2_0, FMT_IQ4_NL, FMT_IQ4_XS, FMT_IQ3_XXS, FMT_IQ2_S, FMT_Q4F,
  FMT_Q4_K, FMT_Q5_K,  // 0059
  FMT_NVFP4,           // 0060
  FMT_Q3F,             // 0061: 3 bit（32 要素ごとに u8 の倍率 + 行ごとの fp32。3.25 bpw）
  FMT_FP8_B128,        // 0069: FP8-E4M3 + 128 要素ごとの fp32 の倍率（8.25 bpw）。番号は .senkoucal に残るので末尾に足す
  FMT_COUNT
};
inline const char* fmt_name(int f) {
  static const char* n[] = {"F32", "BF16", "Q8_0", "Q6_K", "Q5_0", "Q2_0", "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ2_S", "Q4F", "Q4_K", "Q5_K", "NVFP4", "Q3F", "FP8_B128"};
  return f >= 0 && f < FMT_COUNT ? n[f] : "?";
}
inline int fmt_of_ggml(uint32_t t) {
  switch (t) {
    case GT_F32: return FMT_F32; case GT_BF16: return FMT_BF16; case GT_Q8_0: return FMT_Q8_0; case GT_Q6_K: return FMT_Q6_K;
    case GT_Q5_0: return FMT_Q5_0; case GT_Q2_0: return FMT_Q2_0; case GT_IQ4_NL: return FMT_IQ4_NL; case GT_IQ4_XS: return FMT_IQ4_XS;
    case GT_IQ3_XXS: return FMT_IQ3_XXS; case GT_IQ2_S: return FMT_IQ2_S;
    case GT_Q4_K: return FMT_Q4_K; case GT_Q5_K: return FMT_Q5_K;
    case GT_F16: return FMT_F32;  // 0059: 読み込みで F32 に（repack）
    case GT_NVFP4: return FMT_NVFP4;
    case GT_Q3F: return FMT_Q3F;
    case GT_FP8_B128: return FMT_FP8_B128;  // 0069
  }
  return -1;  // GT_Q5_1 は GPU の形式なし（PLE の表をホストで値にするだけ。0069）
}
// ブロック（要素数、ggml のバイト数）
inline void ggml_block(uint32_t t, int& qk, int& bytes) {
  switch (t) {
    case GT_F32: qk = 1; bytes = 4; return; case GT_F16: case GT_BF16: qk = 1; bytes = 2; return;
    case GT_Q8_0: qk = 32; bytes = 34; return; case GT_Q5_0: qk = 32; bytes = 22; return;
    case GT_Q6_K: qk = 256; bytes = 210; return; case GT_Q2_0: qk = 64; bytes = 18; return;
    case GT_IQ4_NL: qk = 32; bytes = 18; return; case GT_IQ4_XS: qk = 256; bytes = 136; return;
    case GT_IQ3_XXS: qk = 256; bytes = 98; return; case GT_IQ2_S: qk = 256; bytes = 82; return;
    case GT_Q4_K: qk = 256; bytes = 144; return; case GT_Q5_K: qk = 256; bytes = 176; return;
    case GT_NVFP4: qk = 256; bytes = 144; return;  // 行の末尾の scale2（4 B）は ggml_row_bytes で足す
    case GT_Q3F: qk = 32; bytes = 13; return;      // 0061: 行の末尾の s（4 B）は ggml_row_bytes で足す
    case GT_Q5_1: qk = 32; bytes = 24; return;     // 0069: UD-Q5_K_{S,M,XL} の PLE の表
    case GT_FP8_B128: qk = 128; bytes = 132; return;  // 0069
  }
  fprintf(stderr, "senkou: unsupported ggml type %u\n", t); exit(1);
}
inline size_t ggml_row_bytes(uint32_t t, int64_t K) { int qk, b; ggml_block(t, qk, b); return (size_t)(K / qk) * b + ((t == GT_NVFP4 || t == GT_Q3F) ? 4 : 0); }
// 0069: ホストの ref_dequant_row が値にできる型（GPU の形式がなくてもよい。PLE の表・ベクトル用）
inline bool host_dequant_ok(uint32_t t) { return t == GT_F16 || t == GT_Q5_1 || fmt_of_ggml(t) >= 0; }

// ---------------------------------------------------------------- fp16 / bf16（ホスト、値どおり）
inline float h2f(uint16_t h) {
  const uint32_t s = (uint32_t)(h & 0x8000) << 16;
  uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
  if (e == 0) {
    if (m == 0) u = s;
    else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; u = s | (e << 23) | (m << 13); }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 127 - 15) << 23) | (m << 13);
  float f; memcpy(&f, &u, 4); return f;
}
inline uint16_t f2h(float f) {  // 最近接偶数への丸め（__float2half と同じ）
  uint32_t x; memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffff;
  if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (m ? 0x200 : 0));
  if (e >= 31) return (uint16_t)(sign | 0x7c00);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    m |= 0x800000;
    const int shift = 14 - e;
    uint32_t r = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return (uint16_t)(sign | r);
  }
  uint32_t r = ((uint32_t)e << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
  return (uint16_t)(sign | r);
}
inline float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
// 0060: FP8-E4M3（OCP、fn: NaN は 0x7F / 0xFF だけ、無限大なし）と E2M1 の値（厳密）
inline float fp8e4m3_f(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v;
  if (e == 15 && m == 7) v = NAN;
  else if (e == 0) v = ldexpf((float)m, -9);
  else v = ldexpf((float)(8 + m), e - 10);
  return s ? -v : v;
}
inline float e2m1_f(int n) {
  static const float t[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  return t[n & 15];
}
inline uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

// ---------------------------------------------------------------- CPU 参照（ggml-quants.c の dequantize_row_* を写したもの）
// 0059: get_scale_min_k4（ggml の ggml-quants.c）
inline void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}
// (d·sc)·q − dmin·m を FMA にしない（GPU の __fmul_rn / __fsub_rn、numpy の参照と同じ丸め）
__attribute__((optimize("fp-contract=off"))) inline float k4_val(float d1, int q, float m1) { const float t = d1 * (float)q; return t - m1; }
// 0060: NVFP4 の 1 要素 = (E2M1·FP8)·scale2。E2M1·FP8 は仮数 2 + 4 bit の積で fp32 に厳密に収まり、丸めは scale2 を掛ける 1 回だけ
__attribute__((optimize("fp-contract=off"))) inline float nvfp4_val(int nib, float f8, float s2) { const float t = e2m1_f(nib) * f8; return t * s2; }
// 0061: Q3F の CPU の式（値 = (s·u8)·L[q]。下の ref_dequant_q3f_row と GPU の Dec<FMT_Q3F> の説明を参照）
constexpr int8_t Q3F_L[8] = {-127, -79, -44, -14, 14, 44, 79, 127};  // ガウスの Lloyd-Max 8 値（±0.245, 0.756, 1.344, 2.152σ）の比を 127 に（実験 0061 の q3exp）
inline float q3f_srow(const uint16_t* d) { float s; uint32_t u = (uint32_t)d[0] | ((uint32_t)d[1] << 16); memcpy(&s, &u, 4); return s; }
inline void q3f_set_srow(uint16_t* d, float s) { uint32_t u; memcpy(&u, &s, 4); d[0] = (uint16_t)(u & 0xFFFF); d[1] = (uint16_t)(u >> 16); }
inline int q3f_bit(int e) { return 4 * (e & 7) + (e >> 3); }
__attribute__((optimize("fp-contract=off"))) inline float q3f_val(float s, int u8, int q) { const float dl = s * (float)u8; return dl * (float)Q3F_L[q]; }
// 0069: Q5_1 の 1 要素 = x·d + m（FMA なし）
__attribute__((optimize("fp-contract=off"))) inline float q5_1_val(int x, float d, float m) { const float t = (float)x * d; return t + m; }
inline void ref_dequant_row(uint32_t type, const uint8_t* x, int64_t k, float* y) {
  switch (type) {
    case GT_F32: memcpy(y, x, k * 4); return;
    case GT_Q3F: {  // 0061
      const int64_t nc = k / 32;
      float sr; memcpy(&sr, x + nc * 13, 4);
      for (int64_t c = 0; c < nc; c++) {
        uint32_t p[3]; memcpy(p, x + 4 * c, 4); memcpy(p + 1, x + 4 * (nc + c), 4); memcpy(p + 2, x + 4 * (2 * nc + c), 4);
        for (int e = 0; e < 32; e++) {
          const int b = q3f_bit(e);
          const int code = ((p[0] >> b) & 1) | (((p[1] >> b) & 1) << 1) | (((p[2] >> b) & 1) << 2);
          y[c * 32 + e] = q3f_val(sr, x[nc * 12 + c], code);
        }
      }
      return;
    }
    case GT_F16: for (int64_t i = 0; i < k; i++) y[i] = h2f(rd16(x + 2 * i)); return;
    case GT_BF16: for (int64_t i = 0; i < k; i++) y[i] = bf2f(rd16(x + 2 * i)); return;
    case GT_NVFP4: {  // 0060
      float s2; memcpy(&s2, x + (k / 256) * 144, 4);
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 144;
        for (int j = 0; j < 256; j++) y[i * 256 + j] = nvfp4_val((b[j >> 1] >> (4 * (j & 1))) & 15, fp8e4m3_f(b[128 + (j >> 4)]), s2);
      }
      return;
    }
    case GT_FP8_B128: {  // 0069: 値 = fp8 · 倍率（fp8 は fp32 で厳密、丸めは掛けるところの 1 回）
      for (int64_t i = 0; i < k / 128; i++) {
        const uint8_t* b = x + i * 132; float s; memcpy(&s, b + 128, 4);
        for (int j = 0; j < 128; j++) y[i * 128 + j] = fp8e4m3_f(b[j]) * s;
      }
      return;
    }
    case GT_Q5_1: {  // 0069: dequantize_row_q5_1（ggml の ggml-quants.c）。x·d + m を FMA にしない（gguf-py の numpy の参照と同じ丸め）
      for (int64_t i = 0; i < k / 32; i++) {
        const uint8_t* b = x + i * 24; const float d = h2f(rd16(b)), m = h2f(rd16(b + 2));
        const uint32_t qh = rd32(b + 4); const uint8_t* qs = b + 8;
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
          const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
          const int x0 = (qs[j] & 0x0F) | xh_0, x1 = (qs[j] >> 4) | xh_1;
          y[i * 32 + j + 0] = q5_1_val(x0, d, m);
          y[i * 32 + j + 16] = q5_1_val(x1, d, m);
        }
      }
      return;
    }
    case GT_Q8_0: {
      for (int64_t i = 0; i < k / 32; i++) {
        const uint8_t* b = x + i * 34; const float d = h2f(rd16(b));
        for (int j = 0; j < 32; ++j) y[i * 32 + j] = (int8_t)b[2 + j] * d;
      }
      return;
    }
    case GT_Q5_0: {
      for (int64_t i = 0; i < k / 32; i++) {
        const uint8_t* b = x + i * 22; const float d = h2f(rd16(b));
        const uint32_t qh = rd32(b + 2); const uint8_t* qs = b + 6;
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
          const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
          const int32_t x0 = ((qs[j] & 0x0F) | xh_0) - 16;
          const int32_t x1 = ((qs[j] >> 4) | xh_1) - 16;
          y[i * 32 + j + 0] = x0 * d;
          y[i * 32 + j + 16] = x1 * d;
        }
      }
      return;
    }
    case GT_Q2_0: {
      for (int64_t i = 0; i < k / 64; i++) {
        const uint8_t* b = x + i * 18; const float d = h2f(rd16(b)); const uint8_t* qs = b + 2;
        for (int j = 0; j < 64; ++j) {
          const uint8_t q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
          y[i * 64 + j] = ((int)q - 1) * d;
        }
      }
      return;
    }
    case GT_Q6_K: {
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 210;
        const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*)(b + 192);
        const float d = h2f(rd16(b + 208));
        float* yy = y + i * 256;
        for (int n = 0; n < 256; n += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            yy[l + 0] = d * sc[is + 0] * q1;
            yy[l + 32] = d * sc[is + 2] * q2;
            yy[l + 64] = d * sc[is + 4] * q3;
            yy[l + 96] = d * sc[is + 6] * q4;
          }
          yy += 128; ql += 64; qh += 32; sc += 8;
        }
      }
      return;
    }
    case GT_Q4_K: {  // dequantize_row_q4_K
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 144; const float d = h2f(rd16(b)), mn = h2f(rd16(b + 2));
        const uint8_t* sc = b + 4; const uint8_t* q = b + 16;
        float* yy = y + i * 256;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
          uint8_t s, m;
          k4_scale_min(is + 0, sc, s, m); const float d1 = d * s, m1 = mn * m;
          k4_scale_min(is + 1, sc, s, m); const float d2 = d * s, m2 = mn * m;
          for (int l = 0; l < 32; ++l) *yy++ = k4_val(d1, q[l] & 0xF, m1);
          for (int l = 0; l < 32; ++l) *yy++ = k4_val(d2, q[l] >> 4, m2);
        }
      }
      return;
    }
    case GT_Q5_K: {  // dequantize_row_q5_K
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 176; const float d = h2f(rd16(b)), mn = h2f(rd16(b + 2));
        const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* ql = b + 48;
        float* yy = y + i * 256;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
          uint8_t s, m;
          k4_scale_min(is + 0, sc, s, m); const float d1 = d * s, m1 = mn * m;
          k4_scale_min(is + 1, sc, s, m); const float d2 = d * s, m2 = mn * m;
          for (int l = 0; l < 32; ++l) *yy++ = k4_val(d1, (ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0), m1);
          for (int l = 0; l < 32; ++l) *yy++ = k4_val(d2, (ql[l] >> 4) + (qh[l] & u2 ? 16 : 0), m2);
        }
      }
      return;
    }
    case GT_IQ4_NL: {
      for (int64_t i = 0; i < k / 32; i++) {
        const uint8_t* b = x + i * 18; const float d = h2f(rd16(b)); const uint8_t* qs = b + 2;
        for (int j = 0; j < 16; ++j) {
          y[i * 32 + j] = d * kvalues_iq4nl[qs[j] & 0xf];
          y[i * 32 + j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
        }
      }
      return;
    }
    case GT_IQ4_XS: {
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 136; const float d = h2f(rd16(b));
        const uint16_t scales_h = rd16(b + 2); const uint8_t* scales_l = b + 4; const uint8_t* qs = b + 8;
        float* yy = y + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
          const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
          const float dl = d * (ls - 32);
          for (int j = 0; j < 16; ++j) {
            yy[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            yy[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
          }
          yy += 32; qs += 16;
        }
      }
      return;
    }
    case GT_IQ3_XXS: {
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 98; const float d = h2f(rd16(b));
        const uint8_t* qs = b + 2; const uint8_t* scales_and_signs = qs + 64;
        float* yy = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t aux32 = rd32(scales_and_signs + 4 * ib32);
          const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
          for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
              yy[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
              yy[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            yy += 8;
          }
          qs += 8;
        }
      }
      return;
    }
    case GT_IQ2_S: {
      for (int64_t i = 0; i < k / 256; i++) {
        const uint8_t* b = x + i * 82; const float d = h2f(rd16(b));
        const uint8_t* qs = b + 2; const uint8_t* qh = b + 66; const uint8_t* scales = b + 74;
        const uint8_t* signs = qs + 32;
        float* yy = y + i * 256;
        float db[2];
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
          db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
          for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; ++j) yy[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            yy += 8;
          }
          qs += 4; signs += 4;
        }
      }
      return;
    }
  }
  fprintf(stderr, "senkou: ref_dequant_row: unsupported type %u\n", type); exit(1);
}

// ---------------------------------------------------------------- ホストの SOA 表現
struct Packed {
  int fmt = -1, K = 0;
  int64_t rows = 0;
  int q_rs = 0, aux_rs = 0, d_rs = 0;  // 1 行あたりの q のバイト数、aux のバイト数、d の個数（fp16）
  std::vector<uint8_t> q, aux;
  std::vector<uint16_t> d;
  size_t bytes() const { return q.size() + aux.size() + d.size() * 2; }
};

// fmt ごとの 1 行の大きさ
inline void fmt_row_sizes(int fmt, int K, int& q_rs, int& aux_rs, int& d_rs) {
  aux_rs = 0; d_rs = 0;
  switch (fmt) {
    case FMT_F32: q_rs = K * 4; break;
    case FMT_BF16: q_rs = K * 2; break;
    case FMT_Q8_0: q_rs = K; d_rs = K / 32; break;
    case FMT_Q6_K: q_rs = (K / 256) * 192; aux_rs = (K / 256) * 16; d_rs = K / 256; break;
    case FMT_Q5_0: q_rs = (K / 32) * 16; aux_rs = (K / 32) * 4; d_rs = K / 32; break;
    case FMT_Q2_0: q_rs = (K / 64) * 16; d_rs = K / 64; break;
    case FMT_IQ4_NL: q_rs = (K / 32) * 16; d_rs = K / 32; break;
    case FMT_IQ4_XS: q_rs = (K / 256) * 128; aux_rs = (K / 256) * 8; d_rs = K / 256; break;
    case FMT_IQ3_XXS: q_rs = (K / 256) * 96; d_rs = K / 256; break;
    case FMT_IQ2_S: q_rs = (K / 256) * 80; d_rs = K / 256; break;
    case FMT_Q4F: q_rs = (K / 32) * 16; d_rs = K / 32; break;
    case FMT_Q4_K: q_rs = (K / 256) * 128; aux_rs = (K / 256) * 16; d_rs = (K / 256) * 2; break;
    case FMT_Q5_K: q_rs = (K / 256) * 160; aux_rs = (K / 256) * 16; d_rs = (K / 256) * 2; break;
    case FMT_NVFP4: q_rs = (K / 256) * 144; d_rs = 2; break;  // 0060: d は行ごとの fp32 の scale2（fp16 2 個の欄）
    case FMT_Q3F: q_rs = (K / 32) * 12; aux_rs = K / 32; d_rs = 2; break;  // 0061: 3 枚のビット面（u32 × K/32 ずつ）| u8 の倍率 | 行の fp32
    case FMT_FP8_B128: q_rs = K; d_rs = 2 * (K / 128); break;  // 0069: fp8 K B | 128 要素ごとの fp32 の倍率（fp16 2 個の欄）
    default: fprintf(stderr, "senkou: bad fmt %d\n", fmt); exit(1);
  }
}

// ggml のブロック列（rows 行 × K）を値どおりに SOA へ並べ替える
inline Packed repack(uint32_t type, const uint8_t* src, int64_t rows, int K) {
  Packed P;
  P.fmt = fmt_of_ggml(type);
  if (P.fmt < 0) { fprintf(stderr, "senkou: repack: unsupported type %u\n", type); exit(1); }
  P.K = K; P.rows = rows;
  fmt_row_sizes(P.fmt, K, P.q_rs, P.aux_rs, P.d_rs);
  P.q.resize((size_t)rows * P.q_rs);
  P.aux.resize((size_t)rows * P.aux_rs);
  P.d.resize((size_t)rows * P.d_rs);
  const size_t srs = ggml_row_bytes(type, K);
  for (int64_t r = 0; r < rows; r++) {
    const uint8_t* s = src + (size_t)r * srs;
    uint8_t* q = P.q.data() + (size_t)r * P.q_rs;
    uint8_t* a = P.aux.data() + (size_t)r * P.aux_rs;
    uint16_t* d = P.d.data() + (size_t)r * P.d_rs;
    switch (P.fmt) {
      case FMT_F32:
        if (type == GT_F16) { float* f = (float*)q; for (int j = 0; j < K; j++) f[j] = h2f(rd16(s + 2 * j)); }  // 0059: 厳密な F32 へ
        else memcpy(q, s, P.q_rs);
        break;
      case FMT_BF16: memcpy(q, s, P.q_rs); break;
      case FMT_NVFP4: memcpy(q, s, P.q_rs); memcpy(d, s + P.q_rs, 4); break;  // 0060: 行の形はそのまま、scale2 を d の欄へ
      case FMT_Q3F: memcpy(q, s, P.q_rs); memcpy(a, s + P.q_rs, P.aux_rs); memcpy(d, s + P.q_rs + P.aux_rs, 4); break;  // 0061
      case FMT_FP8_B128:  // 0069: [fp8 128 | fp32 4] の列 → q（fp8 を詰める）と d（fp32 を詰める）
        for (int b = 0; b < K / 128; b++) { memcpy(q + b * 128, s + b * 132, 128); memcpy(d + 2 * b, s + b * 132 + 128, 4); }
        break;
      case FMT_Q4_K: case FMT_Q5_K: {  // 0059: d, dmin（fp16）| sc[8] m[8]（6 bit を 1 B ずつ）| qs 128（| qh 32）
        const bool k5 = P.fmt == FMT_Q5_K;
        const int bb = k5 ? 176 : 144, qb = k5 ? 160 : 128;
        for (int b = 0; b < K / 256; b++) {
          const uint8_t* B = s + b * bb;
          d[2 * b] = rd16(B); d[2 * b + 1] = rd16(B + 2);
          for (int j = 0; j < 8; j++) { uint8_t sc, m; k4_scale_min(j, B + 4, sc, m); a[b * 16 + j] = sc; a[b * 16 + 8 + j] = m; }
          if (k5) { memcpy(q + b * qb, B + 48, 128); memcpy(q + b * qb + 128, B + 16, 32); }
          else memcpy(q + b * qb, B + 16, 128);
        }
        break;
      }
      case FMT_Q8_0:
        for (int b = 0; b < K / 32; b++) { d[b] = rd16(s + b * 34); memcpy(q + b * 32, s + b * 34 + 2, 32); }
        break;
      case FMT_Q6_K:
        for (int b = 0; b < K / 256; b++) {
          const uint8_t* B = s + b * 210;
          memcpy(q + b * 192, B, 192);          // ql 128 | qh 64
          memcpy(a + b * 16, B + 192, 16);      // scales
          d[b] = rd16(B + 208);
        }
        break;
      case FMT_Q5_0:
        for (int b = 0; b < K / 32; b++) {
          const uint8_t* B = s + b * 22;
          d[b] = rd16(B); memcpy(a + b * 4, B + 2, 4); memcpy(q + b * 16, B + 6, 16);
        }
        break;
      case FMT_Q2_0: case FMT_IQ4_NL: {
        const int qk = P.fmt == FMT_Q2_0 ? 64 : 32;
        for (int b = 0; b < K / qk; b++) { const uint8_t* B = s + b * 18; d[b] = rd16(B); memcpy(q + b * 16, B + 2, 16); }
        break;
      }
      case FMT_IQ4_XS:
        for (int b = 0; b < K / 256; b++) {
          const uint8_t* B = s + b * 136;
          d[b] = rd16(B);
          const uint16_t sh = rd16(B + 2); const uint8_t* sl = B + 4;
          for (int ib = 0; ib < 8; ib++) a[b * 8 + ib] = (uint8_t)(((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4));
          memcpy(q + b * 128, B + 8, 128);
        }
        break;
      case FMT_IQ3_XXS:
        for (int b = 0; b < K / 256; b++) { const uint8_t* B = s + b * 98; d[b] = rd16(B); memcpy(q + b * 96, B + 2, 96); }
        break;
      case FMT_IQ2_S:
        for (int b = 0; b < K / 256; b++) { const uint8_t* B = s + b * 82; d[b] = rd16(B); memcpy(q + b * 80, B + 2, 80); }
        break;
    }
  }
  return P;
}

// ---------------------------------------------------------------- Q4F（高速モード、値は変わる）
// 32 要素ごとに fp16 の d と 4 bit の q（対称: 値 = (q − 8)·d。ggml の Q4_0 の量子化と同じ規則で d を決める）
inline Packed q4f_alloc(int64_t rows, int K) {
  Packed P; P.fmt = FMT_Q4F; P.K = K; P.rows = rows;
  fmt_row_sizes(FMT_Q4F, K, P.q_rs, P.aux_rs, P.d_rs);
  P.q.resize((size_t)rows * P.q_rs); P.d.resize((size_t)rows * P.d_rs);
  return P;
}
// 行 r0..r1−1 を詰める（xr は行 r0 の先頭 = x の行番号は r − r0。M7: 変換を行の塊ごとにして作業域を小さくするため）
inline void quantize_q4f_rows_at(const float* xr, int64_t r0, int64_t r1, int K, Packed& P) {
  for (int64_t r = r0; r < r1; r++) {
    for (int b = 0; b < K / 32; b++) {
      const float* v = xr + (size_t)(r - r0) * K + b * 32;
      float amax = 0.f, mx = 0.f;
      for (int j = 0; j < 32; j++) if (fabsf(v[j]) > amax) { amax = fabsf(v[j]); mx = v[j]; }
      const float d = mx / -8.f;
      const float id = d ? 1.0f / d : 0.0f;
      const uint16_t dh = f2h(d);
      P.d[(size_t)r * P.d_rs + b] = dh;
      uint8_t* q = P.q.data() + (size_t)r * P.q_rs + b * 16;
      for (int j = 0; j < 16; j++) {
        const uint8_t q0 = (uint8_t)std::min(15, (int)(v[j] * id + 8.5f));
        const uint8_t q1 = (uint8_t)std::min(15, (int)(v[j + 16] * id + 8.5f));
        q[j] = q0 | (q1 << 4);
      }
    }
  }
}
// 行 r0..r1−1 を詰める（x は P と同じ行番号。スレッドに分けて呼べる）
inline void quantize_q4f_rows(const float* x, int64_t r0, int64_t r1, int K, Packed& P) { quantize_q4f_rows_at(x + (size_t)r0 * K, r0, r1, K, P); }
inline Packed quantize_q4f(const float* x, int64_t rows, int K) {
  Packed P = q4f_alloc(rows, K);
  quantize_q4f_rows(x, 0, rows, K, P);
  return P;
}
inline void ref_dequant_q4f_row(const Packed& P, int64_t r, float* y) {
  for (int b = 0; b < P.K / 32; b++) {
    const float d = h2f(P.d[(size_t)r * P.d_rs + b]);
    const uint8_t* q = P.q.data() + (size_t)r * P.q_rs + b * 16;
    for (int j = 0; j < 16; j++) { y[b * 32 + j] = ((int)(q[j] & 15) - 8) * d; y[b * 32 + j + 16] = ((int)(q[j] >> 4) - 8) * d; }
  }
}
// ggml の quantize_row_q8_0_ref（--router-q8 用）
// Codex #11: Q8_0 の倍率 d = amax / 127 が fp16 で有限か（amax が有限で、fp16 に丸めて 65504 以下）。超えると d = Inf になり、
// 0 の要素が 0·Inf = NaN になる（BF16 の 2^24 と 0 のブロックなど）
inline bool q8_0_scale_ok(float amax) { return std::isfinite(amax) && (f2h(amax / 127.f) & 0x7c00) != 0x7c00; }
// ok が非 null なら、倍率が fp16 に収まらないブロックがあったとき false を書く（値は ggml と同じ式のまま）
inline std::vector<uint8_t> quantize_q8_0_ggml(const float* x, int64_t rows, int K, bool* ok = nullptr) {
  std::vector<uint8_t> out((size_t)rows * (K / 32) * 34);
  if (ok) *ok = true;
  for (int64_t r = 0; r < rows; r++)
    for (int b = 0; b < K / 32; b++) {
      const float* v = x + (size_t)r * K + b * 32;
      float amax = 0.f;
      for (int j = 0; j < 32; j++) amax = std::max(amax, fabsf(v[j]));
      if (ok && !q8_0_scale_ok(amax)) *ok = false;
      const float d = amax / 127.f, id = d ? 1.0f / d : 0.0f;
      uint8_t* B = out.data() + ((size_t)r * (K / 32) + b) * 34;
      const uint16_t dh = f2h(d); memcpy(B, &dh, 2);
      for (int j = 0; j < 32; j++) B[2 + j] = (uint8_t)(int8_t)roundf(v[j] * id);
    }
  return out;
}

// ---------------------------------------------------------------- 0061: Q3F（3 bit、3.25 bpw。値は変わる）
// 行 = 32 要素のチャンク × K/32。チャンク c の要素 e（0..31）の 3 bit の符号 q は 3 枚のビット面 P0..P2（各 u32、行の中で面ごとに
// K/32 語ずつ並べる: q_row + 4·(p·K/32 + c)）の bit (4·(e % 8) + e / 8)。この並びだと、要素 8g..8g+7 の符号を 3 回の
// シフトと AND で 8 個のニブル（__byte_perm の選択子）にでき、8 値の表を __byte_perm 2 回で引ける（共有メモリの表なし）。
// 値 = (s_row · u8[c]) · L[q]（s_row = 行の fp32、d の欄の 2 個の fp16 に入れる。u8 = aux のチャンクの倍率 1..255。L = Q3F_L の int8）。
// 掛け算の順は GPU と同じ: dl = s_row · u8（fp32 の積）、値 = dl · L（FMA なし）
inline void ref_dequant_q3f_row(const uint8_t* q, const uint8_t* aux, const uint16_t* d, int K, float* y) {
  const int NC = K / 32;
  const float s = q3f_srow(d);
  const uint32_t* P = (const uint32_t*)q;
  for (int c = 0; c < NC; c++) {
    const uint32_t p0 = P[c], p1 = P[NC + c], p2 = P[2 * NC + c];
    for (int e = 0; e < 32; e++) {
      const int b = q3f_bit(e);
      const int code = ((p0 >> b) & 1) | (((p1 >> b) & 1) << 1) | (((p2 >> b) & 1) << 2);
      y[c * 32 + e] = q3f_val(s, aux[c], code);
    }
  }
}
// 符号 codes[K]（0..7）と倍率 u8[K/32]、行の fp32 から 1 行を詰める
inline void pack_q3f_row(const uint8_t* codes, const uint8_t* u8, float s, int K, uint8_t* q, uint8_t* aux, uint16_t* d) {
  const int NC = K / 32;
  uint32_t* P = (uint32_t*)q;
  for (int c = 0; c < NC; c++) {
    uint32_t p[3] = {0, 0, 0};
    for (int e = 0; e < 32; e++) {
      const int v = codes[c * 32 + e] & 7, b = q3f_bit(e);
      for (int k = 0; k < 3; k++) p[k] |= (uint32_t)((v >> k) & 1) << b;
    }
    P[c] = p[0]; P[NC + c] = p[1]; P[2 * NC + c] = p[2];
    aux[c] = u8[c];
  }
  q3f_set_srow(d, s);
}
// RTN（較正なし。--exp-q3 と試験用）: 行の倍率 s = max_c(amax_c) / (127·255)·1.0、チャンクの u8 は誤差（二乗和）最小を u8 の近くで探す
inline void quantize_q3f_row(const float* x, int K, uint8_t* q, uint8_t* aux, uint16_t* d) {
  const int NC = K / 32;
  float amax_row = 0.f;
  for (int i = 0; i < K; i++) amax_row = std::max(amax_row, fabsf(x[i]));
  std::vector<uint8_t> codes(K), u8(NC);
  if (!(amax_row > 0.f)) {  // Codex2 #7: 全 0 の行は s = 0、符号 4（+14）、u8 = 1 → 値はちょうど +0（前は s = 1 で −14 になっていた）
    std::fill(codes.begin(), codes.end(), (uint8_t)4); std::fill(u8.begin(), u8.end(), (uint8_t)1);
    pack_q3f_row(codes.data(), u8.data(), 0.f, K, q, aux, d);
    return;
  }
  const float s = amax_row / (127.f * 255.f);
  for (int c = 0; c < NC; c++) {
    const float* v = x + c * 32;
    float am = 0.f;
    for (int e = 0; e < 32; e++) am = std::max(am, fabsf(v[e]));
    const int u0 = std::max(1, std::min(255, (int)lrintf(am / (127.f * s))));
    double best = 1e300; int bu = u0;
    for (int u = std::max(1, (int)(u0 * 0.6f)); u <= std::min(255, u0 + 2); u++) {
      double err = 0;
      for (int e = 0; e < 32; e++) {
        float bv = 0, be = 1e30f;
        for (int k = 0; k < 8; k++) { const float t = q3f_val(s, u, k), de = fabsf(t - v[e]); if (de < be) { be = de; bv = t; } }
        err += (double)(bv - v[e]) * (bv - v[e]);
      }
      if (err < best) { best = err; bu = u; }
    }
    u8[c] = (uint8_t)bu;
    for (int e = 0; e < 32; e++) {
      int bk = 0; float be = 1e30f;
      for (int k = 0; k < 8; k++) { const float de = fabsf(q3f_val(s, bu, k) - v[e]); if (de < be) { be = de; bk = k; } }
      codes[c * 32 + e] = (uint8_t)bk;
    }
  }
  pack_q3f_row(codes.data(), u8.data(), s, K, q, aux, d);
}
inline Packed quantize_q3f(const float* x, int64_t rows, int K) {
  Packed P; P.fmt = FMT_Q3F; P.K = K; P.rows = rows;
  fmt_row_sizes(FMT_Q3F, K, P.q_rs, P.aux_rs, P.d_rs);
  P.q.resize((size_t)rows * P.q_rs); P.aux.resize((size_t)rows * P.aux_rs); P.d.resize((size_t)rows * P.d_rs);
  for (int64_t r = 0; r < rows; r++)
    quantize_q3f_row(x + (size_t)r * K, K, P.q.data() + (size_t)r * P.q_rs, P.aux.data() + (size_t)r * P.aux_rs, P.d.data() + (size_t)r * P.d_rs);
  return P;
}
// SOA の 1 行を値に（Q4F / Q3F。.senkoucal の照合用）
inline void soa_dequant_row(int fmt, const uint8_t* q, const uint8_t* aux, const uint16_t* d, int K, int q_rs, int aux_rs, int d_rs, int64_t r, float* y) {
  q += (size_t)r * q_rs; aux += (size_t)r * aux_rs; d += (size_t)r * d_rs;
  if (fmt == FMT_Q3F) { ref_dequant_q3f_row(q, aux, d, K, y); return; }
  if (fmt == FMT_Q4F) {
    for (int b = 0; b < K / 32; b++) {
      const float dd = h2f(d[b]);
      for (int j = 0; j < 16; j++) { y[b * 32 + j] = ((int)(q[b * 16 + j] & 15) - 8) * dd; y[b * 32 + j + 16] = ((int)(q[b * 16 + j] >> 4) - 8) * dd; }
    }
    return;
  }
  fprintf(stderr, "senkou: soa_dequant_row: unsupported fmt %s\n", fmt_name(fmt)); exit(1);
}

// ---------------------------------------------------------------- GPU 側の記述子
struct QW {
  int fmt, K;
  int q_rs, aux_rs, d_rs;
  int rows;
  const uint8_t* q;
  const uint8_t* aux;
  const __half* d;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ uint4 ldg16(const void* p) { return __ldg((const uint4*)p); }
__device__ __forceinline__ float4 ldg4f(const float* p) { return __ldg((const float4*)p); }
__device__ __forceinline__ uint32_t byte_of(uint32_t w, int i) { return (w >> (8 * i)) & 0xffu; }
__device__ __forceinline__ uint32_t u4w(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// w のバイト i（0..255 の整数 b）から b − OFF を float で。0x4B000000 | b は 2^23 + b なので、引き算は厳密（I2F を使わない）
template <int OFF>
__device__ __forceinline__ float ubf(uint32_t w, int i) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | (uint32_t)i)) - (8388608.0f + (float)OFF);
}
// 符号ビットを立てる（x · −1 と同じビット列）
__device__ __forceinline__ float neg_if(float x, uint32_t bit) { return __int_as_float(__float_as_int(x) ^ (bit << 31)); }
// g の 4 バイト（各 1..127）のうち、s4 の bit k が立ったバイト k を負にして（int8 の 2 の補数）+128 する。
// m はバイト k に bit k（s4 · 0x00204081 の各項は重ならない）、(g ^ 0xFF) + 1 = 256 − g はバイトの中で収まる（g ≥ 1）
__device__ __forceinline__ uint32_t sign_bytes(uint32_t g, uint32_t s4) {
  const uint32_t m = (s4 * 0x00204081u) & 0x01010101u;
  return ((g ^ (m * 0xFFu)) + m) ^ 0x80808080u;
}
// IQ4 の表（kvalues_iq4nl + 128 をバイトで）。nb の 4 バイト（各 0..15）→ 4 バイト（各 kvalue + 128）。
// __byte_perm で 8 個ずつ 2 回引いて、番号の bit 3 でどちらかを選ぶ（llama.cpp の get_int_from_table_16 と同じ考え方）
__device__ __forceinline__ uint32_t iq4_lut4(uint32_t nb) {
  const uint32_t t = nb | (nb >> 4);
  const uint32_t s = (t & 0xFFu) | ((t >> 8) & 0xFF00u);  // 4 個の番号を 16 bit に
  const uint32_t m = s & 0x7777u;
  const uint32_t lo = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, m);
  const uint32_t hi = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, m);
  return __byte_perm(lo, hi, 0x3210u | ((s & 0x8888u) >> 1));
}

// 0060: 16 値の表を __byte_perm で引く一般形（iq4_lut4 と同じ手順。t0..t3 = 番号 0..3, 4..7, 8..11, 12..15 のバイト）
__device__ __forceinline__ uint32_t lut16_4(uint32_t nb, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
  const uint32_t t = nb | (nb >> 4);
  const uint32_t s = (t & 0xFFu) | ((t >> 8) & 0xFF00u);
  const uint32_t m = s & 0x7777u;
  const uint32_t lo = __byte_perm(t0, t1, m);
  const uint32_t hi = __byte_perm(t2, t3, m);
  return __byte_perm(lo, hi, 0x3210u | ((s & 0x8888u) >> 1));
}
// 0060: E2M1 のニブル 4 個（各バイト 0..15）→ 各バイト 2·値 + 128（0..7 = 0, 1, 2, 3, 4, 6, 8, 12、8..15 は負。−0 は +0 に）
__device__ __forceinline__ uint32_t e2m1_lut4(uint32_t nb) { return lut16_4(nb, 0x83828180u, 0x8C888684u, 0x7D7E7F80u, 0x74787A7Cu); }
// 0060: FP8-E4M3 のバイト → fp32（厳密）。指数と仮数を fp32 の指数・仮数の位置へ置き 2^120 を掛ける（指数 0 の非正規数も
// fp32 の非正規数 × 2^120 で厳密。-ftz なしのビルドが前提）。mul2 = 2^120 以外の 2 冪を渡すと、その倍率も厳密に掛かる。
// Codex #8: NaN の 2 符号（0x7F / 0xFF）は CPU の fp8e4m3_f と同じく NaN（前は 480 の有限値にしていた。読み込みでも弾く）
__device__ __forceinline__ float fp8e4m3_dev(uint32_t b, float mul2 = 0x1p120f) {
  const float v = __int_as_float(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20)) * mul2;
  return (b & 0x7Fu) == 0x7Fu ? __int_as_float(0x7FC00000) : v;
}
// Codex #10: int8 の符号 (v / amax)·127。127 / amax は amax が小さい（1e-37 など）と Inf になり、v = 0 で 0·Inf = NaN、0 < |v| では
// 飽和して誤った符号になる。|v / amax| ≤ 1 なので有限。amax ≤ 0（全 0）は 0
__device__ __forceinline__ float q127_dev(float v, float amax) { return amax > 0.f ? (v / amax) * 127.0f : 0.f; }
// 同じ amax の要素をまとめて符号にする形: amax < 2^-100 なら要素と amax に 2^100 を掛けてから（2 冪なので厳密）127 / amax を作る。
// 普通の amax では k = 1 で前の v·(127 / amax) とビット単位で同じ符号（値を変えない）。BF16 / fp32 の最小の非正規数 2^-149 でも
// amax·k ≥ 2^-49 なので 127 / (amax·k) は有限
__device__ __forceinline__ void q127_prep(float amax, float& k, float& inv) {
  k = amax < 0x1p-100f ? 0x1p100f : 1.f;
  inv = amax > 0.f ? 127.0f / (amax * k) : 0.f;
}
__device__ __forceinline__ int q127s_dev(float v, float k, float inv) { return max(-127, min(127, __float2int_rn((v * k) * inv))); }
__device__ __forceinline__ int q127i_dev(float v, float amax) { float k, inv; q127_prep(amax, k, inv); return q127s_dev(v, k, inv); }

// 表の置き場所（共有メモリに写したもの、またはグローバル）
struct Tabs {
  const uint32_t* g3;  // iq3xxs_grid[256]
  const uint64_t* g2;  // iq2s_grid[1024]
};
__device__ __forceinline__ Tabs tabs_global() { return Tabs{d_iq3xxs_grid, (const uint64_t*)d_iq2s_grid}; }
template <int F1, int F2> struct TabBytes {
  static constexpr int v = (F1 == FMT_IQ2_S || F2 == FMT_IQ2_S) ? 8192 : (F1 == FMT_IQ3_XXS || F2 == FMT_IQ3_XXS) ? 1024 : 16;
};
// 共有メモリへ写す（呼んだ側が __syncthreads してから使う）
template <int F1, int F2>
__device__ __forceinline__ Tabs tabs_setup(uint8_t* buf) {
  Tabs tb = tabs_global();
  if constexpr (F1 == FMT_IQ2_S || F2 == FMT_IQ2_S) {
    uint64_t* g = (uint64_t*)buf;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) g[i] = d_iq2s_grid[i];
    tb.g2 = g;
  } else if constexpr (F1 == FMT_IQ3_XXS || F2 == FMT_IQ3_XXS) {
    uint32_t* g = (uint32_t*)buf;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) g[i] = d_iq3xxs_grid[i];
    tb.g3 = g;
  }
  return tb;
}

// ---- 形式ごとのデコーダ。load で 1 チャンク（CH 要素）ぶんの生データを 16 B 単位で読み、get8 で 8 要素ずつ値にする。
// 値は ggml の式と同じ演算（d·sc を先に掛けてから q を掛けるなど）で、最適化前（legacy_quants.cuh）とビット単位で同じ
template <int F> struct Dec;

template <> struct Dec<FMT_F32> {
  static constexpr int CH = 32;
  const float* p;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) { p = (const float*)(w.q + row * (size_t)w.q_rs) + c * 32; }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const float4 a = ldg4f(p + g * 8), b = ldg4f(p + g * 8 + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
  }
};
template <> struct Dec<FMT_BF16> {
  static constexpr int CH = 32;
  const uint8_t* p;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) { p = w.q + row * (size_t)w.q_rs + (size_t)c * 64; }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const uint4 v = ldg16(p + g * 16);
#pragma unroll
    for (int i = 0; i < 4; i++) { const uint32_t x = u4w(v, i); o[2 * i] = __uint_as_float(x << 16); o[2 * i + 1] = __uint_as_float(x & 0xffff0000u); }
  }
};
template <> struct Dec<FMT_Q8_0> {
  static constexpr int CH = 32;
  uint4 a, b; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const uint8_t* p = w.q + row * (size_t)w.q_rs + (size_t)c * 32;
    a = ldg16(p); b = ldg16(p + 16);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const uint4& v = g < 2 ? a : b;
    const uint32_t w0 = u4w(v, (g & 1) * 2) ^ 0x80808080u, w1 = u4w(v, (g & 1) * 2 + 1) ^ 0x80808080u;  // int8 → b + 128
#pragma unroll
    for (int i = 0; i < 4; i++) { o[i] = ubf<128>(w0, i) * d; o[4 + i] = ubf<128>(w1, i) * d; }
  }
};
template <> struct Dec<FMT_Q6_K> {
  // チャンク c = ブロック × 8 + s。s の half = s / 4、m = s % 4。要素 l（0..31）は ql[64·half + 32·(m&1) + l] と qh[32·half + l]
  static constexpr int CH = 32;
  uint4 l0, l1, h0, h1; float ds0, ds1; int shl, shh;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int b = c >> 3, s = c & 7, half = s >> 2, m = s & 3;
    const uint8_t* B = w.q + row * (size_t)w.q_rs + (size_t)b * 192;
    const uint8_t* ql = B + 64 * half + 32 * (m & 1);
    const uint8_t* qh = B + 128 + 32 * half;
    l0 = ldg16(ql); l1 = ldg16(ql + 16); h0 = ldg16(qh); h1 = ldg16(qh + 16);
    const float d = __half2float(w.d[row * (size_t)w.d_rs + b]);
    const int8_t* sc = (const int8_t*)(w.aux + row * (size_t)w.aux_rs + (size_t)b * 16) + 8 * half + 2 * m;
    ds0 = d * (float)sc[0]; ds1 = d * (float)sc[1];
    shl = (m >> 1) * 4; shh = 2 * m;
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const uint4& L = g < 2 ? l0 : l1;
    const uint4& H = g < 2 ? h0 : h1;
    const float ds = g < 2 ? ds0 : ds1;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t lw = u4w(L, (g & 1) * 2 + h), hw = u4w(H, (g & 1) * 2 + h);
      const uint32_t q = ((lw >> shl) & 0x0F0F0F0Fu) | (((hw >> shh) & 0x03030303u) << 4);  // 4 バイト、各 0..63
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = ds * ubf<32>(q, k);
    }
  }
};
template <> struct Dec<FMT_Q5_0> {
  static constexpr int CH = 32;
  uint4 qs; uint32_t qh; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)c * 16);
    qh = __ldg((const uint32_t*)(w.aux + row * (size_t)w.aux_rs) + c);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    // g = 0,1: 要素 j = 8g..8g+7（下位ニブル、qh の bit j）。g = 2,3: 要素 16 + j（上位ニブル、qh の bit j + 16）
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int j = j0 + 4 * h;
      const uint32_t wq = u4w(qs, j >> 2);
      const uint32_t nb = hi ? (wq >> 4) & 0x0F0F0F0Fu : wq & 0x0F0F0F0Fu;
      const uint32_t bits = (qh >> (j + 16 * hi)) & 0xFu;
      const uint32_t q = nb | (((bits * 0x00204081u) & 0x01010101u) << 4);  // bit k → バイト k の bit 4
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = ubf<16>(q, k) * d;
    }
  }
};
template <> struct Dec<FMT_Q2_0> {
  static constexpr int CH = 64;
  uint4 qs; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)c * 16);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const uint32_t wd = u4w(qs, g >> 1);
    const uint32_t bits = (wd >> (16 * (g & 1))) & 0xffffu;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t t = (bits >> (8 * h)) & 0xFFu;
      const uint32_t q = (t | (t << 6) | (t << 12) | (t << 18)) & 0x03030303u;  // 2 bit ずつバイトへ
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = ubf<1>(q, k) * d;
    }
  }
};
template <> struct Dec<FMT_IQ4_NL> {
  static constexpr int CH = 32;
  uint4 qs; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)c * 16);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t wq = u4w(qs, (j0 >> 2) + h);
      const uint32_t v = iq4_lut4(hi ? (wq >> 4) & 0x0F0F0F0Fu : wq & 0x0F0F0F0Fu);
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = d * ubf<128>(v, k);
    }
  }
};
template <> struct Dec<FMT_IQ4_XS> {
  static constexpr int CH = 32;
  uint4 qs; float dl;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int b = c >> 3, ib = c & 7;
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)b * 128 + ib * 16);
    const float d = __half2float(w.d[row * (size_t)w.d_rs + b]);
    const int ls = (int)w.aux[row * (size_t)w.aux_rs + (size_t)b * 8 + ib];
    dl = d * (float)(ls - 32);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t wq = u4w(qs, (j0 >> 2) + h);
      const uint32_t v = iq4_lut4(hi ? (wq >> 4) & 0x0F0F0F0Fu : wq & 0x0F0F0F0Fu);
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = dl * ubf<128>(v, k);
    }
  }
};
template <> struct Dec<FMT_IQ3_XXS> {
  static constexpr int CH = 32;
  uint2 idx; uint32_t aux32; float db;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int b = c >> 3, ib = c & 7;
    const uint8_t* B = w.q + row * (size_t)w.q_rs + (size_t)b * 96;
    idx = __ldg((const uint2*)(B + 8 * ib));
    aux32 = __ldg((const uint32_t*)(B + 64 + 4 * ib));
    const float d = __half2float(w.d[row * (size_t)w.d_rs + b]);
    db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
  }
  __device__ __forceinline__ void get8(int l, float (&o)[8], const Tabs& tb) const {
    const uint32_t s7 = (aux32 >> (7 * l)) & 127u;
    const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);  // ksigns_iq2xs[s7]
    const uint32_t wd = l < 2 ? idx.x : idx.y;
    const uint32_t g1 = tb.g3[byte_of(wd, (2 * l) & 3)];
    const uint32_t g2 = tb.g3[byte_of(wd, (2 * l + 1) & 3)];
    // M4: 符号を 4 バイトまとめて int8 の値に付け、+128 して ubf<128> で読む（値は前と同じビット列。表の値は 4 以上なので桁上がりなし）
    const uint32_t q1 = sign_bytes(g1, signs & 0xFu), q2 = sign_bytes(g2, signs >> 4);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      o[j] = db * ubf<128>(q1, j);
      o[j + 4] = db * ubf<128>(q2, j);
    }
  }
};
template <> struct Dec<FMT_IQ2_S> {
  static constexpr int CH = 32;
  uint32_t qs, sg, qh; float db0, db1;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int b = c >> 3, ib = c & 7;
    const uint8_t* B = w.q + row * (size_t)w.q_rs + (size_t)b * 80;
    qs = __ldg((const uint32_t*)(B + 4 * ib));
    sg = __ldg((const uint32_t*)(B + 32 + 4 * ib));
    qh = B[64 + ib];
    const uint32_t sc = B[72 + ib];
    const float d = __half2float(w.d[row * (size_t)w.d_rs + b]);
    db0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
  }
  __device__ __forceinline__ void get8(int l, float (&o)[8], const Tabs& tb) const {
    const float dl = l < 2 ? db0 : db1;
    const uint64_t gr = tb.g2[byte_of(qs, l) | ((qh << (8 - 2 * l)) & 0x300)];
    const uint32_t s = byte_of(sg, l);
    const uint32_t qlo = sign_bytes((uint32_t)gr, s & 0xFu), qhi = sign_bytes((uint32_t)(gr >> 32), s >> 4);  // 表の値は 8 以上
#pragma unroll
    for (int j = 0; j < 4; j++) {
      o[j] = dl * ubf<128>(qlo, j);
      o[j + 4] = dl * ubf<128>(qhi, j);
    }
  }
};
template <> struct Dec<FMT_Q4F> {
  static constexpr int CH = 32;
  uint4 qs; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)c * 16);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t wq = u4w(qs, (j0 >> 2) + h);
      const uint32_t nb = hi ? (wq >> 4) & 0x0F0F0F0Fu : wq & 0x0F0F0F0Fu;
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = ubf<8>(nb, k) * d;
    }
  }
};

// ---- 0059: Q4_K / Q5_K。チャンク c = ブロック × 8 + s（s = 0..7 は 32 要素の副ブロック）。要素 l は qs[32·(s >> 1) + l] の
// ニブル（s が奇数なら上位）、Q5_K は qh[l] の bit s を 16 として足す。値 = (d·sc[s])·q − dmin·m[s]（ggml の dequantize_row_q{4,5}_K と同じ演算順、FMA なし）
template <> struct Dec<FMT_Q4_K> {
  static constexpr int CH = 32;
  // a / b は読み込みで 4 bit を取り出し済み（各バイト 0..15）。シフト量を持ち回らない分、レジスタが 1 本減る（0059: k_moe_dn<Q4_K,Q8_0,4> の 4 B の退避）
  uint4 a, b; float d1, m1;
  __device__ __forceinline__ static uint4 nib(uint4 v, int sh) {
    return make_uint4((v.x >> sh) & 0x0F0F0F0Fu, (v.y >> sh) & 0x0F0F0F0Fu, (v.z >> sh) & 0x0F0F0F0Fu, (v.w >> sh) & 0x0F0F0F0Fu);
  }
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int bk = c >> 3, s = c & 7;
    const uint8_t* p = w.q + row * (size_t)w.q_rs + (size_t)bk * 128 + (s >> 1) * 32;
    const int sh = (s & 1) * 4;
    a = nib(ldg16(p), sh); b = nib(ldg16(p + 16), sh);
    const float2 dm = __half22float2(__ldg((const __half2*)(w.d + row * (size_t)w.d_rs) + bk));
    const uint8_t* sm = w.aux + row * (size_t)w.aux_rs + (size_t)bk * 16;
    d1 = __fmul_rn(dm.x, (float)__ldg(sm + s)); m1 = __fmul_rn(dm.y, (float)__ldg(sm + 8 + s));
  }
  __device__ __forceinline__ uint32_t q4(int g, int h) const { return u4w(g < 2 ? a : b, (g & 1) * 2 + h); }  // 要素 8g + 4h .. +3（各バイト 0..15）
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t q = q4(g, h);
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = __fsub_rn(__fmul_rn(d1, ubf<0>(q, k)), m1);
    }
  }
};
template <> struct Dec<FMT_Q5_K> {
  static constexpr int CH = 32;
  // a / b は読み込みで 5 bit に組み立て済み（各バイト 0..31。低 4 bit + qh の第 s ビット）。qh（32 バイト）とシフト量を持ち回らない
  // 分、レジスタが 10 本減る（0059: k_hc_pre<Q5_K,Q5_K> などの退避）
  uint4 a, b; float d1, m1;
  __device__ __forceinline__ static uint32_t q5(uint32_t v, uint32_t H, int sh, int s) {
    return ((v >> sh) & 0x0F0F0F0Fu) | (((H >> s) & 0x01010101u) << 4);
  }
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int bk = c >> 3, s = c & 7, sh = (s & 1) * 4;
    const uint8_t* B = w.q + row * (size_t)w.q_rs + (size_t)bk * 160;
    const uint8_t* p = B + (s >> 1) * 32;
    const uint4 la = ldg16(p), lb = ldg16(p + 16), h0 = ldg16(B + 128), h1 = ldg16(B + 144);
    a = make_uint4(q5(la.x, h0.x, sh, s), q5(la.y, h0.y, sh, s), q5(la.z, h0.z, sh, s), q5(la.w, h0.w, sh, s));
    b = make_uint4(q5(lb.x, h1.x, sh, s), q5(lb.y, h1.y, sh, s), q5(lb.z, h1.z, sh, s), q5(lb.w, h1.w, sh, s));
    const float2 dm = __half22float2(__ldg((const __half2*)(w.d + row * (size_t)w.d_rs) + bk));
    const uint8_t* sm = w.aux + row * (size_t)w.aux_rs + (size_t)bk * 16;
    d1 = __fmul_rn(dm.x, (float)__ldg(sm + s)); m1 = __fmul_rn(dm.y, (float)__ldg(sm + 8 + s));
  }
  __device__ __forceinline__ uint32_t q4(int g, int h) const { return u4w(g < 2 ? a : b, (g & 1) * 2 + h); }  // 要素 8g + 4h .. +3 の 5 bit の値（各バイト 0..31）
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t q = q4(g, h);
#pragma unroll
      for (int k = 0; k < 4; k++) o[4 * h + k] = __fsub_rn(__fmul_rn(d1, ubf<0>(q, k)), m1);
    }
  }
};

// ---- 0060: NVFP4（ModelOpt）。チャンク c = スーパーブロック b = c / 8 の 32 要素 s = c % 8。qs はバイト 16s..16s+15（要素 2j が下位、
// 2j+1 が上位のニブル）、sc はバイト 128 + 2s, 129 + 2s（要素 0..15 と 16..31 の FP8 倍率）。値 = (2e·(f/2))·scale2:
// 2e は表から整数（ubf）、f/2 は FP8 を 2^119 倍で厳密に作る。2e·(f/2) = e·f は厳密で、scale2 を掛ける 1 回だけ丸める（CPU の nvfp4_val と同じ）
template <> struct Dec<FMT_NVFP4> {
  static constexpr int CH = 32;
  uint4 qs; float h0, h1, s2;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const uint8_t* B = w.q + row * (size_t)w.q_rs + (size_t)(c >> 3) * 144;
    const int s = c & 7;
    qs = ldg16(B + s * 16);
    const uint32_t sc = __ldg((const unsigned short*)(B + 128 + 2 * s));
    h0 = fp8e4m3_dev(sc & 0xFFu, 0x1p119f); h1 = fp8e4m3_dev(sc >> 8, 0x1p119f);
    s2 = __ldg((const float*)w.d + row);
  }
  // 要素 8g..8g+7 の 2·値 + 128（lo = 要素 8g + 2k、hi = 8g + 2k + 1）
  __device__ __forceinline__ void lut(int g, uint32_t& lo, uint32_t& hi) const {
    const uint32_t wq = u4w(qs, g);
    lo = e2m1_lut4(wq & 0x0F0F0F0Fu); hi = e2m1_lut4((wq >> 4) & 0x0F0F0F0Fu);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    uint32_t lo, hi;
    lut(g, lo, hi);
    const float h = g < 2 ? h0 : h1;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      o[2 * k] = __fmul_rn(__fmul_rn(ubf<128>(lo, k), h), s2);
      o[2 * k + 1] = __fmul_rn(__fmul_rn(ubf<128>(hi, k), h), s2);
    }
  }
};

// ---- 0061: Q3F（3.25 bpw）。チャンク c の 3 枚のビット面（u32）、u8 の倍率、行の fp32。要素 8g..8g+7 の符号を 8 個のニブルの選択子に
// して（sel）、8 値の表 Q3F_L + 128（T0 = 番号 0..3、T1 = 4..7）を __byte_perm で引く（分岐・共有メモリの表なし）。
// 値 = (s_row·u8)·L（CPU の q3f_val と同じ 2 回の丸め）
constexpr uint32_t Q3F_T0 = 0x72543101u, Q3F_T1 = 0xFFCFAC8Eu;  // L + 128 = {1, 49, 84, 114, 142, 172, 207, 255}
template <> struct Dec<FMT_Q3F> {
  static constexpr int CH = 32;
  uint32_t p0, p1, p2; float dl;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const int nc = w.aux_rs;  // = K / 32
    const uint32_t* P = (const uint32_t*)(w.q + row * (size_t)w.q_rs);
    p0 = __ldg(P + c); p1 = __ldg(P + nc + c); p2 = __ldg(P + 2 * nc + c);
    const float s = __ldg((const float*)w.d + row);
    dl = __fmul_rn(s, (float)__ldg(w.aux + row * (size_t)w.aux_rs + c));
  }
  // 要素 8g + k の符号をニブル k に（bit 3 は常に 0）
  __device__ __forceinline__ uint32_t sel(int g) const {
    return ((p0 >> g) & 0x11111111u) | (((p1 >> g) & 0x11111111u) << 1) | (((p2 >> g) & 0x11111111u) << 2);
  }
  // 要素 8g..8g+3 / 8g+4..8g+7 の L + 128（バイト）
  __device__ __forceinline__ void lut(int g, uint32_t& lo, uint32_t& hi) const {
    const uint32_t m = sel(g);
    lo = __byte_perm(Q3F_T0, Q3F_T1, m & 0xFFFFu); hi = __byte_perm(Q3F_T0, Q3F_T1, m >> 16);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    uint32_t lo, hi;
    lut(g, lo, hi);
#pragma unroll
    for (int k = 0; k < 4; k++) { o[k] = __fmul_rn(dl, ubf<128>(lo, k)); o[4 + k] = __fmul_rn(dl, ubf<128>(hi, k)); }
  }
};

// ---- 0069: FP8_B128（公式 FP8 の routed experts）。チャンク c = 32 要素（128 要素のブロック b = c / 4 の 1/4）。値 = fp8·s:
// fp8 → fp16 は cvt.rn.f16x2.e4m3x2 で厳密（E4M3 の非正規数 2^-9 も fp16 に収まる）、fp16 → fp32 も厳密、丸めは s を掛ける 1 回だけ
// （CPU の ref_dequant_row の fp8e4m3_f(q)·s と同じ値。NaN の 0x7F / 0xFF は両方 NaN）
__device__ __forceinline__ float2 fp8x2_f2(uint32_t two) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
  return __half22float2(*(const __half2*)&h);
}
template <> struct Dec<FMT_FP8_B128> {
  static constexpr int CH = 32;
  uint4 a, b; float s;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    const uint8_t* p = w.q + row * (size_t)w.q_rs + (size_t)c * 32;
    a = ldg16(p); b = ldg16(p + 16);
    s = __ldg((const float*)(w.d + row * (size_t)w.d_rs) + (c >> 2));
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8], const Tabs&) const {
    const uint4& v = g < 2 ? a : b;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t wd = u4w(v, (g & 1) * 2 + h);
      const float2 f0 = fp8x2_f2(wd), f1 = fp8x2_f2(wd >> 16);
      o[4 * h + 0] = __fmul_rn(f0.x, s); o[4 * h + 1] = __fmul_rn(f0.y, s);
      o[4 * h + 2] = __fmul_rn(f1.x, s); o[4 * h + 3] = __fmul_rn(f1.y, s);
    }
  }
};

// ---- M4: int8 の内積（__dp4a）用のデコード。x を 32 要素ごとに int8 + fp32 の倍率にしたものと掛ける（高速モード、値は変わる）。
// DecI<F>::get(dec, g, w0, w1, tb): 要素 8g..8g+3 と 8g+4..8g+7 を int8 ×4 の語に。sc(dec, h): 要素 16h..16h+15 の倍率（NSC = 1 なら h = 0 だけ）
__device__ __forceinline__ uint32_t sign_bytes_s(uint32_t g, uint32_t s4) {  // sign_bytes の +128 なし（int8 の 2 の補数）
  const uint32_t m = (s4 * 0x00204081u) & 0x01010101u;
  return (g ^ (m * 0xFFu)) + m;
}
template <int F> struct DecI;
template <> struct DecI<FMT_IQ3_XXS> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_IQ3_XXS>& d, int) { return d.db; }
  __device__ __forceinline__ static void get(const Dec<FMT_IQ3_XXS>& d, int l, uint32_t& w0, uint32_t& w1, const Tabs& tb) {
    const uint32_t s7 = (d.aux32 >> (7 * l)) & 127u;
    const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);
    const uint32_t wd = l < 2 ? d.idx.x : d.idx.y;
    w0 = sign_bytes_s(tb.g3[byte_of(wd, (2 * l) & 3)], signs & 0xFu);
    w1 = sign_bytes_s(tb.g3[byte_of(wd, (2 * l + 1) & 3)], signs >> 4);
  }
};
template <> struct DecI<FMT_IQ2_S> {
  static constexpr int NSC = 2;
  __device__ __forceinline__ static float sc(const Dec<FMT_IQ2_S>& d, int h) { return h ? d.db1 : d.db0; }
  __device__ __forceinline__ static void get(const Dec<FMT_IQ2_S>& d, int l, uint32_t& w0, uint32_t& w1, const Tabs& tb) {
    const uint64_t gr = tb.g2[byte_of(d.qs, l) | ((d.qh << (8 - 2 * l)) & 0x300)];
    const uint32_t sg = byte_of(d.sg, l);
    w0 = sign_bytes_s((uint32_t)gr, sg & 0xFu);
    w1 = sign_bytes_s((uint32_t)(gr >> 32), sg >> 4);
  }
};
template <> struct DecI<FMT_IQ4_XS> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_IQ4_XS>& d, int) { return d.dl; }
  __device__ __forceinline__ static void get(const Dec<FMT_IQ4_XS>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const int hi = g >> 1, j0 = (g & 1) * 8;
    const uint32_t a = u4w(d.qs, j0 >> 2), b = u4w(d.qs, (j0 >> 2) + 1);
    w0 = iq4_lut4(hi ? (a >> 4) & 0x0F0F0F0Fu : a & 0x0F0F0F0Fu) ^ 0x80808080u;
    w1 = iq4_lut4(hi ? (b >> 4) & 0x0F0F0F0Fu : b & 0x0F0F0F0Fu) ^ 0x80808080u;
  }
};
template <> struct DecI<FMT_Q4F> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q4F>& d, int) { return d.d; }
  __device__ __forceinline__ static void get(const Dec<FMT_Q4F>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const int hi = g >> 1, j0 = (g & 1) * 8;
    const uint32_t a = u4w(d.qs, j0 >> 2), b = u4w(d.qs, (j0 >> 2) + 1);
    // ニブル q（0..15）→ q − 8: q + 120 は 135 以下でバイトに収まり、^0x80 で int8 の q − 8
    w0 = ((hi ? (a >> 4) & 0x0F0F0F0Fu : a & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    w1 = ((hi ? (b >> 4) & 0x0F0F0F0Fu : b & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
  }
};
template <> struct DecI<FMT_Q8_0> {
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q8_0>& d, int) { return d.d; }
  __device__ __forceinline__ static void get(const Dec<FMT_Q8_0>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    const uint4& v = g < 2 ? d.a : d.b;
    w0 = u4w(v, (g & 1) * 2); w1 = u4w(v, (g & 1) * 2 + 1);
  }
};

template <> struct DecI<FMT_Q3F> {  // 0061: int8 は L（±14..±127）、倍率は dl = s_row·u8
  static constexpr int NSC = 1;
  __device__ __forceinline__ static float sc(const Dec<FMT_Q3F>& d, int) { return d.dl; }
  __device__ __forceinline__ static void get(const Dec<FMT_Q3F>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    uint32_t lo, hi;
    d.lut(g, lo, hi);
    w0 = lo ^ 0x80808080u; w1 = hi ^ 0x80808080u;
  }
};
template <> struct DecI<FMT_NVFP4> {  // 0060: int8 は 2e（−12..12）、倍率は 16 要素ごとに (f/2)·scale2（高速モードだけ）
  static constexpr int NSC = 2;
  __device__ __forceinline__ static float sc(const Dec<FMT_NVFP4>& d, int h) { return (h ? d.h1 : d.h0) * d.s2; }
  __device__ __forceinline__ static void get(const Dec<FMT_NVFP4>& d, int g, uint32_t& w0, uint32_t& w1, const Tabs&) {
    uint32_t lo, hi;
    d.lut(g, lo, hi);
    w0 = __byte_perm(lo, hi, 0x5140u) ^ 0x80808080u;
    w1 = __byte_perm(lo, hi, 0x7362u) ^ 0x80808080u;
  }
};

// ---- 入力ベクトル（グローバル。共有メモリへ写すときと、行の少ないカーネルで使う）
struct XPlain {  // x[t·ldx + k]
  const float* x; int ldx;
  __device__ __forceinline__ float4 ld(int t, int k) const { return ldg4f(x + (size_t)t * ldx + k); }
};
struct XHc {  // HC の正規化を読みながら掛ける: (res · rs[t][k / E]) · wn[k]（ggml_rms_norm のあと ggml_mul と同じ順）
  const float* res; const float* rs; const float* wn; int E; int ldx;  // ldx = hc × E
  __device__ __forceinline__ float4 ld(int t, int k) const {
    const float4 r = *(const float4*)(res + (size_t)t * ldx + k);
    const float s = rs[t * 4 + k / E];
    const float4 w = ldg4f(wn + k);
    return make_float4((r.x * s) * w.x, (r.y * s) * w.y, (r.z * s) * w.z, (r.w * s) * w.w);
  }
};

// ---- 入力ベクトルの共有メモリの並び: チャンク c（CH 要素 = NS 個の float4）の float4 の位置を c だけ回す。
// 隣のレーンは隣のチャンクを読むので、8 レーンの 16 B 読みが別々のバンクに当たる（回さないと 8 本が同じバンク）
template <int CH>
__device__ __forceinline__ int xs_pos(int c, int slot) {
  constexpr int NS = CH / 4;
  return c * NS + ((slot + c) & (NS - 1));
}
// x の [k0, k0 + n) を共有メモリ xs[t][n/4] へ（n は CH の倍数）
// M4: 8 個ずつ読みを先に出してから書く（1 個ずつだと L2 の往復を回数ぶん直列に待っていた。値は同じ）
template <int CH, int T, class XG>
__device__ __forceinline__ void stage_x(float4* xs, int ld4, const XG& xg, int k0, int n) {
  // 先に出す読みの数。T ≥ 4 の gemv（launch_bounds(512, 1) で 128 本）は 8 だと 4〜128 B 退避したので減らす
  constexpr int NS = CH / 4, B = T <= 3 ? 8 : T <= 4 ? 4 : T <= 6 ? 2 : 1;
  const int n4 = n >> 2, tot = T * n4, nt = blockDim.x;
  for (int i0 = threadIdx.x; i0 < tot; i0 += B * nt) {
    float4 v[B];
#pragma unroll
    for (int b = 0; b < B; b++) {
      const int i = i0 + b * nt;
      if (i < tot) { const int t = i / n4, q = i - t * n4; v[b] = xg.ld(t, k0 + q * 4); }
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
      const int i = i0 + b * nt;
      if (i < tot) { const int t = i / n4, q = i - t * n4; xs[t * ld4 + xs_pos<CH>(q / NS, q % NS)] = v[b]; }
    }
  }
}

// 1 チャンク（デコード済みの dec）と共有メモリの x の内積を acc[t] に足す。cl はタイルの中のチャンク番号。
// 足す順は最適化前の fma8 と同じ（8 要素ずつ o[0]·x0 から）
template <int F, int T>
__device__ __forceinline__ void chunk_fma(const Dec<F>& dec, const Tabs& tb, const float4* __restrict__ xs, int ld4, int cl, float (&acc)[T]) {
  constexpr int CH = Dec<F>::CH;
#pragma unroll
  for (int g = 0; g < CH / 8; g++) {
    float o[8];
    dec.get8(g, o, tb);
    const int s0 = xs_pos<CH>(cl, 2 * g), s1 = xs_pos<CH>(cl, 2 * g + 1);
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float4 a = xs[t * ld4 + s0], b = xs[t * ld4 + s1];
      float s = acc[t];
      s = fmaf(o[0], a.x, s); s = fmaf(o[1], a.y, s); s = fmaf(o[2], a.z, s); s = fmaf(o[3], a.w, s);
      s = fmaf(o[4], b.x, s); s = fmaf(o[5], b.y, s); s = fmaf(o[6], b.z, s); s = fmaf(o[7], b.w, s);
      acc[t] = s;
    }
  }
}
// M6: 2 行を同時に（x の共有メモリの読みを 2 行で共有する）。各行の足す順は chunk_fma と同じ（値はビット単位で同じ）
template <int F, int T>
__device__ __forceinline__ void chunk_fma2(const Dec<F>& d0, const Dec<F>& d1, const Tabs& tb, const float4* __restrict__ xs, int ld4, int cl,
                                           float (&a0)[T], float (&a1)[T]) {
  constexpr int CH = Dec<F>::CH;
#pragma unroll
  for (int g = 0; g < CH / 8; g++) {
    float o[8], q[8];
    d0.get8(g, o, tb);
    d1.get8(g, q, tb);
    const int s0 = xs_pos<CH>(cl, 2 * g), s1 = xs_pos<CH>(cl, 2 * g + 1);
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float4 a = xs[t * ld4 + s0], b = xs[t * ld4 + s1];
      float s = a0[t];
      s = fmaf(o[0], a.x, s); s = fmaf(o[1], a.y, s); s = fmaf(o[2], a.z, s); s = fmaf(o[3], a.w, s);
      s = fmaf(o[4], b.x, s); s = fmaf(o[5], b.y, s); s = fmaf(o[6], b.z, s); s = fmaf(o[7], b.w, s);
      a0[t] = s;
      s = a1[t];
      s = fmaf(q[0], a.x, s); s = fmaf(q[1], a.y, s); s = fmaf(q[2], a.z, s); s = fmaf(q[3], a.w, s);
      s = fmaf(q[4], b.x, s); s = fmaf(q[5], b.y, s); s = fmaf(q[6], b.z, s); s = fmaf(q[7], b.w, s);
      a1[t] = s;
    }
  }
}
template <int F, int T>
__device__ __forceinline__ void row_tile2(const QW& w, size_t row, const float4* __restrict__ xs, int ld4, int c0, int c1, int lane,
                                          float (&a0)[T], float (&a1)[T], const Tabs& tb) {
  for (int c = c0 + lane; c < c1; c += 32) {
    Dec<F> d0, d1;
    d0.load(w, row, c);
    d1.load(w, row + 1, c);
    chunk_fma2<F, T>(d0, d1, tb, xs, ld4, c - c0, a0, a1);
  }
}
// 1 行のチャンク [c0, c1) のうちレーンの受け持ち（c0 + lane, +32, ...）。x は共有メモリ（チャンク c0 から）
template <int F, int T>
__device__ __forceinline__ void row_tile(const QW& w, size_t row, const float4* __restrict__ xs, int ld4, int c0, int c1, int lane,
                                         float (&acc)[T], const Tabs& tb) {
  // M4 で次のチャンクを先に読む形を試したが、グラフ内の速度は変わらず（kbench-5: 2560×6144 T=3 197 GB/s）、T ≥ 4 で spill が出たので戻した
  for (int c = c0 + lane; c < c1; c += 32) {
    Dec<F> dec;
    dec.load(w, row, c);
    chunk_fma<F, T>(dec, tb, xs, ld4, c - c0, acc);
  }
}

// ---- x がグローバルのままの内積（行の少ない所: 出力層の候補行、埋め込み以外では使わない）
template <int T, class XL>
__device__ __forceinline__ void fma8(float (&acc)[T], const float (&o)[8], const XL& xl, int k) {
#pragma unroll
  for (int t = 0; t < T; t++) {
    const float4 a = xl.ld(t, k), b = xl.ld(t, k + 4);
    float s = acc[t];
    s = fmaf(o[0], a.x, s); s = fmaf(o[1], a.y, s); s = fmaf(o[2], a.z, s); s = fmaf(o[3], a.w, s);
    s = fmaf(o[4], b.x, s); s = fmaf(o[5], b.y, s); s = fmaf(o[6], b.z, s); s = fmaf(o[7], b.w, s);
    acc[t] = s;
  }
}
template <int F, int T, class XL>
__device__ __forceinline__ void row_dot_lane(const QW& w, size_t row, const XL& xl, float (&acc)[T], int lane, const Tabs& tb, int nlanes = 32) {
  constexpr int CH = Dec<F>::CH;
  const int nch = w.K / CH;
  Dec<F> dec;
  for (int c = lane; c < nch; c += nlanes) {
    dec.load(w, row, c);
#pragma unroll
    for (int g = 0; g < CH / 8; g++) {
      float o[8];
      dec.get8(g, o, tb);
      fma8<T>(acc, o, xl, c * CH + g * 8);
    }
  }
}

// 実行時の形式で分岐（warp ごとに一様）。速さの要らない所だけで使う
#define SENKOU_FMT_DISPATCH(fmt, F, ...)                                   \
  switch (fmt) {                                                        \
    case FMT_F32: { constexpr int F = FMT_F32; __VA_ARGS__; } break;     \
    case FMT_BF16: { constexpr int F = FMT_BF16; __VA_ARGS__; } break;   \
    case FMT_Q8_0: { constexpr int F = FMT_Q8_0; __VA_ARGS__; } break;   \
    case FMT_Q6_K: { constexpr int F = FMT_Q6_K; __VA_ARGS__; } break;   \
    case FMT_Q5_0: { constexpr int F = FMT_Q5_0; __VA_ARGS__; } break;   \
    case FMT_Q2_0: { constexpr int F = FMT_Q2_0; __VA_ARGS__; } break;   \
    case FMT_IQ4_NL: { constexpr int F = FMT_IQ4_NL; __VA_ARGS__; } break; \
    case FMT_IQ4_XS: { constexpr int F = FMT_IQ4_XS; __VA_ARGS__; } break; \
    case FMT_IQ3_XXS: { constexpr int F = FMT_IQ3_XXS; __VA_ARGS__; } break; \
    case FMT_IQ2_S: { constexpr int F = FMT_IQ2_S; __VA_ARGS__; } break; \
    case FMT_Q4F: { constexpr int F = FMT_Q4F; __VA_ARGS__; } break;     \
    case FMT_Q4_K: { constexpr int F = FMT_Q4_K; __VA_ARGS__; } break;   \
    case FMT_Q5_K: { constexpr int F = FMT_Q5_K; __VA_ARGS__; } break;   \
    case FMT_NVFP4: { constexpr int F = FMT_NVFP4; __VA_ARGS__; } break; \
    case FMT_Q3F: { constexpr int F = FMT_Q3F; __VA_ARGS__; } break;     \
    case FMT_FP8_B128: { constexpr int F = FMT_FP8_B128; __VA_ARGS__; } break; \
    default: break;                                                     \
  }

template <int T, class XL>
__device__ __forceinline__ void row_dot_any(const QW& w, size_t row, const XL& xl, float (&acc)[T], int lane) {
  const Tabs tb = tabs_global();
  SENKOU_FMT_DISPATCH(w.fmt, F, row_dot_lane<F, T>(w, row, xl, acc, lane, tb));
}

// ---------------------------------------------------------------- 1 行の値（GPU、テスト・埋め込みの取り出し用）
template <int F>
__device__ __forceinline__ void dequant_chunk(const QW& w, size_t row, int c, float* y, const Tabs& tb) {
  Dec<F> dec;
  dec.load(w, row, c);
#pragma unroll
  for (int g = 0; g < Dec<F>::CH / 8; g++) {
    float o[8];
    dec.get8(g, o, tb);
#pragma unroll
    for (int i = 0; i < 8; i++) y[g * 8 + i] = o[i];
  }
}
__device__ __forceinline__ void dequant_row_dev(const QW& w, size_t row, float* y, int tid, int nthr) {
  const Tabs tb = tabs_global();
  SENKOU_FMT_DISPATCH(w.fmt, F, {
    constexpr int CH = Dec<F>::CH;
    for (int c = tid; c < w.K / CH; c += nthr) dequant_chunk<F>(w, row, c, y + c * CH, tb);
  });
}

}  // namespace senkou
