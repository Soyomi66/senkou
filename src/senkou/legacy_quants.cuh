// テスト専用: 最適化前（2026-12-02）の quants.cuh の写し。新しいカーネルの結果がビット単位で同じことを senkou_test で確かめるために残す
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

namespace senkou_legacy {

// ---------------------------------------------------------------- 表（ggml-common.h の原文）
#define SENKOU_TABLE_BEGIN(type, name, size) static const type name[size] = {
#define SENKOU_TABLE_END() };
#include "iq_tables.inc"
#undef SENKOU_TABLE_BEGIN
#define SENKOU_TABLE_BEGIN(type, name, size) static __constant__ type c_##name[size] = {
#include "iq_tables.inc"
#undef SENKOU_TABLE_BEGIN
#undef SENKOU_TABLE_END

// ---------------------------------------------------------------- ggml の型番号
enum GgmlType : uint32_t {
  GT_F32 = 0, GT_F16 = 1, GT_Q5_0 = 6, GT_Q8_0 = 8, GT_Q6_K = 14, GT_IQ3_XXS = 18, GT_IQ4_NL = 20,
  GT_IQ2_S = 22, GT_IQ4_XS = 23, GT_BF16 = 30, GT_Q2_0 = 42,
};

// senkou の GPU 上の形式
enum Fmt : int {
  FMT_F32 = 0, FMT_BF16, FMT_Q8_0, FMT_Q6_K, FMT_Q5_0, FMT_Q2_0, FMT_IQ4_NL, FMT_IQ4_XS, FMT_IQ3_XXS, FMT_IQ2_S, FMT_Q4F,
  FMT_COUNT
};
inline const char* fmt_name(int f) {
  static const char* n[] = {"F32", "BF16", "Q8_0", "Q6_K", "Q5_0", "Q2_0", "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ2_S", "Q4F"};
  return f >= 0 && f < FMT_COUNT ? n[f] : "?";
}
inline int fmt_of_ggml(uint32_t t) {
  switch (t) {
    case GT_F32: return FMT_F32; case GT_BF16: return FMT_BF16; case GT_Q8_0: return FMT_Q8_0; case GT_Q6_K: return FMT_Q6_K;
    case GT_Q5_0: return FMT_Q5_0; case GT_Q2_0: return FMT_Q2_0; case GT_IQ4_NL: return FMT_IQ4_NL; case GT_IQ4_XS: return FMT_IQ4_XS;
    case GT_IQ3_XXS: return FMT_IQ3_XXS; case GT_IQ2_S: return FMT_IQ2_S;
  }
  return -1;
}
// ブロック（要素数、ggml のバイト数）
inline void ggml_block(uint32_t t, int& qk, int& bytes) {
  switch (t) {
    case GT_F32: qk = 1; bytes = 4; return; case GT_F16: case GT_BF16: qk = 1; bytes = 2; return;
    case GT_Q8_0: qk = 32; bytes = 34; return; case GT_Q5_0: qk = 32; bytes = 22; return;
    case GT_Q6_K: qk = 256; bytes = 210; return; case GT_Q2_0: qk = 64; bytes = 18; return;
    case GT_IQ4_NL: qk = 32; bytes = 18; return; case GT_IQ4_XS: qk = 256; bytes = 136; return;
    case GT_IQ3_XXS: qk = 256; bytes = 98; return; case GT_IQ2_S: qk = 256; bytes = 82; return;
  }
  fprintf(stderr, "senkou: unsupported ggml type %u\n", t); exit(1);
}
inline size_t ggml_row_bytes(uint32_t t, int64_t K) { int qk, b; ggml_block(t, qk, b); return (size_t)(K / qk) * b; }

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
inline uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

// ---------------------------------------------------------------- CPU 参照（ggml-quants.c の dequantize_row_* を写したもの）
inline void ref_dequant_row(uint32_t type, const uint8_t* x, int64_t k, float* y) {
  switch (type) {
    case GT_F32: memcpy(y, x, k * 4); return;
    case GT_F16: for (int64_t i = 0; i < k; i++) y[i] = h2f(rd16(x + 2 * i)); return;
    case GT_BF16: for (int64_t i = 0; i < k; i++) y[i] = bf2f(rd16(x + 2 * i)); return;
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
      case FMT_F32: case FMT_BF16: memcpy(q, s, P.q_rs); break;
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
inline Packed quantize_q4f(const float* x, int64_t rows, int K) {
  Packed P; P.fmt = FMT_Q4F; P.K = K; P.rows = rows;
  fmt_row_sizes(FMT_Q4F, K, P.q_rs, P.aux_rs, P.d_rs);
  P.q.resize((size_t)rows * P.q_rs); P.d.resize((size_t)rows * P.d_rs);
  for (int64_t r = 0; r < rows; r++) {
    for (int b = 0; b < K / 32; b++) {
      const float* v = x + (size_t)r * K + b * 32;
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
inline std::vector<uint8_t> quantize_q8_0_ggml(const float* x, int64_t rows, int K) {
  std::vector<uint8_t> out((size_t)rows * (K / 32) * 34);
  for (int64_t r = 0; r < rows; r++)
    for (int b = 0; b < K / 32; b++) {
      const float* v = x + (size_t)r * K + b * 32;
      float amax = 0.f;
      for (int j = 0; j < 32; j++) amax = std::max(amax, fabsf(v[j]));
      const float d = amax / 127.f, id = d ? 1.0f / d : 0.0f;
      uint8_t* B = out.data() + ((size_t)r * (K / 32) + b) * 34;
      const uint16_t dh = f2h(d); memcpy(B, &dh, 2);
      for (int j = 0; j < 32; j++) B[2 + j] = (uint8_t)(int8_t)roundf(v[j] * id);
    }
  return out;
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

// ---- 形式ごとのデコーダ。load で 1 チャンク（CH 要素）ぶんの生データを 16 B 単位で読み、get8 で 8 要素ずつ値にする
template <int F> struct Dec;

template <> struct Dec<FMT_F32> {
  static constexpr int CH = 32;
  const float* p;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) { p = (const float*)(w.q + row * (size_t)w.q_rs) + c * 32; }
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const float4 a = ldg4f(p + g * 8), b = ldg4f(p + g * 8 + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
  }
};
template <> struct Dec<FMT_BF16> {
  static constexpr int CH = 32;
  const uint8_t* p;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) { p = w.q + row * (size_t)w.q_rs + (size_t)c * 64; }
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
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
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const uint4& v = g < 2 ? a : b;
    const uint32_t w0 = u4w(v, (g & 1) * 2), w1 = u4w(v, (g & 1) * 2 + 1);
#pragma unroll
    for (int i = 0; i < 4; i++) { o[i] = (float)(int8_t)byte_of(w0, i) * d; o[4 + i] = (float)(int8_t)byte_of(w1, i) * d; }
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
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const uint4& L = g < 2 ? l0 : l1;
    const uint4& H = g < 2 ? h0 : h1;
    const float ds = g < 2 ? ds0 : ds1;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint32_t lw = u4w(L, (g & 1) * 2 + (i >> 2)), hw = u4w(H, (g & 1) * 2 + (i >> 2));
      const int q = (int)((((lw >> (8 * (i & 3) + shl)) & 0xF)) | (((hw >> (8 * (i & 3) + shh)) & 3) << 4)) - 32;
      o[i] = ds * (float)q;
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
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    // g = 0,1: 要素 j = 8g..8g+7（下位ニブル、qh の bit j）。g = 2,3: 要素 16 + j（上位ニブル、qh の bit j + 16）
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int j = j0 + i;
      const uint32_t byte = byte_of(u4w(qs, j >> 2), j & 3);
      const uint32_t nib = hi ? (byte >> 4) : (byte & 0xF);
      const uint32_t xh = (qh >> (j + 16 * hi)) & 1u;
      o[i] = (float)((int)(nib | (xh << 4)) - 16) * d;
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
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const uint32_t wd = u4w(qs, g >> 1);
    const uint32_t bits = (wd >> (16 * (g & 1))) & 0xffffu;
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = (float)((int)((bits >> (2 * i)) & 3u) - 1) * d;
  }
};
template <> struct Dec<FMT_IQ4_NL> {
  static constexpr int CH = 32;
  uint4 qs; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)c * 16);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int j = j0 + i;
      const uint32_t byte = byte_of(u4w(qs, j >> 2), j & 3);
      o[i] = d * (float)c_kvalues_iq4nl[hi ? (byte >> 4) : (byte & 0xF)];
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
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int j = j0 + i;
      const uint32_t byte = byte_of(u4w(qs, j >> 2), j & 3);
      o[i] = dl * (float)c_kvalues_iq4nl[hi ? (byte >> 4) : (byte & 0xF)];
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
  __device__ __forceinline__ void get8(int l, float (&o)[8]) const {
    const uint32_t signs = c_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
    const uint32_t wd = l < 2 ? idx.x : idx.y;
    const uint32_t g1 = c_iq3xxs_grid[byte_of(wd, (2 * l) & 3)];
    const uint32_t g2 = c_iq3xxs_grid[byte_of(wd, (2 * l + 1) & 3)];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      o[j] = db * (float)byte_of(g1, j) * ((signs >> j) & 1 ? -1.f : 1.f);
      o[j + 4] = db * (float)byte_of(g2, j) * ((signs >> (j + 4)) & 1 ? -1.f : 1.f);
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
  __device__ __forceinline__ void get8(int l, float (&o)[8]) const {
    const float dl = l < 2 ? db0 : db1;
    const uint64_t gr = c_iq2s_grid[byte_of(qs, l) | ((qh << (8 - 2 * l)) & 0x300)];
    const uint32_t s = byte_of(sg, l);
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = dl * (float)((gr >> (8 * j)) & 0xffu) * ((s >> j) & 1 ? -1.f : 1.f);
  }
};
template <> struct Dec<FMT_Q4F> {
  static constexpr int CH = 32;
  uint4 qs; float d;
  __device__ __forceinline__ void load(const QW& w, size_t row, int c) {
    qs = ldg16(w.q + row * (size_t)w.q_rs + (size_t)c * 16);
    d = __half2float(w.d[row * (size_t)w.d_rs + c]);
  }
  __device__ __forceinline__ void get8(int g, float (&o)[8]) const {
    const int hi = g >> 1, j0 = (g & 1) * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int j = j0 + i;
      const uint32_t byte = byte_of(u4w(qs, j >> 2), j & 3);
      o[i] = (float)((int)(hi ? (byte >> 4) : (byte & 0xF)) - 8) * d;
    }
  }
};

// ---- 入力ベクトルの読み方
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

// warp で 1 行。lane ごとの部分和を acc に足す（warp の和はとらない）
template <int F, int T, class XL>
__device__ __forceinline__ void row_dot_lane(const QW& w, size_t row, const XL& xl, float (&acc)[T], int lane, int nlanes = 32) {
  constexpr int CH = Dec<F>::CH;
  const int nch = w.K / CH;
  Dec<F> dec;
  for (int c = lane; c < nch; c += nlanes) {
    dec.load(w, row, c);
#pragma unroll
    for (int g = 0; g < CH / 8; g++) {
      float o[8];
      dec.get8(g, o);
      fma8<T>(acc, o, xl, c * CH + g * 8);
    }
  }
}
// 2 行（同じ形式、同じ K）を、x を 1 回読むだけで同時に（MoE の gate と up）
template <int F, int T, class XL>
__device__ __forceinline__ void row_dot2_lane(const QW& wa, const QW& wb, size_t row, const XL& xl, float (&acca)[T], float (&accb)[T], int lane) {
  constexpr int CH = Dec<F>::CH;
  const int nch = wa.K / CH;
  for (int c = lane; c < nch; c += 32) {
    Dec<F> da, db;
    da.load(wa, row, c);
    db.load(wb, row, c);
#pragma unroll
    for (int g = 0; g < CH / 8; g++) {
      float oa[8], ob[8];
      da.get8(g, oa);
      db.get8(g, ob);
      const int k = c * CH + g * 8;
#pragma unroll
      for (int t = 0; t < T; t++) {
        const float4 a = xl.ld(t, k), b = xl.ld(t, k + 4);
        float s = acca[t], u = accb[t];
        s = fmaf(oa[0], a.x, s); s = fmaf(oa[1], a.y, s); s = fmaf(oa[2], a.z, s); s = fmaf(oa[3], a.w, s);
        s = fmaf(oa[4], b.x, s); s = fmaf(oa[5], b.y, s); s = fmaf(oa[6], b.z, s); s = fmaf(oa[7], b.w, s);
        u = fmaf(ob[0], a.x, u); u = fmaf(ob[1], a.y, u); u = fmaf(ob[2], a.z, u); u = fmaf(ob[3], a.w, u);
        u = fmaf(ob[4], b.x, u); u = fmaf(ob[5], b.y, u); u = fmaf(ob[6], b.z, u); u = fmaf(ob[7], b.w, u);
        acca[t] = s; accb[t] = u;
      }
    }
  }
}

// 実行時の形式で分岐（warp ごとに一様）。0059: quants.cuh の版（Q4_K / Q5_K 入り）と違うので置き換える（legacy は 0059 前の形式だけ）
#undef SENKOU_FMT_DISPATCH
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
    default: break;                                                     \
  }

template <int T, class XL>
__device__ __forceinline__ void row_dot_any(const QW& w, size_t row, const XL& xl, float (&acc)[T], int lane) {
  SENKOU_FMT_DISPATCH(w.fmt, F, row_dot_lane<F, T>(w, row, xl, acc, lane));
}

// ---------------------------------------------------------------- 行列 × ベクトル（T = 1..8）、複数の行列を 1 回の起動で
// 出力の書き方
enum Op : int {
  OP_STORE = 0,   // y[t·ldy + r] = v
  OP_ADD,         // y[t·ldy + r] += v
  OP_RING16,      // y[((pos + t) & 15)·ldy + r] = v（GDN の conv の入力の ring）
  OP_HCCOMB,      // y = res_hc [T][hc][ldy]、p0 = inject [T][hc]: y[t][c][r] += v · (2·sigmoid(inject/hc))
  OP_SILU_SCALE,  // y[t·ldy + r] = silu(v · alpha)
};
struct Seg {
  QW w;
  float* y;
  int ldy, op;
  const float* p0;
  float alpha;
  int row_begin;  // 連結した行番号の先頭
};

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

template <int T>
__device__ __forceinline__ void seg_store(const Seg& s, int r, int t, float v, int pos) {
  switch (s.op) {
    case OP_STORE: s.y[(size_t)t * s.ldy + r] = v; break;
    case OP_ADD: s.y[(size_t)t * s.ldy + r] += v; break;
    case OP_RING16: s.y[(size_t)((pos + t) & 15) * s.ldy + r] = v; break;
    case OP_HCCOMB: {
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const float w = sigmoidf_(s.p0[t * 4 + c] * 0.25f) * 2.0f;
        float* y = s.y + ((size_t)t * 4 + c) * s.ldy + r;
        *y = *y + v * w;
      }
      break;
    }
    case OP_SILU_SCALE: s.y[(size_t)t * s.ldy + r] = siluf_(v * s.alpha); break;
  }
}

// segs は GPU のメモリに置いた記述子（グラフの中で使い回す）。pos は今のラウンドの先頭位置（OP_RING16 用）
template <int T>
__global__ void __launch_bounds__(256, (T == 1 ? 1 : 0)) k_gemv(const Seg* __restrict__ segs, int nseg, int rows_total,
                                              const float* __restrict__ x, int ldx, const int* __restrict__ pos) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  const int p = pos ? *pos : 0;
  const XPlain xl{x, ldx};
  for (int gr = warp; gr < rows_total; gr += nwarps) {
    int si = 0;
    while (si + 1 < nseg && gr >= segs[si + 1].row_begin) si++;
    const Seg& s = segs[si];
    const int r = gr - s.row_begin;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    row_dot_any<T>(s.w, (size_t)r, xl, acc, lane);
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = warp_sum(acc[t]);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < T; t++) seg_store<T>(s, r, t, acc[t], p);
    }
  }
}

// ---------------------------------------------------------------- HEAD_1BIT（出力層の 2 段）
// 1 段目: 行ごとに符号 1 bit（K/32 語）と行スケール（平均 |w|）。点数 = scale_r · Σ_j sign_j · x_j
// 2 段目: 点数の上位 KTOP 行だけを元の形式（Q6_K）で厳密に計算し、その中の最大を返す
struct Head1 {
  int rows, K, words;     // words = K / 32
  const uint32_t* bits;   // [rows][words]
  const float* scale;     // [rows]
};
inline void build_head1_host(const float* w, int64_t rows, int K, std::vector<uint32_t>& bits, std::vector<float>& scale) {
  const int words = K / 32;
  bits.assign((size_t)rows * words, 0u);
  scale.assign(rows, 0.f);
  for (int64_t r = 0; r < rows; r++) {
    double s = 0;
    for (int k = 0; k < K; k++) {
      const float v = w[(size_t)r * K + k];
      s += fabs(v);
      if (v >= 0.f) bits[(size_t)r * words + k / 32] |= 1u << (k % 32);
    }
    scale[r] = (float)(s / K);
  }
}
// 1 段目: warp で 1 行。x は共有メモリ（T × K）
template <int T>
__global__ void __launch_bounds__(256) k_head1_score(Head1 h, const float* __restrict__ x, int ldx, float* __restrict__ score) {
  extern __shared__ float xs[];  // [T][K]
  for (int i = threadIdx.x; i < T * h.K; i += blockDim.x) xs[i] = x[(size_t)(i / h.K) * ldx + i % h.K];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  for (int r = warp; r < h.rows; r += nwarps) {
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    for (int wd = lane; wd < h.words; wd += 32) {
      const uint32_t b = __ldg(h.bits + (size_t)r * h.words + wd);
#pragma unroll 4
      for (int j = 0; j < 32; j++) {
        const float sg = (b >> j) & 1u ? 1.f : -1.f;
#pragma unroll
        for (int t = 0; t < T; t++) acc[t] = fmaf(sg, xs[t * h.K + wd * 32 + j], acc[t]);
      }
    }
    const float sc = __ldg(h.scale + r);
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float v = warp_sum(acc[t]);
      if (lane == 0) score[(size_t)t * h.rows + r] = v * sc;
    }
  }
}
// 上位 KTOP（≤ 1024）行の選択: 基数選択でしきい値を決め、同点は番号の小さい順。1 ブロック（1024 スレッド）で 1 トークン
__global__ void __launch_bounds__(1024) k_topk_rows(const float* __restrict__ score, int rows, int ktop, int* __restrict__ out) {
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_need, s_cnt;
  const int t = blockIdx.x, tid = threadIdx.x;
  const float* sc = score + (size_t)t * rows;
  auto key = [](float f) { const uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); };
  if (tid == 0) { s_prefix = 0u; s_need = ktop; }
  uint32_t hmask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t pre = s_prefix;
    for (int r = tid; r < rows; r += blockDim.x) {
      const uint32_t u = key(sc[r]);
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
  if (tid == 0) s_cnt = 0;
  __syncthreads();
  int* o = out + (size_t)t * ktop;
  for (int r = tid; r < rows; r += blockDim.x)
    if (key(sc[r]) > thr) o[atomicAdd(&s_cnt, 1)] = r;
  __syncthreads();
  if (tid == 0) {
    int c = s_cnt;
    for (int r = 0; r < rows && c < ktop; r++) if (key(sc[r]) == thr) o[c++] = r;
  }
}
// 2 段目: 選んだ行だけを厳密に（warp で 1 行）。logits[t][j]（j < ktop）
template <int T>
__global__ void __launch_bounds__(256) k_head_exact_rows(QW w, const int* __restrict__ cand, int ktop, const float* __restrict__ x, int ldx,
                                                         float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int t = blockIdx.y;
  if (warp >= ktop) return;
  const int r = cand[(size_t)t * ktop + warp];
  float acc[1] = {0.f};
  const XPlain xl{x + (size_t)t * ldx, ldx};
  row_dot_any<1>(w, (size_t)r, xl, acc, lane);
  const float v = warp_sum(acc[0]);
  if (lane == 0) out[(size_t)t * ktop + warp] = v;
}

// ---------------------------------------------------------------- 1 行の値（GPU、テスト・埋め込みの取り出し用）
template <int F>
__device__ __forceinline__ void dequant_chunk(const QW& w, size_t row, int c, float* y) {
  Dec<F> dec;
  dec.load(w, row, c);
#pragma unroll
  for (int g = 0; g < Dec<F>::CH / 8; g++) {
    float o[8];
    dec.get8(g, o);
#pragma unroll
    for (int i = 0; i < 8; i++) y[g * 8 + i] = o[i];
  }
}
__device__ __forceinline__ void dequant_row_dev(const QW& w, size_t row, float* y, int tid, int nthr) {
  SENKOU_FMT_DISPATCH(w.fmt, F, {
    constexpr int CH = Dec<F>::CH;
    for (int c = tid; c < w.K / CH; c += nthr) dequant_chunk<F>(w, row, c, y + c * CH);
  });
}

}  // namespace senkou_legacy
