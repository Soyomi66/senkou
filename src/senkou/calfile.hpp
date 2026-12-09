// 0061: .senkoucal（較正済みの量子化テンソルの置き換え。外部の GPTQ 較正スクリプト（未同梱） が書き、senkou --cal が読む）
//
// 書式（リトルエンディアン）:
//   ヘッダ 256 B: magic "SNKCAL01" | u32 version (1) | u32 n_tensors | u64 fp_model | u64 fp_mtp | u64 index_off | u64 payload_off |
//                 u64 payload_bytes | char note[200]（較正の出所など。NUL 終端）
//   索引 n_tensors × 128 B（索引の順 = 書き出しの順 = senkou の読み込みの順）:
//     char name[56]（GGUF のテンソル名、NUL 終端） | i32 src（0 本体、1 MTP のファイル） | i32 fmt（FMT_*） | i32 K | i32 q_rs | i32 aux_rs | i32 d_rs |
//     i64 r0 | i64 nr（GGUF のテンソルの行 [r0, r0 + nr)） | u64 q_off | u64 aux_off | u64 d_off（payload_off からの位置、64 B 境界）|
//     f32 chk（行 0 を値にした和。読み込みで CPU の式と照合） | u32 pad
//   本体: テンソルごとに q（nr·q_rs B）、aux（nr·aux_rs B）、d（nr·d_rs 個の fp16）。それぞれ 64 B 境界
// 指紋（fp_model / fp_mtp）: シャードごとに（ファイルの大きさ u64、先頭 1 MiB、末尾 1 MiB）を FNV-1a 64 に通す（シャードの順に連結）
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include "quants.cuh"  // FMT_*、fmt_row_sizes

namespace senkou {
namespace cal {

constexpr uint32_t VERSION = 1;
constexpr size_t HDR = 256, IDX = 128, FP_SPAN = (size_t)1 << 20;

inline uint64_t fnv1a(uint64_t h, const uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ULL; }
  return h;
}
// shards: 開いた GGUF のシャードの先頭と大きさ（gguf::File::shards）
template <class Shards>
inline uint64_t fingerprint(const Shards& shards) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (const auto& s : shards) {
    const uint64_t sz = s.size;
    h = fnv1a(h, (const uint8_t*)&sz, 8);
    const size_t a = sz < FP_SPAN ? sz : FP_SPAN;
    h = fnv1a(h, s.base, a);
    h = fnv1a(h, s.base + (sz - a), a);
  }
  return h;
}

#pragma pack(push, 1)
struct Header {
  char magic[8]; uint32_t version, n; uint64_t fp_model, fp_mtp, index_off, payload_off, payload_bytes; char note[200];
};
struct Entry {
  char name[56]; int32_t src, fmt, K, q_rs, aux_rs, d_rs; int64_t r0, nr; uint64_t q_off, aux_off, d_off; float chk; uint32_t pad;
};
#pragma pack(pop)
static_assert(sizeof(Header) == HDR, "header 256 B");
static_assert(sizeof(Entry) == IDX, "entry 128 B");

// Codex2 #1: 範囲の確かめ（off + n が limit を超えない。足し算の桁あふれを起こさない形）
inline bool span_ok(uint64_t off, uint64_t n, uint64_t limit) { return off <= limit && n <= limit - off; }
inline bool mul_ok(uint64_t a, uint64_t b, uint64_t& out) { return !__builtin_mul_overflow(a, b, &out); }
// 0061 の .senkoucal に入る形式（外部の GPTQ 較正スクリプト（未同梱） が書くもの）。ほかの番号は読み込み側の (fm >> fmt) のシフトに届く前に弾く
inline bool fmt_allowed(int32_t f) { return f == FMT_Q4F || f == FMT_Q3F; }
// 行 0 の和と記録した chk の照合。Codex2 #8: 両方が有限であること（Inf ≤ Inf や NaN で通さない）
inline bool chk_ok(double sum, float chk) {
  return std::isfinite(sum) && std::isfinite((double)chk) && std::fabs(sum - (double)chk) <= 1e-3 * (1.0 + std::fabs(sum));
}

struct File {
  std::string path;
  int fd = -1;  // Codex2 #3: mmap の照合と pread の本体を同じファイル（inode）から読む。閉じるのはデストラクタ
  const uint8_t* base = nullptr; size_t size = 0;
  Header h{};
  std::vector<Entry> ent;
  std::map<std::tuple<int, std::string, int64_t, int64_t>, int> by;  // (src, name, r0, nr) → 番号
  std::vector<uint8_t> used;
  File() = default;
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() {
    if (base) munmap((void*)base, size);
    if (fd >= 0) ::close(fd);
  }
  [[noreturn]] void fail(const char* what) const { fprintf(stderr, "senkou: --cal %s: %s\n", path.c_str(), what); exit(1); }
  void open(const std::string& p) {
    path = p;
    fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open");
    struct stat sb;
    if (fstat(fd, &sb) != 0) fail("fstat failed");
    if (!S_ISREG(sb.st_mode) || sb.st_size < 0) fail("not a regular file");
    size = (size_t)sb.st_size;
    if (size < HDR) fail("too small");
    void* m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) fail("mmap failed");
    base = (const uint8_t*)m;
    // 本体は model.hpp の CalUpload が pread で（この fd から）読む。mmap は索引と照合（行 0）だけ（MADV_SEQUENTIAL は読んだページを捨てるので付けない）
    memcpy(&h, base, HDR);
    if (memcmp(h.magic, "SNKCAL01", 8) != 0 || h.version != VERSION) { char b[64]; snprintf(b, sizeof b, "not a .senkoucal v%u file", VERSION); fail(b); }
    // Codex2 #1: 索引・本体の範囲（桁あふれしない比べ方）。本体は 64 B 境界から
    if (!span_ok(h.index_off, (uint64_t)h.n * IDX, size) || !span_ok(h.payload_off, h.payload_bytes, size) || h.payload_off % 64 != 0)
      fail("header out of range");
    ent.resize(h.n);
    if (h.n) memcpy(ent.data(), base + h.index_off, (size_t)h.n * IDX);
    used.assign(h.n, 0);
    for (uint32_t i = 0; i < h.n; i++) {
      Entry& e = ent[i];
      e.name[55] = 0;
      char b[200];
      auto bad = [&](const char* why) { snprintf(b, sizeof b, "entry %u (%s): %s", i, e.name, why); fail(b); };
      // Codex2 #2: 形式・ブロック幅・行の大きさ（K から決まる値と一致）・行の範囲・64 B 境界を、項目を見せる前に確かめる
      if (e.src != 0 && e.src != 1) bad("src must be 0 or 1");
      if (!fmt_allowed(e.fmt)) bad("format is not Q4F / Q3F");
      if (e.K < 32 || e.K % 32 != 0) bad("K must be a positive multiple of 32");
      int q_rs, aux_rs, d_rs; fmt_row_sizes(e.fmt, e.K, q_rs, aux_rs, d_rs);
      if (e.q_rs != q_rs || e.aux_rs != aux_rs || e.d_rs != d_rs) bad("row strides do not match the format and K");
      if (e.r0 < 0 || e.nr < 1 || e.nr > INT32_MAX || e.r0 > INT64_MAX - e.nr) bad("row range out of range");
      uint64_t qb, ab, db;
      if (!mul_ok((uint64_t)e.nr, (uint64_t)q_rs, qb) || !mul_ok((uint64_t)e.nr, (uint64_t)aux_rs, ab) || !mul_ok((uint64_t)e.nr, (uint64_t)d_rs * 2, db))
        bad("byte size overflows");
      if (!span_ok(e.q_off, qb, h.payload_bytes) || (ab && !span_ok(e.aux_off, ab, h.payload_bytes)) || (db && !span_ok(e.d_off, db, h.payload_bytes)))
        bad("payload out of range");
      if (e.q_off % 64 != 0 || (ab && e.aux_off % 64 != 0) || (db && e.d_off % 64 != 0)) bad("payload is not 64-byte aligned");
      if (!by.emplace(std::make_tuple((int)e.src, std::string(e.name), e.r0, e.nr), (int)i).second) bad("duplicate entry");
    }
  }
  const Entry* find(int src, const std::string& name, int64_t r0, int64_t nr, int* idx = nullptr) const {
    auto it = by.find({src, name, r0, nr});
    if (it == by.end()) return nullptr;
    if (idx) *idx = it->second;
    return &ent[it->second];
  }
  const uint8_t* q(const Entry& e) const { return base + h.payload_off + e.q_off; }
  const uint8_t* aux(const Entry& e) const { return base + h.payload_off + e.aux_off; }
  const uint16_t* d(const Entry& e) const { return (const uint16_t*)(base + h.payload_off + e.d_off); }
};

}  // namespace cal
}  // namespace senkou
