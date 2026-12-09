// senkou: GGUF v3 の読み取り（分割ファイル対応）。各シャードを mmap し、CPU からだけ読む。
// 書式: ggml の docs/gguf.md（GGUF の仕様）。--model に 1 番目のシャードを渡すと、同じディレクトリの
// "*-0000N-of-0000M.gguf" をすべて開いてテンソル表を 1 つにまとめる。
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fcntl.h>
#include <map>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace senkou {
namespace gguf {

struct Tensor {
  std::string name;
  int64_t ne[4] = {1, 1, 1, 1};  // ggml の順（ne[0] が内側 = 行の長さ）
  int nd = 0;
  uint32_t type = 0;
  const uint8_t* data = nullptr;
  int shard = 0;
  uint64_t nbytes = 0;  // データのバイト数（senkou が知らない型は 0）
  // 0060: HF の safetensors から組み立てるテンソル（並べ替え・連結・norm の +1 など）は data = null で、使うときに fill(dst) が
  // nbytes バイトを書く（読み込みのときだけ作り、使い終われば放す。hf.hpp）
  std::shared_ptr<const std::function<void(uint8_t*)>> fill;
  int64_t elems() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

struct Shard {
  std::string path;
  const uint8_t* base = nullptr;
  size_t size = 0;
};

struct File {
  // 0060 / Codex #4: HF の safetensors から組み立てたとき、そのモデルの mmap・テンソル表・PLE の表（hf::Model）。File と一緒に放す
  std::shared_ptr<void> ext;
  std::vector<Shard> shards;
  std::map<std::string, double> num;
  std::map<std::string, std::string> str;
  std::map<std::string, std::vector<double>> arr;       // 数値の配列（int64/uint64 は double では 2^53 を超えると丸まるので別に持つ）
  std::map<std::string, std::vector<uint64_t>> arr_u64;  // 整数の配列は値そのまま
  std::map<std::string, std::vector<std::string>> arr_str;
  std::map<std::string, Tensor> tensors;

  const Tensor& t(const std::string& n) const {
    auto it = tensors.find(n);
    if (it == tensors.end()) { fprintf(stderr, "gguf: tensor not found: %s\n", n.c_str()); exit(1); }
    return it->second;
  }
  const Tensor* find(const std::string& n) const {
    auto it = tensors.find(n);
    return it == tensors.end() ? nullptr : &it->second;
  }
  bool has(const std::string& n) const { return tensors.count(n) > 0; }
  double n(const std::string& k) const {
    auto it = num.find(k);
    if (it == num.end()) { fprintf(stderr, "gguf: key not found: %s\n", k.c_str()); exit(1); }
    return it->second;
  }
  double n_or(const std::string& k, double d) const {
    auto it = num.find(k);
    return it == num.end() ? d : it->second;
  }
  const std::vector<uint64_t>& u64(const std::string& k) const {
    auto it = arr_u64.find(k);
    if (it == arr_u64.end()) { fprintf(stderr, "gguf: array not found: %s\n", k.c_str()); exit(1); }
    return it->second;
  }
};

namespace detail {
// 読み取りはすべて mmap の終端 e までに収まることを確かめる（壊れた・切れたファイルで範囲外を読まない）
struct Cur {
  const uint8_t* p;
  const uint8_t* e;
  const char* path = "";
  [[noreturn]] void fail(const char* what) const { fprintf(stderr, "gguf: %s: truncated or corrupt (%s)\n", path, what); exit(1); }
  void need(uint64_t n) const { if (p > e || n > (uint64_t)(e - p)) fail("read past end of file"); }
  template <class T> T get() { need(sizeof(T)); T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
  std::string s() { uint64_t n = get<uint64_t>(); need(n); std::string r((const char*)p, n); p += n; return r; }
};
inline bool is_int(uint32_t t) { return t <= 5 || t == 7 || t == 10 || t == 11; }
inline uint64_t scalar_u64(Cur& c, uint32_t t) {
  switch (t) {
    case 0: return c.get<uint8_t>(); case 1: return (uint64_t)(int64_t)c.get<int8_t>();
    case 2: return c.get<uint16_t>(); case 3: return (uint64_t)(int64_t)c.get<int16_t>();
    case 4: return c.get<uint32_t>(); case 5: return (uint64_t)(int64_t)c.get<int32_t>();
    case 7: return c.get<uint8_t>(); case 10: return c.get<uint64_t>(); case 11: return (uint64_t)c.get<int64_t>();
  }
  fprintf(stderr, "gguf: bad int type %u\n", t); exit(1);
}
inline double scalar(Cur& c, uint32_t t) {
  switch (t) {
    case 0: return c.get<uint8_t>(); case 1: return c.get<int8_t>(); case 2: return c.get<uint16_t>();
    case 3: return c.get<int16_t>(); case 4: return c.get<uint32_t>(); case 5: return c.get<int32_t>();
    case 6: return c.get<float>(); case 7: return c.get<uint8_t>(); case 10: return (double)c.get<uint64_t>();
    case 11: return (double)c.get<int64_t>(); case 12: return c.get<double>();
  }
  fprintf(stderr, "gguf: bad scalar type %u\n", t); exit(1);
}
}  // namespace detail

// ggml の型ごとのブロック（要素数, バイト数）。senkou が扱う型だけ
inline bool type_block(uint32_t t, int& qk, int& bytes) {
  switch (t) {
    case 0: qk = 1; bytes = 4; return true;      // F32
    case 1: qk = 1; bytes = 2; return true;      // F16
    case 30: qk = 1; bytes = 2; return true;     // BF16
    case 8: qk = 32; bytes = 34; return true;    // Q8_0
    case 6: qk = 32; bytes = 22; return true;    // Q5_0
    case 14: qk = 256; bytes = 210; return true; // Q6_K
    case 42: qk = 64; bytes = 18; return true;   // Q2_0
    case 20: qk = 32; bytes = 18; return true;   // IQ4_NL
    case 23: qk = 256; bytes = 136; return true; // IQ4_XS
    case 18: qk = 256; bytes = 98; return true;  // IQ3_XXS
    case 22: qk = 256; bytes = 82; return true;  // IQ2_S
    case 12: qk = 256; bytes = 144; return true; // Q4_K（Codex #2: 0059 の 35B の down_exps。前は表になく 0 B と見て、切れたデータを通していた）
    case 13: qk = 256; bytes = 176; return true; // Q5_K（0059 の 35B の qkv_gate、token_embd、内蔵 MTP）
    case 7: qk = 32; bytes = 24; return true;    // Q5_1（0069: Unsloth の UD-Q5_K_{S,M,XL} の PLE の表）
  }
  return false;
}
// Codex #2: senkou の中だけの型の印（GT_NVFP4 = 0x10001 など、hf.hpp で組み立てたテンソルに付ける）。ファイルの GGUF には現れない
inline bool private_type(uint32_t t) { return t >= 0x10000; }
inline const char* type_name(uint32_t t) {
  switch (t) {
    case 0: return "F32"; case 1: return "F16"; case 30: return "BF16"; case 8: return "Q8_0"; case 6: return "Q5_0";
    case 14: return "Q6_K"; case 42: return "Q2_0"; case 20: return "IQ4_NL"; case 23: return "IQ4_XS";
    case 18: return "IQ3_XXS"; case 22: return "IQ2_S"; case 12: return "Q4_K"; case 13: return "Q5_K"; case 7: return "Q5_1";
  }
  return "?";
}

// 1 つのファイルを読んで f に足す（キーは最初のシャードのものを優先）
inline void open_one(File& f, const std::string& path) {
  Shard sh;
  sh.path = path;
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) { perror(path.c_str()); exit(1); }
  struct stat st;
  if (fstat(fd, &st) != 0) { perror(path.c_str()); exit(1); }
  if (st.st_size < 24) { fprintf(stderr, "%s: too small for a GGUF header\n", path.c_str()); exit(1); }
  sh.size = st.st_size;
  sh.base = (const uint8_t*)mmap(nullptr, sh.size, PROT_READ, MAP_SHARED, fd, 0);
  if (sh.base == MAP_FAILED) { perror("mmap"); exit(1); }
  close(fd);
  const int shard_id = (int)f.shards.size();
  f.shards.push_back(sh);
  detail::Cur c{sh.base, sh.base + sh.size, sh.path.c_str()};
  c.need(4);
  if (memcmp(c.p, "GGUF", 4) != 0) { fprintf(stderr, "%s: not a GGUF file\n", path.c_str()); exit(1); }
  c.p += 4;
  const uint32_t version = c.get<uint32_t>();
  if (version != 3) { fprintf(stderr, "gguf: unsupported version %u\n", version); exit(1); }
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  uint64_t align = 32;
  for (uint64_t i = 0; i < n_kv; i++) {
    std::string k = c.s();
    const uint32_t t = c.get<uint32_t>();
    const bool first = shard_id == 0;
    if (t == 8) { std::string v = c.s(); if (first || !f.str.count(k)) f.str[k] = v; }
    else if (t == 9) {
      const uint32_t et = c.get<uint32_t>();
      const uint64_t n = c.get<uint64_t>();
      if (n > (uint64_t)(c.e - c.p)) c.fail("array length exceeds file");  // 要素は 1 B 以上
      if (et == 8) {
        std::vector<std::string> v; v.reserve(n);
        for (uint64_t j = 0; j < n; j++) v.push_back(c.s());
        if (first || !f.arr_str.count(k)) f.arr_str[k] = std::move(v);
      } else if (detail::is_int(et)) {
        std::vector<uint64_t> v(n);
        for (uint64_t j = 0; j < n; j++) v[j] = detail::scalar_u64(c, et);
        if (first || !f.arr_u64.count(k)) {
          std::vector<double> d(n);
          for (uint64_t j = 0; j < n; j++) d[j] = (et == 1 || et == 3 || et == 5 || et == 11) ? (double)(int64_t)v[j] : (double)v[j];
          f.arr[k] = std::move(d);
          f.arr_u64[k] = std::move(v);
        }
      } else {
        std::vector<double> v(n);
        for (uint64_t j = 0; j < n; j++) v[j] = detail::scalar(c, et);
        if (first || !f.arr.count(k)) f.arr[k] = std::move(v);
      }
    } else {
      const double v = detail::scalar(c, t);
      if (k == "general.alignment") {
        if (!detail::is_int(t) || v <= 0 || v > (double)(1u << 30)) c.fail("general.alignment must be a positive integer");
        align = (uint64_t)v;
        if ((align & (align - 1)) != 0) c.fail("general.alignment must be a power of two");
      }
      if (first || !f.num.count(k)) f.num[k] = v;
    }
  }
  if (n_tensors > (uint64_t)(c.e - c.p) / 24) c.fail("tensor count exceeds file");  // 1 つの記述は 24 B 以上
  std::vector<std::pair<Tensor, uint64_t>> ts(n_tensors);
  for (auto& [t, off] : ts) {
    t.name = c.s();
    const uint32_t nd = c.get<uint32_t>();
    if (nd < 1 || nd > 4) { fprintf(stderr, "gguf: %s: tensor %s has n_dims %u (expected 1..4)\n", path.c_str(), t.name.c_str(), nd); exit(1); }
    t.nd = (int)nd;
    for (int j = 0; j < t.nd; j++) {
      const uint64_t v = c.get<uint64_t>();
      if (v == 0 || v > (uint64_t)INT64_MAX) { fprintf(stderr, "gguf: %s: tensor %s has bad ne[%d] = %llu\n", path.c_str(), t.name.c_str(), j, (unsigned long long)v); exit(1); }
      t.ne[j] = (int64_t)v;
    }
    t.type = c.get<uint32_t>();
    if (private_type(t.type)) { fprintf(stderr, "gguf: %s: tensor %s has type %u, which is an senkou-internal tag (not a ggml type)\n", path.c_str(), t.name.c_str(), t.type); exit(1); }
    off = c.get<uint64_t>();
  }
  const uint64_t hdr = (uint64_t)(c.p - sh.base);
  if (hdr > UINT64_MAX - align) c.fail("header size overflow");
  const uint64_t start = (hdr + align - 1) / align * align;
  for (auto& [t, off] : ts) {
    // 総バイト数を 64 bit の溢れなしに求め、データ領域 [start + off, start + off + bytes) がファイルに収まることを確かめる
    uint64_t bytes = 0;
    int qk = 0, bb = 0;
    if (type_block(t.type, qk, bb)) {
      if (t.ne[0] % qk != 0) { fprintf(stderr, "gguf: %s: tensor %s: ne[0] %lld is not a multiple of block %d\n", path.c_str(), t.name.c_str(), (long long)t.ne[0], qk); exit(1); }
      uint64_t rows = 1;
      for (int j = 1; j < 4; j++) {
        if (__builtin_mul_overflow(rows, (uint64_t)t.ne[j], &rows)) c.fail("tensor element count overflow");
      }
      uint64_t row_bytes;
      if (__builtin_mul_overflow((uint64_t)(t.ne[0] / qk), (uint64_t)bb, &row_bytes) || __builtin_mul_overflow(row_bytes, rows, &bytes))
        c.fail("tensor byte size overflow");
    } else {
      // senkou が扱わない型（ロード時に型の照合で弾く）。位置だけ確かめる
      bytes = 0;
    }
    uint64_t lo, hi;
    if (__builtin_add_overflow(start, off, &lo) || __builtin_add_overflow(lo, bytes, &hi) || hi > (uint64_t)sh.size) {
      fprintf(stderr, "gguf: %s: tensor %s data [%llu, +%llu) is outside the file (%zu B)\n", path.c_str(), t.name.c_str(),
              (unsigned long long)off, (unsigned long long)bytes, sh.size);
      exit(1);
    }
    if (off % align != 0) { fprintf(stderr, "gguf: %s: tensor %s offset %llu is not aligned to %llu\n", path.c_str(), t.name.c_str(), (unsigned long long)off, (unsigned long long)align); exit(1); }
    t.data = sh.base + lo;
    t.nbytes = bytes;
    t.shard = shard_id;
    f.tensors[t.name] = t;
  }
}

// path が "...-00001-of-00004.gguf" なら全シャードを、そうでなければ 1 ファイルだけを開く
inline void open_split(File& f, const std::string& path) {
  const size_t p = path.rfind("-of-");
  if (p != std::string::npos && p >= 6 && path.size() >= p + 4 + 5 + 5) {
    const std::string pre = path.substr(0, p - 5);   // "-" の後ろまで
    const std::string cnt = path.substr(p + 4, 5);
    const std::string post = path.substr(p + 9);
    const int n = atoi(cnt.c_str());
    if (n > 0 && n < 1000) {
      for (int i = 1; i <= n; i++) {
        char num[16]; snprintf(num, sizeof num, "%05d", i);
        open_one(f, pre + num + "-of-" + cnt + post);
      }
      return;
    }
  }
  open_one(f, path);
}

}  // namespace gguf
}  // namespace senkou
