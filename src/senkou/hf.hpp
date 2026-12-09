// senkou 0060: HF の safetensors のフォルダ（RadixArk/Qwen4-35B-A3B-NVFP4 など、Qwen4MoeForConditionalGeneration の形）を、
// GGUF（qwen4exp）と同じ名前・同じ形・同じ値のテンソル表に組み立てる。Weights（model.hpp）は GGUF と同じ道で読む。
//
// 対応（llama.cpp の conversion/qwen4exp.py の逆）:
// - 名前: model.language_model.X → 本体、mtp.X → blk.<n_layer>（MTP）。lm_head → output、embed_tokens → token_embd、
//   hyper_connection_mixer → output_hc_* / nextn.hc_head_*、{attn,mlp}_hyper_connection.{hc_norm,input_mix_weight_down,
//   block_inject_weight,input_mix_weight_up} → hc_{attn,ffn}_{norm,down,inject,up}
// - norm の +1（HF は 0 中心の gamma w、ggml は 1 + w を掛ける）: hc_norm、q_norm / k_norm、indexer.{q,k}_layernorm、
//   ple.norm_{key,query,conv}、mtp.pre_fc_norm_{embedding,hidden}。linear_attn.norm は +1 しない
// - GDN の v ヘッドの並べ替え（llama.cpp の _reorder_v_heads）: GGUF の v ヘッド j = HF の v ヘッド (j % NKH)·(NVH/NKH) + j / NKH。
//   in_proj_qkv の v の行、in_proj_z、in_proj_a / b、A_log、dt_bias、conv1d の v のチャンネル、out_proj の列。ssm_a = −exp(A_log)
// - 連結: indexer.index_qk_proj = [q 512 行; k 128 行]、mtp.eh_proj = [fc_embedding | fc_hidden]（列）、
//   mtp.experts.gate_up_proj[e] = [gate 512 行; up 512 行]
// - routed experts（本体・MTP とも、safetensors の名前と型から自動で判別。0069）:
//   NVFP4（RadixArk、エキスパートごとに別テンソル）: 行 = [K/256 個の (qs 128 | sc 16)] + fp32 の scale2 の GT_NVFP4（quants.cuh）
//   FP8（公式 Qwen/Qwen4-35B-A3B-FP8、エキスパートごとの F8_E4M3 + weight_scale_inv F32 [N/128, K/128]）: 行 r = K/128 個の
//     [fp8 128 B | scale_inv[r/128][b] 4 B] の GT_FP8_B128（値 = fp8·scale_inv）
//   BF16 の 3D 融合（公式 Qwen/Qwen4-35B-A3B、RadixArk の MTP）: gate_up_proj [NE, 2·FF, E] → gate / up、down_proj [NE, E, FF]
// - PLE の n-gram 表（128 枚。FP8-E4M3 で値 = fp8·weight_scale（F32 [1] か BF16 [1]）、または BF16（倍率なし。公式 BF16））:
//   写さずに mmap のまま引く（PleFp8）
// BF16 のまま使えるもの（並べ替えのない行列）は mmap を直接指す。組み立てが要るものは fill で読み込みのときだけ作る。
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "gguf.hpp"
#include "quants.cuh"

namespace senkou {
namespace hf {

// ---------------------------------------------------------------- JSON（config.json、vocab.json、tokenizer_config.json を読むだけの小さなパーサ）
struct JV {
  char t = 'n';  // n(ull) b(ool) d(number) s(tring) a(rray) o(bject)
  bool b = false;
  double d = 0;
  std::string s;
  std::vector<JV> a;
  std::vector<std::pair<std::string, JV>> o;
  const JV* get(const std::string& k) const {
    if (t != 'o') return nullptr;
    for (auto& kv : o) if (kv.first == k) return &kv.second;
    return nullptr;
  }
};
struct JParser {
  const char* p; const char* e; const char* what;
  int depth = 0;  // Codex #1: 入れ子の深さの上限（壊れたヘッダでスタックを使い切らない）
  [[noreturn]] void fail(const char* m) const { fprintf(stderr, "senkou: %s: JSON %s near '%.24s'\n", what, m, p < e ? p : ""); exit(1); }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
  static void put_utf8(std::string& s, uint32_t c) {
    if (c < 0x80) s += (char)c;
    else if (c < 0x800) { s += (char)(0xC0 | (c >> 6)); s += (char)(0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { s += (char)(0xE0 | (c >> 12)); s += (char)(0x80 | ((c >> 6) & 0x3F)); s += (char)(0x80 | (c & 0x3F)); }
    else { s += (char)(0xF0 | (c >> 18)); s += (char)(0x80 | ((c >> 12) & 0x3F)); s += (char)(0x80 | ((c >> 6) & 0x3F)); s += (char)(0x80 | (c & 0x3F)); }
  }
  uint32_t hex4() {
    if (e - p < 4) fail("short \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
      const char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else fail("bad \\u escape");
    }
    return v;
  }
  std::string str() {
    ws(); if (p >= e || *p != '"') fail("expected string"); p++;
    std::string s;
    while (p < e && *p != '"') {
      if (*p != '\\') { s += *p++; continue; }
      p++; if (p >= e) fail("bad escape");
      const char c = *p++;
      switch (c) {
        case '"': s += '"'; break; case '\\': s += '\\'; break; case '/': s += '/'; break;
        case 'b': s += '\b'; break; case 'f': s += '\f'; break; case 'n': s += '\n'; break; case 'r': s += '\r'; break; case 't': s += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
            p += 2; const uint32_t lo = hex4();
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          put_utf8(s, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    if (p >= e) fail("unterminated string");
    p++;
    return s;
  }
  JV val() {
    ws(); if (p >= e) fail("unexpected end");
    JV v;
    if ((*p == '{' || *p == '[') && ++depth > 64) fail("nested too deep");
    if (*p == '{') {
      v.t = 'o'; p++; ws();
      if (p < e && *p == '}') { p++; depth--; return v; }
      for (;;) {
        std::string k = str(); ws(); if (p >= e || *p++ != ':') fail("expected ':'");
        v.o.emplace_back(std::move(k), val()); ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == '}') { p++; depth--; return v; }
        fail("expected ',' or '}'");
      }
    }
    if (*p == '[') {
      v.t = 'a'; p++; ws();
      if (p < e && *p == ']') { p++; depth--; return v; }
      for (;;) {
        v.a.push_back(val()); ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == ']') { p++; depth--; return v; }
        fail("expected ',' or ']'");
      }
    }
    if (*p == '"') { v.t = 's'; v.s = str(); return v; }
    if (e - p >= 4 && !strncmp(p, "true", 4)) { v.t = 'b'; v.b = true; p += 4; return v; }
    if (e - p >= 5 && !strncmp(p, "false", 5)) { v.t = 'b'; p += 5; return v; }
    if (e - p >= 4 && !strncmp(p, "null", 4)) { p += 4; return v; }
    char* q; v.d = strtod(p, &q); if (q == p) fail("bad value"); p = q; v.t = 'd';
    return v;
  }
};
inline std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { fprintf(stderr, "senkou: cannot read %s\n", path.c_str()); exit(1); }
  std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
inline JV parse_file(const std::string& path) {
  const std::string s = slurp(path);
  JParser P{s.data(), s.data() + s.size(), path.c_str()};
  JV v = P.val();
  return v;
}

inline bool is_dir(const std::string& p) { struct stat sb; return stat(p.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode); }
inline bool file_exists(const std::string& p) { struct stat sb; return stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode); }
// HF のフォルダ（config.json と model-*.safetensors がある）か
inline bool is_hf_dir(const std::string& p) { return is_dir(p) && file_exists(p + "/config.json"); }
// config.json の text_config（なければ全体）の hidden_size。読めなければ 0（senkou.cu の execv の切り替え用）
inline double hidden_size(const std::string& dir) {
  const JV c = parse_file(dir + "/config.json");
  const JV* tc = c.get("text_config"); if (!tc) tc = &c;
  const JV* h = tc->get("hidden_size");
  return h && h->t == 'd' ? h->d : 0;
}

// ---------------------------------------------------------------- safetensors（senkou 専用の読み取り。Codex #1）
// 書式: 先頭 8 B がヘッダ長（little endian）、続いて JSON、その後がデータ。src/st.hpp（q38q2 と共有）はヘッダ長と data_offsets を
// 確かめずに読んでいた（切れたシャードで mmap の外を読む）。ここではヘッダをファイルの大きさの中に限って JSON を読み、各テンソルの
// data_offsets が 2 個で off0 <= off1 <= データ領域の長さ、かつ (off1 - off0) = 要素数 × dtype の大きさであることを確かめてから見せる
namespace sts {
struct Tensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int64_t elems() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};
// dtype の 1 要素のバイト数（知らない型は 0）
inline int dtype_size(const std::string& d) {
  if (d == "F64" || d == "I64" || d == "U64") return 8;
  if (d == "F32" || d == "I32" || d == "U32") return 4;
  if (d == "F16" || d == "BF16" || d == "I16" || d == "U16") return 2;
  if (d == "F8_E4M3" || d == "F8_E5M2" || d == "I8" || d == "U8" || d == "BOOL") return 1;
  return 0;
}
struct File {
  std::map<std::string, Tensor> t;
  std::vector<std::pair<void*, size_t>> maps;  // 自分で mmap した領域（デストラクタで放す）
  std::vector<std::string> paths;
  File() = default;
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { for (auto& m : maps) if (m.first) munmap(m.first, m.second); }

  [[noreturn]] static void fail(const std::string& path, const std::string& what) {
    fprintf(stderr, "senkou: safetensors %s: truncated or corrupt (%s)\n", path.c_str(), what.c_str());
    exit(1);
  }
  // メモリ上のファイル [base, base + size) のテンソルを足す（base は呼んだ側が持ち続ける）
  void add_bytes(const uint8_t* base, size_t size, const std::string& path) {
    if (size < 8) fail(path, "smaller than the 8-byte header length");
    uint64_t hlen; memcpy(&hlen, base, 8);
    if (hlen > size - 8) fail(path, "header length " + std::to_string(hlen) + " exceeds the file (" + std::to_string(size) + " B)");
    const std::string hs((const char*)base + 8, (size_t)hlen);  // NUL で終わる写し（strtod が終端を越えて読まない）
    JParser P{hs.data(), hs.data() + hs.size(), path.c_str()};
    const JV root = P.val();
    P.ws();
    if (P.p != P.e && *P.p != '\0') fail(path, "trailing bytes after the header JSON");
    if (root.t != 'o') fail(path, "header is not a JSON object");
    const uint8_t* data = base + 8 + hlen;
    const uint64_t data_len = size - 8 - hlen;
    auto u53 = [](const JV& x, uint64_t& out) {
      if (x.t != 'd' || !(x.d >= 0 && x.d <= 9007199254740992.0) || x.d != std::floor(x.d)) return false;
      out = (uint64_t)x.d; return true;
    };
    for (auto& kv : root.o) {
      const std::string& name = kv.first;
      if (name == "__metadata__") continue;
      const JV& v = kv.second;
      const std::string tn = "tensor " + name;
      if (v.t != 'o') fail(path, tn + ": entry is not an object");
      const JV* dt = v.get("dtype"); const JV* sh = v.get("shape"); const JV* of = v.get("data_offsets");
      if (!dt || dt->t != 's') fail(path, tn + ": no dtype");
      if (!sh || sh->t != 'a') fail(path, tn + ": no shape");
      if (!of || of->t != 'a' || of->a.size() != 2) fail(path, tn + ": data_offsets must have 2 entries");
      Tensor x; x.name = name; x.dtype = dt->s;
      const int esz = dtype_size(x.dtype);
      if (esz == 0) fail(path, tn + ": unsupported dtype " + x.dtype);
      uint64_t n = 1;
      for (const JV& d : sh->a) {
        uint64_t k;
        if (!u53(d, k)) fail(path, tn + ": shape entry is not a non-negative integer");
        if (__builtin_mul_overflow(n, k, &n) || n > (uint64_t)INT64_MAX) fail(path, tn + ": element count overflow");
        x.shape.push_back((int64_t)k);
      }
      uint64_t want, o0, o1;
      if (__builtin_mul_overflow(n, (uint64_t)esz, &want)) fail(path, tn + ": byte size overflow");
      if (!u53(of->a[0], o0) || !u53(of->a[1], o1)) fail(path, tn + ": data_offsets are not non-negative integers");
      if (o0 > o1 || o1 > data_len) fail(path, tn + ": data_offsets [" + std::to_string(o0) + ", " + std::to_string(o1) + ") outside the data (" + std::to_string(data_len) + " B)");
      if (o1 - o0 != want) fail(path, tn + ": data_offsets span " + std::to_string(o1 - o0) + " B, dtype x shape needs " + std::to_string(want) + " B");
      x.data = data + o0; x.bytes = (size_t)want;
      if (t.count(name)) fail(path, tn + ": defined twice");
      t[name] = std::move(x);
    }
  }
  void add(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror(path.c_str()); exit(1); }
    struct stat sb;
    if (fstat(fd, &sb) != 0) { perror(path.c_str()); exit(1); }
    if (sb.st_size < 8) { ::close(fd); fail(path, "smaller than the 8-byte header length"); }
    void* m = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    maps.push_back({m, (size_t)sb.st_size});
    paths.push_back(path);
    add_bytes((const uint8_t*)m, (size_t)sb.st_size, path);
  }
  // ディレクトリの model-*.safetensors を全部（名前順）
  void open_dir(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (!d) { perror(dir.c_str()); exit(1); }
    std::vector<std::string> names;
    while (auto* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.rfind("model-", 0) == 0 && n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") names.push_back(n);
    }
    closedir(d);
    if (names.empty()) { fprintf(stderr, "senkou: no model-*.safetensors in %s\n", dir.c_str()); exit(1); }
    std::sort(names.begin(), names.end());
    for (auto& n : names) add(dir + "/" + n);
  }
  const Tensor& get(const std::string& name) const {
    auto it = t.find(name);
    if (it == t.end()) { fprintf(stderr, "senkou: safetensors: tensor not found: %s\n", name.c_str()); exit(1); }
    return it->second;
  }
  bool has(const std::string& name) const { return t.count(name) != 0; }
};
}  // namespace sts

// ---------------------------------------------------------------- PLE の FP8 表（128 枚。mmap のまま）
// Codex: 0x10002 は GT_Q3F（quants.cuh）と同じ番号だったので、senkou の中だけの型の印を別の番号に
constexpr uint32_t GT_FP8_PLE = 0x10003;  // gguf::Tensor の type の印（model.hpp の open_meta が見る。0069: BF16 の表も同じ印で、esz が 2）
static_assert(GT_FP8_PLE != GT_NVFP4 && GT_FP8_PLE != GT_Q3F && GT_FP8_PLE != GT_FP8_B128, "private type tags must differ");
struct PleFp8 {
  std::vector<const uint8_t*> parts;  // シャード s の先頭（[rows_per][dim]）
  int64_t rows_per = 0;
  int dim = 0;
  int esz = 1;  // 0069: 1 要素のバイト数（1 = FP8-E4M3 で値 = lut[バイト]、2 = BF16 で値 = bf16 そのもの）
  float scale = 0.f;
  float lut[256] = {};  // fp8(b)·scale（fp8 の仮数 4 bit × scale の 5 bit で fp32 に厳密。0060）
  size_t row_bytes() const { return (size_t)dim * (size_t)esz; }
  // Codex #5: 行番号は 64 bit のまま（表は 128 × 125 万行 = 1.6 億行。INT32_MAX を超える表でも負にならない）
  const uint8_t* row(int64_t r) const { return parts[(size_t)(r / rows_per)] + (size_t)(r % rows_per) * row_bytes(); }
};
// 0069: weight_scale（F32 [1]: RadixArk、BF16 [1]: 公式 FP8）の値。無い・形が違えば止める
inline float read_scalar_scale(const sts::Tensor& t) {
  if (t.shape.size() != 1 || t.shape[0] != 1 || (t.dtype != "F32" && t.dtype != "BF16")) {
    fprintf(stderr, "senkou: %s: expected F32 [1] or BF16 [1], got %s\n", t.name.c_str(), t.dtype.c_str()); exit(1);
  }
  if (t.dtype == "F32") { float v; memcpy(&v, t.data, 4); return v; }
  uint16_t b; memcpy(&b, t.data, 2); return bf2f(b);
}
// Codex #8: FP8-E4M3 の NaN（0x7F / 0xFF）
inline bool fp8_is_nan(uint8_t b) { return (b & 0x7F) == 0x7F; }

// ---------------------------------------------------------------- HF のモデル 1 つぶんの状態（Codex #4: 前はプロセスで 1 つの static で、
// 2 つ目のモデルを開くと 1 つ目の mmap とテンソル表が残り、PLE の表も上書きしていた）。gguf::File::ext が持ち、File と一緒に放す
struct Model {
  sts::File S;
  PleFp8 ple;
  std::string dir;
};
inline Model* model_of(const gguf::File& f) { return static_cast<Model*>(f.ext.get()); }
inline Model& attach(gguf::File& f) {
  auto m = std::make_shared<Model>();
  f.ext = m;
  return *m;
}

// ---- 1 本のテンソルを名前で（型と形を照合）
inline const sts::Tensor& need(const sts::File& S, const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) {
  const sts::Tensor& t = S.get(name);
  bool ok = t.dtype == dtype && t.shape.size() == shape.size();
  if (ok) { size_t i = 0; for (int64_t d : shape) ok = ok && t.shape[i++] == d; }
  if (!ok) {
    std::string sh; for (auto d : t.shape) sh += std::to_string(d) + ",";
    std::string ex; for (auto d : shape) ex += std::to_string(d) + ",";
    fprintf(stderr, "senkou: safetensors %s: %s [%s], senkou expects %s [%s]\n", name.c_str(), t.dtype.c_str(), sh.c_str(), dtype, ex.c_str());
    exit(1);
  }
  return t;
}
inline float bf(const uint8_t* p, int64_t i) { uint16_t v; memcpy(&v, p + 2 * i, 2); return bf2f(v); }

// Codex #9: NVFP4 の scale2 の上限。GPU の int8 の経路は 16 要素の倍率 (f/2)·scale2（f/2 ≤ 224）を先に掛け、float の経路は
// (2e·(f/2))·scale2（≤ 2688·scale2）を作る。2688·scale2 が有限なら、どちらの積も有限で、全 0 のグループでも 0·Inf = NaN にならない
// 上限は 2^116（2688·2^116 = 21·2^123 は fp32 で厳密に表せて FLT_MAX より小さい。丸めは単調なのでどの積もこれを超えない）。実モデルの scale2 は 1e-4 前後
inline bool nvfp4_scale2_ok(float s2) { return std::isfinite(s2) && s2 > 0 && s2 <= 0x1p116f; }

struct Builder {
  gguf::File& f;
  const sts::File& S;      // Codex #4: このモデルの safetensors（モデルごと）
  int NKH, NVH, DSK, DSV;  // GDN: k ヘッド、v ヘッド、k / v の次元
  const sts::Tensor& need(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) const { return hf::need(S, name, dtype, shape); }
  // GGUF の v ヘッド j の HF の番号
  int vperm(int j) const { return (j % NKH) * (NVH / NKH) + j / NKH; }

  gguf::Tensor& add(const std::string& name, uint32_t type, std::initializer_list<int64_t> ne) {
    gguf::Tensor t; t.name = name; t.type = type; t.nd = (int)ne.size();
    int i = 0; for (int64_t d : ne) t.ne[i++] = d;
    t.nbytes = type == GT_F32 ? (uint64_t)t.elems() * 4 : type == GT_BF16 ? (uint64_t)t.elems() * 2
             : (type == GT_NVFP4 || type == GT_FP8_B128) ? (uint64_t)ggml_row_bytes(type, t.ne[0]) * (t.elems() / t.ne[0]) : 0;
    f.tensors[name] = t;
    return f.tensors[name];
  }
  // BF16 をそのまま（mmap を指す）。HF の [rows, K] の行 r0 から nr 行（nr = 0 なら全部）
  void bf16(const std::string& gname, const std::string& hname, int64_t K, int64_t rows, int64_t r0 = 0, int64_t tot = 0) {
    const sts::Tensor& t = tot ? need(hname, "BF16", {tot, K}) : need(hname, "BF16", {rows, K});
    gguf::Tensor& g = add(gname, GT_BF16, {K, rows});
    g.data = t.data + (size_t)r0 * K * 2;
  }
  // BF16 の 1 次元（norm 以外のベクトル、conv1d など）。値を変えずに型だけ BF16 のまま
  void bf16_vec(const std::string& gname, const std::string& hname, std::initializer_list<int64_t> hshape, std::initializer_list<int64_t> ne) {
    const sts::Tensor& t = need(hname, "BF16", hshape);
    gguf::Tensor& g = add(gname, GT_BF16, ne);
    g.data = t.data;
  }
  // norm: F32 で 1 + w（offset = false なら w のまま）
  void norm(const std::string& gname, const std::string& hname, int64_t n, bool offset = true) {
    const uint8_t* src = need(hname, "BF16", {n}).data;
    gguf::Tensor& g = add(gname, GT_F32, {n});
    g.fill = std::make_shared<const std::function<void(uint8_t*)>>([src, n, offset](uint8_t* dst) {
      float* y = (float*)dst;
      for (int64_t i = 0; i < n; i++) y[i] = offset ? 1.0f + bf(src, i) : bf(src, i);
    });
  }
  // 行の並べ替え（BF16 [rows, K]）。dst の行 r = src の行 map(r)
  void bf16_rows(const std::string& gname, const std::string& hname, int64_t K, int64_t rows, std::function<int64_t(int64_t)> map) {
    const uint8_t* src = need(hname, "BF16", {rows, K}).data;
    gguf::Tensor& g = add(gname, GT_BF16, {K, rows});
    g.fill = std::make_shared<const std::function<void(uint8_t*)>>([src, K, rows, map](uint8_t* dst) {
      for (int64_t r = 0; r < rows; r++) memcpy(dst + (size_t)r * K * 2, src + (size_t)map(r) * K * 2, (size_t)K * 2);
    });
  }
  // v のヘッド単位（hd 行・列ずつ）の並べ替え。base より前はそのまま
  int64_t vmap(int64_t i, int64_t base, int hd) const {
    if (i < base) return i;
    const int64_t j = (i - base) / hd, d = (i - base) % hd;
    return base + (int64_t)vperm((int)j) * hd + d;
  }

  void gdn(const std::string& b, const std::string& h, int64_t E) {
    const int64_t QK = 2LL * NKH * DSK, VDm = (int64_t)NVH * DSV, QKVc = QK + VDm;
    bf16_rows(b + "attn_qkv.weight", h + "linear_attn.in_proj_qkv.weight", E, QKVc, [*this, QK](int64_t r) { return vmap(r, QK, DSV); });
    bf16_rows(b + "attn_gate.weight", h + "linear_attn.in_proj_z.weight", E, VDm, [*this](int64_t r) { return vmap(r, 0, DSV); });
    bf16_rows(b + "ssm_beta.weight", h + "linear_attn.in_proj_b.weight", E, NVH, [*this](int64_t r) { return (int64_t)vperm((int)r); });
    bf16_rows(b + "ssm_alpha.weight", h + "linear_attn.in_proj_a.weight", E, NVH, [*this](int64_t r) { return (int64_t)vperm((int)r); });
    {  // out_proj [E, VD]: 列の並べ替え
      const uint8_t* src = need(h + "linear_attn.out_proj.weight", "BF16", {E, VDm}).data;
      gguf::Tensor& g = add(b + "ssm_out.weight", GT_BF16, {VDm, E});
      g.fill = std::make_shared<const std::function<void(uint8_t*)>>([*this, src, E, VDm](uint8_t* dst) {
        for (int64_t r = 0; r < E; r++)
          for (int64_t c = 0; c < VDm; c++) memcpy(dst + ((size_t)r * VDm + c) * 2, src + ((size_t)r * VDm + vmap(c, 0, DSV)) * 2, 2);
      });
    }
    {  // conv1d [QKV, 1, 4] → GGUF の [QKV][4]（v のチャンネルを並べ替え）
      const uint8_t* src = need(h + "linear_attn.conv1d.weight", "BF16", {QKVc, 1, 4}).data;
      gguf::Tensor& g = add(b + "ssm_conv1d.weight", GT_BF16, {4, QKVc});
      g.fill = std::make_shared<const std::function<void(uint8_t*)>>([*this, src, QK, QKVc](uint8_t* dst) {
        for (int64_t c = 0; c < QKVc; c++) memcpy(dst + (size_t)c * 8, src + (size_t)vmap(c, QK, DSV) * 8, 8);
      });
    }
    {  // dt_bias、A_log → ssm_a = −exp(A_log)（F32）
      const uint8_t* dt = need(h + "linear_attn.dt_bias", "BF16", {NVH}).data;
      const uint8_t* al = need(h + "linear_attn.A_log", "BF16", {NVH}).data;
      const int nv = NVH;
      gguf::Tensor& g1 = add(b + "ssm_dt.bias", GT_F32, {NVH});
      g1.fill = std::make_shared<const std::function<void(uint8_t*)>>([*this, dt, nv](uint8_t* dst) {
        for (int j = 0; j < nv; j++) ((float*)dst)[j] = bf(dt, vperm(j));
      });
      gguf::Tensor& g2 = add(b + "ssm_a", GT_F32, {NVH});
      g2.fill = std::make_shared<const std::function<void(uint8_t*)>>([*this, al, nv](uint8_t* dst) {
        for (int j = 0; j < nv; j++) ((float*)dst)[j] = -expf(bf(al, vperm(j)));
      });
    }
    norm(b + "ssm_norm.weight", h + "linear_attn.norm.weight", DSV, false);
  }

  void hc(const std::string& b, const std::string& h, const char* gk, const char* hk, int64_t E, int64_t HCn, int64_t LRn) {
    const int64_t HCDn = HCn * E;
    const std::string g = b + "hc_" + gk + "_", s = h + hk + "_hyper_connection.";
    norm(g + "norm.weight", s + "hc_norm.weight", HCDn);
    bf16(g + "down.weight", s + "input_mix_weight_down.weight", HCDn, LRn);
    bf16(g + "inject.weight", s + "block_inject_weight.weight", HCDn, HCn);
    bf16(g + "up.weight", s + "input_mix_weight_up.weight", LRn, HCDn);
  }
  void attn(const std::string& b, const std::string& h, int64_t E, int64_t NHn, int64_t NKVn, int64_t HDn, int64_t IH, int64_t ID) {
    const std::string s = h + "self_attn.";
    bf16(b + "attn_q.weight", s + "q_proj.weight", E, NHn * 2 * HDn);
    bf16(b + "attn_k.weight", s + "k_proj.weight", E, NKVn * HDn);
    bf16(b + "attn_v.weight", s + "v_proj.weight", E, NKVn * HDn);
    bf16(b + "attn_output.weight", s + "o_proj.weight", NHn * HDn, E);
    norm(b + "attn_q_norm.weight", s + "q_norm.weight", HDn);
    norm(b + "attn_k_norm.weight", s + "k_norm.weight", HDn);
    if (S.has(s + "indexer.index_qk_proj.weight")) {
      bf16(b + "indexer.q_proj.weight", s + "indexer.index_qk_proj.weight", E, IH * ID, 0, (IH + 1) * ID);
      bf16(b + "indexer.k_proj.weight", s + "indexer.index_qk_proj.weight", E, ID, IH * ID, (IH + 1) * ID);
      norm(b + "indexer.q_norm.weight", s + "indexer.q_layernorm.weight", ID);
      norm(b + "indexer.k_norm.weight", s + "indexer.k_layernorm.weight", ID);
    }
  }
  void shared_mlp(const std::string& b, const std::string& h, int64_t E, int64_t NE, int64_t SFF) {
    const std::string s = h + "mlp.";
    bf16(b + "ffn_gate_inp.weight", s + "gate.weight", E, NE);
    bf16(b + "ffn_gate_inp_shexp.weight", s + "shared_expert_gate.weight", E, 1);
    bf16(b + "ffn_gate_shexp.weight", s + "shared_expert.gate_proj.weight", E, SFF);
    bf16(b + "ffn_up_shexp.weight", s + "shared_expert.up_proj.weight", E, SFF);
    bf16(b + "ffn_down_shexp.weight", s + "shared_expert.down_proj.weight", SFF, E);
  }
  // BF16 の 3D 融合 experts（RadixArk / 公式の MTP、公式 BF16 の本体。h = "...mlp.experts."）: gate_up_proj [NE, 2·FF, E] → gate（各エキスパートの
  // 先頭 FF 行）/ up（残り FF 行）、down_proj [NE, E, FF] はそのまま
  void mtp_experts(const std::string& b, const std::string& h, int64_t NE, int64_t FFn, int64_t E) {
    const uint8_t* gu = need(h + "gate_up_proj", "BF16", {NE, 2 * FFn, E}).data;
    for (int part = 0; part < 2; part++) {
      gguf::Tensor& g = add(b + (part ? "ffn_up_exps.weight" : "ffn_gate_exps.weight"), GT_BF16, {E, FFn, NE});
      g.fill = std::make_shared<const std::function<void(uint8_t*)>>([gu, NE, FFn, E, part](uint8_t* dst) {
        const size_t blk = (size_t)FFn * E * 2;
        for (int64_t e = 0; e < NE; e++) memcpy(dst + (size_t)e * blk, gu + ((size_t)e * 2 + part) * blk, blk);
      });
    }
    const sts::Tensor& dn = need(h + "down_proj", "BF16", {NE, E, FFn});
    gguf::Tensor& g = add(b + "ffn_down_exps.weight", GT_BF16, {FFn, E, NE});
    g.data = dn.data;
  }
  // eh_proj = [fc_embedding | fc_hidden]（列方向）。行 r = fc_embedding[r, :] の後に fc_hidden[r, :]
  void eh_proj(const std::string& gname, const std::string& he, const std::string& hh, int64_t E) {
    const uint8_t* fe = need(he, "BF16", {E, E}).data;
    const uint8_t* fh = need(hh, "BF16", {E, E}).data;
    gguf::Tensor& g = add(gname, GT_BF16, {2 * E, E});
    g.fill = std::make_shared<const std::function<void(uint8_t*)>>([fe, fh, E](uint8_t* dst) {
      for (int64_t r = 0; r < E; r++) {
        memcpy(dst + (size_t)r * 4 * E, fe + (size_t)r * 2 * E, (size_t)E * 2);
        memcpy(dst + (size_t)r * 4 * E + 2 * E, fh + (size_t)r * 2 * E, (size_t)E * 2);
      }
    });
  }
  // routed experts（NVFP4、エキスパートごと）→ GT_NVFP4 の [NE·N 行, K]
  void nvfp4_exps(const std::string& gname, const std::string& h, const char* proj, int64_t NE, int64_t N, int64_t K) {
    if (K % 256) { fprintf(stderr, "senkou: %s: K %lld is not a multiple of 256\n", gname.c_str(), (long long)K); exit(1); }
    struct Src { const uint8_t* w; const uint8_t* sc; float s2; };
    auto src = std::make_shared<std::vector<Src>>(NE);
    for (int64_t e = 0; e < NE; e++) {
      const std::string p = h + "mlp.experts." + std::to_string(e) + "." + proj + "_proj.";
      Src& x = (*src)[e];
      x.w = need(p + "weight", "U8", {N, K / 2}).data;
      x.sc = need(p + "weight_scale", "F8_E4M3", {N, K / 16}).data;
      memcpy(&x.s2, need(p + "weight_scale_2", "F32", {}).data, 4);
      if (!nvfp4_scale2_ok(x.s2)) { fprintf(stderr, "senkou: %sweight_scale_2 = %g (must be finite, > 0 and <= 2^116)\n", p.c_str(), x.s2); exit(1); }
    }
    gguf::Tensor& g = add(gname, GT_NVFP4, {K, N, NE});
    const size_t rb = ggml_row_bytes(GT_NVFP4, K);
    const std::string gn = gname;
    g.fill = std::make_shared<const std::function<void(uint8_t*)>>([src, NE, N, K, rb, gn](uint8_t* dst) {
      const int nth = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
      std::vector<std::thread> th;
      std::vector<int64_t> bad(nth, -1);  // Codex #8: FP8-E4M3 の NaN の倍率（0x7F / 0xFF）を見つけた最初の (e, n)
      for (int k = 0; k < nth; k++)
        th.emplace_back([&, k]() {
          for (int64_t e = NE * k / nth; e < NE * (k + 1) / nth; e++) {
            const Src& x = (*src)[e];
            for (int64_t n = 0; n < N; n++) {
              uint8_t* d = dst + ((size_t)e * N + n) * rb;
              for (int64_t b = 0; b < K / 256; b++) {
                memcpy(d + b * 144, x.w + (size_t)n * (K / 2) + b * 128, 128);
                const uint8_t* sc = x.sc + (size_t)n * (K / 16) + b * 16;
                memcpy(d + b * 144 + 128, sc, 16);
                bool nan = false;
                for (int j = 0; j < 16; j++) nan |= fp8_is_nan(sc[j]);
                if (nan && bad[k] < 0) bad[k] = e * N + n;
              }
              memcpy(d + (K / 256) * 144, &x.s2, 4);
            }
          }
        });
      for (auto& t : th) t.join();
      for (int64_t b : bad)
        if (b >= 0) { fprintf(stderr, "senkou: %s: expert %lld row %lld has an FP8-E4M3 NaN block scale (0x7F / 0xFF)\n", gn.c_str(), (long long)(b / N), (long long)(b % N)); exit(1); }
    });
  }
  // 0069: routed experts（公式 FP8、エキスパートごと）→ GT_FP8_B128 の [NE·N 行, K]。weight F8_E4M3 [N, K]、weight_scale_inv F32 [N/128, K/128]
  // （128×128 のブロック）。行 n のブロック b の倍率 = scale_inv[n / 128][b]
  void fp8_exps(const std::string& gname, const std::string& h, const char* proj, int64_t NE, int64_t N, int64_t K) {
    if (K % 128 || N % 128) { fprintf(stderr, "senkou: %s: N %lld / K %lld must be multiples of 128 (FP8 block 128x128)\n", gname.c_str(), (long long)N, (long long)K); exit(1); }
    struct Src { const uint8_t* w; const float* si; };
    auto src = std::make_shared<std::vector<Src>>(NE);
    for (int64_t e = 0; e < NE; e++) {
      const std::string p = h + "mlp.experts." + std::to_string(e) + "." + proj + "_proj.";
      Src& x = (*src)[e];
      x.w = need(p + "weight", "F8_E4M3", {N, K}).data;
      x.si = (const float*)need(p + "weight_scale_inv", "F32", {N / 128, K / 128}).data;
    }
    gguf::Tensor& g = add(gname, GT_FP8_B128, {K, N, NE});
    const size_t rb = ggml_row_bytes(GT_FP8_B128, K);
    const std::string gn = gname;
    g.fill = std::make_shared<const std::function<void(uint8_t*)>>([src, NE, N, K, rb, gn](uint8_t* dst) {
      const int nth = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
      std::vector<std::thread> th;
      std::vector<int64_t> bad_w(nth, -1), bad_s(nth, -1);  // FP8-E4M3 の NaN の重み（0x7F / 0xFF）、有限でない倍率を見つけた最初の (e, n)
      for (int k = 0; k < nth; k++)
        th.emplace_back([&, k]() {
          for (int64_t e = NE * k / nth; e < NE * (k + 1) / nth; e++) {
            const Src& x = (*src)[e];
            for (int64_t n = 0; n < N; n++) {
              uint8_t* d = dst + ((size_t)e * N + n) * rb;
              const uint8_t* wr = x.w + (size_t)n * K;
              const float* sr = x.si + (size_t)(n / 128) * (K / 128);
              bool nan = false, inf = false;
              for (int64_t b = 0; b < K / 128; b++) {
                memcpy(d + b * 132, wr + b * 128, 128);
                memcpy(d + b * 132 + 128, sr + b, 4);
                inf |= !std::isfinite(sr[b]);
                for (int j = 0; j < 128; j++) nan |= fp8_is_nan(wr[b * 128 + j]);
              }
              if (nan && bad_w[k] < 0) bad_w[k] = e * N + n;
              if (inf && bad_s[k] < 0) bad_s[k] = e * N + n;
            }
          }
        });
      for (auto& t : th) t.join();
      for (int k = 0; k < nth; k++) {
        if (bad_w[k] >= 0) { fprintf(stderr, "senkou: %s: expert %lld row %lld has an FP8-E4M3 NaN weight (0x7F / 0xFF)\n", gn.c_str(), (long long)(bad_w[k] / N), (long long)(bad_w[k] % N)); exit(1); }
        if (bad_s[k] >= 0) { fprintf(stderr, "senkou: %s: expert %lld row %lld has a non-finite weight_scale_inv\n", gn.c_str(), (long long)(bad_s[k] / N), (long long)(bad_s[k] % N)); exit(1); }
      }
    });
  }
  // 0069: routed experts を safetensors の名前と型で判別して組み立てる（本体の層も MTP も。h = "model.language_model.layers.N." / "mtp.layers.0."）。
  // 返り値は形式の名前（ログ用）
  const char* routed_experts(const std::string& b, const std::string& h, int64_t NE, int64_t FFn, int64_t E) {
    const std::string e0 = h + "mlp.experts.0.gate_proj.weight";
    if (S.has(e0)) {
      const std::string& dt = S.get(e0).dtype;
      if (dt == "U8") {
        nvfp4_exps(b + "ffn_gate_exps.weight", h, "gate", NE, FFn, E);
        nvfp4_exps(b + "ffn_up_exps.weight", h, "up", NE, FFn, E);
        nvfp4_exps(b + "ffn_down_exps.weight", h, "down", NE, E, FFn);
        return "NVFP4";
      }
      if (dt == "F8_E4M3") {
        fp8_exps(b + "ffn_gate_exps.weight", h, "gate", NE, FFn, E);
        fp8_exps(b + "ffn_up_exps.weight", h, "up", NE, FFn, E);
        fp8_exps(b + "ffn_down_exps.weight", h, "down", NE, E, FFn);
        return "FP8_B128";
      }
      fprintf(stderr, "senkou: %s: routed experts of dtype %s are not supported (U8 = NVFP4, F8_E4M3 = FP8 block 128)\n", e0.c_str(), dt.c_str());
      exit(1);
    }
    if (S.has(h + "mlp.experts.gate_up_proj")) {
      mtp_experts(b, h + "mlp.experts.", NE, FFn, E);
      return "BF16";
    }
    fprintf(stderr, "senkou: %smlp.experts: no routed experts (experts.0.gate_proj.weight or experts.gate_up_proj)\n", h.c_str());
    exit(1);
  }
};

// ---------------------------------------------------------------- 語彙（tokenizer-compat/vocab.json + tokenizer_config.json の追加トークン）
// GGUF（llama.cpp の変換）と同じ: 通常 1、special の追加トークン 3（CONTROL）、そうでない追加トークン 4（USER_DEFINED）、
// 埋め草 [PAD<id>] 5（UNUSED）
// llama.cpp の変換の does_token_look_special（llama.cpp の conversion/base.py、`_set_vocab_gpt2` 系）。special: false の <|fim_prefix|> など 6 個も
// CONTROL にする（GGUF の CONTROL 33 個と合わせる。0060）
inline bool looks_special(const std::string& t) {
  auto sw = [&](const char* p) { return t.rfind(p, 0) == 0; };
  auto ew = [&](const char* p) { const size_t n = strlen(p); return t.size() >= n && t.compare(t.size() - n, n, p) == 0; };
  return t == "<pad>" || t == "<mask>" || t == "<2mass>" || t == "[@BOS@]" || (sw("<|") && ew("|>")) || (sw("<\xef\xbd\x9c") && ew("\xef\xbd\x9c>")) ||
         (sw("<unused") && ew(">"));
}
inline void load_vocab(gguf::File& f, const std::string& dir, int vocab, int& eos) {
  std::string tdir = dir + "/tokenizer-compat";
  if (!file_exists(tdir + "/vocab.json")) tdir = dir;
  if (!file_exists(tdir + "/vocab.json")) { fprintf(stderr, "senkou: %s: no vocab.json (tokenizer-compat/ or the folder)\n", dir.c_str()); exit(1); }
  std::vector<std::string> tok(vocab);
  std::vector<double> type(vocab, 0);
  {
    const JV v = parse_file(tdir + "/vocab.json");
    for (auto& kv : v.o) {
      const int id = (int)kv.second.d;
      if (id >= 0 && id < vocab) { tok[id] = kv.first; type[id] = 1; }
    }
  }
  std::string tcfg = tdir + "/tokenizer_config.json";
  if (!file_exists(tcfg)) tcfg = dir + "/tokenizer_config.json";
  std::string eos_s;
  if (file_exists(tcfg)) {
    const JV c = parse_file(tcfg);
    if (const JV* a = c.get("added_tokens_decoder"))
      for (auto& kv : a->o) {
        const int id = atoi(kv.first.c_str());
        const JV* ct = kv.second.get("content"); const JV* sp = kv.second.get("special");
        if (id >= 0 && id < vocab && ct) { tok[id] = ct->s; type[id] = (sp && sp->b) || looks_special(ct->s) ? 3 : 4; }
      }
    if (const JV* e = c.get("eos_token")) eos_s = e->t == 's' ? e->s : (e->get("content") ? e->get("content")->s : "");
  }
  for (int i = 0; i < vocab; i++) if (type[i] == 0) { tok[i] = "[PAD" + std::to_string(i) + "]"; type[i] = 5; }
  eos = -1;
  for (int i = 0; i < vocab && !eos_s.empty(); i++) if (type[i] == 3 && tok[i] == eos_s) { eos = i; break; }
  f.arr_str["tokenizer.ggml.tokens"] = std::move(tok);
  f.arr["tokenizer.ggml.token_type"] = std::move(type);
}

// Codex #6: mrope_section（rope_parameters の、無ければ text_config の）。無ければ llama.cpp の変換と同じ [11, 11, 10, 0]。
// 4 個までの 0 以上の整数で、和が 0 より大きいこと（CUDA の rope_cs が和で % を取る）。足りない分は 0
inline bool mrope_sections(const JV* ms, std::vector<double>& sec, std::string& err) {
  sec.clear();
  if (!ms || ms->t == 'n') { sec = {11, 11, 10, 0}; return true; }
  if (ms->t != 'a' || ms->a.empty() || ms->a.size() > 4) { err = "mrope_section must be an array of 1..4 integers"; return false; }
  double sum = 0;
  for (const JV& x : ms->a) {
    if (x.t != 'd' || !(x.d >= 0 && x.d <= 1024) || x.d != std::floor(x.d)) { err = "mrope_section entries must be integers in 0..1024"; return false; }
    sec.push_back(x.d); sum += x.d;
  }
  if (sum <= 0) { err = "mrope_section is all zero"; return false; }
  while (sec.size() < 4) sec.push_back(0);
  return true;
}
// Codex #7: QSA の indexer の圧縮比。CUDA（kernels.cuh の IDX_CR）は 4 トークンを 1 塊に固定しているので、0（使わない）か 4 だけ
constexpr int INDEXER_CR = 4;
inline bool compress_ratio_ok(double r) { return r == 0 || r == INDEXER_CR; }

// ---------------------------------------------------------------- 本体: フォルダを開いて f を埋める
// build_mtp = false なら MTP（mtp.*）のテンソルを組み立てず、照合もしない（Codex #12: --draft 0 / 外部の --mtp のとき）
inline void open_dir(gguf::File& f, const std::string& dir, bool build_mtp = true) {
  Model& S = attach(f);
  S.dir = dir;
  const JV cfg = parse_file(dir + "/config.json");
  const JV* tcp = cfg.get("text_config"); if (!tcp) tcp = &cfg;
  const JV& tc = *tcp;
  auto num = [&](const char* k) -> double {
    const JV* v = tc.get(k);
    if (!v || v->t != 'd') { fprintf(stderr, "senkou: %s/config.json: text_config.%s is missing or not a number\n", dir.c_str(), k); exit(1); }
    return v->d;
  };
  auto num_or = [&](const char* k, double d) -> double { const JV* v = tc.get(k); return v && v->t == 'd' ? v->d : d; };
  S.S.open_dir(dir);
  // 量子化の記述（hf_quant_config.json）: routed experts が NVFP4 で group 16、PLE が FP8 であることだけ見る（無ければ safetensors の型で判断）
  const int64_t E_ = (int64_t)num("hidden_size"), NL = (int64_t)num("num_hidden_layers");
  const int64_t NMTP = (int64_t)num_or("mtp_num_hidden_layers", 0);
  const int64_t NHn = (int64_t)num("num_attention_heads"), NKVn = (int64_t)num("num_key_value_heads"), HDn = (int64_t)num("head_dim");
  const int64_t NE = (int64_t)num("num_experts"), TOPKn = (int64_t)num("num_experts_per_tok"), FFn = (int64_t)num("moe_intermediate_size");
  const int64_t SFF = (int64_t)num("shared_expert_intermediate_size");
  const int64_t HCn = (int64_t)num("hc_count"), LRn = (int64_t)num("hc_lowrank");
  const int64_t IH = (int64_t)num("indexer_n_heads"), ID = (int64_t)num("indexer_head_dim");
  const int NKHn = (int)num("linear_num_key_heads"), NVHn = (int)num("linear_num_value_heads");
  const int DSKn = (int)num("linear_key_head_dim"), DSVn = (int)num("linear_value_head_dim");
  const JV* rp = tc.get("rope_parameters");
  const double prf = rp && rp->get("partial_rotary_factor") ? rp->get("partial_rotary_factor")->d : num("partial_rotary_factor");
  const double theta = rp && rp->get("rope_theta") ? rp->get("rope_theta")->d : num("rope_theta");
  const std::string P = "qwen4exp.";
  f.str["general.architecture"] = "qwen4exp";
  f.num[P + "embedding_length"] = (double)E_;
  f.num[P + "block_count"] = (double)(NL + NMTP);
  f.num[P + "nextn_predict_layers"] = (double)NMTP;
  f.num[P + "hyper_connection.count"] = (double)HCn;
  f.num[P + "hyper_connection.low_rank"] = (double)LRn;
  f.num[P + "attention.head_count"] = (double)NHn;
  f.num[P + "attention.head_count_kv"] = (double)NKVn;
  f.num[P + "attention.key_length"] = (double)HDn;
  f.num[P + "rope.dimension_count"] = (double)(int64_t)llround(HDn * prf);
  f.num[P + "ssm.state_size"] = DSKn;
  f.num[P + "ssm.group_count"] = NKHn;
  f.num[P + "ssm.time_step_rank"] = NVHn;
  f.num[P + "ssm.conv_kernel"] = num("linear_conv_kernel_dim");
  f.num[P + "expert_count"] = (double)NE;
  f.num[P + "expert_used_count"] = (double)TOPKn;
  f.num[P + "expert_feed_forward_length"] = (double)FFn;
  f.num[P + "attention.indexer.head_count"] = (double)IH;
  f.num[P + "attention.indexer.key_length"] = (double)ID;
  f.num[P + "attention.indexer.top_k"] = num("indexer_budget");
  f.num[P + "ple.conv_kernel"] = num("ple_conv_kernel_size");
  f.num[P + "ple.ngram_size"] = num("ngram_size");
  f.num[P + "ple.heads_per_ngram"] = num("heads_per_ngram");
  f.num[P + "ple.eos_token_id"] = num("eos_token_id");
  f.num[P + "rope.freq_base"] = theta;
  if (DSKn != DSVn) { fprintf(stderr, "senkou: linear_key_head_dim %d != linear_value_head_dim %d\n", DSKn, DSVn); exit(1); }
  {
    std::vector<double> sec; std::string err;
    const JV* ms = rp ? rp->get("mrope_section") : nullptr;
    if (!ms) ms = tc.get("mrope_section");
    if (!mrope_sections(ms, sec, err)) { fprintf(stderr, "senkou: %s/config.json: %s\n", dir.c_str(), err.c_str()); exit(1); }
    f.arr[P + "rope.dimension_sections"] = sec;
  }
  {
    const JV* lt = tc.get("layer_types");
    if (!lt || (int64_t)lt->a.size() != NL) { fprintf(stderr, "senkou: config: layer_types must have %lld entries\n", (long long)NL); exit(1); }
    const double ratio = num("indexer_compress_ratio");
    if (!compress_ratio_ok(ratio)) { fprintf(stderr, "senkou: %s/config.json: indexer_compress_ratio = %g is not supported (senkou pools %d tokens per block; 0 or %d)\n", dir.c_str(), ratio, INDEXER_CR, INDEXER_CR); exit(1); }
    std::vector<double> cr;
    for (auto& x : lt->a) cr.push_back(x.s == "linear_attention" ? 0 : ratio);
    for (int64_t i = 0; i < NMTP; i++) cr.push_back(ratio);
    f.arr[P + "attention.compress_ratios"] = cr;
  }
  Builder B{f, S.S, NKHn, NVHn, DSKn, DSVn};
  const std::string LM = "model.language_model.";
  // 埋め込み・出力層・最後の hc
  B.bf16("token_embd.weight", LM + "embed_tokens.weight", E_, (int64_t)num("vocab_size"));
  B.bf16("output.weight", "lm_head.weight", E_, (int64_t)num("vocab_size"));
  B.norm("output_hc_norm.weight", LM + "hyper_connection_mixer.hc_norm.weight", HCn * E_);
  B.bf16("output_hc_down.weight", LM + "hyper_connection_mixer.input_mix_weight_down.weight", HCn * E_, LRn);
  B.bf16("output_hc_up.weight", LM + "hyper_connection_mixer.input_mix_weight_up.weight", LRn, HCn * E_);
  int ple_layer = -1;
  const char* exp_fmt = "?";
  const char* mtp_exp_fmt = "-";
  for (int64_t il = 0; il < NL; il++) {
    const std::string b = "blk." + std::to_string(il) + ".", h = LM + "layers." + std::to_string(il) + ".";
    B.hc(b, h, "attn", "attn", E_, HCn, LRn);
    B.hc(b, h, "ffn", "mlp", E_, HCn, LRn);
    if (S.S.has(h + "linear_attn.in_proj_qkv.weight")) B.gdn(b, h, E_);
    else B.attn(b, h, E_, NHn, NKVn, HDn, IH, ID);
    B.shared_mlp(b, h, E_, NE, SFF);
    exp_fmt = B.routed_experts(b, h, NE, FFn, E_);  // 0069
    if (S.S.has(h + "ple.key_proj.weight")) {
      if (ple_layer >= 0) { fprintf(stderr, "senkou: more than one PLE layer (%d, %lld)\n", ple_layer, (long long)il); exit(1); }
      ple_layer = (int)il;
      const int64_t HCDn = HCn * E_;
      B.bf16(b + "ple_key.weight", h + "ple.key_proj.weight", E_, HCDn);
      B.bf16(b + "ple_value.weight", h + "ple.value_proj.weight", E_, E_);
      B.norm(b + "ple_norm_key.weight", h + "ple.norm_key.weight", HCDn);
      B.norm(b + "ple_norm_query.weight", h + "ple.norm_query.weight", HCDn);
      B.norm(b + "ple_norm_conv.weight", h + "ple.norm_conv.weight", HCDn);
      const int64_t pk = (int64_t)num("ple_conv_kernel_size");
      B.bf16_vec(b + "ple_conv1d.weight", h + "ple.conv1d.weight", {HCDn, 1, pk}, {pk, HCDn});
      // n-gram 表（FP8 の 128 枚）と hash の定数
      const std::string pe = h + "ple.ple_embedding.";
      const double npd = num("split_ngram_parts");
      if (!(npd >= 1 && npd <= 65536 && npd == std::floor(npd))) { fprintf(stderr, "senkou: config: split_ngram_parts = %g is out of range\n", npd); exit(1); }
      const int nparts = (int)npd;
      PleFp8& T = S.ple;
      T.parts.clear();
      for (int s = 0; s < nparts; s++) {
        const sts::Tensor& t = S.S.get(pe + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
        // 0069: F8_E4M3（RadixArk / 公式 FP8）か BF16（公式 BF16）。全シャードで同じ型
        const int esz = t.dtype == "F8_E4M3" ? 1 : t.dtype == "BF16" ? 2 : 0;
        if (esz == 0 || t.shape.size() != 2) { fprintf(stderr, "senkou: %s: expected F8_E4M3 or BF16 [rows, dim]\n", t.name.c_str()); exit(1); }
        if (s == 0) T.esz = esz;
        if (esz != T.esz) { fprintf(stderr, "senkou: %s: shard dtypes differ\n", t.name.c_str()); exit(1); }
        // Codex #5: シャードの行数と幅は正（rows_per = 0 だと row() が 0 で割る）
        if (t.shape[0] < 1 || t.shape[1] < 1 || t.shape[1] > 65536) { fprintf(stderr, "senkou: %s: shard shape [%lld, %lld] must be positive\n", t.name.c_str(), (long long)t.shape[0], (long long)t.shape[1]); exit(1); }
        if (s == 0) { T.rows_per = t.shape[0]; T.dim = (int)t.shape[1]; }
        if (t.shape[0] != T.rows_per || t.shape[1] != T.dim) { fprintf(stderr, "senkou: %s: shard shapes differ\n", t.name.c_str()); exit(1); }
        T.parts.push_back(t.data);
      }
      if (T.esz == 1) {  // FP8: 値 = fp8·weight_scale（0069: weight_scale は F32 [1] でも BF16 [1] でも）
        T.scale = read_scalar_scale(S.S.get(pe + "ngram_embedding.weight_scale"));
        if (!(std::isfinite(T.scale) && T.scale > 0)) { fprintf(stderr, "senkou: %sngram_embedding.weight_scale = %g (must be finite and > 0)\n", pe.c_str(), T.scale); exit(1); }
        for (int i = 0; i < 256; i++) T.lut[i] = fp8e4m3_f((uint8_t)i) * T.scale;
      } else {  // 0069: BF16 の表は倍率なし（weight_scale があれば 1 であること）
        T.scale = 1.f;
        if (S.S.has(pe + "ngram_embedding.weight_scale")) {
          const float sc = read_scalar_scale(S.S.get(pe + "ngram_embedding.weight_scale"));
          if (sc != 1.f) { fprintf(stderr, "senkou: %sngram_embedding.weight_scale = %g with a BF16 table (senkou expects none or 1)\n", pe.c_str(), sc); exit(1); }
        }
      }
      // Codex #5: 全行数とバイト数を溢れなしに（行番号は 64 bit のまま引く）
      int64_t total_rows; uint64_t total_bytes;
      if (__builtin_mul_overflow(T.rows_per, (int64_t)nparts, &total_rows) || __builtin_mul_overflow((uint64_t)total_rows, (uint64_t)T.row_bytes(), &total_bytes)) {
        fprintf(stderr, "senkou: %s: PLE table size overflows\n", pe.c_str()); exit(1);
      }
      gguf::Tensor& g = B.add("per_layer_token_embd.weight", GT_FP8_PLE, {T.dim, total_rows});
      g.nbytes = total_bytes;
      f.num[P + "embedding_length_per_layer_input"] = T.dim;
      auto i64 = [&](const char* k, int64_t n) {
        const sts::Tensor& t = B.need(pe + k, "I64", {n});
        std::vector<uint64_t> v(n);
        memcpy(v.data(), t.data, n * 8);
        return v;
      };
      const int64_t ng = (int64_t)num("ngram_size"), nh = (ng - 1) * (int64_t)num("heads_per_ngram");
      f.arr_u64[P + "ple.layer_multipliers"] = i64("layer_multipliers", ng);
      f.arr_u64[P + "ple.head_offsets"] = i64("ngram_heads_offsets", nh);
      f.arr_u64[P + "ple.head_vocab_sizes"] = i64("ngram_heads_vocab_sizes", nh);
    }
  }
  if (ple_layer < 0) { fprintf(stderr, "senkou: %s: no PLE layer (layers.N.ple.key_proj.weight)\n", dir.c_str()); exit(1); }
  // MTP（mtp.* → blk.NL）
  if (build_mtp && NMTP == 1 && S.S.has("mtp.fc_embedding.weight")) {
    const std::string b = "blk." + std::to_string(NL) + ".", h = "mtp.layers.0.";
    B.hc(b, h, "attn", "attn", E_, HCn, LRn);
    B.hc(b, h, "ffn", "mlp", E_, HCn, LRn);
    B.attn(b, h, E_, NHn, NKVn, HDn, IH, ID);
    B.shared_mlp(b, h, E_, NE, SFF);
    mtp_exp_fmt = B.routed_experts(b, h, NE, FFn, E_);  // 0069: RadixArk は BF16 の融合、公式 FP8 はエキスパートごとの FP8
    B.eh_proj(b + "nextn.eh_proj.weight", "mtp.fc_embedding.weight", "mtp.fc_hidden.weight", E_);
    B.norm(b + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", E_);
    B.norm(b + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", HCn * E_);
    B.norm(b + "nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", HCn * E_);
    B.bf16(b + "nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", HCn * E_, LRn);
    B.bf16(b + "nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", LRn, HCn * E_);
  } else {
    f.num[P + "nextn_predict_layers"] = 0;
    f.num[P + "block_count"] = (double)NL;
  }
  // 語彙
  int eos = -1;
  load_vocab(f, dir, (int)num("vocab_size"), eos);
  if (eos >= 0) f.num["tokenizer.ggml.eos_token_id"] = eos;
  fprintf(stderr, "senkou: HF %s: %zu safetensors, %zu tensors -> %zu GGUF-named tensors, experts %s (MTP %s), PLE layer %d (%s, %zu parts x %lld rows, scale %g)\n",
          dir.c_str(), S.S.maps.size(), S.S.t.size(), f.tensors.size(), exp_fmt, mtp_exp_fmt, ple_layer, S.ple.esz == 2 ? "BF16" : "FP8",
          S.ple.parts.size(), (long long)S.ple.rows_per, S.ple.scale);
}

// gguf::Tensor の中身（mmap か、fill で作ったもの）。keep が作業域
inline const uint8_t* data_of(const gguf::Tensor& t, std::vector<uint8_t>& keep) {
  if (t.data) return t.data;
  if (!t.fill) { fprintf(stderr, "senkou: tensor %s has no data\n", t.name.c_str()); exit(1); }
  keep.resize(t.nbytes);
  (*t.fill)(keep.data());
  return keep.data();
}

}  // namespace hf
}  // namespace senkou
