// 0062: prefix cache の入れ物（ホストだけ。GPU の状態との写しは serve.hpp）。
//   1 段目: RAM の LRU（上限 --prefix-ram-mb。溢れたものは 2 段目へ書く）
//   2 段目: NVMe の O_DIRECT のファイル（上限 --prefix-ssd-mb。古いものから消す）
// 1 件 = 塊（blob）: [ヘッダ 4096 B][トークン列 n_tok·4 を 4 KiB に切り上げ][状態の本体][4 KiB への詰め物]。
// 塊は posix_memalign(4096) の領域で、大きさも 4 KiB の倍数なので、そのまま O_DIRECT で読み書きできる
// （ページキャッシュを通さないので、mmap した PLE の表（20〜28 GB）を追い出さない）。
// 読むときは magic・版・形の印（モデルと設定のハッシュ）・大きさ・本体の大きさ（モデルが決める snap_bytes(n_tok)）・チェックサム・
// トークン列を確かめ、どれかが違えば使わない。
// Codex 0062:
//   #5  ヘッダの位置と長さは、溢れを確かめる演算でファイルの大きさと比べてから使う（ハッシュや n_tok の int への変換の前）
//   #6  本体の大きさはモデルの決める値（payload_of(n_tok)）と完全に一致しなければ、目録にも GPU への写しにも使わない
//   #9  2 段目のフォルダは O_DIRECTORY | O_NOFOLLOW で開いた fd に対して openat / renameat / unlinkat。一時ファイルは
//       O_CREAT | O_EXCL | O_NOFOLLOW の一意な名前（O_DIRECT の確かめも同じ）。フォルダが自分のものでないか、ほかの人が書けるなら使わない
//   #13 読み込みは EINTR をやり直し、O_DIRECT の短い転送や I/O の失敗は「一時的」として消さない。消すのは中身が壊れていると確かめたときだけ
//   #14 RAM に入れない（--prefix-ram-mb 0 など）SSD の当たりは、呼び手に所有（Hit::owned）を渡し、GPU へ写した後すぐ放す
//   #12 塊は variant（prefill の attention の経路など、同じトークン列でも値が変わる条件）ごとに別の鍵
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <dirent.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <iterator>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace senkou {
namespace pfx {

constexpr size_t ALIGN = 4096;
constexpr char MAGIC[8] = {'S', 'N', 'K', 'P', 'F', 'X', '0', '1'};
constexpr uint32_t VERSION = 2;  // 2: pad0 → variant（Codex #12）
inline size_t align_up(size_t n) { return (n + ALIGN - 1) & ~(ALIGN - 1); }
// 溢れを確かめる版
inline bool add_ok(uint64_t a, uint64_t b, uint64_t* r) { return !__builtin_add_overflow(a, b, r); }
inline bool align_up_ok(uint64_t n, uint64_t* r) { uint64_t t; if (!add_ok(n, ALIGN - 1, &t)) return false; *r = t & ~(uint64_t)(ALIGN - 1); return true; }

// 64 bit のハッシュ（xxhash64 の round を 4 本並べる。整列した 8 B 単位、端数はバイトで）
inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t hash64(const void* p, size_t n, uint64_t seed = 0) {
  constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull;
  const uint8_t* b = (const uint8_t*)p;
  uint64_t h[4] = {seed + P1 + P2, seed + P2, seed, seed - P1};
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (int k = 0; k < 4; k++) { uint64_t w; memcpy(&w, b + i + 8 * k, 8); h[k] = rotl(h[k] + w * P2, 31) * P1; }
  uint64_t r = rotl(h[0], 1) + rotl(h[1], 7) + rotl(h[2], 12) + rotl(h[3], 18) + (uint64_t)n;
  for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, b + i, 8); r ^= rotl(w * P2, 31) * P1; r = rotl(r, 27) * P1 + P3; }
  for (; i < n; i++) { r ^= b[i] * 0x27D4EB2F165667C5ull; r = rotl(r, 11) * P1; }
  r ^= r >> 33; r *= P2; r ^= r >> 29; r *= P3; r ^= r >> 32;
  return r;
}
// トークン列の先頭 n 個の鍵（形の印と variant を混ぜる）
inline uint64_t prefix_key(const int* tok, int n, uint64_t sig, uint32_t variant = 0) {
  return hash64(tok, (size_t)n * 4, sig ^ ((uint64_t)n << 32) ^ ((uint64_t)variant * 0x9E3779B97F4A7C15ull));
}

struct Header {
  char magic[8];
  uint32_t version, hdr_bytes;
  uint64_t sig;           // モデル・設定の印
  uint64_t key;           // prefix_key(tok, n_tok, sig, variant)
  uint32_t n_tok, variant;
  uint64_t tok_off, payload_off, payload_bytes, total_bytes;
  uint64_t checksum;      // [tok_off, payload_off + payload_bytes) のハッシュ
};
static_assert(sizeof(Header) <= ALIGN, "header");
// n_tok 個のトークンの塊が持つべき本体の大きさ（モデルが決める。serve の snap_bytes）。空なら確かめない（単体試験だけ）
using PayloadFn = std::function<uint64_t(uint32_t)>;

// 単体試験の差し込み口: O_DIRECT の pread（EINTR・短い転送・I/O の失敗を作る）
using PreadFn = ssize_t (*)(int, void*, size_t, off_t);
inline PreadFn& pread_fn() { static PreadFn f = ::pread; return f; }

// 4 KiB に整列した領域（posix_memalign）。n_live は生きている塊の数（単体試験で一時の塊が放されたことを確かめる）
struct Blob {
  uint8_t* p = nullptr; size_t bytes = 0;
  static std::atomic<long>& n_live() { static std::atomic<long> n{0}; return n; }
  Blob() = default;
  Blob(const Blob&) = delete; Blob& operator=(const Blob&) = delete;
  ~Blob() { release(); }
  void release() { if (p) { free(p); n_live()--; } p = nullptr; bytes = 0; }
  bool alloc(size_t n) {
    release();
    uint64_t a; if (!align_up_ok(n, &a) || a == 0) return false;
    void* q = nullptr;
    if (posix_memalign(&q, ALIGN, (size_t)a) != 0) return false;
    p = (uint8_t*)q; bytes = (size_t)a; n_live()++;
    return true;
  }
  Header& hdr() { return *(Header*)p; }
  const Header& hdr() const { return *(const Header*)p; }
  const int* tokens() const { return (const int*)(p + hdr().tok_off); }
  uint8_t* payload() { return p + hdr().payload_off; }
  const uint8_t* payload() const { return p + hdr().payload_off; }
};
// 塊を作る（ヘッダとトークン列を書き、本体の場所を空けておく。本体を書いた後で seal でチェックサムを入れる）
inline std::unique_ptr<Blob> make_blob(const int* tok, int n_tok, size_t payload_bytes, uint64_t sig, uint32_t variant = 0) {
  if (n_tok <= 0 || n_tok > INT_MAX / 4) return nullptr;
  auto b = std::make_unique<Blob>();
  const size_t tok_off = ALIGN, payload_off = tok_off + align_up((size_t)n_tok * 4);
  uint64_t end, total;
  if (!add_ok(payload_off, payload_bytes, &end) || !align_up_ok(end, &total)) return nullptr;
  if (!b->alloc((size_t)total)) return nullptr;
  memset(b->p, 0, payload_off);
  memset(b->p + payload_off + payload_bytes, 0, total - payload_off - payload_bytes);
  Header& h = b->hdr();
  memcpy(h.magic, MAGIC, 8); h.version = VERSION; h.hdr_bytes = (uint32_t)ALIGN;
  h.sig = sig; h.key = prefix_key(tok, n_tok, sig, variant); h.n_tok = (uint32_t)n_tok; h.variant = variant;
  h.tok_off = tok_off; h.payload_off = payload_off; h.payload_bytes = payload_bytes; h.total_bytes = total;
  memcpy(b->p + tok_off, tok, (size_t)n_tok * 4);
  return b;
}
// header_ok を通ったヘッダにだけ使う
inline uint64_t blob_checksum(const Blob& b) {
  const Header& h = b.hdr();
  return hash64(b.p + h.tok_off, h.payload_off + h.payload_bytes - h.tok_off, h.key);
}
inline void seal(Blob& b) { b.hdr().checksum = blob_checksum(b); }
// ヘッダの形と大きさ。file_bytes はファイル（または領域）の実際の大きさで、total_bytes と完全に一致しなければならない。
// 位置と長さは溢れを確かめて計算する（Codex #5）。want があれば本体の大きさが want(n_tok) と一致しなければならない（Codex #6）
inline bool header_ok(const Header& h, uint64_t sig, uint64_t file_bytes, const char** why, const PayloadFn& want = PayloadFn()) {
  if (memcmp(h.magic, MAGIC, 8) != 0) { *why = "magic"; return false; }
  if (h.version != VERSION || h.hdr_bytes != ALIGN) { *why = "version"; return false; }
  if (h.sig != sig) { *why = "model/config signature"; return false; }
  if (h.n_tok == 0 || h.n_tok > (uint32_t)(INT_MAX / 4)) { *why = "layout (n_tok)"; return false; }
  uint64_t tok_end, end, total;
  if (h.tok_off != ALIGN || !align_up_ok((uint64_t)h.n_tok * 4, &tok_end) || !add_ok(h.tok_off, tok_end, &tok_end) || h.payload_off != tok_end ||
      !add_ok(h.payload_off, h.payload_bytes, &end) || !align_up_ok(end, &total) || h.total_bytes != total) { *why = "layout"; return false; }
  if (file_bytes != h.total_bytes) { *why = "size"; return false; }
  if (want && want(h.n_tok) != h.payload_bytes) { *why = "payload size (other model/config)"; return false; }
  return true;
}
// 全体の確認（ヘッダ・チェックサム・鍵 = トークン列のハッシュ）
inline bool blob_ok(const Blob& b, uint64_t sig, const char** why, const PayloadFn& want = PayloadFn()) {
  if (!b.p || b.bytes < ALIGN) { *why = "empty"; return false; }
  const Header& h = b.hdr();
  if (!header_ok(h, sig, b.bytes, why, want)) return false;
  if (blob_checksum(b) != h.checksum) { *why = "checksum"; return false; }
  if (prefix_key(b.tokens(), (int)h.n_tok, sig, h.variant) != h.key) { *why = "key"; return false; }
  return true;
}

// ---------------------------------------------------------------- フォルダと一時ファイル（Codex #9）
// 途中のフォルダも作る（mkdir -p）。すでにあれば何もしない
inline void mkdir_p(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); i++)
    if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0700);
}
// 最後の要素が symlink でないフォルダを開く。自分のもので、group / other が書けないことも確かめる。失敗は −1 と理由
inline int open_dir_safe(const std::string& dir, std::string* why) {
  const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) { if (why) *why = std::string("open: ") + strerror(errno); return -1; }
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) { if (why) *why = "not a directory"; close(fd); return -1; }
  if (st.st_uid != geteuid()) { if (why) *why = "directory is owned by another user"; close(fd); return -1; }
  if (st.st_mode & (S_IWGRP | S_IWOTH)) { if (why) *why = "directory is writable by group/other"; close(fd); return -1; }
  return fd;
}
// 一意な一時ファイルを O_CREAT | O_EXCL | O_NOFOLLOW で作る（名前は *name に）。失敗は −1
inline int create_tmp_at(int dfd, const std::string& base, int extra_flags, std::string* name) {
  static std::atomic<uint64_t> ctr{0};
  for (int tries = 0; tries < 16; tries++) {
    timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    const uint64_t r = hash64(&ts, sizeof ts, ((uint64_t)getpid() << 32) ^ ctr.fetch_add(1));
    char nm[96]; snprintf(nm, sizeof nm, ".%s.tmp.%d.%016llx", base.c_str(), (int)getpid(), (unsigned long long)r);
    const int fd = openat(dfd, nm, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC | extra_flags, 0600);
    if (fd >= 0) { *name = nm; return fd; }
    if (errno != EEXIST) return -1;
  }
  errno = EEXIST;
  return -1;
}
// fd のフォルダに O_DIRECT のファイルを作れるか（tmpfs などは EINVAL）
inline bool direct_supported_at(int dfd) {
  std::string nm;
  const int fd = create_tmp_at(dfd, "odirect-probe", O_DIRECT, &nm);
  if (fd < 0) return false;
  const int fl = fcntl(fd, F_GETFL);
  close(fd); unlinkat(dfd, nm.c_str(), 0);
  return fl >= 0 && (fl & O_DIRECT);
}
inline bool direct_supported(const std::string& dir) {
  const int dfd = open_dir_safe(dir, nullptr);
  if (dfd < 0) return false;
  const bool ok = direct_supported_at(dfd);
  close(dfd);
  return ok;
}

// ---------------------------------------------------------------- O_DIRECT の読み書き
// 書く: 一意な一時ファイル（O_EXCL | O_NOFOLLOW | O_DIRECT）→ fdatasync → renameat（途中で落ちても壊れたファイルを残さない）
inline bool write_direct_at(int dfd, const std::string& name, const Blob& b, std::string* err) {
  std::string tmp;
  const int fd = create_tmp_at(dfd, name, O_DIRECT, &tmp);
  if (fd < 0) { if (err) *err = "create temp for " + name + ": " + strerror(errno); return false; }
  const size_t n = b.hdr().total_bytes;
  size_t off = 0;
  bool ok = true;
  while (off < n) {
    const ssize_t w = pwrite(fd, b.p + off, std::min<size_t>(n - off, (size_t)1 << 30), (off_t)off);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) { if (err) *err = std::string("pwrite: ") + (w == 0 ? "no progress" : strerror(errno)); ok = false; break; }
    off += (size_t)w;
    if (off < n && off % ALIGN != 0) { if (err) *err = "pwrite: short unaligned O_DIRECT transfer"; ok = false; break; }
  }
  if (ok && fdatasync(fd) != 0) { if (err) *err = std::string("fdatasync: ") + strerror(errno); ok = false; }
  close(fd);
  if (ok && renameat(dfd, tmp.c_str(), dfd, name.c_str()) != 0) { if (err) *err = std::string("rename: ") + strerror(errno); ok = false; }
  if (!ok) unlinkat(dfd, tmp.c_str(), 0);  // 自分で O_EXCL で作った一時ファイルだけ
  return ok;
}
// ヘッダだけ（起動時の目録づくり）。通常のファイルでなければ false
inline bool read_header_at(int dfd, const std::string& name, Header* out, uint64_t* file_bytes) {
  const int fd = openat(dfd, name.c_str(), O_RDONLY | O_DIRECT | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st; if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)ALIGN) { close(fd); return false; }
  void* q = nullptr; if (posix_memalign(&q, ALIGN, ALIGN) != 0) { close(fd); return false; }
  ssize_t r;
  do r = pread_fn()(fd, q, ALIGN, 0); while (r < 0 && errno == EINTR);
  close(fd);
  const bool ok = r == (ssize_t)ALIGN;
  if (ok) memcpy(out, q, sizeof(Header));
  free(q);
  *file_bytes = (uint64_t)st.st_size;
  return ok;
}
// 読んだ結果: OK、MISSING（無い）、IO（一時的な失敗。消さない）、BAD（中身が壊れている・違う。消してよい）
enum class Rd { OK, MISSING, IO, BAD };
inline const char* rd_name(Rd r) { return r == Rd::OK ? "ok" : r == Rd::MISSING ? "missing" : r == Rd::IO ? "io" : "bad"; }
// 全体を O_DIRECT で読み、確かめる。ヘッダを先に読んで大きさを確かめてから全体の領域を取る
inline std::unique_ptr<Blob> read_direct_at(int dfd, const std::string& name, uint64_t sig, const PayloadFn& want, Rd* res, std::string* err) {
  auto fail = [&](Rd r, const std::string& m) -> std::unique_ptr<Blob> { *res = r; if (err) *err = m; return nullptr; };
  const int fd = openat(dfd, name.c_str(), O_RDONLY | O_DIRECT | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    const int e = errno;
    if (e == ENOENT) return fail(Rd::MISSING, "open: missing");
    if (e == ELOOP) return fail(Rd::BAD, "open: symlink");
    return fail(Rd::IO, std::string("open: ") + strerror(e));
  }
  struct Closer { int fd; ~Closer() { close(fd); } } cl{fd};
  struct stat st;
  if (fstat(fd, &st) != 0) return fail(Rd::IO, std::string("fstat: ") + strerror(errno));
  if (!S_ISREG(st.st_mode)) return fail(Rd::BAD, "not a regular file");
  if (st.st_size < (off_t)ALIGN || st.st_size % ALIGN != 0) return fail(Rd::BAD, "size");
  const size_t n = (size_t)st.st_size;
  auto b = std::make_unique<Blob>();
  // 1) ヘッダ（4 KiB）
  {
    Blob h; if (!h.alloc(ALIGN)) return fail(Rd::IO, "alloc");
    ssize_t r;
    do r = pread_fn()(fd, h.p, ALIGN, 0); while (r < 0 && errno == EINTR);
    if (r < 0) return fail(Rd::IO, std::string("pread: ") + strerror(errno));
    if (r != (ssize_t)ALIGN) return fail(Rd::IO, "pread: short header");
    const char* why = "";
    if (!header_ok(h.hdr(), sig, n, &why, want)) return fail(Rd::BAD, std::string("invalid: ") + why);
  }
  // 2) 全体
  if (!b->alloc(n)) return fail(Rd::IO, "alloc");
  size_t off = 0;
  while (off < n) {
    const ssize_t r = pread_fn()(fd, b->p + off, std::min<size_t>(n - off, (size_t)1 << 30), (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) return fail(Rd::IO, std::string("pread: ") + strerror(errno));
    if (r == 0) return fail(Rd::IO, "pread: eof (file changed while reading)");
    off += (size_t)r;
    if (off < n && off % ALIGN != 0) return fail(Rd::IO, "pread: short unaligned O_DIRECT transfer");
  }
  const char* why = "";
  if (!blob_ok(*b, sig, &why, want)) return fail(Rd::BAD, std::string("invalid: ") + why);
  *res = Rd::OK;
  return b;
}
// パスで呼ぶ版（単体試験用）。フォルダを open_dir_safe で開いて *_at を呼ぶ
inline std::string dir_of(const std::string& p) { const size_t s = p.rfind('/'); return s == std::string::npos ? "." : (s == 0 ? "/" : p.substr(0, s)); }
inline std::string base_of(const std::string& p) { const size_t s = p.rfind('/'); return s == std::string::npos ? p : p.substr(s + 1); }
inline bool write_direct(const std::string& path, const Blob& b, std::string* err) {
  std::string why;
  const int dfd = open_dir_safe(dir_of(path), &why);
  if (dfd < 0) { if (err) *err = "cache dir: " + why; return false; }
  const bool ok = write_direct_at(dfd, base_of(path), b, err);
  close(dfd);
  return ok;
}
inline std::unique_ptr<Blob> read_direct(const std::string& path, uint64_t sig, std::string* err, const PayloadFn& want = PayloadFn(), Rd* res = nullptr) {
  Rd r0; Rd* rr = res ? res : &r0;
  std::string why;
  const int dfd = open_dir_safe(dir_of(path), &why);
  if (dfd < 0) { *rr = Rd::IO; if (err) *err = "cache dir: " + why; return nullptr; }
  auto b = read_direct_at(dfd, base_of(path), sig, want, rr, err);
  close(dfd);
  return b;
}

// ---------------------------------------------------------------- 2 段の入れ物
struct Stats { long ram_hits = 0, ssd_hits = 0, misses = 0, tokens_reused = 0, saved = 0, spilled = 0, ssd_writes = 0, ssd_bad = 0, ssd_io_err = 0, ssd_evicted = 0, ram_evicted = 0; };
// lookup の結果。blob は RAM の塊（次に Cache を変えるまで有効）か、owned の塊（呼び手のもの。写した後で放す）
struct Hit {
  int L = 0, tier = 0;  // 長さ（外れは 0）、段（1 = RAM、2 = SSD）
  const Blob* blob = nullptr;
  std::unique_ptr<Blob> owned;
};
class Cache {
 public:
  uint64_t sig = 0;
  size_t ram_cap = 0, ssd_cap = 0;  // バイト
  std::string ssd_dir;              // 空なら 2 段目なし
  PayloadFn payload_of;             // n_tok → 本体の大きさ（serve の snap_bytes）
  Stats st;
  size_t ram_used = 0, ssd_used = 0;
  bool verbose = true;
  bool promote = true;              // 2 段目で当たったものを 1 段目へ上げる
  Cache() = default;
  Cache(const Cache&) = delete; Cache& operator=(const Cache&) = delete;
  ~Cache() { if (dfd >= 0) close(dfd); }

  // 起動時: 2 段目のフォルダの *.senkoupfx を目録に（印・本体の大きさの違うものは無視。消さない）
  void open_ssd() {
    if (ssd_dir.empty()) return;
    mkdir_p(ssd_dir);
    std::string why;
    dfd = open_dir_safe(ssd_dir, &why);
    if (dfd < 0) { fprintf(stderr, "senkou: prefix cache: %s: %s; tier 2 disabled\n", ssd_dir.c_str(), why.c_str()); ssd_dir.clear(); return; }
    if (!direct_supported_at(dfd)) {
      fprintf(stderr, "senkou: prefix cache: O_DIRECT is not supported in %s; tier 2 disabled\n", ssd_dir.c_str());
      close(dfd); dfd = -1; ssd_dir.clear(); return;
    }
    const int dd = dup(dfd);
    DIR* d = dd >= 0 ? fdopendir(dd) : nullptr;
    if (!d) { if (dd >= 0) close(dd); return; }
    int n = 0, skip = 0;
    while (dirent* e = readdir(d)) {
      const std::string nm = e->d_name;
      if (nm.size() < 11 || nm[0] == '.' || nm.compare(nm.size() - 10, 10, ".senkoupfx") != 0) continue;
      Header h; uint64_t fb = 0; const char* why2 = "";
      if (!read_header_at(dfd, nm, &h, &fb) || !header_ok(h, sig, fb, &why2, payload_of) || ssd_idx.count(h.key)) { skip++; continue; }
      ssd_lru.push_front(SsdEnt{h.key, (int)h.n_tok, nm, (size_t)h.total_bytes});
      ssd_idx[h.key] = ssd_lru.begin(); ssd_used += h.total_bytes; n++;
    }
    closedir(d);
    if (verbose) fprintf(stderr, "senkou: prefix cache tier 2 %s: %d entries (%.1f MB), %d skipped (other model/config)\n", ssd_dir.c_str(), n, ssd_used / 1e6, skip);
    ssd_trim(0);
  }
  // 長さの候補（blk の倍数、≤ max_len）を長い順に見て、最初に当たったもの。tok は要求のプロンプト
  Hit lookup(const std::vector<int>& tok, int blk, int max_len, uint32_t variant = 0) {
    Hit hit;
    if (blk <= 0) return hit;
    max_len = std::min(max_len, (int)tok.size());
    for (int L = (max_len / blk) * blk; L >= blk; L -= blk) {
      const uint64_t k = prefix_key(tok.data(), L, sig, variant);
      auto it = ram_idx.find(k);
      if (it != ram_idx.end() && same_tokens(*it->second.blob, tok, L, variant)) {
        ram_lru.splice(ram_lru.begin(), ram_lru, it->second.it);
        st.ram_hits++; st.tokens_reused += L; hit.L = L; hit.tier = 1; hit.blob = it->second.blob.get(); return hit;
      }
      auto js = ssd_idx.find(k);
      if (js != ssd_idx.end() && dfd >= 0) {
        std::string err; Rd rs = Rd::IO;
        auto b = read_direct_at(dfd, js->second->name, sig, payload_of, &rs, &err);
        if (!b) {
          if (verbose) fprintf(stderr, "senkou: prefix cache: %s %s (%s)\n", rs == Rd::BAD ? "dropping" : rs == Rd::MISSING ? "forgetting" : "skipping",
                               js->second->name.c_str(), err.c_str());
          if (rs == Rd::BAD) { st.ssd_bad++; ssd_drop(js->second, true); }   // 壊れていると確かめた: 消す
          else if (rs == Rd::MISSING) ssd_drop(js->second, false);          // 無い: 目録から外すだけ
          else st.ssd_io_err++;                                              // 一時的: 残す
          continue;
        }
        if (!same_tokens(*b, tok, L, variant)) continue;  // 鍵の衝突（塊は正しい。残す）
        ssd_lru.splice(ssd_lru.begin(), ssd_lru, js->second);
        st.ssd_hits++; st.tokens_reused += L; hit.L = L; hit.tier = 2;
        if (promote && b->hdr().total_bytes <= ram_cap && !ram_idx.count(k)) {
          put_ram(std::move(b));  // 次は RAM で当たる（押し出された RAM だけの塊は SSD へ書く）
          auto r = ram_idx.find(k);
          if (r != ram_idx.end()) { hit.blob = r->second.blob.get(); return hit; }
          return Hit{};  // 起きないはず（put_ram は入る大きさなら必ず入れる）
        }
        hit.owned = std::move(b); hit.blob = hit.owned.get();  // RAM に入れない: 呼び手が持ち、写した後で放す
        return hit;
      }
    }
    st.misses++;
    return hit;
  }
  bool has(const int* tok, int L, uint32_t variant = 0) const {
    const uint64_t k = prefix_key(tok, L, sig, variant);
    return ram_idx.count(k) || ssd_idx.count(k);
  }
  // 新しい塊を 1 段目へ（溢れたものは 2 段目へ書く）
  void put(std::unique_ptr<Blob> b) { st.saved++; put_ram(std::move(b)); }
  size_t ram_entries() const { return ram_lru.size(); }
  size_t ssd_entries() const { return ssd_lru.size(); }
  void drop_ram_all() {  // 試験・計測用: 1 段目を空にする（2 段目へは書かない）
    ram_idx.clear(); ram_lru.clear(); ram_used = 0;
  }
  // 2 段目へ今ある 1 段目を全部書く（計測: SSD から読む場合を作る）
  void flush_to_ssd() { for (auto& k : ram_lru) spill(*ram_idx[k].blob); }

 private:
  int dfd = -1;  // 2 段目のフォルダ（O_DIRECTORY | O_NOFOLLOW）
  struct RamEnt { std::unique_ptr<Blob> blob; std::list<uint64_t>::iterator it; };
  std::list<uint64_t> ram_lru;  // 先頭が新しい
  std::unordered_map<uint64_t, RamEnt> ram_idx;
  struct SsdEnt { uint64_t key; int n_tok; std::string name; size_t bytes; };
  std::list<SsdEnt> ssd_lru;
  std::unordered_map<uint64_t, std::list<SsdEnt>::iterator> ssd_idx;

  static bool same_tokens(const Blob& b, const std::vector<int>& tok, int L, uint32_t variant) {
    return (int)b.hdr().n_tok == L && b.hdr().variant == variant && (int)tok.size() >= L && memcmp(b.tokens(), tok.data(), (size_t)L * 4) == 0;
  }
  static std::string name_of(uint64_t k) { char nm[64]; snprintf(nm, sizeof nm, "%016llx.senkoupfx", (unsigned long long)k); return nm; }
  // 押し出したものは 2 段目へ書く（spill は 2 段目にすでにあるものを書き直さない。SSD から上げた塊を押し出しても書かない）
  void put_ram(std::unique_ptr<Blob> b) {
    const uint64_t k = b->hdr().key;
    const size_t n = b->hdr().total_bytes;
    if (ram_idx.count(k)) return;
    if (n > ram_cap) { spill(*b); return; }  // 1 段目に入らない大きさは直接 2 段目へ
    while (ram_used + n > ram_cap && !ram_lru.empty()) {
      const uint64_t old = ram_lru.back();
      auto it = ram_idx.find(old);
      spill(*it->second.blob);
      ram_used -= it->second.blob->hdr().total_bytes;
      ram_idx.erase(it); ram_lru.pop_back(); st.ram_evicted++;
    }
    ram_lru.push_front(k);
    ram_used += n;
    ram_idx[k] = RamEnt{std::move(b), ram_lru.begin()};
  }
  void spill(const Blob& b) {
    if (ssd_dir.empty() || ssd_cap == 0 || dfd < 0) return;
    const Header& h = b.hdr();
    if (ssd_idx.count(h.key) || h.total_bytes > ssd_cap) return;
    ssd_trim(h.total_bytes);
    const std::string nm = name_of(h.key);
    std::string err;
    if (!write_direct_at(dfd, nm, b, &err)) { fprintf(stderr, "senkou: prefix cache: write %s/%s failed: %s\n", ssd_dir.c_str(), nm.c_str(), err.c_str()); return; }
    ssd_lru.push_front(SsdEnt{h.key, (int)h.n_tok, nm, (size_t)h.total_bytes});
    ssd_idx[h.key] = ssd_lru.begin(); ssd_used += h.total_bytes;
    st.spilled++; st.ssd_writes++;
  }
  void ssd_drop(std::list<SsdEnt>::iterator it, bool del) {
    if (del && dfd >= 0) unlinkat(dfd, it->name.c_str(), 0);
    ssd_used -= it->bytes; ssd_idx.erase(it->key); ssd_lru.erase(it);
  }
  void ssd_trim(size_t need) {
    while (!ssd_lru.empty() && ssd_used + need > ssd_cap) { ssd_drop(std::prev(ssd_lru.end()), true); st.ssd_evicted++; }
  }
};

}  // namespace pfx
}  // namespace senkou
