// 0062: serve の GPU に依存しない部分（小さな JSON、サンプリング、Unix ソケットの IPC）。serve.hpp が include し、senkou_test も直接試す。
//
// IPC（Codex 0062 #3 #4 #8 #10）
//   - 接続ごとに単調増加の conn_id（uint64）。要求・送信・取り消しは conn_id で照合する（fd の番号は閉じた後に別の接続へ使い回される）
//   - 書き込みは接続ごとの送信キュー（上限 max_out。超えた遅い接続は切る）。ソケットは非ブロッキングで、GPU のスレッドは
//     キューへ足して非ブロッキングの send を 1 回試すだけ。残りは IO のスレッドが POLLOUT で流す（ブロックする I/O の間に mutex を持たない）
//   - 読み込みは 1 行（1 要求）max_line まで。超えたら error を返して切る。GPU のスレッドが取り出していない要求が max_queue 件を
//     超えたら、IO のスレッドは読むのを止める（背圧）
//   - 起動時、ソケットのパスが通常のファイルなどソケットでなければ断る。ソケットなら接続を試し、相手が聞いていれば断る
//     （止まった前の起動の残りで、自分の uid のものだけ消す）。終了時は自分が作った inode のときだけ消す
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace serve {

// ---------------------------------------------------------------- 小さな JSON
// 数は文字列（raw）のまま持ち、整数の欄は raw から int64 / uint64 で読む（Codex #16: double を経ると 2^53 を超える seed が丸まり、
// 範囲外の double → int の変換は未定義）
struct J {
  enum Ty { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  bool b = false; double n = 0; std::string s; std::string raw; std::vector<J> a; std::vector<std::pair<std::string, J>> o;
  const J* get(const char* k) const { if (t != OBJ) return nullptr; for (auto& kv : o) if (kv.first == k) return &kv.second; return nullptr; }
  std::string str(const char* k, const std::string& d = "") const { const J* v = get(k); return v && v->t == STR ? v->s : d; }
  // 整数の字面（-?[0-9]+、小数点・指数なし）で int64 に収まるとき true
  bool i64(int64_t* out) const {
    if (t != NUM || raw.empty()) return false;
    for (size_t i = raw[0] == '-' ? 1 : 0; i < raw.size(); i++) if (raw[i] < '0' || raw[i] > '9') return false;
    errno = 0; char* q = nullptr;
    const long long v = strtoll(raw.c_str(), &q, 10);
    if (errno == ERANGE || !q || *q) return false;
    *out = (int64_t)v; return true;
  }
  // 負でない整数の字面で uint64 に収まるとき true
  bool u64(uint64_t* out) const {
    if (t != NUM || raw.empty() || raw[0] == '-') return false;
    for (char c : raw) if (c < '0' || c > '9') return false;
    errno = 0; char* q = nullptr;
    const unsigned long long v = strtoull(raw.c_str(), &q, 10);
    if (errno == ERANGE || !q || *q) return false;
    *out = (uint64_t)v; return true;
  }
};
struct JParser {
  const char* p; const char* e; bool ok = true;
  void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++; }
  bool lit(const char* w) { const size_t n = strlen(w); if ((size_t)(e - p) >= n && memcmp(p, w, n) == 0) { p += n; return true; } return false; }
  static void put_utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
  }
  bool hex4(uint32_t& v) {
    if (e - p < 4) return false;
    v = 0;
    for (int i = 0; i < 4; i++) { const char c = p[i]; v <<= 4; if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else return false; }
    p += 4; return true;
  }
  bool string(std::string& out) {
    if (p >= e || *p != '"') return false;
    p++;
    while (p < e && *p != '"') {
      if (*p == '\\') {
        p++; if (p >= e) return false;
        const char c = *p++;
        switch (c) {
          case '"': out += '"'; break; case '\\': out += '\\'; break; case '/': out += '/'; break;
          case 'b': out += '\b'; break; case 'f': out += '\f'; break; case 'n': out += '\n'; break; case 'r': out += '\r'; break; case 't': out += '\t'; break;
          case 'u': {
            uint32_t v; if (!hex4(v)) return false;
            if (v >= 0xD800 && v < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { p += 2; uint32_t w; if (!hex4(w)) return false; v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00); }
            put_utf8(out, v); break;
          }
          default: return false;
        }
      } else out += *p++;
    }
    if (p >= e) return false;
    p++; return true;
  }
  // JSON の数の文法（-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?）で終わりを決め、字面を raw に
  bool number(J& v) {
    const char* q = p;
    auto digits = [&]() { const char* s = q; while (q < e && *q >= '0' && *q <= '9') q++; return q > s; };
    if (q < e && *q == '-') q++;
    if (q < e && *q == '0') q++;
    else if (!digits()) return false;
    if (q < e && *q == '.') { q++; if (!digits()) return false; }
    if (q < e && (*q == 'e' || *q == 'E')) { q++; if (q < e && (*q == '+' || *q == '-')) q++; if (!digits()) return false; }
    v.t = J::NUM; v.raw.assign(p, q);
    v.n = strtod(v.raw.c_str(), nullptr);
    p = q; return true;
  }
  bool value(J& v, int depth = 0) {
    if (depth > 32) return false;
    ws();
    if (p >= e) return false;
    if (*p == '{') {
      v.t = J::OBJ; p++; ws();
      if (p < e && *p == '}') { p++; return true; }
      while (true) {
        ws(); std::string k; if (!string(k)) return false;
        ws(); if (p >= e || *p != ':') return false; p++;
        J x; if (!value(x, depth + 1)) return false;
        v.o.emplace_back(std::move(k), std::move(x));
        ws(); if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == '}') { p++; return true; }
        return false;
      }
    }
    if (*p == '[') {
      v.t = J::ARR; p++; ws();
      if (p < e && *p == ']') { p++; return true; }
      while (true) {
        J x; if (!value(x, depth + 1)) return false;
        v.a.push_back(std::move(x));
        ws(); if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == ']') { p++; return true; }
        return false;
      }
    }
    if (*p == '"') { v.t = J::STR; return string(v.s); }
    if (lit("true")) { v.t = J::BOOL; v.b = true; return true; }
    if (lit("false")) { v.t = J::BOOL; v.b = false; return true; }
    if (lit("null")) { v.t = J::NUL; return true; }
    return number(v);
  }
};
inline bool parse_json(const std::string& s, J& v) {
  v = J{};  // 前の値（失敗した途中の欄も）を残さない
  JParser P{s.data(), s.data() + s.size()};
  if (!P.value(v)) return false;
  P.ws();
  return P.p == P.e;
}
inline std::string jq(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\n': o += "\\n"; break; case '\r': o += "\\r"; break; case '\t': o += "\\t"; break;
      default: if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char)c;
    }
  }
  return o + "\"";
}
inline std::string jnum(double v) { char b[64]; if (!std::isfinite(v)) return "0"; snprintf(b, sizeof b, "%.6g", v); return b; }
inline std::string jints(const std::vector<int>& v) { std::string o = "["; for (size_t i = 0; i < v.size(); i++) { if (i) o += ','; o += std::to_string(v[i]); } return o + "]"; }
// 要求の "id"（文字列か整数）をそのまま返す欄 ,"id":... （無い・ほかの型なら空）。health / metrics / cache の応答に付ける
inline std::string id_echo(const J& j) {
  const J* v = j.get("id");
  if (!v) return "";
  if (v->t == J::STR) return ",\"id\":" + jq(v->s);
  int64_t i; uint64_t u;
  if (v->i64(&i) || v->u64(&u)) return ",\"id\":" + v->raw;
  return "";
}

// ---------------------------------------------------------------- サンプリング
// 候補（値は logit）から引く。temperature で割り、top_k、softmax、top_p、min_p の順に絞って、u ∈ [0,1) で引く。
// Codex #15: 最大の logit を double で引いてから temperature で割る（小さな temperature で logit / T が float で溢れ、inf − inf = NaN に
// なっていた）。有限の候補がなければ ids[0]（上位の先頭）、重みの和が有限の正でなければ最大の logit の候補を返す
inline int sample_cands(const int* ids, const float* lg, int n, float temp, int top_k, float top_p, float min_p, double u) {
  std::vector<std::pair<float, int>> v; v.reserve(n);
  for (int i = 0; i < n; i++) if (std::isfinite(lg[i])) v.push_back({lg[i], ids[i]});
  if (v.empty()) return n > 0 ? ids[0] : 0;
  // 同点は番号の小さい方を先（決まった順）。temperature > 0 で割っても順は変わらない
  std::sort(v.begin(), v.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  if (!(temp > 0.f) || !std::isfinite(temp)) return v[0].second;
  size_t m = v.size();
  if (top_k > 0) m = std::min(m, (size_t)top_k);
  std::vector<double> p(m);
  const double mx = (double)v[0].first, it = 1.0 / (double)temp;
  double s = 0;
  for (size_t i = 0; i < m; i++) { p[i] = exp(((double)v[i].first - mx) * it); s += p[i]; }
  if (!(s > 0.0) || !std::isfinite(s)) return v[0].second;
  for (auto& x : p) x /= s;
  size_t keep = m;
  if (top_p < 1.f) { double c = 0; for (size_t i = 0; i < m; i++) { c += p[i]; if (c >= top_p) { keep = i + 1; break; } } }
  if (min_p > 0.f) { size_t k = 0; while (k < keep && p[k] >= min_p * p[0]) k++; keep = std::max<size_t>(1, k); }
  double z = 0; for (size_t i = 0; i < keep; i++) z += p[i];
  if (!(z > 0.0) || !std::isfinite(z)) return v[0].second;
  double c = 0, target = u * z;
  for (size_t i = 0; i < keep; i++) { c += p[i]; if (target < c) return v[i].second; }
  return v[keep - 1].second;
}

// ---------------------------------------------------------------- ソケットのパス（Codex #8）
// bind の前: パスが無ければ可。ソケットでなければ断る。ソケットなら接続を試し、相手が聞いていれば断る。止まった残り（ECONNREFUSED）で
// 自分の uid のものだけ消す。断るときは false と理由
inline bool sock_path_prepare(const std::string& p, std::string* why) {
  struct stat st;
  if (lstat(p.c_str(), &st) != 0) {
    if (errno == ENOENT) return true;
    *why = std::string("lstat: ") + strerror(errno); return false;
  }
  if (!S_ISSOCK(st.st_mode)) { *why = "path exists and is not a socket (refusing to remove it)"; return false; }
  if (st.st_uid != geteuid()) { *why = "socket is owned by another user"; return false; }
  sockaddr_un sa{}; sa.sun_family = AF_UNIX;
  if (p.size() >= sizeof sa.sun_path) { *why = "path too long"; return false; }
  memcpy(sa.sun_path, p.c_str(), p.size() + 1);
  const int c = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (c < 0) { *why = std::string("socket: ") + strerror(errno); return false; }
  const int r = connect(c, (sockaddr*)&sa, sizeof sa);
  const int e = errno;
  close(c);
  if (r == 0 || e == EAGAIN || e == EINPROGRESS) { *why = "another server is listening on this socket"; return false; }
  if (e == ENOENT) return true;  // 調べている間に消えた
  if (e != ECONNREFUSED) { *why = std::string("cannot probe the existing socket: ") + strerror(e); return false; }
  if (unlink(p.c_str()) != 0 && errno != ENOENT) { *why = std::string("unlink stale socket: ") + strerror(errno); return false; }
  return true;
}

// ---------------------------------------------------------------- IPC（受け付け・読み込み・送信キューの書き出しは IO のスレッド）
struct Msg { uint64_t conn = 0; J j; bool disconnect = false; };
struct IpcLimits {
  size_t max_line = (size_t)16 << 20;   // 1 行（1 要求）の上限。超えたら error を返して切る
  size_t max_out = (size_t)64 << 20;    // 接続ごとの送信キューの上限。超えた（読まない）接続は切る
  size_t max_queue = 4096;              // GPU のスレッドがまだ取り出していない要求。超えたら読むのを止める
};
class Ipc {
 public:
  IpcLimits lim;
  std::atomic<bool> stop{false};
  std::atomic<long> n_slow_dropped{0}, n_line_too_long{0};
  std::string path;
  Ipc() = default;
  Ipc(const Ipc&) = delete; Ipc& operator=(const Ipc&) = delete;
  ~Ipc() { if (th.joinable() || lfd >= 0 || own) shutdown(); }

  bool start(const std::string& p) {
    path = p;
    sockaddr_un sa{}; sa.sun_family = AF_UNIX;
    if (p.size() >= sizeof sa.sun_path) { fprintf(stderr, "senkou: --serve-sock path too long\n"); return false; }
    memcpy(sa.sun_path, p.c_str(), p.size() + 1);
    std::string why;
    if (!sock_path_prepare(p, &why)) { fprintf(stderr, "senkou: --serve-sock %s: %s\n", p.c_str(), why.c_str()); return false; }
    lfd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (lfd < 0) { perror("senkou: socket"); return false; }
    const mode_t old = umask(0177);  // ソケットのファイルは 0600 で作る（bind の後の chmod までの隙をなくす）
    const int br = bind(lfd, (sockaddr*)&sa, sizeof sa);
    const int be = errno;
    umask(old);
    if (br != 0) { fprintf(stderr, "senkou: bind %s: %s\n", p.c_str(), strerror(be)); close(lfd); lfd = -1; return false; }
    struct stat st;
    if (lstat(p.c_str(), &st) == 0) { own_dev = st.st_dev; own_ino = st.st_ino; own = true; }
    chmod(p.c_str(), 0600);
    if (listen(lfd, 64) != 0) { perror("senkou: listen"); shutdown(); return false; }
    if (pipe2(wake, O_CLOEXEC | O_NONBLOCK) != 0) { perror("senkou: pipe2"); shutdown(); return false; }
    th = std::thread([this] { loop(); });
    return true;
  }
  void shutdown() {
    stop = true;
    poke();
    if (th.joinable()) th.join();
    if (lfd >= 0) { close(lfd); lfd = -1; }
    // 残りの送信キューを少しだけ（最大 200 ms）流してから閉じる
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200)) {
      bool left = false;
      { std::lock_guard<std::mutex> g(wmu); for (auto& kv : conns) { flush_locked(kv.second); left |= !kv.second.dead && kv.second.wbuf.size() > kv.second.woff; } }
      if (!left) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    { std::lock_guard<std::mutex> g(wmu); for (auto& kv : conns) close(kv.second.fd); conns.clear(); }
    for (int& f : wake) if (f >= 0) { close(f); f = -1; }
    if (own) {  // 自分が作った inode のときだけ消す（ほかの起動が置き換えたものは残す）
      struct stat st;
      if (lstat(path.c_str(), &st) == 0 && S_ISSOCK(st.st_mode) && st.st_dev == own_dev && st.st_ino == own_ino) unlink(path.c_str());
      own = false;
    }
  }
  // conn へ 1 行。キューへ足して非ブロッキングで流せる分だけ流す。接続が無い・切れた・キューが溢れたら false
  bool send(uint64_t conn, const std::string& line) {
    std::lock_guard<std::mutex> g(wmu);
    auto it = conns.find(conn);
    if (it == conns.end() || it->second.dead) return false;
    Conn& c = it->second;
    if (c.wbuf.size() - c.woff + line.size() + 1 > lim.max_out) {
      c.dead = true; n_slow_dropped++;
      poke();
      return false;
    }
    c.wbuf += line; c.wbuf += '\n';
    flush_locked(c);
    if (c.dead || c.wbuf.size() > c.woff) poke();  // 残り（または切断）は IO のスレッドへ
    return !c.dead;
  }
  bool connected(uint64_t conn) {
    std::lock_guard<std::mutex> g(wmu);
    auto it = conns.find(conn);
    return it != conns.end() && !it->second.dead;
  }
  size_t n_conns() { std::lock_guard<std::mutex> g(wmu); return conns.size(); }
  // 次のメッセージ（無ければ timeout_ms まで待つ。0 なら待たない）
  bool pop(Msg& m, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu);
    if (q.empty() && timeout_ms > 0) cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q.empty(); });
    if (q.empty()) return false;
    m = std::move(q.front()); q.pop_front();
    const bool was_full = q.size() + 1 >= lim.max_queue;
    lk.unlock();
    if (was_full) poke();  // 読むのを止めていたら再開させる
    return true;
  }
  void push(Msg m) { { std::lock_guard<std::mutex> g(mu); q.push_back(std::move(m)); } cv.notify_one(); }

 private:
  struct Conn { int fd = -1; std::string wbuf; size_t woff = 0; bool dead = false; };
  int lfd = -1;
  int wake[2] = {-1, -1};
  bool own = false; dev_t own_dev = 0; ino_t own_ino = 0;
  std::thread th;
  std::mutex mu; std::condition_variable cv; std::deque<Msg> q;  // 受けた要求
  std::mutex wmu; std::map<uint64_t, Conn> conns;                 // 接続（足す・消すのは IO のスレッドだけ）
  uint64_t next_id = 1;

  void poke() { if (wake[1] >= 0) { const char b = 1; ssize_t r = write(wake[1], &b, 1); (void)r; } }
  // wmu を持って呼ぶ。非ブロッキングの send だけ（待たない）
  void flush_locked(Conn& c) {
    while (!c.dead && c.woff < c.wbuf.size()) {
      const ssize_t w = ::send(c.fd, c.wbuf.data() + c.woff, c.wbuf.size() - c.woff, MSG_NOSIGNAL | MSG_DONTWAIT);
      if (w > 0) { c.woff += (size_t)w; continue; }
      if (w < 0 && errno == EINTR) continue;
      if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
      c.dead = true;  // EPIPE など
    }
    if (c.woff == c.wbuf.size()) { c.wbuf.clear(); c.woff = 0; }
    else if (c.woff > ((size_t)1 << 20) && c.woff * 2 > c.wbuf.size()) { c.wbuf.erase(0, c.woff); c.woff = 0; }
  }
  void close_conn(uint64_t id, std::map<uint64_t, std::string>& rbuf) {
    { std::lock_guard<std::mutex> g(wmu); auto it = conns.find(id); if (it != conns.end()) { close(it->second.fd); conns.erase(it); } }
    rbuf.erase(id);
    push(Msg{id, J{}, true});
  }
  bool queue_full() { std::lock_guard<std::mutex> g(mu); return q.size() >= lim.max_queue; }
  void loop() {
    std::map<uint64_t, std::string> rbuf;  // 読みかけの行（IO のスレッドだけが触る）
    std::vector<pollfd> fds; std::vector<uint64_t> ids;
    std::vector<char> tmp(65536);
    while (!stop) {
      fds.clear(); ids.clear();
      fds.push_back(pollfd{lfd, POLLIN, 0}); fds.push_back(pollfd{wake[0], POLLIN, 0});
      const bool full = queue_full();
      {
        std::lock_guard<std::mutex> g(wmu);
        for (auto& kv : conns) {
          short ev = 0;
          if (!full && !kv.second.dead) ev |= POLLIN;
          if (!kv.second.dead && kv.second.wbuf.size() > kv.second.woff) ev |= POLLOUT;
          fds.push_back(pollfd{kv.second.fd, ev, 0}); ids.push_back(kv.first);
        }
      }
      const int r = poll(fds.data(), fds.size(), 100);
      if (r < 0 && errno != EINTR) break;
      if (fds[1].revents & POLLIN) { char b[256]; while (read(wake[0], b, sizeof b) > 0) {} }
      if (fds[0].revents & POLLIN) {
        while (true) {
          const int c = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
          if (c < 0) break;
          std::lock_guard<std::mutex> g(wmu);
          const uint64_t id = next_id++;
          conns[id] = Conn{c, std::string(), 0, false};
          rbuf[id];
        }
      }
      std::vector<uint64_t> gone;
      for (size_t i = 2; i < fds.size(); i++) {
        const uint64_t id = ids[i - 2];
        const short rv = fds[i].revents;
        if (rv & POLLOUT) { std::lock_guard<std::mutex> g(wmu); auto it = conns.find(id); if (it != conns.end()) flush_locked(it->second); }
        if (!(rv & (POLLIN | POLLHUP | POLLERR))) continue;
        if (!(fds[i].events & POLLIN)) { if (rv & (POLLHUP | POLLERR)) gone.push_back(id); continue; }
        const ssize_t n = recv(fds[i].fd, tmp.data(), tmp.size(), 0);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
        if (n <= 0) { gone.push_back(id); continue; }
        std::string& b = rbuf[id];
        b.append(tmp.data(), (size_t)n);
        size_t start = 0, pos;
        while ((pos = b.find('\n', start)) != std::string::npos) {
          std::string line = b.substr(start, pos - start); start = pos + 1;
          if (line.empty() || line == "\r") continue;
          Msg m{id, J{}, false};
          if (!parse_json(line, m.j) || m.j.t != J::OBJ) { send(id, "{\"type\":\"error\",\"message\":\"bad json\"}"); continue; }
          push(std::move(m));
        }
        b.erase(0, start);
        if (b.size() > lim.max_line) {
          n_line_too_long++;
          send(id, "{\"type\":\"error\",\"message\":\"line too long\"}");
          b.clear();
          std::lock_guard<std::mutex> g(wmu); auto it = conns.find(id); if (it != conns.end()) { flush_locked(it->second); it->second.dead = true; }
        }
      }
      // 切れた・溢れた接続を閉じる（dead の印は send / flush が付ける）
      {
        std::lock_guard<std::mutex> g(wmu);
        for (auto& kv : conns) if (kv.second.dead && std::find(gone.begin(), gone.end(), kv.first) == gone.end()) gone.push_back(kv.first);
      }
      for (uint64_t id : gone) close_conn(id, rbuf);
    }
  }
};

}  // namespace serve
