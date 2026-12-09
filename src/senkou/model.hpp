// senkou: 重みの読み込み（単一の cudaMalloc の Arena）、PLE の n-gram（ホスト）、語彙のデコード。
#pragma once
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>
#include <string>
#include <vector>
#include "gguf.hpp"
#include "hf.hpp"
#include "kernels.cuh"
#include "head2.cuh"
#include "calfile.hpp"

#define SENKOU_CK(x)                                                                                \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); exit(1); } \
  } while (0)

namespace senkou {
static_assert(hf::INDEXER_CR == IDX_CR, "hf.hpp の indexer の圧縮比の前提は kernels.cuh の IDX_CR と同じ");

// ---------------------------------------------------------------- 設定
// Codex #14: dense（attn / GDN の射影、共有エキスパート）の精度を 1 つの値に（前は --dense-q4 / --dense-q8 の 2 つのフラグで、
// --preset fast --dense-q8 でも Q4F が勝っていた）。CLI は後ろに書いた方が勝つ
enum class Dense { Keep = 0, Q8, Q4 };
// --dense-q4 / --dense-q8 なら d を書き換えて true
inline bool dense_flag(const std::string& s, Dense& d) {
  if (s == "--dense-q4") { d = Dense::Q4; return true; }
  if (s == "--dense-q8") { d = Dense::Q8; return true; }  // 0060: HF の BF16 の dense を半分の読み込みに
  return false;
}
struct Opts {
  Dense dense = Dense::Keep;
  bool want_mtp = true;    // Codex #12: MTP（外部の --mtp も本体の中のものも）を読む。main は投機（--draft / --sweep のドラフト > 0）があるときだけ
  bool hc_q8q4 = false;    // HC の down は Q8_0 のまま、up を Q4F に
  bool hc_q4 = false;      // HC の down / up を Q4F に
  bool hc_dn_q8 = false, hc_up_q8 = false;  // 0067: HC の down / up を Q8_0 に（--hc-q8 は両方。inject は F32 のまま。--hc-q4 / --hc-q8q4 が勝つ）
  bool router_q8 = false;  // ルーターを Q8_0 に
  bool mtp_q4 = false;     // MTP の Q8_0 を Q4F に
  bool exp_down_q4 = false;  // M4: 本体の Q5_0 の down_exps を Q4F に（値は変わる）
  bool gu_i8 = false;        // M4: MoE の gate/up を x の int8 化 + __dp4a で（値は変わる）
  int head_approx = 0;     // 本体の出力層を 1 bit + 上位 K 行の厳密計算に（0 = 厳密）
  int draft_head_approx = 0;
  bool head_2bit = false;        // M8A: 本体の出力層の 1 段目を 2 bit の表で（--head-2bit）
  bool draft_head_2bit = false;  // M8A: MTP の出力層の 1 段目を 2 bit の表で（--draft-head-2bit）
  bool head_check_2bit = false;  // M8A: --head-check で両方の表を比べるので 2 bit の表も作る
  // 8B 修正 #6: --sweep の各設定（head / dha）が使う表。main が全設定を先に走査して立てる（head_approx / draft_head_approx は先頭の設定の値なので足りない）
  bool need_head1 = false, need_head2 = false;
  int ctx = 8192;
  // 0061: .senkoucal（較正済みのテンソル。名前と行の範囲が一致するものは GGUF の代わりにこれを読む。変換のフラグより優先）
  std::string cal;
  std::vector<std::string> cal_skip;  // 名前にこの文字列を含む項目は使わない（ablation: --cal-skip _exps で dense だけ）
};

// ---------------------------------------------------------------- PLE の n-gram（qwen4exp.cpp の llm_graph_input_ple::set_input）
struct PleHash {
  int n_gram = 3, per_gram = 8, n_heads = 16;
  int64_t eos = 248044;
  uint64_t mult[8] = {};
  uint32_t offs[32] = {}, vocab[32] = {};
};
// hist[0..t] がトークン列（位置 t が今のトークン）。rows[h] に表の行番号
// Codex #5: 行番号は 64 bit（offset + vocab ≤ 2^33。HF の FP8 の表は 128 枚で INT32_MAX を超えうる）
inline void ple_rows(const PleHash& P, const int* hist, int t, int64_t* rows) {
  int64_t ctx[8];
  ctx[0] = hist[t];
  bool cut = false;
  for (int s = 1; s < P.n_gram; ++s) {
    // s 個前。範囲の外（列の先頭より前）は EOS と同じ。EOS があればそこから前は全部 EOS
    const int64_t tk = cut ? -1 : (t - s >= 0 ? (int64_t)hist[t - s] : -1);
    cut = cut || tk < 0 || tk == P.eos;
    ctx[s] = cut ? P.eos : tk;
  }
  for (int n = 2; n <= P.n_gram; ++n) {
    uint64_t mixed = (uint64_t)ctx[0] * P.mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * P.mult[j];
    const int base = (n - 2) * P.per_gram;
    for (int g = 0; g < P.per_gram; ++g) {
      const int h = base + g;
      rows[h] = (int64_t)(mixed % P.vocab[h] + (uint64_t)P.offs[h]);
    }
  }
}

// Codex 0062 #17: ページの大きさは実行時に（64 KiB ページのカーネルでは 4 KiB 決め打ちの mincore が範囲外の vec を読み書きしていた）
inline uintptr_t host_page_size() {
  static const uintptr_t pg = [] { const long v = sysconf(_SC_PAGESIZE); return v > 0 && (v & (v - 1)) == 0 ? (uintptr_t)v : (uintptr_t)4096; }();
  return pg;
}
// 0062: [addr, addr + len) のページがすべて常駐なら 1、どれかが常駐でなければ 0、mincore が失敗したら −1（範囲外・mmap でない領域など）
inline int pages_resident(const void* addr, size_t len) {
  const uintptr_t pg = host_page_size();
  const uintptr_t a = (uintptr_t)addr & ~(pg - 1), e = ((uintptr_t)addr + std::max<size_t>(len, 1) + pg - 1) & ~(pg - 1);
  unsigned char vec[64];
  for (uintptr_t x = a; x < e; x += 64 * pg) {
    const size_t n = std::min<uintptr_t>(64 * pg, e - x);
    if (mincore((void*)x, n, vec) != 0) return -1;
    for (size_t i = 0; i < (n + pg - 1) / pg; i++) if (!(vec[i] & 1)) return 0;
  }
  return 1;
}
// 表（per_layer_token_embd、IQ4_NL、ホストの mmap）から 1 トークンぶん（16 × 160）を取り出す
struct PleTable {
  const uint8_t* data = nullptr;
  uint32_t type = 0;
  int dim = PLE_DIM;
  size_t row_bytes = 0;
  PleHash H;
  const hf::PleFp8* fp8 = nullptr;  // 0060: HF の FP8 の表（128 枚、mmap のまま。値 = lut[バイト]）。0069: esz = 2 なら BF16 の表（値 = bf16）
  const uint8_t* row_ptr(int64_t r) const { return fp8 ? fp8->row(r) : data + (size_t)r * row_bytes; }
  void embed(const int* hist, int t, float* out) const {
    int64_t rows[32];
    ple_rows(H, hist, t, rows);
    if (fp8) {
      // Codex #8: FP8-E4M3 の NaN（0x7F / 0xFF）の要素は止める。表は 20 GB の mmap なので読み込みで全部は見ず、引いた行だけ確かめる
      bool nan = false;
      for (int h = 0; h < H.n_heads; h++) {
        const uint8_t* p = fp8->row(rows[h]);
        if (fp8->esz == 2) {  // 0069: BF16 の表
          for (int i = 0; i < dim; i++) { const float v = bf2f(rd16(p + 2 * i)); out[h * dim + i] = v; nan |= std::isnan(v); }
        } else {
          for (int i = 0; i < dim; i++) { out[h * dim + i] = fp8->lut[p[i]]; nan |= hf::fp8_is_nan(p[i]); }
        }
      }
      if (nan) { fprintf(stderr, "senkou: PLE n-gram table: NaN in a row used at position %d\n", t); exit(1); }
      return;
    }
    for (int h = 0; h < H.n_heads; h++) ref_dequant_row(type, data + (size_t)rows[h] * row_bytes, dim, out + h * dim);
  }
  // 読む行のページを先に頼む（pitfalls: n-gram 表のページフォールトを 1 本ずつ待たない。0045）
  // 0062: gate_mincore（serve）なら、行のページが常駐かを mincore で見て、常駐でないものだけ madvise する（mincore が失敗したら今までどおり頼む）
  bool gate_mincore = false;
  mutable long st_rows = 0, st_skip = 0, st_madv = 0, st_fail = 0;  // 引いた行、常駐で飛ばした行、madvise した行、mincore の失敗
  size_t row_len() const { return fp8 ? fp8->row_bytes() : row_bytes; }
  void prefetch(const int* hist, int t) const {
    int64_t rows[32];
    ple_rows(H, hist, t, rows);
    const uintptr_t pg = host_page_size();
    for (int h = 0; h < H.n_heads; h++) {
      const uintptr_t a = (uintptr_t)row_ptr(rows[h]) & ~(pg - 1);
      const uintptr_t e = ((uintptr_t)row_ptr(rows[h]) + row_len() + pg - 1) & ~(pg - 1);  // 行の終わりを含むページまで
      if (gate_mincore) {
        const int r = pages_resident(row_ptr(rows[h]), row_len());
        __atomic_fetch_add(&st_rows, 1, __ATOMIC_RELAXED);
        if (r == 1) { __atomic_fetch_add(&st_skip, 1, __ATOMIC_RELAXED); continue; }
        if (r < 0) __atomic_fetch_add(&st_fail, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_madv, 1, __ATOMIC_RELAXED);
      }
      madvise((void*)a, (size_t)(e - a), MADV_WILLNEED);
    }
  }
  // 0067 wave3: 位置 t0..t1−1 の行のページをまとめて頼む（まとめた prefill の次の塊）。prefetch を 1 行ずつ呼ぶと 8K の塊で
  // madvise が 131,072 回（16 行 × 8192）になる。ここではページの範囲を並べ替えて重ねてまとめ、process_madvise で 1024 範囲ずつ
  // 1 回のシステムコールにする（使えなければまとめた範囲ごとに madvise）。gate_mincore なら、まとめた範囲ごとに mincore で常駐を見て飛ばす。
  // 数（st_*）は prefetch と同じく行の単位（範囲に入った行の数）
  void prefetch_many(const int* hist, int t0, int t1) const {
    if (t1 <= t0) return;
    const uintptr_t pg = host_page_size();
    struct Rg { uintptr_t a, e; int rows; };
    std::vector<Rg> v;
    v.reserve((size_t)(t1 - t0) * H.n_heads);
    int64_t rows[32];
    for (int t = t0; t < t1; t++) {
      ple_rows(H, hist, t, rows);
      for (int h = 0; h < H.n_heads; h++) {
        const uintptr_t p = (uintptr_t)row_ptr(rows[h]);
        v.push_back({p & ~(pg - 1), (p + row_len() + pg - 1) & ~(pg - 1), 1});
      }
    }
    std::sort(v.begin(), v.end(), [](const Rg& x, const Rg& y) { return x.a < y.a; });
    size_t m = 0;
    for (size_t i = 1; i < v.size(); i++) {
      if (v[i].a <= v[m].e) { v[m].e = std::max(v[m].e, v[i].e); v[m].rows += v[i].rows; }
      else v[++m] = v[i];
    }
    v.resize(m + 1);
    std::vector<iovec> iov;
    iov.reserve(v.size());
    for (const Rg& r : v) {
      if (gate_mincore) {
        const int res = pages_resident((const void*)r.a, (size_t)(r.e - r.a));
        __atomic_fetch_add(&st_rows, r.rows, __ATOMIC_RELAXED);
        if (res == 1) { __atomic_fetch_add(&st_skip, r.rows, __ATOMIC_RELAXED); continue; }
        if (res < 0) __atomic_fetch_add(&st_fail, r.rows, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_madv, r.rows, __ATOMIC_RELAXED);
      }
      iov.push_back({(void*)r.a, (size_t)(r.e - r.a)});
    }
    madvise_many(iov);
  }
  static void madvise_many(const std::vector<iovec>& iov) {
#ifdef SYS_process_madvise
    static int pidfd = -2;
    if (pidfd == -2) {
#ifdef SYS_pidfd_open
      pidfd = (int)syscall(SYS_pidfd_open, (int)getpid(), 0);
#else
      pidfd = -1;
#endif
    }
    size_t i = 0;
    if (pidfd >= 0) {
      for (; i < iov.size(); i += 1024) {
        const size_t k = std::min<size_t>(1024, iov.size() - i);
        size_t want = 0;
        for (size_t j = 0; j < k; j++) want += iov[i + j].iov_len;
        const long r = syscall(SYS_process_madvise, pidfd, iov.data() + i, k, MADV_WILLNEED, 0u);
        if (r != (long)want) break;  // 使えない・途中で止まった: ここからは madvise で
      }
    }
    for (; i < iov.size(); i++) madvise(iov[i].iov_base, iov[i].iov_len, MADV_WILLNEED);
#else
    for (const iovec& x : iov) madvise(x.iov_base, x.iov_len, MADV_WILLNEED);
#endif
  }
};

// 0067 wave3: 常駐の作業スレッド。submit(f, n) は f(k)（k = 0..n−1）を作業スレッドに配ってすぐ戻り、wait() で全部の終わりを待つ。
// 1 度に 1 つの仕事だけ（次の submit の前に wait）。まとめた prefill の PLE の埋め込みを、前の塊を GPU が計算している間に作るのに使う
struct WorkPool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv_go, cv_done;
  std::function<void(int)> fn;
  int nwork = 0, next = 0, left = 0;
  long gen = 0;
  bool quit = false;
  int size() const { return (int)th.size(); }
  void start(int n) { for (int i = 0; i < n; i++) th.emplace_back([this] { loop(); }); }
  void loop() {
    long seen = 0;
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      cv_go.wait(lk, [&] { return quit || (gen != seen && next < nwork); });
      if (quit) return;
      while (next < nwork) {
        const int k = next++;
        std::function<void(int)> f = fn;
        lk.unlock();
        f(k);
        lk.lock();
        if (--left == 0) cv_done.notify_all();
      }
      seen = gen;
    }
  }
  void submit(std::function<void(int)> f, int n) {
    wait();
    std::lock_guard<std::mutex> g(mu);
    fn = std::move(f); nwork = n; next = 0; left = n; gen++;
    cv_go.notify_all();
  }
  void wait() { std::unique_lock<std::mutex> lk(mu); cv_done.wait(lk, [&] { return left == 0; }); }
  ~WorkPool() {
    wait();
    { std::lock_guard<std::mutex> g(mu); quit = true; }
    cv_go.notify_all();
    for (auto& t : th) t.join();
  }
};

// ---------------------------------------------------------------- 語彙（GPT-2 の byte-level BPE の文字 → バイト）
struct Vocab {
  std::vector<std::string> tok;
  std::vector<int> type;
  int byte_of_cp[512];
  void init(const gguf::File& f) {
    auto it = f.arr_str.find("tokenizer.ggml.tokens");
    if (it != f.arr_str.end()) tok = it->second;
    auto jt = f.arr.find("tokenizer.ggml.token_type");
    if (jt != f.arr.end()) for (double v : jt->second) type.push_back((int)v);
    // bytes_to_unicode の逆
    for (int i = 0; i < 512; i++) byte_of_cp[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
      const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      if (keep) byte_of_cp[b] = b;
      else byte_of_cp[256 + n++] = b;
    }
  }
  std::string decode(int id) const {
    if (id < 0 || id >= (int)tok.size()) return "";
    const std::string& s = tok[id];
    if (id < (int)type.size() && (type[id] == 3 || type[id] == 4)) return s;  // 制御・ユーザー定義はそのまま
    std::string out;
    for (size_t i = 0; i < s.size();) {
      uint32_t cp; const unsigned char c = (unsigned char)s[i];
      int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
      if (len == 1) cp = c;
      else if (len == 2) cp = ((c & 0x1f) << 6) | (s[i + 1] & 0x3f);
      else if (len == 3) cp = ((c & 0x0f) << 12) | ((s[i + 1] & 0x3f) << 6) | (s[i + 2] & 0x3f);
      else cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3f) << 12) | ((s[i + 2] & 0x3f) << 6) | (s[i + 3] & 0x3f);
      if (cp < 512 && byte_of_cp[cp] >= 0) out.push_back((char)byte_of_cp[cp]);
      else out.append(s, i, len);
      i += len;
    }
    return out;
  }
};

// ---------------------------------------------------------------- Arena（重みを 1 回の cudaMalloc に。テンソルと各領域は 64 B 境界）
struct Arena {
  uint8_t* base = nullptr;
  size_t size = 0, off = 0;
  bool dry = true;
  void* take(size_t n) {
    off = (off + 63) & ~(size_t)63;
    void* p = dry ? nullptr : base + off;
    off += n;
    if (!dry && off > size) { fprintf(stderr, "senkou: arena overflow\n"); exit(1); }
    return p;
  }
};

enum Conv { AS_IS = 0, TO_Q4F, TO_Q8_0, TO_F32 };  // 0059: TO_F32 = 値どおりに F32 へ（hc の inject 4 行など。値は変わらない）

struct LayerW {
  bool recr = false, ple = false, mtp = false;
  bool qsa = false;  // 0059: full attention が QSA（indexer）を使う（本体は常に。MTP は indexer のテンソルがあり compress_ratios[il] > 0 のとき）
  const float* hc_attn_norm = nullptr; const float* hc_ffn_norm = nullptr;
  QW hc_attn_down{}, hc_attn_up{}, hc_attn_inject{}, hc_ffn_down{}, hc_ffn_up{}, hc_ffn_inject{};
  // GDN
  QW wqkv{}, wgate{}, ssm_alpha{}, ssm_beta{}, ssm_out{};
  const float* conv_w = nullptr; const float* dt = nullptr; const float* ssm_a = nullptr; const float* ssm_norm = nullptr;
  // full attention
  QW wq{}, wk{}, wv{}, wo{}, iq{}, ik{};
  AttnW an{};
  int fa_idx = -1;  // KV の番号
  // PLE
  QW ple_key{}, ple_value{};
  const float* ple_nk = nullptr; const float* ple_nq = nullptr; const float* ple_nc = nullptr; const float* ple_conv = nullptr;
  // MoE
  QW router{}, shgate{};
  MoeW moe{};
  // MTP
  QW eh_proj{}; const float* enorm = nullptr; const float* hnorm = nullptr;
  const float* head_norm = nullptr; QW head_down{}, head_up{};
};

struct Weights {
  gguf::File f, fm;
  bool hf_dir = false;  // 0060: --model が HF の safetensors のフォルダ（hf.hpp で GGUF の名前に組み立てた）
  Arena A;
  Opts o;
  std::vector<LayerW> L;  // 本体（125B: 48 層、35B: 40 層）
  LayerW M;               // MTP（125B: 外部ファイルの blk.48、35B: 本体のシャード 1 の blk.40 か外部ファイル）
  bool has_mtp = false;
  bool mtp_internal = false;  // 0059: MTP を本体の GGUF（nextn_predict_layers = 1 の blk.n_layer）から読む
  std::vector<double> compress_ratios;  // 0059: qwen4exp.attention.compress_ratios（層ごと。MTP の層の QSA の判定）
  QW tok_embd{}, output{};
  const float* out_hc_norm = nullptr; QW out_hc_down{}, out_hc_up{};
  Head1 head1{}, head1_draft{};
  Head2 head2{};          // M8A: 2 bit の表（--head-2bit / --draft-head-2bit / --head-check）
  PleTable ple;
  int n_layer = 48, vocab = 0;
  int sec[4] = {11, 11, 10, 0};
  float rope_base = 1e7f;
  size_t bytes_by_fmt[FMT_COUNT] = {};
  cal::File calf;           // 0061
  bool has_cal = false;
  size_t cal_bytes = 0; int cal_hits = 0;
  // 0061: .senkoucal の本体を GPU へ。mmap のページを cudaMemcpy に渡すと、MADV_SEQUENTIAL で読んだページがすぐ捨てられ、
  // ページング可能なメモリからのコピーも遅かった（29 GB で cold 254 s / warm 134 s）。pread（4 スレッド）でピン留めの 2 面のバッファに読み、
  // cudaMemcpyAsync と重ねる
  struct CalUpload {
    int fd = -1; uint8_t* pin[2] = {nullptr, nullptr}; cudaStream_t st = nullptr; cudaEvent_t ev[2] = {}; int cur = 0;
    static constexpr size_t CH = (size_t)64 << 20;
    // Codex2 #3: 照合した cal::File の fd を借りる（パスを開き直すと、その間に置き換えられたファイルを読む）。閉じるのは cal::File
    void open(int cal_fd) {
      fd = cal_fd;
      posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
      for (int i = 0; i < 2; i++) { SENKOU_CK(cudaHostAlloc((void**)&pin[i], CH, cudaHostAllocDefault)); SENKOU_CK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming)); }
      SENKOU_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }
    void read_at(uint8_t* dst, uint64_t off, size_t n) {
      constexpr int NT = 4;
      std::thread th[NT];
      for (int k = 0; k < NT; k++)
        th[k] = std::thread([this, dst, off, n, k]() {
          size_t a = n * k / NT, b = n * (k + 1) / NT;
          while (a < b) {
            const ssize_t r = pread(fd, dst + a, b - a, (off_t)(off + a));
            if (r < 0 && errno == EINTR) continue;  // Codex2 #12: シグナルで割り込まれたら同じ位置から読み直す
            if (r <= 0) { fprintf(stderr, "senkou: --cal: read failed at %llu\n", (unsigned long long)(off + a)); exit(1); }
            a += (size_t)r;
          }
        });
      for (auto& t : th) t.join();
    }
    void copy(void* dst, uint64_t off, size_t n) {
      for (size_t done = 0; done < n; done += CH) {
        const size_t m = std::min(CH, n - done);
        SENKOU_CK(cudaEventSynchronize(ev[cur]));  // この面の前のコピーが終わってから上書き
        read_at(pin[cur], off + done, m);
        SENKOU_CK(cudaMemcpyAsync((uint8_t*)dst + done, pin[cur], m, cudaMemcpyHostToDevice, st));
        SENKOU_CK(cudaEventRecord(ev[cur], st));
        cur ^= 1;
      }
    }
    void finish() {
      if (fd < 0) return;
      SENKOU_CK(cudaStreamSynchronize(st));
      for (int i = 0; i < 2; i++) { SENKOU_CK(cudaFreeHost(pin[i])); SENKOU_CK(cudaEventDestroy(ev[i])); pin[i] = nullptr; }
      SENKOU_CK(cudaStreamDestroy(st)); fd = -1;  // fd は cal::File のもの
    }
  } cal_up;
  bool cal_skipped(const std::string& name) const {
    for (const std::string& x : o.cal_skip) if (name.find(x) != std::string::npos) return true;
    return false;
  }

  // M7: 変換（--dense-q4、--exp-down-q4 など）の作業域はメンバーに持たない（前は行列全体の fp32 を持ち続け、down_exps 1 層で 3.125 GiB が
  // 読み込みの後も残っていた）。行の塊（CONV_ROWS 行）ごとに値にして詰め、関数を出るときに放す

  // ---- M7: 読み込むテンソルの照合（型・軸の長さ・行数をカーネルの前提と比べ、違えば名前つきで止める）
  // 許す形式（変換の後の FMT_*）のビット
  // 0059: Q4_K（本体の down_exps）、Q5_K（GDN の qkv_gate、token_embd、内蔵 MTP の全行列）、hc_up の Q6_K / Q5_K
  static constexpr unsigned FM_K = (1u << FMT_Q4_K) | (1u << FMT_Q5_K);
  static constexpr unsigned FM_GEMV = (1u << FMT_F32) | (1u << FMT_BF16) | (1u << FMT_Q8_0) | (1u << FMT_Q6_K) | (1u << FMT_Q4F) | FM_K;
  // 0060: NVFP4（RadixArk の routed experts）と BF16（HF の MTP の experts・共有 down・hc の up）
  static constexpr unsigned FM_HF = (1u << FMT_NVFP4) | (1u << FMT_BF16);
  // 0069: Unsloth の全グレードの routed experts（gate/up: IQ4_XS / Q4_K / Q5_K / Q6_K / Q8_0 / BF16、down: Q4_K / Q5_K / Q6_K / Q8_0 / BF16）と
  // 公式 FP8 の FP8_B128、UD-Q5_K_* の内蔵 MTP の Q6_K の共有 down
  static constexpr unsigned FM_GU = (1u << FMT_IQ3_XXS) | (1u << FMT_IQ4_XS) | (1u << FMT_IQ2_S) | (1u << FMT_Q8_0) | (1u << FMT_Q4F) | FM_K | (1u << FMT_Q6_K) | FM_HF | (1u << FMT_Q3F) | (1u << FMT_FP8_B128);
  static constexpr unsigned FM_DN = (1u << FMT_Q5_0) | (1u << FMT_IQ4_NL) | (1u << FMT_Q2_0) | (1u << FMT_Q8_0) | (1u << FMT_Q4F) | FM_K | FM_HF | (1u << FMT_Q3F) | (1u << FMT_IQ4_XS) | (1u << FMT_Q6_K) | (1u << FMT_FP8_B128);
  static constexpr unsigned FM_SDN = (1u << FMT_Q8_0) | (1u << FMT_Q4F) | (1u << FMT_Q5_K) | (1u << FMT_BF16) | (1u << FMT_Q6_K);
  static constexpr unsigned FM_HCUP = (1u << FMT_Q8_0) | (1u << FMT_Q4F) | (1u << FMT_Q6_K) | (1u << FMT_Q5_K) | (1u << FMT_BF16) | (1u << FMT_Q4_K);
  static constexpr unsigned FM_ANY = ~0u;
  [[noreturn]] static void bad(const std::string& name, const char* what) { fprintf(stderr, "senkou: tensor %s: %s\n", name.c_str(), what); exit(1); }
  static void check_vec(const gguf::Tensor& t, int64_t n) {
    if (t.elems() != n) { char b[160]; snprintf(b, sizeof b, "has %lld elements, senkou expects %lld", (long long)t.elems(), (long long)n); bad(t.name, b); }
    if (t.type != GT_F32 && !host_dequant_ok(t.type)) bad(t.name, "unsupported type for a vector");
  }

  // F32 のベクトル（norm など）をそのまま。n = 要素数の前提
  const float* vec(const gguf::File& g, const std::string& name, int64_t n) {
    const gguf::Tensor& t = g.t(name);
    check_vec(t, n);
    std::vector<float> tmp(t.elems());
    std::vector<uint8_t> keep;
    const uint8_t* src = hf::data_of(t, keep);
    if (t.type == GT_F32) memcpy(tmp.data(), src, tmp.size() * 4);
    else ref_dequant_row(t.type, src, t.elems(), tmp.data());
    float* p = (float*)A.take(tmp.size() * 4);
    if (!A.dry) SENKOU_CK(cudaMemcpy(p, tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice));
    return p;
  }
  QW put(const Packed& P) {
    QW w{};
    w.fmt = P.fmt; w.K = P.K; w.rows = (int)P.rows; w.q_rs = P.q_rs; w.aux_rs = P.aux_rs; w.d_rs = P.d_rs;
    w.q = (const uint8_t*)A.take(P.q.size());
    w.aux = P.aux.empty() ? nullptr : (const uint8_t*)A.take(P.aux.size());
    w.d = P.d.empty() ? nullptr : (const __half*)A.take(P.d.size() * 2);
    if (!A.dry) {
      SENKOU_CK(cudaMemcpy((void*)w.q, P.q.data(), P.q.size(), cudaMemcpyHostToDevice));
      if (w.aux) SENKOU_CK(cudaMemcpy((void*)w.aux, P.aux.data(), P.aux.size(), cudaMemcpyHostToDevice));
      if (w.d) SENKOU_CK(cudaMemcpy((void*)w.d, P.d.data(), P.d.size() * 2, cudaMemcpyHostToDevice));
    } else bytes_by_fmt[P.fmt] += P.bytes();
    return w;
  }
  // 行列（ne[0] = K、残りの次元の積 = 行数）。dry のときは大きさだけ数える。eK / erows = 前提の K と行数、fm = 許す形式（変換の後）
  QW mat(const gguf::File& g, const std::string& name, int64_t eK, int64_t erows, unsigned fm, Conv cv = AS_IS) {
    return mat_rows(g, name, eK, erows, 0, erows, fm, cv);
  }
  // 0059: 融合テンソル（[a | b] を行方向に連結。llama.cpp の conversion/qwen.py の _merge_shared_input）の行 [r0, r0 + nr) だけを
  // 別の行列として読む。etot = 融合テンソルの全行数の前提
  QW mat_rows(const gguf::File& g, const std::string& name, int64_t eK, int64_t etot, int64_t r0, int64_t nr, unsigned fm, Conv cv = AS_IS) {
    const gguf::Tensor& tf = g.t(name);
    const int64_t trows = tf.ne[1] * tf.ne[2] * tf.ne[3];
    if (tf.ne[0] != eK || trows != etot) {
      char b[200]; snprintf(b, sizeof b, "shape K %lld x rows %lld, senkou expects K %lld x rows %lld", (long long)tf.ne[0], (long long)trows, (long long)eK, (long long)etot);
      bad(name, b);
    }
    if (r0 < 0 || nr < 1 || r0 + nr > trows) bad(name, "row range out of the tensor");
    // Codex #2: ファイルの GGUF のデータは、読む行数ぶんが gguf.hpp の確かめた範囲（nbytes）に収まること（型の表に漏れがあっても範囲外を読まない）
    if (tf.data && fmt_of_ggml(tf.type) >= 0) {
      int qk, bb; ggml_block(tf.type, qk, bb);
      if (tf.ne[0] % qk != 0 || (uint64_t)trows * ggml_row_bytes(tf.type, tf.ne[0]) > tf.nbytes) bad(name, "tensor data is shorter than its shape needs");
    }
    if (has_cal && !cal_skipped(name)) {  // 0061: .senkoucal の置き換え（読み込み順に並んでいるので mmap を順に読む）
      const int src = (&g == &this->fm) ? 1 : 0;
      int ci = -1;
      if (const cal::Entry* e = calf.find(src, name, r0, nr, &ci)) return from_cal(name, *e, ci, eK, fm);
    }
    if (fmt_of_ggml(tf.type) < 0) { char b[64]; snprintf(b, sizeof b, "unsupported ggml type %u (%s)", tf.type, gguf::type_name(tf.type)); bad(name, b); }
    gguf::Tensor t = tf;  // 行の部分（ggml の行は連続なので、先頭をずらして行数を変えるだけ）
    std::vector<uint8_t> keep;  // 0060: HF から組み立てるテンソルの作業域（dry のときは作らない）
    t.data = A.dry ? nullptr : hf::data_of(tf, keep) + (size_t)r0 * ggml_row_bytes(tf.type, tf.ne[0]);
    t.ne[1] = nr; t.ne[2] = 1; t.ne[3] = 1;
    const int64_t rows = nr;
    if (rows > INT32_MAX) bad(name, "too many rows");
    const int K = (int)t.ne[0];
    if (fmt_of_ggml(t.type) < 0) { char b[64]; snprintf(b, sizeof b, "unsupported ggml type %u (%s)", t.type, gguf::type_name(t.type)); bad(name, b); }
    { int qk, bb; ggml_block(t.type, qk, bb); if (K % qk != 0) bad(name, "row length is not a multiple of the block"); }
    if (cv == TO_Q8_0 && t.type == GT_Q8_0) cv = AS_IS;
    if (cv == TO_F32 && t.type == GT_F32) cv = AS_IS;
    if ((cv == TO_Q4F || cv == TO_Q8_0) && K % 32 != 0) bad(name, "row length is not a multiple of 32 (needed for conversion)");
    {
      const int f = cv == TO_Q4F ? FMT_Q4F : cv == TO_Q8_0 ? FMT_Q8_0 : cv == TO_F32 ? FMT_F32 : fmt_of_ggml(t.type);
      if (!((fm >> f) & 1u)) { char b[96]; snprintf(b, sizeof b, "format %s is not supported by the kernel that reads it", fmt_name(f)); bad(name, b); }
    }
    if (A.dry) {
      Packed P; P.K = K; P.rows = rows;
      P.fmt = cv == TO_Q4F ? FMT_Q4F : cv == TO_Q8_0 ? FMT_Q8_0 : cv == TO_F32 ? FMT_F32 : fmt_of_ggml(t.type);
      fmt_row_sizes(P.fmt, K, P.q_rs, P.aux_rs, P.d_rs);
      QW w{}; w.fmt = P.fmt; w.K = K; w.rows = (int)rows; w.q_rs = P.q_rs; w.aux_rs = P.aux_rs; w.d_rs = P.d_rs;
      A.take((size_t)rows * P.q_rs); if (P.aux_rs) A.take((size_t)rows * P.aux_rs); if (P.d_rs) A.take((size_t)rows * P.d_rs * 2);
      bytes_by_fmt[P.fmt] += (size_t)rows * (P.q_rs + P.aux_rs + 2 * P.d_rs);
      return w;
    }
    if (cv == AS_IS) return put(repack(t.type, t.data, rows, K));
    const size_t rb = ggml_row_bytes(t.type, K);
    if (cv == TO_F32) {  // 0059: ggml の式で値にした F32（Q8_0 なら fp16 × int8 で厳密）
      std::vector<float> buf((size_t)rows * K);
      for (int64_t r = 0; r < rows; r++) ref_dequant_row(t.type, t.data + r * rb, K, buf.data() + (size_t)r * K);
      return put(repack(GT_F32, (const uint8_t*)buf.data(), rows, K));
    }
    constexpr int64_t CONV_ROWS = 256;  // 1 スレッドの作業域 256 行（K = 2560 で 2.5 MiB）
    if (cv == TO_Q4F) {  // 行をスレッドに分けて値にし、詰める（1 スレッドと同じ値。M4: down_exps は 1 層 8 億要素）
      Packed P = q4f_alloc(rows, K);
      const int nth = rows >= 4096 ? (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency())) : 1;
      std::vector<std::thread> th;
      for (int k = 0; k < nth; k++) {
        const int64_t r0 = rows * k / nth, r1 = rows * (k + 1) / nth;
        auto job = [&, r0, r1]() {
          std::vector<float> buf((size_t)std::min(CONV_ROWS, std::max<int64_t>(1, r1 - r0)) * K);
          for (int64_t c0 = r0; c0 < r1; c0 += CONV_ROWS) {
            const int64_t c1 = std::min(r1, c0 + CONV_ROWS);
            for (int64_t r = c0; r < c1; r++) ref_dequant_row(t.type, t.data + r * rb, K, buf.data() + (size_t)(r - c0) * K);
            quantize_q4f_rows_at(buf.data(), c0, c1, K, P);
          }
        };
        if (nth == 1) job(); else th.emplace_back(job);
      }
      for (auto& x : th) x.join();
      return put(P);
    }
    std::vector<uint8_t> q8;
    q8.reserve((size_t)rows * (K / 32) * 34);
    {
      std::vector<float> buf((size_t)std::min(CONV_ROWS, rows) * K);
      for (int64_t c0 = 0; c0 < rows; c0 += CONV_ROWS) {
        const int64_t c1 = std::min(rows, c0 + CONV_ROWS);
        for (int64_t r = c0; r < c1; r++) ref_dequant_row(t.type, t.data + r * rb, K, buf.data() + (size_t)(r - c0) * K);
        bool ok = true;
        const std::vector<uint8_t> part = quantize_q8_0_ggml(buf.data(), c1 - c0, K, &ok);
        // Codex #11: 32 要素の最大 / 127 が fp16 を超えると倍率が Inf になり、0 の要素が NaN になる（2^24 と 0 など）。値を壊さずに止める
        if (!ok) bad(name, "a 32-element block max / 127 overflows the FP16 scale of Q8_0; drop --dense-q8 / --router-q8 for this model");
        q8.insert(q8.end(), part.begin(), part.end());
      }
    }
    return put(repack(GT_Q8_0, q8.data(), rows, K));
  }

  // 0061: .senkoucal の 1 項目を Arena へ（dry なら大きさだけ）。行 0 を CPU の式で値にして chk と照合する
  QW from_cal(const std::string& name, const cal::Entry& e, int ci, int64_t eK, unsigned fm) {
    if (e.K != eK) bad(name, ".senkoucal entry has a different K");
    if (e.fmt < 0 || e.fmt >= 32 || !((fm >> e.fmt) & 1u)) { char b[96]; snprintf(b, sizeof b, ".senkoucal format %s is not supported by the kernel that reads it", fmt_name(e.fmt)); bad(name, b); }
    int q_rs, aux_rs, d_rs; fmt_row_sizes(e.fmt, e.K, q_rs, aux_rs, d_rs);
    if (q_rs != e.q_rs || aux_rs != e.aux_rs || d_rs != e.d_rs) bad(name, ".senkoucal row sizes do not match the format");
    QW w{}; w.fmt = e.fmt; w.K = e.K; w.rows = (int)e.nr; w.q_rs = q_rs; w.aux_rs = aux_rs; w.d_rs = d_rs;
    const size_t qb = (size_t)e.nr * q_rs, ab = (size_t)e.nr * aux_rs, db = (size_t)e.nr * d_rs * 2;
    w.q = (const uint8_t*)A.take(qb);
    w.aux = ab ? (const uint8_t*)A.take(ab) : nullptr;
    w.d = db ? (const __half*)A.take(db) : nullptr;
    if (A.dry) { bytes_by_fmt[e.fmt] += qb + ab + db; return w; }
    if (!calf.used[ci]) {
      std::vector<float> y(e.K);
      soa_dequant_row(e.fmt, calf.q(e), calf.aux(e), calf.d(e), e.K, q_rs, aux_rs, d_rs, 0, y.data());
      double sum = 0; for (float v : y) sum += v;
      // Codex2 #8: Inf の和は Inf の chk と「差 ≤ 許容」で通ってしまう。両方が有限であること
      if (!cal::chk_ok(sum, e.chk)) bad(name, ".senkoucal row-0 checksum mismatch (corrupt file or format change)");
    }
    cal_up.copy((void*)w.q, calf.h.payload_off + e.q_off, qb);
    if (ab) cal_up.copy((void*)w.aux, calf.h.payload_off + e.aux_off, ab);
    if (db) cal_up.copy((void*)w.d, calf.h.payload_off + e.d_off, db);
    calf.used[ci] = 1; cal_hits++; cal_bytes += qb + ab + db;
    return w;
  }
  void load_layer(const gguf::File& g, int il, LayerW& w, bool mtp) {
    char b[160];
    auto nm = [&](const char* s) { snprintf(b, sizeof b, "blk.%d.%s", il, s); return std::string(b); };
    const Conv dq = o.dense == Dense::Q4 ? TO_Q4F : o.dense == Dense::Q8 ? TO_Q8_0 : AS_IS;
    const Conv mq = mtp && o.mtp_q4 ? TO_Q4F : AS_IS;
    // 0067: --hc-q8 / --hc-dn-q8 / --hc-up-q8 は MTP の層にも（--mtp-q4 があればそちら）
    const Conv hdn = o.hc_q4 ? TO_Q4F : (mtp && mq != AS_IS) ? mq : o.hc_dn_q8 ? TO_Q8_0 : AS_IS;
    const Conv hup = (o.hc_q4 || o.hc_q8q4) ? TO_Q4F : (mtp && mq != AS_IS) ? mq : o.hc_up_q8 ? TO_Q8_0 : AS_IS;
    const Conv dense = mtp ? mq : dq;
    w.mtp = mtp;
    // 0059: hc の down と inject は融合テンソル hc_{attn,ffn}_down_inject（[HCD, LR + HC]、行 0..LR−1 が down、LR..LR+HC−1 が inject）か
    // 別々のテンソル。どちらも 1/hc を掛けるのは同じ（llama.cpp の src/models/qwen4exp.cpp の build_hc_mix）。inject の 4 行は
    // 値どおりの F32 にする（125B の hc_*_inject と同じ形式。hc_pre の F32 の inject の経路をそのまま使う）
    auto hc_down_inject = [&](const char* which, QW& down, QW& inject) {
      char fused[64], d[64], i[64];
      snprintf(fused, sizeof fused, "hc_%s_down_inject.weight", which); snprintf(d, sizeof d, "hc_%s_down.weight", which); snprintf(i, sizeof i, "hc_%s_inject.weight", which);
      if (g.has(nm(fused))) {
        down = mat_rows(g, nm(fused), HCD, LR + HC, 0, LR, FM_GEMV, hdn);
        inject = mat_rows(g, nm(fused), HCD, LR + HC, LR, HC, FM_GEMV, TO_F32);
      } else {
        down = mat(g, nm(d), HCD, LR, FM_GEMV, hdn);
        inject = mat(g, nm(i), HCD, HC, FM_GEMV, TO_F32);  // 0060: HF の BF16 の inject も F32 に（125B の GGUF は F32 のまま）
      }
    };
    w.hc_attn_norm = vec(g, nm("hc_attn_norm.weight"), HCD);
    hc_down_inject("attn", w.hc_attn_down, w.hc_attn_inject);
    w.hc_attn_up = mat(g, nm("hc_attn_up.weight"), LR, HCD, FM_HCUP, hup);
    w.hc_ffn_norm = vec(g, nm("hc_ffn_norm.weight"), HCD);
    hc_down_inject("ffn", w.hc_ffn_down, w.hc_ffn_inject);
    w.hc_ffn_up = mat(g, nm("hc_ffn_up.weight"), LR, HCD, FM_HCUP, hup);
    w.recr = g.has(nm("attn_qkv.weight")) || g.has(nm("attn_qkv_gate.weight"));
    if (w.recr) {
      // 0059: attn_qkv_gate（[E, QKV + VD]、行 0..QKV−1 が qkv、残り VD 行が z の gate）と ssm_beta_alpha（[E, 2·NVH]、beta が先、alpha が後）
      if (g.has(nm("attn_qkv_gate.weight"))) {
        w.wqkv = mat_rows(g, nm("attn_qkv_gate.weight"), E, QKV + VD, 0, QKV, FM_GEMV, dense);
        w.wgate = mat_rows(g, nm("attn_qkv_gate.weight"), E, QKV + VD, QKV, VD, FM_GEMV, dense);
      } else {
        w.wqkv = mat(g, nm("attn_qkv.weight"), E, QKV, FM_GEMV, dense);
        w.wgate = mat(g, nm("attn_gate.weight"), E, VD, FM_GEMV, dense);
      }
      if (g.has(nm("ssm_beta_alpha.weight"))) {
        w.ssm_beta = mat_rows(g, nm("ssm_beta_alpha.weight"), E, 2 * NVH, 0, NVH, FM_GEMV);
        w.ssm_alpha = mat_rows(g, nm("ssm_beta_alpha.weight"), E, 2 * NVH, NVH, NVH, FM_GEMV);
      } else {
        w.ssm_alpha = mat(g, nm("ssm_alpha.weight"), E, NVH, FM_GEMV);
        w.ssm_beta = mat(g, nm("ssm_beta.weight"), E, NVH, FM_GEMV);
      }
      w.ssm_out = mat(g, nm("ssm_out.weight"), VD, E, FM_GEMV, dense);
      w.conv_w = vec(g, nm("ssm_conv1d.weight"), (int64_t)4 * QKV);
      w.dt = vec(g, nm("ssm_dt.bias"), NVH);
      w.ssm_a = vec(g, nm("ssm_a"), NVH);
      w.ssm_norm = vec(g, nm("ssm_norm.weight"), DS);
    } else {
      w.wq = mat(g, nm("attn_q.weight"), E, NH * 2 * HD, FM_GEMV, dense);
      w.wk = mat(g, nm("attn_k.weight"), E, NKV * HD, FM_GEMV, dense);
      w.wv = mat(g, nm("attn_v.weight"), E, NKV * HD, FM_GEMV, dense);
      w.wo = mat(g, nm("attn_output.weight"), NH * HD, E, FM_GEMV, dense);
      w.an.q_norm = vec(g, nm("attn_q_norm.weight"), HD);
      w.an.k_norm = vec(g, nm("attn_k_norm.weight"), HD);
      // 本体は常に QSA。MTP は 0059 の llama.cpp（llama.cpp の src/models/qwen4exp.cpp の graph_mtp → build_layer_attn: indexer の
      // キャッシュがあり compress_ratios[il] > 0 なら QSA）に合わせ、indexer のテンソルがあり compress_ratios[il] > 0 のときだけ
      // （125B の共有 MTP は indexer がなく、compress_ratios も 48 層ぶんなので密な attention のまま）
      w.qsa = !mtp || (g.has(nm("indexer.q_proj.weight")) && il < (int)compress_ratios.size() && compress_ratios[il] > 0 && !getenv("SENKOU_MTP_NOQSA"));  // SENKOU_MTP_NOQSA: 調べる用（MTP を QSA なしの full attention に）
      if (w.qsa) {
        w.iq = mat(g, nm("indexer.q_proj.weight"), E, IDX_H * IDX_D, FM_GEMV);
        w.ik = mat(g, nm("indexer.k_proj.weight"), E, IDX_D, FM_GEMV);
        w.an.iq_norm = vec(g, nm("indexer.q_norm.weight"), IDX_D);
        w.an.ik_norm = vec(g, nm("indexer.k_norm.weight"), IDX_D);
      }
    }
    w.ple = g.has(nm("ple_key.weight"));
    if (w.ple) {
      w.ple_key = mat(g, nm("ple_key.weight"), E, HCD, FM_GEMV);
      w.ple_value = mat(g, nm("ple_value.weight"), E, E, FM_GEMV);
      w.ple_nk = vec(g, nm("ple_norm_key.weight"), HCD);
      w.ple_nq = vec(g, nm("ple_norm_query.weight"), HCD);
      w.ple_nc = vec(g, nm("ple_norm_conv.weight"), HCD);
      w.ple_conv = vec(g, nm("ple_conv1d.weight"), (int64_t)PLE_K * HCD);
    }
    w.router = mat(g, nm("ffn_gate_inp.weight"), E, NEXP, FM_GEMV, o.router_q8 ? TO_Q8_0 : AS_IS);
    w.shgate = mat(g, nm("ffn_gate_inp_shexp.weight"), E, 1, FM_GEMV, o.router_q8 ? TO_Q8_0 : AS_IS);  // ルーターと同じ形式に（1 回の起動の形式は 2 種まで）
    w.moe.gate = mat(g, nm("ffn_gate_exps.weight"), E, (int64_t)NEXP * FF, FM_GU, mq);
    w.moe.up = mat(g, nm("ffn_up_exps.weight"), E, (int64_t)NEXP * FF, FM_GU, mq);
    if (w.moe.gate.fmt != w.moe.up.fmt) bad(nm("ffn_up_exps.weight"), "gate and up experts must have the same format");
    // M4: --exp-down-q4 は本体の Q5_0 の down_exps だけ（IQ4_NL の層はそのまま）
    const Conv edq = !mtp && o.exp_down_q4 && g.t(nm("ffn_down_exps.weight")).type == GT_Q5_0 ? TO_Q4F : mq;
    w.moe.down = mat(g, nm("ffn_down_exps.weight"), FF, (int64_t)NEXP * E, FM_DN, edq);
    w.moe.sgate = mat(g, nm("ffn_gate_shexp.weight"), E, FF, FM_GEMV, dense);
    w.moe.sup = mat(g, nm("ffn_up_shexp.weight"), E, FF, FM_GEMV, dense);
    w.moe.sdown = mat(g, nm("ffn_down_shexp.weight"), FF, E, FM_SDN, dense);
    if (mtp) {
      w.eh_proj = mat(g, nm("nextn.eh_proj.weight"), 2 * E, E, FM_GEMV, mq);
      w.enorm = vec(g, nm("nextn.enorm.weight"), E);
      w.hnorm = vec(g, nm("nextn.hnorm.weight"), HCD);
      w.head_norm = vec(g, nm("nextn.hc_head_norm.weight"), HCD);
      w.head_down = mat(g, nm("nextn.hc_head_down.weight"), HCD, LR, FM_GEMV, hdn);
      w.head_up = mat(g, nm("nextn.hc_head_up.weight"), LR, HCD, FM_HCUP, hup);
    }
  }

  // 出力層の 1 bit 表（Q6_K を参照の式で値にしてから符号と行スケール）と、M8A の 2 bit 表（同じ値から GPU の k_head2_build で）。
  // 値にするのは CHUNK 行ずつで、2 bit の変換の作業域（GPU、CHUNK·K·4 B = 84 MB）も関数を出るときに放す
  void build_heads(bool need1, bool need2) {
    const gguf::Tensor& t = f.t("output.weight");
    const int K = (int)t.ne[0]; const int64_t rows = t.ne[1];
    if (K % 32 != 0) bad(t.name, "row length must be a multiple of 32 for the 1-bit head");
    if (need2 && K != E) bad(t.name, "row length must be n_embd for the 2-bit head");
    uint32_t* bits = nullptr; float* sc = nullptr; uint4* qs = nullptr; __half* dd = nullptr;
    if (need1) {
      head1 = Head1{}; head1.rows = (int)rows; head1.K = K; head1.words = K / 32;
      bits = (uint32_t*)A.take((size_t)rows * head1.words * 4);
      sc = (float*)A.take((size_t)rows * 4);
      head1.bits = bits; head1.scale = sc;
      head1_draft = head1;
    }
    if (need2) {
      head2 = Head2{}; head2.rows = (int)rows; head2.K = K; head2.nb = K / H2_BLK;
      qs = (uint4*)A.take((size_t)rows * head2.nb * 16);
      dd = (__half*)A.take((size_t)rows * head2.nb * 2);
      head2.qs = qs; head2.d = dd;
    }
    if (A.dry) return;
    std::vector<uint8_t> keep;
    const uint8_t* tdata = hf::data_of(t, keep);
    const size_t rb = ggml_row_bytes(t.type, K);
    const int64_t CHUNK = 8192;
    std::vector<float> w((size_t)CHUNK * K);
    std::vector<uint32_t> bb; std::vector<float> ss;
    float* dw = nullptr;
    if (need2) SENKOU_CK(cudaMalloc(&dw, (size_t)CHUNK * K * 4));
    for (int64_t r0 = 0; r0 < rows; r0 += CHUNK) {
      const int64_t n = std::min(CHUNK, rows - r0);
      for (int64_t r = 0; r < n; r++) ref_dequant_row(t.type, tdata + (r0 + r) * rb, K, w.data() + (size_t)r * K);
      if (need2) {
        SENKOU_CK(cudaMemcpy(dw, w.data(), (size_t)n * K * 4, cudaMemcpyHostToDevice));
        k_head2_build<<<1024, 256>>>(dw, (int)n, K, qs + (size_t)r0 * head2.nb, dd + (size_t)r0 * head2.nb);
        SENKOU_CK(cudaGetLastError());
      }
      if (need1) {
        build_head1_host(w.data(), n, K, bb, ss);
        SENKOU_CK(cudaMemcpy(bits + (size_t)r0 * head1.words, bb.data(), bb.size() * 4, cudaMemcpyHostToDevice));
        SENKOU_CK(cudaMemcpy(sc + r0, ss.data(), ss.size() * 4, cudaMemcpyHostToDevice));
      }
      if (need2) SENKOU_CK(cudaDeviceSynchronize());  // w を次の塊で書き換える前に、コピーと変換を終える
    }
    if (dw) SENKOU_CK(cudaFree(dw));
  }

  void load_all() {
    tok_embd = mat(f, "token_embd.weight", E, vocab, FM_ANY);
    output = mat(f, "output.weight", E, vocab, FM_GEMV);
    out_hc_norm = vec(f, "output_hc_norm.weight", HCD);
    out_hc_down = mat(f, "output_hc_down.weight", HCD, LR, FM_GEMV, o.hc_q4 ? TO_Q4F : o.hc_dn_q8 ? TO_Q8_0 : AS_IS);
    out_hc_up = mat(f, "output_hc_up.weight", LR, HCD, FM_HCUP, (o.hc_q4 || o.hc_q8q4) ? TO_Q4F : o.hc_up_q8 ? TO_Q8_0 : AS_IS);
    L.assign(n_layer, LayerW{});
    int fa = 0;
    for (int il = 0; il < n_layer; il++) {
      load_layer(f, il, L[il], false);
      if (!L[il].recr) L[il].fa_idx = fa++;
    }
    if (has_mtp) { load_layer(mtp_internal ? f : fm, n_layer, M, true); M.fa_idx = fa; }
    // M8A: 1 bit の表は、1 bit を使う側（本体・ドラフト）か --head-check があるときだけ。2 bit の表は使う側か --head-check のときだけ
    const bool use1 = (o.head_approx > 0 && !o.head_2bit) || (o.draft_head_approx > 0 && !o.draft_head_2bit) || o.head_check_2bit || o.need_head1;
    const bool use2 = (o.head_approx > 0 && o.head_2bit) || (o.draft_head_approx > 0 && o.draft_head_2bit) || o.head_check_2bit || o.need_head2;
    if (use1 || use2) build_heads(use1, use2);
  }

  void open(const std::string& model, const std::string& mtp, const Opts& opts) { open_meta(model, mtp, opts); load(); }
  // メタデータと形の照合だけ（mmap。重みはまだ読まない）。M7: プロンプトの検査（語彙の範囲）を重みの読み込みの前にするため分けた
  void open_meta(const std::string& model, const std::string& mtp, const Opts& opts) {
    o = opts;
    hf_dir = hf::is_hf_dir(model);
    // Codex #12: MTP は投機があるときだけ読む（--draft 0 で内蔵 MTP の層と KV を確保していた。NVFP4 の BF16 の MTP で 1.5 GiB）。
    // 外部の --mtp を先に決め、そのときは本体の中の MTP を組み立ても照合もしない
    const bool ext_mtp = o.want_mtp && !mtp.empty();
    if (hf_dir) hf::open_dir(f, model, o.want_mtp && !ext_mtp);  // 0060
    else gguf::open_split(f, model);
    if (ext_mtp) { gguf::open_split(fm, mtp); has_mtp = true; }
    else if (!mtp.empty()) fprintf(stderr, "senkou: --mtp %s is not loaded (no drafting: --draft 0)\n", mtp.c_str());
    {
      auto it = f.arr.find("qwen4exp.attention.compress_ratios");
      if (it != f.arr.end()) compress_ratios = it->second;
      // Codex #7: CUDA の indexer は IDX_CR（4）トークンを 1 塊に固定している。0（QSA なし）か IDX_CR だけ
      for (size_t i = 0; i < compress_ratios.size(); i++)
        if (!hf::compress_ratio_ok(compress_ratios[i])) {
          fprintf(stderr, "senkou: qwen4exp.attention.compress_ratios[%zu] = %g is not supported (0 or %d)\n", i, compress_ratios[i], IDX_CR); exit(1);
        }
    }
    // 形の照合（kernels.cuh の定数）
    auto need = [&](const char* k, double v) {
      const double x = f.n(std::string("qwen4exp.") + k);
      if (x != v) { fprintf(stderr, "senkou: qwen4exp.%s = %g (senkou は %g を前提)\n", k, x, v); exit(1); }
    };
    need("embedding_length", E); need("hyper_connection.count", HC); need("hyper_connection.low_rank", LR);
    need("attention.head_count", NH); need("attention.head_count_kv", NKV); need("attention.key_length", HD);
    need("rope.dimension_count", ROT); need("ssm.state_size", DS); need("ssm.group_count", NKH); need("ssm.time_step_rank", NVH);
    need("expert_count", NEXP); need("expert_used_count", TOPK); need("expert_feed_forward_length", FF);
    need("attention.indexer.head_count", IDX_H); need("attention.indexer.key_length", IDX_D);
    need("attention.indexer.top_k", IDX_TOPK); need("ple.conv_kernel", PLE_K); need("ple.ngram_size", PLE_DIL);
    need("embedding_length_per_layer_input", PLE_DIM); need("ssm.conv_kernel", 4);
    {
      const double nl = f.n("qwen4exp.block_count");
      if (!(nl >= 1 && nl <= 256 && nl == (int)nl)) { fprintf(stderr, "senkou: qwen4exp.block_count = %g is out of range\n", nl); exit(1); }
      // 0059: block_count は MTP の層を含む（Qwen4-35B-A3B: 41 = 本体 40 + nextn 1）。本体の層数 = block_count − nextn_predict_layers
      const double nn = f.n_or("qwen4exp.nextn_predict_layers", 0);
      if (!(nn == 0 || nn == 1)) { fprintf(stderr, "senkou: qwen4exp.nextn_predict_layers = %g (senkou は 0 か 1)\n", nn); exit(1); }
      n_layer = (int)nl - (int)nn;
      if (n_layer < 1) { fprintf(stderr, "senkou: no trunk layers\n"); exit(1); }
      // 内蔵 MTP: --mtp がなく、本体の GGUF に blk.n_layer の nextn があればそれを使う（token_embd・output は本体と共有）
      char b[64]; snprintf(b, sizeof b, "blk.%d.nextn.eh_proj.weight", n_layer);
      if (o.want_mtp && !has_mtp && nn == 1 && f.has(b)) { has_mtp = true; mtp_internal = true; }
    }
    if (!o.cal.empty()) {  // 0061（MTP を決めた後: 外部の MTP を読まないときは、その指紋も照合しない）
      if (hf_dir) { fprintf(stderr, "senkou: --cal is for the GGUF model\n"); exit(1); }
      calf.open(o.cal); has_cal = true;
      const uint64_t fp = cal::fingerprint(f.shards);
      if (fp != calf.h.fp_model) { fprintf(stderr, "senkou: --cal %s was made for another model (fingerprint %016llx, model %016llx)\n", o.cal.c_str(), (unsigned long long)calf.h.fp_model, (unsigned long long)fp); exit(1); }
      bool need_m = false; for (auto& e : calf.ent) need_m = need_m || e.src == 1;
      if (need_m && has_mtp && !mtp_internal && cal::fingerprint(fm.shards) != calf.h.fp_mtp) { fprintf(stderr, "senkou: --cal %s was made for another MTP file\n", o.cal.c_str()); exit(1); }
      fprintf(stderr, "senkou: cal %s: %u tensors (%.200s)\n", o.cal.c_str(), calf.h.n, calf.h.note);
    }
    rope_base = (float)f.n("qwen4exp.rope.freq_base");
    {
      auto it = f.arr.find("qwen4exp.rope.dimension_sections");
      if (it == f.arr.end() || it->second.size() < 4) { fprintf(stderr, "senkou: qwen4exp.rope.dimension_sections must have 4 entries\n"); exit(1); }
      // Codex #6: CUDA の rope_cs は和で % を取る。各項は 0 以上の整数、和は正で ROT / 2 以下
      int sum = 0;
      for (int i = 0; i < 4; i++) {
        const double v = it->second[i];
        if (!(v >= 0 && v <= ROT && v == (int)v)) { fprintf(stderr, "senkou: qwen4exp.rope.dimension_sections[%d] = %g is not an integer in 0..%d\n", i, v, ROT); exit(1); }
        sec[i] = (int)v; sum += sec[i];
      }
      if (sum <= 0 || sum > ROT / 2) { fprintf(stderr, "senkou: qwen4exp.rope.dimension_sections sum %d must be in 1..%d\n", sum, ROT / 2); exit(1); }
    }
    {
      const gguf::Tensor& ot = f.t("output.weight");
      if (ot.nd != 2 || ot.ne[1] < 1 || ot.ne[1] > INT32_MAX / TMAX) bad(ot.name, "vocab size out of range");
      vocab = (int)ot.ne[1];
    }
    // PLE（M7: メタデータと表の形をすべて照合する。前は配列の長さも行の範囲も見ずに引いていた）
    const gguf::Tensor& pt = f.t("per_layer_token_embd.weight");
    if (pt.nd != 2 || pt.ne[2] != 1 || pt.ne[3] != 1) bad(pt.name, "must be a 2-D table");
    if (pt.ne[0] != PLE_DIM) bad(pt.name, "row width must be embedding_length_per_layer_input");
    if (pt.type == hf::GT_FP8_PLE) {  // 0060: HF の FP8 の表（mmap の 128 枚。Codex #4: このモデルの表）
      const hf::Model* hm = hf::model_of(f);
      if (!hm) bad(pt.name, "FP8 PLE table without an HF model");
      ple.fp8 = &hm->ple; ple.type = pt.type; ple.dim = (int)pt.ne[0]; ple.row_bytes = hm->ple.row_bytes();
    } else {
      if (!host_dequant_ok(pt.type) || !pt.data) bad(pt.name, "unsupported type");  // 0069: Q5_1 は GPU の形式なし（ホストで値にする）
      ple.data = pt.data; ple.type = pt.type; ple.dim = (int)pt.ne[0]; ple.row_bytes = ggml_row_bytes(pt.type, pt.ne[0]);
      if ((uint64_t)pt.ne[1] * ple.row_bytes > pt.nbytes) bad(pt.name, "table data is shorter than its shape needs");
    }
    const uint64_t ple_rows = (uint64_t)pt.ne[1];
    ple.H.n_gram = (int)f.n("qwen4exp.ple.ngram_size");
    {
      const double hp = f.n("qwen4exp.ple.heads_per_ngram");
      if (!(hp >= 1 && hp <= 32 && hp == (int)hp)) { fprintf(stderr, "senkou: qwen4exp.ple.heads_per_ngram = %g is out of range\n", hp); exit(1); }
      ple.H.per_gram = (int)hp;
    }
    if (ple.H.n_gram < 2 || ple.H.n_gram > 8) { fprintf(stderr, "senkou: qwen4exp.ple.ngram_size = %d (2..8)\n", ple.H.n_gram); exit(1); }
    ple.H.n_heads = (ple.H.n_gram - 1) * ple.H.per_gram;
    // 行の幅の合計（ヘッド数 × 行の幅）が E（PLE の出力 [16][160] = 2560）
    if (ple.H.n_heads != PLE_NHEADS || (int64_t)ple.H.n_heads * ple.dim != E) {
      fprintf(stderr, "senkou: PLE heads %d x width %d = %lld, senkou expects %d x %d = %d\n", ple.H.n_heads, ple.dim, (long long)ple.H.n_heads * ple.dim, PLE_NHEADS, PLE_DIM, E);
      exit(1);
    }
    ple.H.eos = (int64_t)f.n("qwen4exp.ple.eos_token_id");
    const auto& mu = f.u64("qwen4exp.ple.layer_multipliers");
    const auto& of = f.u64("qwen4exp.ple.head_offsets");
    const auto& vs = f.u64("qwen4exp.ple.head_vocab_sizes");
    if ((int)mu.size() < ple.H.n_gram) { fprintf(stderr, "senkou: qwen4exp.ple.layer_multipliers has %zu entries (< ngram_size %d)\n", mu.size(), ple.H.n_gram); exit(1); }
    if ((int)of.size() != ple.H.n_heads || (int)vs.size() != ple.H.n_heads) {
      fprintf(stderr, "senkou: qwen4exp.ple.head_offsets / head_vocab_sizes have %zu / %zu entries (expected %d)\n", of.size(), vs.size(), ple.H.n_heads);
      exit(1);
    }
    for (int h = 0; h < ple.H.n_heads; h++) {
      // 行番号 = (hash % vocab) + offset が 0..vocab−1 + offset、つまり [offset, offset + vocab) が表の行数に収まること
      if (vs[h] == 0 || vs[h] > UINT32_MAX || of[h] > UINT32_MAX || of[h] + vs[h] > ple_rows) {
        fprintf(stderr, "senkou: PLE head %d: offset %llu + vocab %llu is outside per_layer_token_embd (%llu rows) or zero\n", h,
                (unsigned long long)of[h], (unsigned long long)vs[h], (unsigned long long)ple_rows);
        exit(1);
      }
    }
    for (int i = 0; i < ple.H.n_gram; i++) ple.H.mult[i] = mu[i];
    for (int h = 0; h < ple.H.n_heads; h++) { ple.H.offs[h] = (uint32_t)of[h]; ple.H.vocab[h] = (uint32_t)vs[h]; }
    {
      const uintptr_t pg = host_page_size();
      if (ple.fp8) for (const uint8_t* p : ple.fp8->parts) madvise((void*)((uintptr_t)p & ~(pg - 1)), (size_t)ple.fp8->rows_per * ple.fp8->row_bytes() + ((uintptr_t)p & (pg - 1)), MADV_RANDOM);
      else madvise((void*)((uintptr_t)pt.data & ~(pg - 1)), (size_t)pg, MADV_RANDOM);
    }
  }
  // 重みを GPU へ（open_meta の後）
  void load() {
    // 1 周目: 大きさ、2 周目: 写す
    A.dry = true; A.off = 0;
    load_all();
    A.size = A.off + 64;
    fprintf(stderr, "senkou: weights on GPU %.2f GiB (", A.size / 1073741824.0);
    for (int i = 0; i < FMT_COUNT; i++) if (bytes_by_fmt[i]) fprintf(stderr, " %s %.2f", fmt_name(i), bytes_by_fmt[i] / 1073741824.0);
    fprintf(stderr, " )\n");
    SENKOU_CK(cudaMalloc((void**)&A.base, A.size));
    A.dry = false; A.off = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (has_cal) cal_up.open(calf.fd);
    load_all();
    if (has_cal) cal_up.finish();
    fprintf(stderr, "senkou: loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (has_cal) {
      int unused = 0, skipped = 0;
      for (size_t i = 0; i < calf.ent.size(); i++) {
        if (calf.used[i]) continue;
        if (cal_skipped(calf.ent[i].name)) { skipped++; continue; }
        if (calf.ent[i].src == 1 && !has_mtp) { skipped++; continue; }
        // Codex #12: 内蔵 MTP（blk.n_layer）を読まないとき（--draft 0）は、その項目も使わない
        if (!has_mtp && std::string(calf.ent[i].name).rfind("blk." + std::to_string(n_layer) + ".", 0) == 0) { skipped++; continue; }
        unused++; if (unused <= 5) fprintf(stderr, "senkou: cal: unused entry %s (src %d rows %lld)\n", calf.ent[i].name, calf.ent[i].src, (long long)calf.ent[i].nr);
      }
      fprintf(stderr, "senkou: cal: %d tensors (%.2f GiB) from .senkoucal, %d skipped (--cal-skip / no MTP), %d unused\n", cal_hits, cal_bytes / 1073741824.0, skipped, unused);
      if (unused) { fprintf(stderr, "senkou: cal: entries did not match any tensor that senkou loads\n"); exit(1); }
    }
  }
};

}  // namespace senkou
