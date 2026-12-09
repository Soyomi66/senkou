// 0062: 常駐の serve（senkou / senkou_35b --serve --serve-sock PATH）。senkou.cu の main から呼ぶ（Engine / Args / RunCfg / AdaptDepth の後で include）。
//
// IPC: Unix ドメインソケット（SOCK_STREAM）に 1 行 1 個の JSON（NDJSON）。受け付け・読み書きは serve_io.hpp（接続は conn_id で区別）。
//   要求  {"op":"submit","id":"r1","prompt":[ids],"max_tokens":256,"temperature":0,"top_p":1,"top_k":0,"min_p":0,"seed":0,"stop":[ids],
//          "cache_at":[n],"ignore_eos":0}（cache_at: 最後のブロック境界のほかに、n の手前の境界でも prefix のスナップショットを取る。最大 8 個）
//         {"op":"cancel","id":"r1"}  {"op":"health"}  {"op":"metrics"}  {"op":"cache","action":"drop_ram"|"flush_ssd"}  {"op":"shutdown"}
//         health / metrics / cache に "id"（文字列か整数）があれば、応答にそのまま付ける
//   応答  {"type":"token","id":"r1","ids":[...]}  {"type":"done","id":"r1","reason":"stop|length|cancel",...}
//         {"type":"error","id":"r1","message":"..."}  {"type":"status",...}  {"type":"metrics",...}
//   整数の欄（prompt / stop の id、max_tokens、top_k、seed、cache_at）は整数の字面だけを受け、int64 / uint64 で範囲を確かめる
// スケジューラ（GPU は 1 本のスレッド）: 空きスロットがあれば 1 件ずつ prefill（prefix cache を引く）。生成中があるときは prefill を
// 続けて PF_QUOTA 件までにして、生成中の decode を 1 段はさむ（短い要求が続いても生成中が止まらない）。生成中が 1 件で greedy なら
// CLI と同じ S=1 の投機のラウンド（スロットごとの CUDA Graph）、2 件以上かサンプリングならまとめた decode（T = 生成中の数、グラフは T ごと）。
// 待ちの要求は全体 MAX_PENDING 件・接続ごと MAX_PENDING_CONN 件・トークン数 pending_tok_cap まで。超えたら error を返す。
#pragma once
#include <signal.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>
#include <thread>
#include "serve_io.hpp"
#include "prefix_cache.hpp"

extern char** environ;

namespace serve {

// ---------------------------------------------------------------- PLE の先読み（mincore で常駐でない行だけ。別スレッド）
class PleWorker {
 public:
  const PleTable* ple = nullptr;
  std::mutex mu; std::condition_variable cv; std::deque<std::vector<int>> jobs; std::atomic<bool> stop{false};
  std::thread th;
  void start(const PleTable* p) { ple = p; th = std::thread([this] { loop(); }); }
  void submit(const std::vector<int>& h) {
    { std::lock_guard<std::mutex> g(mu); if (jobs.size() >= 64) jobs.pop_front(); jobs.push_back(h); }  // 先読みだけなので古いものは捨ててよい
    cv.notify_one();
  }
  void shutdown() { stop = true; cv.notify_all(); if (th.joinable()) th.join(); }
 private:
  void loop() {
    while (!stop) {
      std::vector<int> h;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !jobs.empty() || stop; });
        if (jobs.empty()) continue;
        h = std::move(jobs.front()); jobs.pop_front();
      }
      for (int t = 0; t < (int)h.size() && !stop; t++) ple->prefetch(h.data(), t);
    }
  }
};

// ---------------------------------------------------------------- 要求とスロット
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
struct Req {
  std::string id; uint64_t conn = 0;  // Codex #3: 接続は conn_id（fd の番号は使い回される）
  std::vector<int> prompt; int max_tokens = 256;
  float temperature = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; uint64_t seed = 0;
  std::vector<int> stop_ids;
  std::vector<int> cache_at;  // ここ（の手前のブロック境界）でもスナップショットを取る（共有の system prompt や前のターンの終わり）
  bool ignore_eos = false;    // 計測用: eos で止めない（stop の id では止める）
  Clock::time_point t_recv;
  bool internal = false;  // ウォームアップ（出力を送らない）
};
struct Slot {
  bool active = false, cancel = false, spec_ready = false;
  Req req;
  std::vector<int> hist;  // プロンプト + 生成（末尾 = 次の入力。位置 pos）
  int pos = 0, ngen = 0, nd = 0, cached = 0, prompt_n = 0;
  int cap = 0;            // 0067 wave4: このスロットの位置の上限（eng.slot_ctx。--long-ctx では最後のスロットだけ長い）
  int bdraft = -1;        // 0064: まとめた投機の次のドラフト（位置 pos + 1。-1 = なし）
  AdaptDepth ad;
  DfGate dg;              // 0068: DFlash2 のゲート（要求ごと）
  uint64_t rng = 0;
  std::vector<int> out;   // まだ送っていないトークン
  double ttft_ms = 0, prefill_ms = 0; Clock::time_point t_dec0;
  std::string reason;
  bool greedy() const { return req.temperature <= 0.f; }
};

// splitmix64
inline uint64_t mix64(uint64_t x) { x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }

// mmap したファイルの中身の指紋（Codex #7）: 大きさ、先頭と末尾の 1 MiB、等間隔の 63 か所の 64 KiB。全体（60 GB）は読まない
inline uint64_t fp_bytes(const uint8_t* base, size_t size, uint64_t h) {
  h = pfx::hash64(&size, sizeof size, h ^ 0xF1F1F1F1ull);
  if (!base || !size) return h;
  auto take = [&](size_t off, size_t len) { len = std::min(len, size - off); h = pfx::hash64(base + off, len, h ^ (uint64_t)off); };
  const size_t W = (size_t)1 << 20;
  take(0, W);
  if (size > W) take(size - W, W);
  for (int i = 1; i < 64; i++) take(size / 64 * (size_t)i, (size_t)65536);
  return h;
}

// ---------------------------------------------------------------- 本体
class Server {
 public:
  static constexpr int PF_QUOTA = 2;              // 生成中があるとき、続けてよい prefill の件数（Codex #10）
  static constexpr size_t MAX_PENDING = 256, MAX_PENDING_CONN = 64, MAX_STOP = 256;
  Engine& eng; Args& a; RunCfg cfg; Vocab& vocab; int eos; bool use_graph; int* d_first;
  Ipc ipc; PleWorker plew;
  pfx::Cache cache; bool cache_on = false; int blk = 0;
  std::vector<Slot> slots;
  std::deque<Req> pending;
  size_t pending_tok = 0, pending_tok_cap = 0;
  int pf_streak = 0;
  int Kd = 0;
  int df_owner = -1, df_next = -1;  // 0068: ドラフト（DFlash2）の KV を持つスロットと、次に足す位置（違えば spec_init で ctx を空に）
  int df_d0() const { return eng.df && eng.df->hybrid && Kd > 0 ? 1 : 0; }
  // 計数
  int s1_owner = -1;
  size_t rr_next = 0;  // エンジン共有のドラフトの入れ物（eng.tok / h_tok / ctl）を今持っている S=1 のスロット。prefill とまとめた decode が上書きする
  long n_req = 0, n_done = 0, n_prompt_tok = 0, n_cached_tok = 0, n_gen = 0, n_prefill_tok = 0, s1_rounds = 0, b_steps = 0, b_rows = 0, n_rejected = 0, b_acc_rows = 0, b_acc_ok = 0;
  double t_decode = 0, t_prefill = 0, warmup_s = 0, t_snap_save = 0, t_snap_load = 0, t_sig = 0;
  std::vector<double> ttfts;
  std::atomic<bool>* quit;

  Server(Engine& e, Args& a_, const RunCfg& c, Vocab& v, int eos_, bool ug, int* df, std::atomic<bool>* q)
      : eng(e), a(a_), cfg(c), vocab(v), eos(eos_), use_graph(ug), d_first(df), quit(q) {}

  int pick_nd(const Ctl& c) const {
    const std::vector<float>& gthr = cfg.vgate.empty() ? cfg.gate : cfg.vgate;
    if (gthr.empty()) return Kd;
    for (int j = 0; j < Kd; j++) {
      const float th = cfg.vgate.empty() ? (j < (int)gthr.size() ? gthr[j] : -1.f) : gthr[std::min<size_t>(j, gthr.size() - 1)];
      if ((cfg.gate_cum ? c.cum[j] : c.conf[j]) < th) return j;
    }
    return Kd;
  }
  AdaptDepth new_ad() const {
    AdaptDepth ad; ad.on = a.adapt && Kd > 0; ad.dmin = a.adapt_min; ad.dmax = std::min(a.adapt_max, Kd); ad.cost = a.adapt_cost; ad.alpha = a.adapt_ema; ad.prior = a.adapt_prior;
    ad.reset();
    return ad;
  }

  // ---- 状態の写し（prefix cache）。位置 0..L−1 の KV / indexer、GDN の S と ring、PLE の ring、hcarry
  size_t snap_bytes(int L) const {
    size_t n = 0;
    for (size_t i = 0; i < eng.kvb.size(); i++) n += (size_t)L * NKV * HD * kv_el() * 2 + (size_t)L * IDX_D * 4 + (size_t)(L / IDX_CR) * IDX_D * 4;
    for (auto& Lw : eng.W.L) if (Lw.recr) n += (size_t)NVH * DS * DS * 4 + (size_t)GDN_RING * QKV * 4;
    n += (size_t)PLE_RING * HCD * 4 + (size_t)HCD * 4;
    return n;
  }
  size_t kv_el() const { return eng.kv16 ? 2 : 4; }  // 0067 wave4: K / V の 1 要素のバイト数
  // 位置 L のあとで変わる小さな状態（GDN の S と ring、PLE の ring、hcarry）の大きさ。KV / indexer の 0..L−1 は後の prefill で変わらない
  size_t snap_small_bytes() const {
    size_t n = 0;
    for (auto& Lw : eng.W.L) if (Lw.recr) n += (size_t)NVH * DS * DS * 4 + (size_t)GDN_RING * QKV * 4;
    return n + (size_t)PLE_RING * HCD * 4 + (size_t)HCD * 4;
  }
  template <class F> void small_parts(F&& f) {
    for (size_t il = 0; il < eng.W.L.size(); il++) if (eng.W.L[il].recr) { f(eng.gS[il], (size_t)NVH * DS * DS * 4); f(eng.gRing[il], (size_t)GDN_RING * QKV * 4); }
    f(eng.ple_ring, (size_t)PLE_RING * HCD * 4);
    f(eng.hcarry, (size_t)HCD * 4);
  }
  // 小さな状態を GPU の退避先 dst へ（eng.st の順で、その時点の値）
  void stash_small(uint8_t* dst) {
    small_parts([&](void* dev, size_t bytes) { SENKOU_CK(cudaMemcpyAsync(dst, dev, bytes, cudaMemcpyDeviceToDevice, eng.st)); dst += bytes; });
  }
  // 今 bind しているスロット。p から avail バイトが使える領域で、snap_bytes(L) が収まらなければ何もしないで false（Codex #6）。
  // stash があれば小さな状態はそこ（stash_small で退避した位置 L の値）から写す
  bool snap_copy(int L, uint8_t* p, size_t avail, bool save, const uint8_t* stash = nullptr) {
    const size_t total = snap_bytes(L);
    if (L <= 0 || L > eng.slot_ctx(eng.cur_slot) || avail < total) return false;
    // 塊（posix_memalign のページング可能な領域）を写す間だけページを固定する。固定しないと D2H がドライバの小さな中継バッファ
    // 経由になり、390 MB に 3.2 s かかった（0062 の初回。固定すると数十 ms）。固定に失敗したら固定なしで写す。
    // 0065: 固定はページを触るので 1.5 GB で約 220 ms（SnapJob で最初のトークンの後に回す）
    uint8_t* const p0 = p;
    const bool reg = cudaHostRegister(p0, total, cudaHostRegisterDefault) == cudaSuccess;
    if (!reg) cudaGetLastError();
    auto cp = [&](void* dev, size_t bytes) {
      if (save) SENKOU_CK(cudaMemcpyAsync(p, dev, bytes, cudaMemcpyDeviceToHost, eng.st));
      else SENKOU_CK(cudaMemcpyAsync(dev, p, bytes, cudaMemcpyHostToDevice, eng.st));
      p += bytes;
    };
    for (auto& c : eng.kvc) {
      cp(c.K, (size_t)L * NKV * HD * kv_el()); cp(c.V, (size_t)L * NKV * HD * kv_el());
      cp(c.IK, (size_t)L * IDX_D * 4); cp(c.IP, (size_t)(L / IDX_CR) * IDX_D * 4);
    }
    if (stash && save) cp((void*)stash, snap_small_bytes());
    else small_parts(cp);
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    if (reg) SENKOU_CK(cudaHostUnregister(p0));
    return true;
  }
  // 0065: prefill の途中の写し（KV の 0..L−1 と、L の時点で GPU に退避した小さな状態）を、最初のトークンを返した後に回す。
  // 前は prefill の中で固定 220 + 写し 23 + seal 60 ms（32K で 1.5 GB）。固定を別スレッドで prefill と重ねると prefill が約 0.25 s 遅れた
  struct SnapJob { int L = 0; std::unique_ptr<pfx::Blob> blob; uint8_t* stash = nullptr; };
  std::vector<uint8_t*> stash_pool;  // 退避先（snap_small_bytes の大きさ。使い回す）
  std::vector<SnapJob> snap_jobs;
  void snap_begin(int L, const std::vector<int>& prompt, uint32_t var) {
    auto ts = Clock::now();
    const size_t need = snap_bytes(L);
    // RAM にも SSD にも入らない大きさは作らない（前は 87K で 5 GB を写してから捨てていた）
    if (need > cache.ram_cap && cache.ssd_dir.empty()) return;
    SnapJob j; j.L = L;
    j.blob = pfx::make_blob(prompt.data(), L, need, cache.sig, var);
    if (!j.blob) return;
    if (stash_pool.size() <= snap_jobs.size()) { uint8_t* d; SENKOU_CK(cudaMalloc(&d, snap_small_bytes())); stash_pool.push_back(d); }
    j.stash = stash_pool[snap_jobs.size()];
    stash_small(j.stash);
    snap_jobs.push_back(std::move(j));
    t_snap_save += ms_since(ts);
  }
  void snap_finish() {
    for (auto& j : snap_jobs) {
      auto ts = Clock::now();
      if (snap_copy(j.L, j.blob->payload(), j.blob->bytes - j.blob->hdr().payload_off, true, j.stash)) {
        const double tm1 = ms_since(ts);
        pfx::seal(*j.blob);
        if (getenv("SENKOU_SNAP_T")) fprintf(stderr, "senkou: snap %d: copy %.1f seal %.1f ms\n", j.L, tm1, ms_since(ts) - tm1);
        cache.put(std::move(j.blob));
      }
      t_snap_save += ms_since(ts);
    }
    snap_jobs.clear();
  }
  // Codex #12: 同じトークン列でも値の変わる prefill の条件。M9 の FA は要求全体の長さ Nb が F16_MAXPOS 以下なら fp16 の k_fa16、
  // 超えれば fp32 の k_pf_attn（pf_run の fa_ref）。塊の鍵に混ぜ、違う経路のスナップショットを使わない
  uint32_t variant_for(int Nb) const { return (eng.pf_m9 && Nb > F16_MAXPOS) ? 1u : 0u; }
  // Codex #7: モデル・設定の印。読んだ重み（GGUF / HF / .senkoucal）の中身の指紋とテンソル表、実際に効いている数値の設定（exact、fp16、
  // SENKOU_* の環境変数、量子化、MoE の top-p など）、引数（serve だけの引数は除く）
  uint64_t cache_sig() {
    auto t0 = Clock::now();
    uint64_t h = 0x5544345046580002ull;
    auto mix = [&](const std::string& s) { h = pfx::hash64(s.data(), s.size(), h); };
    auto tens = [&](const gguf::File& g) {
      for (auto& kv : g.tensors) {
        const gguf::Tensor& t = kv.second;
        char b[160]; snprintf(b, sizeof b, "|%u|%lld,%lld,%lld,%lld|%llu|", t.type, (long long)t.ne[0], (long long)t.ne[1], (long long)t.ne[2], (long long)t.ne[3],
                              (unsigned long long)t.nbytes);
        mix(kv.first + b);
        if (t.data && t.nbytes) h = pfx::hash64(t.data, (size_t)std::min<uint64_t>(t.nbytes, 4096), h);
      }
      for (auto& s : g.shards) { mix("shard"); h = fp_bytes(s.base, s.size, h); }
    };
    tens(eng.W.f);
    tens(eng.W.fm);
    if (eng.W.hf_dir) if (const hf::Model* m = hf::model_of(eng.W.f)) for (auto& mp : m->S.maps) { mix("hf"); h = fp_bytes((const uint8_t*)mp.first, mp.second, h); }
    if (eng.W.has_cal) { mix("cal"); h = fp_bytes(eng.W.calf.base, eng.W.calf.size, h); }
    const Opts& o = eng.W.o;
    char b[1024];
    snprintf(b, sizeof b,
             "E%d|L%zu|kv%zu|B%d|pfb%d|pfmin%d|fast%d|exact%d|fp16 %d tcdn %d tcgu %d m9 %d strict %d|hcf %d mm %d shpar %d|mtp %d int %d Kd %d|"
             "dense %d hcq8q4 %d hcq4 %d rq8 %d mtpq4 %d edq4 %d gui8 %d ha %d dha %d h2 %d dh2 %d cal %d %d|topp %.9g %.9g %.9g mink %d|vocab %d",
             E, eng.W.L.size(), eng.kvb.size(), blk, a.pf_batch, a.pf_min, (int)a.fast_pf, (int)a.exact, (int)eng.pf_fp16, (int)eng.pf_tc_dn, (int)eng.pf_tc_gu,
             (int)eng.pf_m9, (int)eng.pfg.strict, (int)eng.hc_fuse, (int)eng.moe_merge, (int)eng.sh_par, (int)eng.W.has_mtp, (int)eng.W.mtp_internal, Kd,
             (int)o.dense, (int)o.hc_q8q4, (int)o.hc_q4, (int)o.router_q8, (int)o.mtp_q4, (int)o.exp_down_q4, (int)o.gu_i8, o.head_approx, o.draft_head_approx,
             (int)o.head_2bit, (int)o.draft_head_2bit, (int)eng.W.has_cal, eng.W.cal_hits, (double)cfg.topp, (double)cfg.tail_topp, (double)cfg.mtp_topp, cfg.mink,
             eng.W.vocab);
    mix(b);
    // 0067 wave4: KV の要素の型（fp32 と fp16 のスナップショットを混ぜない。fp32 のときは前の指紋のまま。本体の大きさも snap_bytes で別になる）
    if (eng.kv16) mix("kv16 1");
    // 0067: 後から足した量子化の切り替え（既定の値では前の指紋のまま）
    if (o.hc_dn_q8 || o.hc_up_q8) {
      snprintf(b, sizeof b, "hcq8 %d %d", (int)o.hc_dn_q8, (int)o.hc_up_q8);
      mix(b);
    }
    for (auto& s : o.cal_skip) mix("calskip|" + s);
    // SENKOU_* の環境変数（SENKOU_PF_M9 / SENKOU_PF_FP16 / SENKOU_PF_TC / SENKOU_PF_SPLITK / SENKOU_SHPAR など。名前順）
    std::vector<std::string> env;
    for (char** e = environ; e && *e; e++) if (strncmp(*e, "SENKOU_", 7) == 0) env.push_back(*e);
    std::sort(env.begin(), env.end());
    for (auto& e : env) mix("env|" + e);
    // 引数（serve だけのものを除く）
    static const std::set<std::string> skip1 = {"--serve-sock", "--max-batch", "--serve-s1-max", "--prefix-ram-mb", "--prefix-ssd-dir", "--prefix-ssd-mb", "--ctx", "--long-ctx", "--n", "--repeat"};
    for (size_t i = 0; i < a.argv_all.size(); i++) {
      const std::string& x = a.argv_all[i];
      if (x == "--serve" || x == "--no-warmup" || x == "--quiet") continue;
      if (skip1.count(x)) { i++; continue; }
      mix("|" + x);
    }
    t_sig = ms_since(t0);
    return h;
  }

  // ---- 送る（送れなければ接続が切れた・溢れた: その要求を止める）
  void send_err(uint64_t conn, const std::string& id, const std::string& m) { ipc.send(conn, "{\"type\":\"error\",\"id\":" + jq(id) + ",\"message\":" + jq(m) + "}"); }
  void flush_out(Slot& S) {
    if (S.out.empty() || S.req.internal) { S.out.clear(); return; }
    if (!ipc.send(S.req.conn, "{\"type\":\"token\",\"id\":" + jq(S.req.id) + ",\"ids\":" + jints(S.out) + "}") && S.active) S.cancel = true;
    S.out.clear();
  }
  void finish(Slot& S, const std::string& reason) {
    S.reason = reason;
    flush_out(S);
    const double dec_ms = ms_since(S.t_dec0);
    if (!S.req.internal) {
      char b[512];
      snprintf(b, sizeof b, ",\"reason\":\"%s\",\"prompt_tokens\":%d,\"cached_tokens\":%d,\"completion_tokens\":%d,\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"decode_tok_s\":%.2f}",
               reason.c_str(), S.prompt_n, S.cached, S.ngen, S.ttft_ms, S.prefill_ms, dec_ms, S.ngen > 1 ? (S.ngen - 1) / (dec_ms / 1e3) : 0.0);
      ipc.send(S.req.conn, "{\"type\":\"done\",\"id\":" + jq(S.req.id) + b);
      n_done++;
    }
    S.active = false; S.spec_ready = false; S.cancel = false;
  }
  // トークン 1 個を出す。止めたら false
  bool emit(Slot& S, int tok) {
    if ((tok == eos && !S.req.ignore_eos) || std::find(S.req.stop_ids.begin(), S.req.stop_ids.end(), tok) != S.req.stop_ids.end()) { finish(S, "stop"); return false; }
    S.out.push_back(tok); S.ngen++; n_gen++;
    if (S.ngen >= S.req.max_tokens) { finish(S, "length"); return false; }
    if (S.pos + 2 * TMAX + 8 >= S.cap) { finish(S, "length"); return false; }
    return true;
  }

  // ---- prefill（CLI と同じ手順。prefix cache の当たりは 0..L−1 を戻して L から）
  int sample_last_row(Slot& S, int row, int nc_stride) {
    const int nc = eng.bcand_n();
    if (eng.o.head_approx == 0) {
      launch_topk(eng.logits + (size_t)row * eng.V, eng.V, nc, nc, nullptr, 1, eng.tk_key, eng.tk_idx, eng.cand, eng.st);
      k_b_cand_vals<<<1, 256, 0, eng.st>>>(eng.logits + (size_t)row * eng.V, eng.V, eng.cand, nc, eng.cvals);
      SENKOU_CK(cudaMemcpyAsync(eng.h_bcand, eng.cand, nc * 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaMemcpyAsync(eng.h_bcval, eng.cvals, nc * 4, cudaMemcpyDeviceToHost, eng.st));
    } else {
      SENKOU_CK(cudaMemcpyAsync(eng.h_bcand, eng.cand + (size_t)row * nc_stride, nc * 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaMemcpyAsync(eng.h_bcval, eng.cvals + (size_t)row * nc_stride, nc * 4, cudaMemcpyDeviceToHost, eng.st));
    }
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    return draw(S, eng.h_bcand, eng.h_bcval, nc);
  }
  int draw(Slot& S, const int* ids, const float* lg, int nc) {
    const uint64_t r = mix64(S.req.seed ^ mix64(S.rng++ + 0x1234567ull));
    const double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    return sample_cands(ids, lg, nc, S.req.temperature, S.req.top_k, S.req.top_p, S.req.min_p, u);
  }
  void prefill(int si) {
    Slot& S = slots[si];
    s1_owner = -1;
    const Req& R = S.req;
    auto t0 = Clock::now();
    eng.bind(si);
    eng.reset_state();
    const std::vector<int>& prompt = R.prompt;
    const int N = (int)prompt.size();
    S.hist = prompt; S.hist.reserve(S.cap + 16);
    S.prompt_n = N; S.cached = 0; S.ngen = 0; S.rng = 0; S.out.clear(); S.ad = new_ad(); S.spec_ready = false;
    if (!R.internal) plew.submit(prompt);
    SENKOU_CK(cudaMemcpyAsync(eng.hist, prompt.data(), (size_t)N * 4, cudaMemcpyHostToDevice, eng.st));
    eng.set_int(eng.d_np, N);
    const bool pf_ok = a.fast_pf && !a.gu_i8;
    int pstart = 0, prevT = 0, lastT = 0, df_lo = 0;
    if (eng.df) eng.df->cap_from = N - df::WIN;
    if (pf_ok && N >= a.pf_min) {
      const int Nb = N - 1;
      const uint32_t var = variant_for(Nb);
      int start = 0;
      if (cache_on && !R.internal) {
        pfx::Hit hit = cache.lookup(prompt, blk, Nb, var);
        if (hit.L > 0 && hit.blob) {
          auto ts = Clock::now();
          const pfx::Header& h = hit.blob->hdr();
          const size_t need = snap_bytes(hit.L);
          // Codex #6: 本体の大きさがこのモデルの snap_bytes(L) と一致し、領域に収まるときだけ写す
          const bool ok = h.payload_bytes == need && h.payload_off <= hit.blob->bytes && hit.blob->bytes - h.payload_off >= need &&
                          snap_copy(hit.L, const_cast<uint8_t*>(hit.blob->payload()), hit.blob->bytes - h.payload_off, false);
          if (ok) {
            t_snap_load += ms_since(ts);
            start = hit.L; S.cached = hit.L;
            if (!a.quiet) fprintf(stderr, "senkou: serve %s: prefix cache %s hit, %d tokens (%.1f ms)\n", R.id.c_str(), hit.tier == 1 ? "RAM" : "SSD", hit.L, ms_since(ts));
          } else {
            fprintf(stderr, "senkou: serve %s: prefix cache entry has payload %llu B, expected %zu B; ignored\n", R.id.c_str(), (unsigned long long)h.payload_bytes, need);
          }
        }
        hit.owned.reset();  // Codex #14: RAM に入れなかった SSD の塊は、写し終えたらすぐ放す
      }
      // 取る位置: 要求の cache_at を切り下げたブロック境界と、最後の境界 Ls。blk は pf のチャンクの倍数なので（run）、
      // そこで止めて続きを pf_run(start) で回しても、止めずに回したときと同じチャンクの切れ目・同じ attention の経路（fa_ref = Nb）になる
      std::vector<int> pts;
      for (int c : R.cache_at) pts.push_back(std::min(c, Nb) / blk * blk);
      pts.push_back(Nb / blk * blk);
      std::sort(pts.begin(), pts.end());
      pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
      std::vector<int> stops;
      for (int Ls : pts)
        if (cache_on && !R.internal && Ls > start && Ls <= Nb && !cache.has(prompt.data(), Ls, var)) stops.push_back(Ls);
      if (!stops.empty() && stops.back() == Nb) {  // 最後の位置ちょうどで取るときは pf_run の後で
        stops.pop_back();
        if (Nb > start) eng.pf_run(prompt, Nb, a.pf_batch, Kd > 0, start, Nb, &stops, [&](int Ls) { snap_begin(Ls, prompt, var); });
        start = Nb;
        snap_begin(Nb, prompt, var);
      }
      df_lo = start;
      if (Nb > start) eng.pf_run(prompt, Nb, a.pf_batch, Kd > 0, start, Nb, &stops, [&](int Ls) { snap_begin(Ls, prompt, var); });
      pstart = Nb;
    }
    const int PC = a.pf_chunk;
    for (int p = pstart; p < N; p += PC) {
      const int T = std::min(PC, N - p);
      lastT = T;
      SENKOU_CK(cudaMemcpyAsync(eng.tok, prompt.data() + p, T * 4, cudaMemcpyHostToDevice, eng.st));
      eng.set_round(eng.R_main, p, prevT);
      eng.upload_ple(S.hist, p, T);
      const bool last = p + T >= N;
      eng.main_pass(T, last);
      if (eng.df) eng.df->tap_to_ring(p, T, eng.st);
      if (Kd > 0) {
        SENKOU_CK(cudaMemcpyAsync(eng.hm, eng.hcarry, HCD * 4, cudaMemcpyDeviceToDevice, eng.st));
        if (T > 1) SENKOU_CK(cudaMemcpyAsync(eng.hm + HCD, eng.res, (size_t)(T - 1) * HCD * 4, cudaMemcpyDeviceToDevice, eng.st));
        SENKOU_CK(cudaMemcpyAsync(eng.hcarry, eng.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, eng.st));
        eng.set_round(eng.R_tmp, p, 0);
        eng.mtp_pass(T, eng.hm, eng.tok, eng.R_tmp, false);
      }
      prevT = T;
    }
    const int last_row = lastT - 1;
    int y0;
    if (!S.greedy()) {
      const int k = std::min(eng.o.head_approx, eng.o.head_2bit ? eng.W.head2.rows : eng.W.head1.rows);
      y0 = sample_last_row(S, last_row, eng.o.head_approx > 0 ? k + 1 : 0);
    } else if (cfg.ban > 1) {
      SENKOU_CK(cudaMemsetAsync(d_first + 1, 0, sizeof(int), eng.st));
      k_ban_first<<<1, 256, 0, eng.st>>>(eng.hist, N - 1, cfg.ban, eng.topc + (size_t)last_row * NCAND, eng.ctrl, d_first, d_first + 1);
      SENKOU_CK(cudaGetLastError());
      int h2[2];
      SENKOU_CK(cudaMemcpyAsync(h2, d_first, 2 * sizeof(int), cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      y0 = h2[0];
    } else {
      SENKOU_CK(cudaMemcpyAsync(&y0, eng.zi + last_row, 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
    }
    eng.set_round(eng.R_main, N, prevT);
    S.pos = N;
    S.hist.push_back(y0);
    eng.set_int(eng.hist + N, y0);
    S.prefill_ms = ms_since(t0);
    S.ttft_ms = ms_since(R.t_recv);
    if (getenv("SENKOU_SERVE_T") && !R.internal)
      fprintf(stderr, "senkou: serve %s: prompt %d, cached %d, prefill %.1f ms, ttft %.1f ms (wait before prefill %.1f ms)\n", R.id.c_str(), N, S.cached, S.prefill_ms, S.ttft_ms,
              std::chrono::duration<double, std::milli>(t0 - R.t_recv).count());
    S.t_dec0 = Clock::now();
    if (!R.internal) {
      n_prefill_tok += N - S.cached; t_prefill += S.prefill_ms / 1e3; n_cached_tok += S.cached; n_prompt_tok += N;
      ttfts.push_back(S.ttft_ms); if (ttfts.size() > 4096) ttfts.erase(ttfts.begin(), ttfts.begin() + 2048);
    }
    if (emit(S, y0)) flush_out(S);
    // 0068: ドラフトの ctx は最初のトークンを送った後に積む（約 2048 位置 × 数本の起動。TTFT に入れない）
    if (eng.df) { eng.df->build_ctx(N, eng.st, df_lo); df_owner = si; df_next = N; S.dg.reset(eng.df->hybrid && eng.df->gate && Kd > 0); }
    snap_finish();
  }

  // ---- S=1: CLI と同じ投機のラウンド
  void spec_init(int si) {
    Slot& S = slots[si];
    eng.bind(si);
    const int y = S.hist.back(), pos = S.pos;
    eng.set_int(eng.hist + pos, y);
    eng.set_int(eng.tok, y);
    const int d0 = S.ad.on ? S.ad.choose() : eng.df ? df_d0() : Kd;
    if (eng.df) {
      if (df_owner != si || df_next != pos) { eng.df->set_lo(pos, eng.st); df_owner = si; df_next = pos; }  // tap の欠けた位置はドラフトの ctx から外す
      eng.set_round(eng.R_tmp, pos, 0);
      if (d0 > 0) {
        eng.mtp_pass(1, eng.hcarry, eng.tok, eng.R_tmp, true);
        k_select<<<1, 256, 0, eng.st>>>(eng.mres, nullptr, 0, eng.hchain, eng.mzi, eng.mzv, eng.mlse, eng.tok + 1, eng.ctl, 0);
      }
      eng.df->forward(eng.tok, eng.R_tmp, eng.W.tok_embd, eng.st);
      eng.df->select(eng.W, eng.score, eng.tk_key, eng.tk_idx, eng.cand, eng.cvals, eng.tok, eng.ctl, d0 > 0, eng.st);
      SENKOU_CK(cudaMemcpyAsync(eng.h_ctl, eng.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaMemcpyAsync(eng.h_tok, eng.tok, TMAX * 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      S.nd = eng.df->pick(*eng.h_ctl);
    } else if (Kd > 0) {
      eng.set_round(eng.R_tmp, pos, 0);
      eng.mtp_pass(1, eng.hcarry, eng.tok, eng.R_tmp, true);
      k_select<<<1, 256, 0, eng.st>>>(eng.mres, nullptr, 0, eng.hchain, eng.mzi, eng.mzv, eng.mlse, eng.tok + 1, eng.ctl, 0);
      for (int j = 1; j < d0; j++) {
        eng.set_round(eng.R_chain + (j - 1), pos + j, 0);
        eng.mtp_pass(1, eng.hchain, eng.tok + j, eng.R_chain + (j - 1), true);
        k_select<<<1, 256, 0, eng.st>>>(eng.mres, nullptr, 0, eng.hchain, eng.mzi, eng.mzv, eng.mlse, eng.tok + j + 1, eng.ctl, j);
      }
      SENKOU_CK(cudaMemcpyAsync(eng.h_ctl, eng.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaMemcpyAsync(eng.h_tok, eng.tok, TMAX * 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      S.nd = S.ad.on ? d0 : pick_nd(*eng.h_ctl);
    } else {
      eng.h_tok[0] = y; S.nd = 0;
    }
    S.spec_ready = true;
  }
  // nd_force >= 0 ならドラフト数を固定（ウォームアップでグラフの組を全部作る）
  void s1_round(int si, int nd_force = -1, int kr_force = -1, int skip_force = -1) {
    Slot& S = slots[si];
    if (!S.spec_ready || s1_owner != si) spec_init(si);  // 別のスロットの S=1・prefill・まとめた decode が入れ物を上書きしていたら作り直す
    s1_owner = si;
    eng.bind(si);
    auto t0 = Clock::now();
    if (nd_force >= 0) S.nd = std::min(nd_force, eng.df ? eng.df->K : Kd);
    if (skip_force >= 0) eng.df_skip = skip_force != 0;
    const int T = S.nd + 1;
    for (int t = 1; t < T; t++) S.hist.push_back(eng.h_tok[t]);
    eng.upload_ple(S.hist, S.pos, T);
    S.hist.resize(S.hist.size() - (T - 1));
    eng.Kr = kr_force >= 0 ? kr_force : (S.ad.on ? S.ad.choose() : eng.df ? df_d0() : Kd);
    if (eng.df && skip_force < 0) eng.df_skip = S.dg.skip();
    const bool skipped = eng.df_skip;
    eng.run_round(T, use_graph);
    S.bdraft = -1;  // まとめた投機のドラフトは古い
    k_save_hcarry<<<1, 256, 0, eng.st>>>(eng.res, eng.sel_row, eng.hcarry);
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    const Ctl c = *eng.h_ctl;
    s1_rounds++;
    bool alive = true;
    for (int i = 0; i < c.n_out && alive; i++) { S.hist.push_back(c.out[i]); alive = emit(S, c.out[i]); }
    S.pos += c.n_out;
    if (eng.df) { df_next = S.pos; if (skip_force < 0) S.dg.observe(c.n_out, ms_since(t0), S.nd, c.a); }
    if (S.ad.on) { S.ad.observe(S.nd, c.a); S.nd = eng.Kr; }
    else S.nd = eng.df ? (skipped ? std::min(eng.Kr, 1) : eng.df->pick(c)) : pick_nd(c);
    eng.df_skip = false;
    t_decode += ms_since(t0) / 1e3;
    if (S.active) flush_out(S);
  }
  // ---- まとめた decode（act のスロットを 1 トークンずつ）
  void batch_step(const std::vector<int>& act) {
    const int T = (int)act.size();
    s1_owner = -1;
    auto t0 = Clock::now();
    std::vector<const std::vector<int>*> hs(T);
    int pos[BMAX];
    for (int t = 0; t < T; t++) {
      Slot& S = slots[act[t]];
      S.spec_ready = false;
      eng.h_bio[t] = act[t]; eng.h_bio[BMAX + t] = S.pos; eng.h_bio[2 * BMAX + t] = S.hist.back();
      hs[t] = &S.hist; pos[t] = S.pos;
    }
    eng.upload_ple_rows(hs, pos, T);
    eng.run_batch(T, use_graph);
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    b_steps++; b_rows += T;
    const int nc = eng.bcand_n();
    for (int t = 0; t < T; t++) {
      Slot& S = slots[act[t]];
      const int tok = S.greedy() ? eng.h_bio[3 * BMAX + t] : draw(S, eng.h_bcand + (size_t)t * nc, eng.h_bcval + (size_t)t * nc, nc);
      S.hist.push_back(tok); S.pos++;
      if (emit(S, tok)) flush_out(S);
    }
    t_decode += ms_since(t0) / 1e3;
  }

  // ---- 0064: まとめた投機。greedy でドラフトのあるストリームは 2 行（[最後のトークン, ドラフト]）、他は 1 行。
  // MTP の行はストリームごとに nr + 1（先頭は (hcarry, 位置 pos のトークン) で KV を埋め直す）。採用は GPU（k_bs_accept）
  bool bspec = false;
  void batch_step_spec(const std::vector<int>& act) {
    s1_owner = -1;
    auto t0 = Clock::now();
    const int nS = (int)act.size(), B = BMAX;
    int* h = eng.h_bs;
    int T = 0, Tm = 0;
    std::vector<const std::vector<int>*> hs;
    std::vector<int> pos, pushed;
    for (int s = 0; s < nS; s++) {
      Slot& S = slots[act[s]];
      S.spec_ready = false;
      const bool d = S.greedy() && S.bdraft >= 0 && 3 * nS <= B;
      const int nr = d ? 2 : 1;
      h[6 * B + s] = act[s]; h[7 * B + s] = T; h[8 * B + s] = nr; h[9 * B + s] = Tm;
      h[3 * B + Tm] = act[s]; h[4 * B + Tm] = S.pos; h[5 * B + Tm] = -1; Tm++;
      if (d) { S.hist.push_back(S.bdraft); pushed.push_back(act[s]); }  // PLE の n-gram はドラフトの位置まで
      for (int i = 0; i < nr; i++) {
        const int t = T + i;
        h[t] = act[s]; h[B + t] = S.pos + i; h[2 * B + t] = S.hist[S.pos + i];
        h[3 * B + Tm] = act[s]; h[4 * B + Tm] = S.pos + i + 1; h[5 * B + Tm] = t; Tm++;
        hs.push_back(&S.hist); pos.push_back(S.pos + i);
      }
      T += nr;
    }
    eng.upload_ple_rows(hs, pos.data(), T);
    for (int si : pushed) slots[si].hist.pop_back();
    eng.run_batch_spec(T, nS, Tm, use_graph);
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    b_steps++; b_rows += T;
    const int nc = eng.bcand_n();
    for (int s = 0; s < nS; s++) {
      Slot& S = slots[act[s]];
      const int r0 = h[7 * B + s], nr = h[8 * B + s], a = h[11 * B + s];
      bool alive = true;
      if (!S.greedy()) {
        const int tok = draw(S, eng.h_bcand + (size_t)r0 * nc, eng.h_bcval + (size_t)r0 * nc, nc);
        S.hist.push_back(tok); S.pos++; alive = emit(S, tok);
        S.bdraft = -1;
      } else {
        for (int i = 0; i < a && alive; i++) {
          const int tok = i + 1 < a ? h[2 * B + r0 + i + 1] : h[14 * B + r0 + i];
          S.hist.push_back(tok); S.pos++; alive = emit(S, tok);
        }
        S.bdraft = alive && Kd > 0 ? h[15 * B + s] : -1;
        b_acc_rows += nr - 1; b_acc_ok += a - 1;
      }
      if (S.active) flush_out(S);
    }
    t_decode += ms_since(t0) / 1e3;
  }

  // ---- メッセージ
  void pending_drop(std::deque<Req>::iterator& it) { pending_tok -= it->prompt.size(); it = pending.erase(it); }
  // Codex #16: 整数の欄は整数の字面だけ（J::i64 / u64）。無い・null なら既定値。合わなければ error を返す
  void handle(Msg& m) {
    if (m.disconnect) {
      for (auto& S : slots) if (S.active && S.req.conn == m.conn) S.cancel = true;
      for (auto it = pending.begin(); it != pending.end();) { if (it->conn == m.conn) pending_drop(it); else ++it; }
      return;
    }
    const std::string op = m.j.str("op");
    const std::string id = m.j.str("id");
    if (op == "submit") {
      Req r; r.id = id.empty() ? "r" + std::to_string(n_req) : id; r.conn = m.conn; r.t_recv = Clock::now();
      auto fail = [&](const std::string& why) { n_rejected++; send_err(m.conn, r.id, why); };
      const J* p = m.j.get("prompt");
      if (!p || p->t != J::ARR || p->a.empty()) { fail("prompt must be a non-empty array of token ids"); return; }
      if (p->a.size() > (size_t)eng.ctx) { fail("prompt too long for --ctx " + std::to_string(eng.ctx)); return; }
      r.prompt.reserve(p->a.size());
      for (auto& x : p->a) {
        int64_t v;
        if (!x.i64(&v) || v < 0 || v >= eng.W.vocab) { fail("token id out of range (integers in [0, vocab))"); return; }
        r.prompt.push_back((int)v);
      }
      auto present = [&](const char* k) -> const J* { const J* x = m.j.get(k); return x && x->t != J::NUL ? x : nullptr; };
      int64_t iv; uint64_t uv;
      if (const J* x = present("max_tokens")) {
        if (!x->i64(&iv)) { fail("max_tokens must be an integer"); return; }
        r.max_tokens = (int)std::max<int64_t>(1, std::min<int64_t>(iv, INT_MAX));
      }
      if (const J* x = present("top_k")) {
        if (!x->i64(&iv)) { fail("top_k must be an integer"); return; }
        r.top_k = iv <= 0 ? 0 : (int)std::min<int64_t>(iv, INT_MAX);  // 0 以下は絞らない
      }
      if (const J* x = present("seed")) {
        if (x->u64(&uv)) r.seed = uv;
        else if (x->i64(&iv)) r.seed = (uint64_t)iv;  // 負の値は 2 の補数（定義された変換）
        else { fail("seed must be an integer in [-2^63, 2^64)"); return; }
      }
      auto real = [&](const char* k, double d, double* out) -> bool {
        const J* x = present(k);
        if (!x) { *out = d; return true; }
        if (x->t != J::NUM || !std::isfinite(x->n)) return false;
        *out = x->n; return true;
      };
      double temp, top_p, min_p;
      if (!real("temperature", 0, &temp) || !real("top_p", 1, &top_p) || !real("min_p", 0, &min_p) ||
          !(temp >= 0.0 && temp <= 1e4) || !(top_p > 0.0 && top_p <= 1.0) || !(min_p >= 0.0 && min_p < 1.0)) { fail("bad sampling parameters"); return; }
      r.temperature = (float)temp; r.top_p = (float)top_p; r.min_p = (float)min_p;
      if (const J* s = present("stop")) {
        if (s->t != J::ARR || s->a.size() > MAX_STOP) { fail("stop must be an array of at most " + std::to_string(MAX_STOP) + " token ids"); return; }
        for (auto& x : s->a) {
          if (!x.i64(&iv) || iv < 0 || iv >= eng.W.vocab) { fail("stop token id out of range"); return; }
          r.stop_ids.push_back((int)iv);
        }
      }
      if (const J* x = present("ignore_eos")) {
        if (x->t == J::BOOL) r.ignore_eos = x->b;
        else if (x->i64(&iv)) r.ignore_eos = iv != 0;
        else { fail("ignore_eos must be a boolean or an integer"); return; }
      }
      if (const J* s = present("cache_at")) {
        if (s->t != J::ARR) { fail("cache_at must be an array of integers"); return; }
        for (auto& x : s->a) {
          if (!x.i64(&iv)) { fail("cache_at must be an array of integers"); return; }
          if (iv > 0 && r.cache_at.size() < 8) r.cache_at.push_back((int)std::min<int64_t>(iv, INT_MAX));
        }
      }
      const int room = eng.ctx - 2 * TMAX - 8 - (int)r.prompt.size();
      if (room < 1) { fail("prompt too long for --ctx " + std::to_string(eng.ctx)); return; }
      r.max_tokens = std::min(r.max_tokens, room);
      // Codex #10: 待ちの上限
      size_t mine = 0; for (auto& q : pending) mine += q.conn == m.conn;
      if (pending.size() >= MAX_PENDING || mine >= MAX_PENDING_CONN || pending_tok + r.prompt.size() > pending_tok_cap) {
        fail("server busy: request queue is full (" + std::to_string(pending.size()) + " requests, " + std::to_string(pending_tok) + " tokens waiting)"); return;
      }
      n_req++;
      pending_tok += r.prompt.size();
      pending.push_back(std::move(r));
    } else if (op == "cancel") {
      for (auto& S : slots) if (S.active && S.req.id == id && S.req.conn == m.conn) S.cancel = true;
      for (auto it = pending.begin(); it != pending.end();) {
        if (it->id == id && it->conn == m.conn) { ipc.send(m.conn, "{\"type\":\"done\",\"id\":" + jq(id) + ",\"reason\":\"cancel\",\"prompt_tokens\":0,\"completion_tokens\":0}"); pending_drop(it); }
        else ++it;
      }
    } else if (op == "health") {
      int act = 0; for (auto& S : slots) act += S.active;
      char b[384];
      snprintf(b, sizeof b, "{\"type\":\"status\",\"ok\":true,\"active_slots\":%d,\"queue_depth\":%zu,\"max_batch\":%d,\"ctx\":%d,\"vocab\":%d,\"eos\":%d,\"arch\":\"%s\"",
               act, pending.size(), (int)slots.size(), eng.ctx, eng.W.vocab, eos, E == 2048 ? "qwen4-35b" : "qwen3.8-125b");
      ipc.send(m.conn, std::string(b) + id_echo(m.j) + "}");
    } else if (op == "metrics") {
      ipc.send(m.conn, metrics_json(id_echo(m.j)));
    } else if (op == "cache") {
      const std::string act = m.j.str("action");
      if (act == "flush_ssd") cache.flush_to_ssd();
      else if (act == "drop_ram") cache.drop_ram_all();
      else if (act == "flush_drop") { cache.flush_to_ssd(); cache.drop_ram_all(); }
      ipc.send(m.conn, "{\"type\":\"status\",\"ok\":true,\"action\":" + jq(act) + id_echo(m.j) + "}");
    } else if (op == "shutdown") {
      *quit = true;
    } else send_err(m.conn, id, "unknown op " + op);
  }
  std::string metrics_json(const std::string& id_field = "") {
    int act = 0; for (auto& S : slots) act += S.active;
    std::vector<double> t = ttfts; std::sort(t.begin(), t.end());
    auto pct = [&](double q) { return t.empty() ? 0.0 : t[std::min(t.size() - 1, (size_t)(q * (t.size() - 1) + 0.5))]; };
    const auto& P = eng.W.ple;
    std::string o = "{\"type\":\"metrics\"" + id_field;
    auto add = [&](const char* k, double v) { o += ",\""; o += k; o += "\":" + jnum(v); };
    add("active_slots", act); add("queue_depth", (double)pending.size()); add("queue_tokens", (double)pending_tok); add("max_batch", (double)slots.size());
    add("requests_total", n_req); add("requests_done", n_done); add("requests_rejected", n_rejected);
    add("prompt_tokens_total", n_prompt_tok); add("cached_tokens_total", n_cached_tok); add("gen_tokens_total", n_gen);
    add("decode_time_s", t_decode); add("decode_tok_s", t_decode > 0 ? n_gen / t_decode : 0);
    add("prefill_tokens_total", n_prefill_tok); add("prefill_time_s", t_prefill); add("prefill_tok_s", t_prefill > 0 ? n_prefill_tok / t_prefill : 0);
    add("ttft_ms_p50", pct(0.5)); add("ttft_ms_p90", pct(0.9));
    add("prefix_ram_hits", cache.st.ram_hits); add("prefix_ssd_hits", cache.st.ssd_hits); add("prefix_misses", cache.st.misses);
    add("prefix_tokens_reused", cache.st.tokens_reused); add("prefix_saved", cache.st.saved); add("prefix_spilled", cache.st.spilled);
    add("prefix_ram_entries", (double)cache.ram_entries()); add("prefix_ram_mb", cache.ram_used / 1e6);
    add("prefix_ssd_entries", (double)cache.ssd_entries()); add("prefix_ssd_mb", cache.ssd_used / 1e6); add("prefix_ssd_bad", cache.st.ssd_bad);
    add("prefix_ssd_io_errors", cache.st.ssd_io_err);
    add("snap_save_ms_total", t_snap_save); add("snap_load_ms_total", t_snap_load);
    add("s1_rounds", s1_rounds); add("batch_steps", b_steps); add("batch_rows", b_rows); add("batch_draft_rows", b_acc_rows); add("batch_draft_ok", b_acc_ok);
    // Codex #18: 先読みのスレッドが原子的に足す計数は、原子的に読む
    add("ple_rows_checked", (double)__atomic_load_n(&P.st_rows, __ATOMIC_RELAXED)); add("ple_rows_resident", (double)__atomic_load_n(&P.st_skip, __ATOMIC_RELAXED));
    add("ple_madvise", (double)__atomic_load_n(&P.st_madv, __ATOMIC_RELAXED)); add("ple_mincore_fail", (double)__atomic_load_n(&P.st_fail, __ATOMIC_RELAXED));
    add("ipc_clients", (double)ipc.n_conns()); add("ipc_slow_dropped", (double)ipc.n_slow_dropped.load()); add("ipc_line_too_long", (double)ipc.n_line_too_long.load());
    add("warmup_s", warmup_s);
    return o + "}";
  }

  // ---- 0067 wave4: スロットの選び方。長いスロット（最後）は --long-ctx のときだけ別扱い
  static constexpr int RESERVE = 2 * TMAX + 8;  // emit が止める余白
  bool needs_long(const Req& r) const { return eng.long_slots() && (int)r.prompt.size() + RESERVE + 1 > eng.ctx_s; }  // 短いスロットに入らない
  int pick_slot(const Req& r, bool long_wait) const {
    if (!eng.long_slots()) {
      for (size_t i = 0; i < slots.size(); i++) if (!slots[i].active) return (int)i;
      return -1;
    }
    const int ls = (int)slots.size() - 1;
    const bool lfree = !slots[ls].active;
    if (needs_long(r)) return lfree ? ls : -1;
    // 出力の長さまで含めて短いスロットに入らない要求は、長い要求が待っていなければ長いスロットを先に（入らなければ短いスロットで上限まで）
    const bool want_long = (long long)r.prompt.size() + r.max_tokens + RESERVE > eng.ctx_s;
    if (want_long && lfree && !long_wait) return ls;
    for (int i = 0; i < ls; i++) if (!slots[i].active) return i;
    return lfree && !long_wait ? ls : -1;
  }
  // ---- 1 回の仕事（受け入れ 1 件か、decode 1 段）。仕事がなければ false
  bool tick() {
    for (size_t i = 0; i < slots.size(); i++) if (slots[i].active && slots[i].cancel) { slots[i].cancel = false; finish(slots[i], "cancel"); }
    bool any_active = false;
    for (auto& S : slots) any_active |= S.active;
    // 空きスロットへ 1 件（prefill の間は他の生成が止まるので、1 回に 1 件まで。生成中があれば PF_QUOTA 件ごとに decode を 1 段はさむ）
    if (!pending.empty() && (!any_active || pf_streak < PF_QUOTA)) {
      // 0067 wave4: 待ちの先頭から順に、入るスロットがある最初の要求を入れる（--long-ctx でなければ先頭を最初の空きスロットへ = 前と同じ）
      bool long_wait = false;
      for (auto& q : pending) long_wait |= needs_long(q);
      for (auto it = pending.begin(); it != pending.end(); ++it) {
        const int si = pick_slot(*it, long_wait);
        if (si < 0) continue;
        Slot& S = slots[si];
        S = Slot{}; S.active = true; S.req = std::move(*it); pending.erase(it);
        pending_tok -= S.req.prompt.size();
        S.cap = eng.slot_ctx(si);
        S.req.max_tokens = std::max(1, std::min(S.req.max_tokens, S.cap - RESERVE - (int)S.req.prompt.size()));
        pf_streak++;
        prefill(si);
        return true;
      }
    }
    std::vector<int> act;
    for (size_t i = 0; i < slots.size(); i++) if (slots[i].active) act.push_back((int)i);
    if (act.empty()) return false;
    pf_streak = 0;
    // greedy が --serve-s1-max 件以下なら S=1 の投機のラウンドを順番に。スロットを替えるたびに spec_init（MTP の最初のドラフト）をやり直すので、
    // 2 件ではまとめた decode より遅かった（0062 の A/B: 125B 92.2 対 94.8、35B 104.3 対 125.0 tok/s）。既定は 1（2 件以上はまとめた decode）
    bool all_greedy = true;
    for (int i : act) all_greedy = all_greedy && slots[i].greedy();
    if (all_greedy && (int)act.size() <= std::max(1, a.serve_s1_max)) {
      const int si = act[rr_next++ % act.size()];
      s1_round(si);
    } else if (bspec) batch_step_spec(act);
    else batch_step(act);
    return true;
  }

  // ---- ウォームアップ: 全スロットで短い要求を通し（prefill、S=1 の (T, Kr) の組すべて）、まとめた decode を T = 1..maxb で 1 段ずつ
  // Codex #2: 合成のプロンプトの長さは ctx から、強制するラウンドの分と emit の余白を引いた範囲に収める。スロットが止まったら（emit が
  // ctx の余白で止める）、そのスロットの残りのラウンドとまとめた decode には入れない
  void warmup() {
    auto t0 = Clock::now();
    std::vector<int> combosT, combosK;
    if (eng.df) { for (int t = 1; t <= eng.df->K + 1; t++) combosT.push_back(t); combosK.push_back(df_d0()); }
    else if (a.adapt && Kd > 0) { for (int t = a.adapt_min + 1; t <= std::min(a.adapt_max, Kd) + 1; t++) combosT.push_back(t); for (int k = a.adapt_min; k <= std::min(a.adapt_max, Kd); k++) combosK.push_back(k); }
    else { if (!cfg.gate.empty() || !cfg.vgate.empty()) for (int t = 1; t <= Kd + 1; t++) combosT.push_back(t); else combosT.push_back(Kd + 1); combosK.push_back(Kd); }
    const int reserve = 2 * TMAX + 8;  // emit が止める余白
    const int rounds = (int)(combosT.size() * combosK.size()) * TMAX + (int)slots.size() + 1;
    const int np = std::min(std::max(a.pf_min, 64) + 16, eng.slot_ctx(0) - reserve - 1 - rounds);
    int warmed = 0;
    for (size_t si = 0; si < slots.size(); si++) {
      Slot& S = slots[si];
      S = Slot{};
      if (np < 1) continue;  // ctx が小さすぎる: 温めない（グラフは最初の要求で作る）
      S.active = true; S.cap = eng.slot_ctx((int)si);
      S.req.internal = true; S.req.ignore_eos = true; S.req.max_tokens = 1 << 20; S.req.t_recv = Clock::now();
      for (int i = 0; i < np; i++) S.req.prompt.push_back(1000 + (int)((i * 7919u + si * 131u) % 20000u));
      prefill((int)si);
      for (int T : combosT) for (int K : combosK) if (S.active) s1_round((int)si, T - 1, K, eng.df ? 0 : -1);
      if (eng.df && df_d0() > 0 && S.active) s1_round((int)si, 1, df_d0(), 1);  // 0068: ゲートの skip 段のグラフ（T = 2）
      warmed++;
    }
    for (int T = 1; T <= (int)slots.size(); T++) {
      std::vector<int> act; for (int t = 0; t < T; t++) if (slots[t].active) act.push_back(t);
      if (act.empty()) continue;
      if (bspec) { for (int k = 0; k < 2; k++) { for (int si : act) if (k == 0) slots[si].bdraft = -1; batch_step_spec(act); } }  // ドラフトなし / あり
      else batch_step(act);
    }
    for (size_t si = 0; si < slots.size(); si++) { Slot& S = slots[si]; S = Slot{}; eng.bind((int)si); eng.reset_state(); eng.set_round(eng.R_main, 0, 0); }
    s1_owner = -1;
    eng.bind(0);
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    s1_rounds = b_steps = b_rows = b_acc_rows = b_acc_ok = 0; n_gen = 0; t_decode = 0;
    warmup_s = std::chrono::duration<double>(Clock::now() - t0).count();
    fprintf(stderr, "senkou: serve warmup %.2f s (%d/%zu slots, prompt %d tokens, S=1 graphs T {", warmup_s, warmed, slots.size(), std::max(np, 0));
    for (int T : combosT) fprintf(stderr, " %d", T);
    fprintf(stderr, " } x Kr {"); for (int K : combosK) fprintf(stderr, " %d", K);
    fprintf(stderr, " }, batch T 1..%zu)\n", slots.size());
  }

  int run() {
    Kd = cfg.draft;
    eng.Kd = Kd; eng.eps = cfg.eps; eng.eps_list = cfg.eps_list; eng.eps_sum = cfg.eps_sum; eng.eps_copy = cfg.eps_copy; eng.ban_n = cfg.ban; eng.o.head_approx = cfg.head_approx;
    eng.o.draft_head_approx = cfg.dha; eng.rep_w = cfg.rep_w; eng.rep_n = std::max(2, cfg.rep_n); eng.pmin = cfg.pmin;
    eng.topp_main = MoeTopP{cfg.topp, cfg.tail_topp < 0.f ? cfg.topp : cfg.tail_topp, cfg.mink};
    eng.topp_mtp = MoeTopP{cfg.mtp_topp, cfg.mtp_topp, cfg.mink};
    eng.vgate = cfg.vgate; eng.vgate_cum = cfg.gate_cum; eng.Kr = Kd;
    slots.resize(eng.maxb);
    pending_tok_cap = std::max((size_t)std::max(eng.slot_ctx(0), 1) * 64, (size_t)eng.ctx * 4);
    // prefix の切れ目 = まとめた prefill の塊（pf_batch）と indexer の圧縮（IDX_CR）の公倍数。Codex #12: 前は pf_batch を IDX_CR に
    // 切り下げていたので、--pf-chunk 5 では 4 で切れて、続きのチャンクの境目が冷えた計算とずれた
    {
      const long long pb = std::max(1, a.pf_batch);
      long long g = pb, r = IDX_CR; while (r) { const long long t = g % r; g = r; r = t; }
      const long long l = pb / g * IDX_CR;
      blk = (int)std::min<long long>(l, INT_MAX / 2);
    }
    const bool pf_ok = a.fast_pf && !a.gu_i8;
    cache_on = pf_ok && (a.prefix_ram_mb > 0 || !a.prefix_ssd_dir.empty());
    if (cache_on) cache.sig = cache_sig();
    cache.ram_cap = (size_t)std::max(0, a.prefix_ram_mb) << 20;
    cache.ssd_cap = (size_t)std::max(0, a.prefix_ssd_mb) << 20;
    cache.ssd_dir = a.prefix_ssd_dir;
    cache.verbose = !a.quiet;
    cache.payload_of = [this](uint32_t n) -> uint64_t { return n > (uint32_t)eng.ctx ? 0 : (uint64_t)snap_bytes((int)n); };
    if (cache_on) cache.open_ssd();
    eng.W.ple.gate_mincore = true;
    plew.start(&eng.W.ple);
    {
      size_t freeb = 0, tot = 0; cudaMemGetInfo(&freeb, &tot);
      if (eng.long_slots()) fprintf(stderr, "senkou: serve: slots 0..%d ctx %d, slot %d ctx %d (--long-ctx)\n", eng.maxb - 2, eng.ctx_s, eng.maxb - 1, eng.ctx);
      fprintf(stderr, "senkou: serve: %d slots, ctx %d, draft %d, prefix cache %s (block %d, RAM %d MB, SSD %s %d MB, %.1f MB per %d-token snapshot, signature %.0f ms), free %.1f GiB\n",
              eng.maxb, eng.ctx, Kd, cache_on ? "on" : "off", blk, a.prefix_ram_mb, a.prefix_ssd_dir.empty() ? "-" : a.prefix_ssd_dir.c_str(), a.prefix_ssd_mb,
              snap_bytes(std::min(blk, eng.ctx)) / 1e6, blk, t_sig, freeb / 1073741824.0);
    }
    {  // 0064: まとめた投機（SENKOU_BSPEC=0 で前のまとめた decode）。高速モードの prefill（m9 fp16）と MTP が要る
      const char* e = getenv("SENKOU_BSPEC");
      bspec = (!e || atoi(e) != 0) && FAST16 && eng.pf_m9 && eng.pf_fp16 && eng.W.has_mtp && Kd > 0 && eng.maxb > 1;
      if (bspec) eng.wide_alloc();
      fprintf(stderr, "senkou: serve: batched decode %s\n", bspec ? "with 1-draft speculation (wide rows)" : "without speculation");
    }
    if (!a.no_warmup) warmup();
    if (!ipc.start(a.serve_sock)) { plew.shutdown(); return 1; }
    printf("READY {\"sock\":%s,\"max_batch\":%d,\"ctx\":%d,\"slot_ctx\":%d,\"vocab\":%d,\"eos\":%d,\"warmup_s\":%.3f}\n", jq(a.serve_sock).c_str(), eng.maxb, eng.ctx, eng.slot_ctx(0), eng.W.vocab, eos, warmup_s);
    fflush(stdout);
    while (!*quit) {
      Msg m;
      bool busy = false;
      for (auto& S : slots) busy |= S.active;
      busy |= !pending.empty();
      while (ipc.pop(m, busy ? 0 : 50)) { handle(m); busy = true; if (*quit) break; }
      if (*quit) break;
      tick();
    }
    for (auto& S : slots) if (S.active) finish(S, "cancel");
    plew.shutdown();
    ipc.shutdown();
    fprintf(stderr, "senkou: serve: stopped (%ld requests, %ld generated tokens)\n", n_req, n_gen);
    return 0;
  }
};

inline std::atomic<bool> g_quit{false};
inline void on_signal(int) { g_quit = true; }

}  // namespace serve

static int serve_main(Engine& eng, Args& a, const RunCfg& cfg, Vocab& vocab, int eos, bool use_graph, int* d_first) {
  signal(SIGTERM, serve::on_signal); signal(SIGINT, serve::on_signal); signal(SIGPIPE, SIG_IGN);
  serve::Server s(eng, a, cfg, vocab, eos, use_graph, d_first, &serve::g_quit);
  return s.run();
}
