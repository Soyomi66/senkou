// senkou: Qwen3.8 Flash Next（qwen4exp）UD-IQ4_XS + 共有 MTP（Q8_0）専用の推論エンジン（DGX Spark / GB10）。
//
//   ./build/senkou --model <...-00001-of-00004.gguf> --mtp <mtp.gguf> --prompt-file p.i32 --n 256 --draft 3
//
// 計算グラフは llama.cpp の src/models/qwen4exp.cpp（graph と graph_mtp）。1 ラウンド:
//   本体で [y0, d1..dK] を検証（T = K+1）→ 採用（GPU）→ MTP を (h_{n+i}, z_i) の組で T 個（位置 n+i+1）→ 行 a から K−1 段の連鎖
// を 1 つの CUDA Graph にして、GPU → CPU の同期はラウンドに 1 回（次の入力の PLE を CPU で引くため）。
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <algorithm>
#include <unistd.h>
#include "model.hpp"
#include "cli.hpp"

using namespace senkou;

#define SENKOU_T_SWITCH(Tv, ...)                                         \
  switch (Tv) {                                                      \
    case 1: { constexpr int TT = 1; __VA_ARGS__; } break;            \
    case 2: { constexpr int TT = 2; __VA_ARGS__; } break;            \
    case 3: { constexpr int TT = 3; __VA_ARGS__; } break;            \
    case 4: { constexpr int TT = 4; __VA_ARGS__; } break;            \
    case 5: { constexpr int TT = 5; __VA_ARGS__; } break;            \
    case 6: { constexpr int TT = 6; __VA_ARGS__; } break;            \
    case 7: { constexpr int TT = 7; __VA_ARGS__; } break;            \
    case 8: { constexpr int TT = 8; __VA_ARGS__; } break;            \
    default: fprintf(stderr, "senkou: bad T %d\n", (int)(Tv)); exit(1); \
  }

#include "accept.cuh"
#include "prefill.cuh"
#include "prefill_tc.cuh"
#include "fa_sparse.cuh"
#include "hc_fused.cuh"
#include "moe16.cuh"
#include "q8g.cuh"
#include "hess.cuh"
#include "batch.cuh"
#include "dflash2.cuh"
// 0064: まとめた decode の行の上限（T ≤ TMAX = 8 は decode のカーネル、9..BMAX は prefill のテンソルコアのカーネルの行モード）
constexpr int BMAX = 48;  // 投機のとき本体 2 行 + MTP 3 行 / ストリーム。--max-batch は BMAX / 2 まで

// M5 --draft-vocab: 部分の語彙の 1 bit 表（行 i = 語彙 sub[i]）を全体の表から集める、候補の番号を語彙の番号に戻す
// （dw = 新しい表の 1 行の語数。src.words より小さければ先頭の dw 語 = 先頭の 32·dw 次元だけ。--draft-head-words）
__global__ void k_head1_gather(Head1 src, const int* __restrict__ sub, int n, int dw, uint32_t* __restrict__ bits, float* __restrict__ scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)n * dw; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / dw, w = i - r * dw;
    bits[i] = src.bits[(size_t)sub[r] * src.words + w];
    if (w == 0) scale[r] = src.scale[sub[r]];
  }
}
__global__ void k_map_cand(int* __restrict__ cand, int n, const int* __restrict__ map) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) cand[i] = map[cand[i]];
}
// 日本語の文章で使う文字だけか（ASCII・ラテン・ギリシャ・記号・かな・漢字・全角・絵文字）。UTF-8 として不完全なら true（バイトの断片）
static bool ja_text_ok(const std::string& s) {
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || i + len > s.size()) return true;
    uint32_t cp = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
    for (int k = 1; k < len; k++) { const unsigned char d = (unsigned char)s[i + k]; if ((d >> 6) != 2) return true; cp = (cp << 6) | (d & 0x3F); }
    i += len;
    const bool ok = cp < 0x250 || (cp >= 0x370 && cp < 0x400) || (cp >= 0x2000 && cp < 0x2C00) || (cp >= 0x3000 && cp < 0x3100) ||
                    (cp >= 0x3190 && cp < 0x3400) || (cp >= 0x4E00 && cp < 0xA000) || (cp >= 0xF900 && cp < 0xFB00) || (cp >= 0xFE00 && cp < 0xFE50) ||
                    (cp >= 0xFF00 && cp < 0xFFF0) || (cp >= 0x1F000 && cp < 0x1FB00);
    if (!ok) return false;
  }
  return true;
}

// --head-check: 近似の出力層の argmax（zi）と厳密な argmax（zx）を比べ、cnt[0] に行数、cnt[1] に一致数を足す
__global__ void k_head_cmp(const int* __restrict__ zi, const int* __restrict__ zx, int T, unsigned long long* cnt) {
  if (threadIdx.x != 0) return;
  int ok = 0;
  for (int t = 0; t < T; t++) ok += zi[t] == zx[t];
  cnt[0] += T; cnt[1] += ok;
}

// M7: ホストの値を GPU の Round / int に置く。スタックの変数からの cudaMemcpyAsync（ホストの寿命とコピーの完了の競合）をやめ、値渡しのカーネルで
__global__ void k_set_round(Round* __restrict__ d, int p0, int n_pend) { d->p0 = p0; d->n_pend = n_pend; d->pad[0] = 0; d->pad[1] = 0; }
__global__ void k_set_int(int* __restrict__ d, int v) { *d = v; }

// M7: --dump-logits / --tf-dump の書き込みは毎回確かめる（ディスクが一杯などで黙って短いファイルになっていた）
static void fwrite_or_die(const void* p, size_t sz, size_t n, FILE* f, const char* what) {
  if (fwrite(p, sz, n, f) != n) { fprintf(stderr, "senkou: %s: write failed: %s\n", what, strerror(errno)); exit(1); }
}
static FILE* fopen_or_die(const std::string& path, const char* what) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { fprintf(stderr, "senkou: %s: cannot open %s: %s\n", what, path.c_str(), strerror(errno)); exit(1); }
  return f;
}
static void fclose_or_die(FILE* f, const char* what) {
  if (!f) return;
  const bool bad = fflush(f) != 0 || ferror(f) != 0;
  if (fclose(f) != 0 || bad) { fprintf(stderr, "senkou: %s: close failed: %s\n", what, strerror(errno)); exit(1); }
}

// ---------------------------------------------------------------- 計測（--profile）
// --profile の各ラウンドの先頭で GPU を待たせる長さ
constexpr long long PROF_SPIN_NS = 150000000LL;
__global__ void k_spin(long long ns) {
  long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
// M7: --profile の CUDA API はすべて戻り値を見る（失敗したら未初期化の値を集計せずに止める）
#define SENKOU_PCK(x)                                                                                              \
  do {                                                                                                          \
    cudaError_t e_ = (x);                                                                                       \
    if (e_ != cudaSuccess) { fprintf(stderr, "senkou: --profile: CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); exit(1); } \
  } while (0)
struct Prof {
  bool on = false;
  cudaStream_t st;
  std::string prefix;                                    // "mtp." など
  struct Ev { std::string name; cudaEvent_t a, b; double bytes; };
  std::vector<Ev> ev;
  std::vector<int> stk;
  std::map<std::string, double> acc, bytes;              // ms、読むバイト
  std::map<std::string, long> calls;
  // MoE: 和集合の大きさは GPU にしかないので、起動ごとに n_u を dev の欄へ写し、ラウンドの後で読む
  int* d_nu = nullptr; std::vector<std::pair<std::string, double>> nu_slot;  // (名前, 1 エキスパートのバイト)
  void begin(const char* name, double b = 0) {
    if (!on) return;
    Ev e{prefix + name, nullptr, nullptr, b};
    SENKOU_PCK(cudaEventCreate(&e.a)); SENKOU_PCK(cudaEventCreate(&e.b));
    SENKOU_PCK(cudaEventRecord(e.a, st));
    ev.push_back(e); stk.push_back((int)ev.size() - 1);
  }
  void end() {
    if (!on) return;
    if (stk.empty()) { fprintf(stderr, "senkou: --profile: end() without begin()\n"); exit(1); }
    SENKOU_PCK(cudaEventRecord(ev[stk.back()].b, st)); stk.pop_back();
  }
  // name の区間に n_u × per_expert のバイトを足す（count なら和集合の大きさの平均も表に出す）
  void moe_nu(const int* src_nu, const char* name, double per_expert, bool count) {
    if (!on) return;
    if (!d_nu) SENKOU_PCK(cudaMalloc(&d_nu, 8192 * 4));
    if (nu_slot.size() >= 8192) { fprintf(stderr, "senkou: --profile: too many MoE slots in one round\n"); exit(1); }
    SENKOU_PCK(cudaMemcpyAsync(d_nu + nu_slot.size(), src_nu, 4, cudaMemcpyDeviceToDevice, st));
    nu_slot.push_back({prefix + name, per_expert});
    nu_cnt.push_back(count);
  }
  std::vector<bool> nu_cnt;
  void collect() {
    if (!on) return;
    if (!stk.empty()) { fprintf(stderr, "senkou: --profile: %zu sections not closed\n", stk.size()); exit(1); }
    SENKOU_PCK(cudaStreamSynchronize(st));
    for (auto& e : ev) {
      float ms = 0.f; SENKOU_PCK(cudaEventElapsedTime(&ms, e.a, e.b));
      acc[e.name] += ms; bytes[e.name] += e.bytes; calls[e.name]++;
      SENKOU_PCK(cudaEventDestroy(e.a)); SENKOU_PCK(cudaEventDestroy(e.b));
    }
    ev.clear();
    if (!nu_slot.empty()) {
      std::vector<int> nu(nu_slot.size());
      SENKOU_PCK(cudaMemcpy(nu.data(), d_nu, nu.size() * 4, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < nu.size(); i++) {
        bytes[nu_slot[i].first] += nu[i] * nu_slot[i].second;
        if (nu_cnt[i]) { nu_sum[nu_slot[i].first] += nu[i]; nu_n[nu_slot[i].first]++; }
      }
      nu_slot.clear(); nu_cnt.clear();
    }
  }
  std::map<std::string, double> nu_sum; std::map<std::string, long> nu_n;
  void reset() { acc.clear(); bytes.clear(); calls.clear(); nu_sum.clear(); nu_n.clear(); }
};
static double qwb(const QW& w) { return (double)w.rows * (w.q_rs + w.aux_rs + 2.0 * w.d_rs); }

// ---------------------------------------------------------------- エンジン
struct LSeg {
  SegList hca, hcf;   // hc_attn / hc_ffn: down + inject
  SegList proj, out;
  SegList router;     // ルーター + shgate
  SegList shexp;      // 共有エキスパートの gate / up（M4: 別ストリームでルーター・sched・gu と並べる）
  SegList router_sh;  // M5 --moe-merge: ルーター + shgate + 共有の gate / up（n == 0 なら使わない）
  SegList ple;
  SegList proj_b;     // 0062: まとめた decode の GDN の射影（W_qkv を ring でなく qkvb [T][QKV] へ）
};

struct Engine {
  Weights W;
  Opts o;
  cudaStream_t st;
  cudaStream_t st2 = nullptr; cudaEvent_t ev_fork = nullptr, ev_join = nullptr;  // M4: 共有エキスパートの gate / up を並べる
  cudaStream_t st_df = nullptr; cudaEvent_t ev_dfork = nullptr, ev_djoin = nullptr;  // 0068 Phase 3A: DFlash2 の ctx の追記と通しを MTP の層と並べる
  // 0068 Phase 3B: prefill の合わせ（k_comb_xh）と HC（k_hc_dn16 / k_hc_upmix16）を小塊に分けて 2 本のストリームで重ねる（pf_comb_hc_pipe）
  cudaStream_t st_pf2 = nullptr; static constexpr int PF_PIPE_MAX = 16; cudaEvent_t ev_pf[PF_PIPE_MAX + 2] = {};
  bool sh_par = false;  // SENKOU_SHPAR=1 で別ストリーム（M4 の A/B では速くならなかった: draft 2 32.18 vs 31.10 ms/round、result-q5 / q5s）
  Prof prof;
  RopeP rp{};
  int ctx = 8192, Kd = 0, V = 0;
  float eps = 0.f; int ban_n = 0;
  std::vector<float> eps_list; float eps_sum = 0.f;  // M4: 深さごとの eps（空なら全段 eps）、ラウンドの差の和の上限
  int eps_copy = 0; int* d_np = nullptr;            // M4: --eps-copy、プロンプトの長さ（GPU）
  int rep_w = 0, rep_n = 3;                         // M5: --eps-rep W、--eps-rep-n
  float pmin = 0.f;                                 // M5: --eps-pmin（0 = なし）
  MoeTopP topp_main{}, topp_mtp{};                  // M5: --moe-topp（本体）、--mtp-topp（MTP の層）
  std::vector<float> vgate; bool vgate_cum = false; // M5: --vgate（GPU 側で連鎖を打ち切る）のしきい値（深さ j ごと）、累積で判定するか
  cudaStream_t st_cap[TMAX] = {};                   // M5: IF ノードの中身を取り込むストリーム（入れ子の深さごと）
  int in_cond = 0;
  FILE* dump_router = nullptr;                      // M5: SENKOU_DUMP_ROUTER（本体のルーターの logit。prefill のときだけ）
  bool dumped_hidden = false;
  const uint8_t* ctrl = nullptr;  // [V] 制御トークン（緩い採用で受け入れない）
  bool head_check = false; int* zx = nullptr; unsigned long long* hcnt = nullptr;  // --head-check
  // M8A --head-check-k: 1 bit / 2 bit の表 × K の並びで argmax の一致を数える（本体と MTP。厳密な argmax と比べる）。
  // hcnt[2 + 2·(((m·2) + tab)·nK + ki)]（m = 0 本体 / 1 MTP、tab = 0 1 bit / 1 2 bit）に行数と一致数
  std::vector<int> hck_K; int* hzi = nullptr; float* hzv = nullptr; float* hlse = nullptr; int* hzx = nullptr;
  int Kr = 0;  // M8A: このラウンドで作るドラフトの段数（--adapt-draft で毎ラウンド変わる。グラフは (T, Kr) ごと）
  int prof_pos = 0;  // --profile の KV のバイト数の見積もり用（今の位置）
  FILE* dump_sub = nullptr; int dump_T = 0;
  // 0068: --dump-taps（--tf-dump の teacher forcing の prefill だけ）。層 il の入口の HC 混合 mixed [T][E] を
  // 記録 {int32 il, int32 p0, int32 T, float[T][E]} で書く（DFlash2 のドラフトの入力。0068）
  FILE* taps_f = nullptr; std::vector<char> tap_on;
  DFlash2* df = nullptr;  // 0068 Phase 2: --dflash2（S = 1 の CLI / serve の投機）
  bool df_skip = false;   // 0068 ゲート: このラウンドは DFlash2 の forward / 選択を回さない（ドラフトは MTP の d1 だけ。グラフは別）
  bool df_tap(int il) const {
    static const bool notap = getenv("SENKOU_DF_NOTAP") != nullptr;  // 0068 Phase 3A 調べる用: prefill の tap を写さない（TTFT の差の切り分け。ドラフトの ctx は欠ける）
    return df && !notap && !pf_rows && il >= 0 && il < 64 && df->tap_slot[il] >= 0;
  }
  // prefill の塊 [pf_p0, pf_p0 + n) が環へ写す範囲（cap_from 以上）にかかるときだけ tap の fp32 を書く（長い prefill の前の塊は書かない）
  bool df_tap_pf(int il, int n) const { return df_tap(il) && pf_p0 + n > df->cap_from; }
  void dump_tap(int T, int il) {
    std::vector<float> h((size_t)T * E);
    SENKOU_CK(cudaMemcpyAsync(h.data(), mixed, h.size() * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaStreamSynchronize(st));
    const int hd[3] = {il, dbg_p0, T};
    fwrite_or_die(hd, 4, 3, taps_f, "--dump-taps"); fwrite_or_die(h.data(), 4, h.size(), taps_f, "--dump-taps");
  }
  void dump_row(FILE* f, const float* src = nullptr) {
    if (!f) return;
    std::vector<float> h(HCD);
    SENKOU_CK(cudaMemcpyAsync(h.data(), (src ? src : res) + (size_t)(dump_T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaStreamSynchronize(st));
    fwrite(h.data(), 4, HCD, f);
  }
  // 作業域
  float *res, *mres, *rs, *lo, *inj, *mixed, *qf, *kv, *ix, *z, *ab, *qbuf, *iqbuf, *attn_o, *gdn_o, *rlog, *shg, *hbuf;
  float *ple_emb, *ple_key, *ple_val, *ple_ring;
  uint32_t* tk_key; int* tk_idx;  // 上位候補選びの作業領域
  float *logits, *mlogits, *score, *cvals, *zv, *lse, *mzv, *mlse, *dlog;
  int8_t* h1_xq = nullptr; float* h1_sct = nullptr; int* h1_sqt = nullptr;  // 0068 Phase 3A: k_head1_mma の x の量子化（TMAX 行）
  float *gsh, *ush, *part, *hpart;  // 共有エキスパートの gate / up [T][FF]、down の部分和 [T][TOPK+1][E]
  int *zi, *mzi, *cand, *topc, *qsa_lst, *qsa_cnt;
  // 0065: 文脈が k_idx_select の共有メモリ（点数 ctx/4 個）に入らないときは、点数を global（[BMAX][idx_ldg]）に書いて k_idx_sel2 で選ぶ
  __half* iph = nullptr;  // 0066: prefill の圧縮鍵の fp16（k_idx_score16h）
  long sel3_rows = 0, sel3_bad = 0;  // 0066 調べる用（SENKOU_SEL3_CHECK）
  long idxf_rows = 0, idxf_bad = 0, idxf_fb = 0;  // 0068 Phase 3B 調べる用（SENKOU_IDXF_CHECK）
  bool idx_g = false; float* idx_gsc = nullptr; int idx_ldg = 0;
  float *memb, *xin, *hchain, *hcarry, *hm;
  MoeSched* sched;
  std::vector<float*> gS, gRing, gLog;
  std::vector<AttnCache> kvc;
  std::vector<LSeg> LS; LSeg MS;
  SegList seg_head, seg_mhead, seg_out_mat, seg_mout_mat;
  SegList seg_eh[4];
  // ラウンドの状態（GPU）
  Round *R_main, *R_mupd, *R_chain, *R_tmp;
  int *tok, *mtp_tok, *sel_row, *hist;
  Ctl* ctl;
  // ホストの写し（pinned）
  Ctl* h_ctl; int* h_tok; float* h_ple;
  std::vector<cudaGraphExec_t> graphs;
  // ---- 0062: スロット（serve）。状態はスロットごとに連続に置き、スロット s = 基底 + s·stride。maxb = 1（CLI）なら確保は前と同じ
  int maxb = 1, cur_slot = 0;
  // 0067 wave4: --kv-fp16（K / V を fp16 で持つ。--exact では使わない）と --long-ctx（非対称のスロット: 最後のスロット maxb−1 だけが ctx（= 長い方）、
  // 他は ctx_s。最後に置くので、どのスロットも「基底 + s·stride」のまま（カーネルの番地の計算は前と同じ）。ctx_s = 0 なら全部 ctx）
  bool kv16 = false; int ctx_s = 0;
  int slot_ctx(int s) const { return (ctx_s > 0 && s != maxb - 1) ? ctx_s : ctx; }
  bool long_slots() const { return ctx_s > 0 && ctx_s < ctx && maxb > 1; }
  bool want_slots = false;  // Codex 0062 #1: --serve は --max-batch 1 でもまとめた decode の作業域（h_bio など）を作る
  float* ple_ring_base = nullptr; float* hcarry_base = nullptr; int* hist_base = nullptr; int* np_base = nullptr; Round* Rm_base = nullptr;
  std::vector<float*> gS_base, gRing_base, gLog_base;
  std::vector<AttnCacheB> kvb;
  size_t hist_stride = 0;
  struct SlotBind {
    std::vector<float*> gS, gRing, gLog; std::vector<AttnCache> kvc; std::vector<SegList> proj;
    float* ple_ring; float* hcarry; int* hist; int* d_np; Round* R_main;
    std::vector<cudaGraphExec_t> graphs;
  };
  std::vector<SlotBind> slots;
  // まとめた decode（bmode）: 行 t のスロットと位置（GPU）、入力トークン、選んだトークン、候補（サンプリング用）
  bool bmode = false; BRows brows{}; int *b_slot = nullptr, *b_pos = nullptr, *b_tok = nullptr, *b_out = nullptr; float* qkvb = nullptr;
  int* h_bio = nullptr;  // pinned: [slot BMAX][pos BMAX][tok BMAX][out BMAX]
  int* h_bcand = nullptr; float* h_bcval = nullptr;  // pinned [TMAX][BCAND]
  static constexpr int BCAND = 1024;
  std::vector<cudaGraphExec_t> bgraphs;
  void bind(int s) {
    if (s == cur_slot) return;
    slots[cur_slot].graphs.swap(graphs);
    SlotBind& b = slots[s];
    gS = b.gS; gRing = b.gRing; gLog = b.gLog; kvc = b.kvc;
    for (size_t il = 0; il < W.L.size(); il++) if (W.L[il].recr) LS[il].proj = b.proj[il];
    ple_ring = b.ple_ring; hcarry = b.hcarry; hist = b.hist; d_np = b.d_np; R_main = b.R_main;
    graphs.swap(b.graphs);
    cur_slot = s;
  }

  template <class T> T* dalloc(size_t n) { T* p; SENKOU_CK(cudaMalloc((void**)&p, std::max<size_t>(n, 1) * sizeof(T))); SENKOU_CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T))); return p; }
  // M7: 形式の組がカーネルにあるかを読み込みのときに確かめる（前は最初の起動で止まっていた）。hc = hc_pre で読む組
  SegList upload_segs(std::vector<Seg> v, bool hc = false) {
    SegList L = make_seglist(std::move(v));
    if (hc ? !hc_pre_pair_supported(L.f1, L.f2) : !gemv_pair_supported(L.f1, L.f2)) {
      fprintf(stderr, "senkou: unsupported weight format pair %s/%s for %s (check the --*-q4 / --router-q8 options)\n", fmt_name(L.f1), fmt_name(L.f2), hc ? "hc_pre" : "gemv");
      exit(1);
    }
    return L;
  }
  static Seg mk(QW w, float* y, int ldy, int op, const float* p0 = nullptr, float alpha = 0.f) {
    Seg s{}; s.w = w; s.y = y; s.ldy = ldy; s.op = op; s.p0 = p0; s.alpha = alpha; return s;
  }

  void build_layer_segs(LayerW& L, LSeg& S, float* resb, float* ring) {
    S.hca = upload_segs({mk(L.hc_attn_down, lo, LR, OP_SILU_SCALE, nullptr, 1.0f / HC), mk(L.hc_attn_inject, inj, HC, OP_STORE)}, true);
    S.hcf = upload_segs({mk(L.hc_ffn_down, lo, LR, OP_SILU_SCALE, nullptr, 1.0f / HC), mk(L.hc_ffn_inject, inj, HC, OP_STORE)}, true);
    if (L.recr) {
      // W_qkv + W_gate + W_alpha + W_beta を 1 回の起動で（x = mixed を共有）
      S.proj = upload_segs({mk(L.wqkv, ring, QKV, OP_RING16), mk(L.wgate, z, VD, OP_STORE), mk(L.ssm_alpha, ab, 2 * NVH, OP_STORE),
                            mk(L.ssm_beta, ab + NVH, 2 * NVH, OP_STORE)});  // M6: F32 を先に回す slow_first は遅かった（M6 の計測）
      S.out = upload_segs({mk(L.ssm_out, resb, E, OP_HCCOMB, inj)});
    } else {
      std::vector<Seg> v = {mk(L.wq, qf, NH * 2 * HD, OP_STORE), mk(L.wk, kv, 2 * NKV * HD, OP_STORE), mk(L.wv, kv + NKV * HD, 2 * NKV * HD, OP_STORE)};
      if (L.qsa) { v.push_back(mk(L.iq, ix, (IDX_H + 1) * IDX_D, OP_STORE)); v.push_back(mk(L.ik, ix + IDX_H * IDX_D, (IDX_H + 1) * IDX_D, OP_STORE)); }
      S.proj = upload_segs(v);  // M6: BF16 を先にすると T=4 で 109 → 118 µs（M6 の計測）
      S.out = upload_segs({mk(L.wo, resb, E, OP_HCCOMB, inj)});
    }
    // ルーター（512 + shgate 1）と共有エキスパートの gate / up（x = mixed を共有）
    S.router = upload_segs({mk(L.router, rlog, NEXP, OP_STORE), mk(L.shgate, shg, 1, OP_STORE)});
    // M5 --moe-merge: ルーター + shgate + 共有エキスパートの gate / up を 1 回の起動に（形式が 2 種に収まるときだけ）
    // Codex #3: 形式の組（ルーター / 共有エキスパート）が gemv にあるときだけ。無ければ別々の起動のまま（35B の内蔵 MTP は
    // --router-q8 で Q8_0 のルーター + Q5_K の共有エキスパートになり、前は起動のときに止まっていた）
    if (moe_merge && L.router.fmt == L.shgate.fmt && L.moe.sgate.fmt == L.moe.sup.fmt && gemv_pair_supported(L.router.fmt, L.moe.sgate.fmt))
      S.router_sh = upload_segs({mk(L.router, rlog, NEXP, OP_STORE), mk(L.shgate, shg, 1, OP_STORE), mk(L.moe.sgate, gsh, FF, OP_STORE), mk(L.moe.sup, ush, FF, OP_STORE)});
    S.shexp = upload_segs({mk(L.moe.sgate, gsh, FF, OP_STORE), mk(L.moe.sup, ush, FF, OP_STORE)});
    if (L.ple) S.ple = upload_segs({mk(L.ple_key, ple_key, HCD, OP_STORE), mk(L.ple_value, ple_val, E, OP_STORE)});
  }

  void init(int ctx_, int Kd_) {
    ctx = ctx_; Kd = Kd_; Kr = Kd_; V = W.vocab;
    SENKOU_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    SENKOU_CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    for (int i = 0; i < TMAX; i++) SENKOU_CK(cudaStreamCreateWithFlags(&st_cap[i], cudaStreamNonBlocking));
    SENKOU_CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming)); SENKOU_CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    SENKOU_CK(cudaStreamCreateWithFlags(&st_df, cudaStreamNonBlocking));
    SENKOU_CK(cudaEventCreateWithFlags(&ev_dfork, cudaEventDisableTiming)); SENKOU_CK(cudaEventCreateWithFlags(&ev_djoin, cudaEventDisableTiming));
    {  // 0068 Phase 3B: HC 側のストリームは優先度を上げる（合わせの多数のブロックより先に SM へ載せる。SENKOU_PF_PIPE_PRIO=0 で既定の優先度）
      int lo_p = 0, hi_p = 0; SENKOU_CK(cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p));
      const bool hp = !getenv("SENKOU_PF_PIPE_PRIO") || atoi(getenv("SENKOU_PF_PIPE_PRIO")) != 0;
      SENKOU_CK(cudaStreamCreateWithPriority(&st_pf2, cudaStreamNonBlocking, hp ? hi_p : lo_p));
      for (auto& e : ev_pf) SENKOU_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    { const char* e = getenv("SENKOU_SHPAR"); sh_par = e && atoi(e) != 0; }
    prof.st = st;
    for (int i = 0; i < 4; i++) rp.sec[i] = W.sec[i];
    rp.theta_scale = powf(W.rope_base, -2.0f / ROT);
    res = dalloc<float>((size_t)TMAX * HCD); mres = dalloc<float>((size_t)TMAX * HCD);
    rs = dalloc<float>(TMAX * HC); lo = dalloc<float>(TMAX * LR); inj = dalloc<float>(TMAX * HC); mixed = dalloc<float>((size_t)TMAX * E);
    qf = dalloc<float>((size_t)TMAX * NH * 2 * HD); kv = dalloc<float>((size_t)TMAX * 2 * NKV * HD); ix = dalloc<float>((size_t)TMAX * (IDX_H + 1) * IDX_D);
    z = dalloc<float>((size_t)TMAX * VD); ab = dalloc<float>(TMAX * 2 * NVH); qbuf = dalloc<float>((size_t)TMAX * NH * HD);
    iqbuf = dalloc<float>((size_t)TMAX * IDX_H * IDX_D); attn_o = dalloc<float>((size_t)TMAX * NH * HD); gdn_o = dalloc<float>((size_t)TMAX * VD);
    rlog = dalloc<float>(TMAX * NEXP); shg = dalloc<float>(TMAX); hbuf = dalloc<float>((size_t)(TMAX * TOPK + 1) * TMAX * FF);
    ple_emb = dalloc<float>((size_t)BMAX * E); ple_key = dalloc<float>((size_t)TMAX * HCD); ple_val = dalloc<float>((size_t)TMAX * E);
    ple_ring = ple_ring_base = dalloc<float>((size_t)maxb * PLE_RING * HCD);
    logits = dalloc<float>((size_t)TMAX * V); mlogits = dalloc<float>((size_t)TMAX * V);
    score = dalloc<float>((size_t)TMAX * V); cvals = dalloc<float>(TMAX * 1025); cand = dalloc<int>(TMAX * 1025); dlog = dalloc<float>(TMAX);
    tk_key = dalloc<uint32_t>(TMAX * TOPK_WS); tk_idx = dalloc<int>(TMAX * TOPK_WS);
    h1_xq = dalloc<int8_t>((size_t)TMAX * E); h1_sct = dalloc<float>(TMAX); h1_sqt = dalloc<int>(TMAX);
    gsh = dalloc<float>((size_t)TMAX * FF); ush = dalloc<float>((size_t)TMAX * FF); part = dalloc<float>((size_t)TMAX * (TOPK + 1) * E);
    hpart = dalloc<float>((size_t)HC * TMAX * HC_PART_LD);
    { unsigned* b = dalloc<unsigned>(2); hbar.cnt = b; hbar.gen = b + 1; }
    d_np = np_base = dalloc<int>(maxb);
    zx = dalloc<int>(TMAX); hcnt = dalloc<unsigned long long>(2 + 8 * std::max<size_t>(1, hck_K.size()));
    hzi = dalloc<int>(TMAX); hzv = dalloc<float>(TMAX); hlse = dalloc<float>(TMAX); hzx = dalloc<int>(TMAX);
    zi = dalloc<int>(BMAX); zv = dalloc<float>(BMAX); lse = dalloc<float>(BMAX); mzi = dalloc<int>(BMAX); mzv = dalloc<float>(BMAX); mlse = dalloc<float>(BMAX);
    topc = dalloc<int>(BMAX * NCAND);
    qsa_lst = dalloc<int>((size_t)TMAX * IDX_LST); qsa_cnt = dalloc<int>(TMAX);
    memb = dalloc<float>((size_t)TMAX * E); xin = dalloc<float>((size_t)TMAX * HC * 2 * E);
    hchain = dalloc<float>(HCD); hcarry = hcarry_base = dalloc<float>((size_t)maxb * HCD); hm = dalloc<float>((size_t)BMAX * HCD);
    sched = dalloc<MoeSched>(1);
    R_main = Rm_base = dalloc<Round>(maxb); R_mupd = dalloc<Round>(1); R_chain = dalloc<Round>(TMAX); R_tmp = dalloc<Round>(1);
    tok = dalloc<int>(TMAX); mtp_tok = dalloc<int>(TMAX); sel_row = dalloc<int>(1); hist_stride = (size_t)ctx + 16; hist = hist_base = dalloc<int>((size_t)maxb * hist_stride);
    ctl = dalloc<Ctl>(1);
    SENKOU_CK(cudaMallocHost(&h_ctl, sizeof(Ctl))); SENKOU_CK(cudaMallocHost(&h_tok, TMAX * sizeof(int)));
    SENKOU_CK(cudaMallocHost(&h_ple, (size_t)BMAX * E * sizeof(float)));
    // 層ごとの状態
    int nfa = 0;
    for (auto& L : W.L) if (!L.recr) nfa++;
    for (auto& L : W.L) {
      if (L.recr) { gS.push_back(dalloc<float>((size_t)maxb * NVH * DS * DS)); gRing.push_back(dalloc<float>((size_t)maxb * GDN_RING * QKV)); gLog.push_back(dalloc<float>((size_t)maxb * TMAX * NVH * LOGW)); }
      else { gS.push_back(nullptr); gRing.push_back(nullptr); gLog.push_back(nullptr); }
    }
    gS_base = gS; gRing_base = gRing; gLog_base = gLog;
    // 0067 wave4: スロット 0..maxb−2 は cs 位置ずつ、最後のスロットは ctx 位置（--long-ctx がなければ cs = ctx で前と同じ）
    if (!(ctx_s > 0 && ctx_s < ctx && maxb > 1)) ctx_s = 0;
    const int cs = ctx_s > 0 ? ctx_s : ctx;
    const size_t sK = (size_t)cs * NKV * HD, sIK = (size_t)cs * IDX_D, sIP = (size_t)(cs / IDX_CR + 1) * IDX_D;
    const size_t nK = (size_t)(maxb - 1) * sK + (size_t)ctx * NKV * HD, nIK = (size_t)(maxb - 1) * sIK + (size_t)ctx * IDX_D,
                 nIP = (size_t)(maxb - 1) * sIP + (size_t)(ctx / IDX_CR + 1) * IDX_D;
    for (int i = 0; i < nfa + (W.has_mtp ? 1 : 0); i++) {
      AttnCache c{};
      if (kv16) { c.K = (float*)dalloc<__half>(nK); c.V = (float*)dalloc<__half>(nK); }
      else { c.K = dalloc<float>(nK); c.V = dalloc<float>(nK); }
      c.IK = dalloc<float>(nIK); c.IP = dalloc<float>(nIP); c.ctx = slot_ctx(0); c.kv16 = kv16 ? 1 : 0;
      kvc.push_back(c);
      kvb.push_back(AttnCacheB{c.K, c.V, c.IK, c.IP, sK, sIK, sIP, cs, c.kv16});
    }
    LS.resize(W.L.size());
    for (size_t il = 0; il < W.L.size(); il++) build_layer_segs(W.L[il], LS[il], res, gRing[il]);
    if (W.has_mtp) {
      build_layer_segs(W.M, MS, mres, nullptr);
      seg_mout_mat = upload_segs({mk(W.output, mlogits, V, OP_STORE)});
      seg_mhead = upload_segs({mk(W.M.head_down, lo, LR, OP_SILU_SCALE, nullptr, 1.0f / HC)}, true);
      for (int c = 0; c < 4; c++) seg_eh[c] = upload_segs({mk(W.M.eh_proj, mres + (size_t)c * 8 * E, E, OP_STORE)});
    }
    seg_head = upload_segs({mk(W.out_hc_down, lo, LR, OP_SILU_SCALE, nullptr, 1.0f / HC)}, true);
    seg_out_mat = upload_segs({mk(W.output, logits, V, OP_STORE)});
    // k_idx_select の動的な共有メモリ（静的な分と合わせて 48 KiB を超えるなら opt-in。上限は main で確保の前に確かめてある）
    // 0065: 既定は global（複数ブロックで点数を出すので、32K の decode で 61.3 → 76.2、8K で 76.1 → 79.7 tok/s。列は同じ）。
    // SENKOU_IDX_SM: 比較用に前の k_idx_select（共有メモリに入る長さだけ）
    const bool fits = smem_try_prepare((const void*)k_idx_select, (int)((size_t)(ctx / IDX_CR + 1) * 4));
    idx_g = !fits || getenv("SENKOU_IDX_SM") == nullptr;
    if (idx_g) {
      idx_ldg = ctx / IDX_CR + 1;
      idx_gsc = dalloc<float>((size_t)BMAX * idx_ldg);
      if (!fits) fprintf(stderr, "senkou: ctx %d: QSA scores in global memory (%.1f MB; shared memory fits up to about %d positions)\n", ctx, (double)BMAX * idx_ldg * 4 / 1e6,
                         (smem_optin_max() - smem_static((const void*)k_idx_select)) / 4 * IDX_CR);
    }
    graphs.assign(2 * (TMAX + 1) * (TMAX + 1), nullptr);
    if (maxb > 1 || want_slots) init_slots();
  }
  // 0062: スロット 1..maxb−1 の束（ポインタ、GDN の射影の SegList）と、まとめた decode の作業域
  void init_slots() {
    slots.resize(maxb);
    for (int s = 0; s < maxb; s++) {
      SlotBind& b = slots[s];
      for (size_t il = 0; il < W.L.size(); il++) {
        b.gS.push_back(gS_base[il] ? gS_base[il] + (size_t)s * NVH * DS * DS : nullptr);
        b.gRing.push_back(gRing_base[il] ? gRing_base[il] + (size_t)s * GDN_RING * QKV : nullptr);
        b.gLog.push_back(gLog_base[il] ? gLog_base[il] + (size_t)s * TMAX * NVH * LOGW : nullptr);
      }
      for (auto& k : kvb) { AttnCache c = k.at(s); c.ctx = slot_ctx(s); b.kvc.push_back(c); }
      b.proj.resize(W.L.size());
      for (size_t il = 0; il < W.L.size(); il++) {
        if (!W.L[il].recr) continue;
        if (s == 0) { b.proj[il] = LS[il].proj; continue; }
        LayerW& L = W.L[il];
        b.proj[il] = upload_segs({mk(L.wqkv, b.gRing[il], QKV, OP_RING16), mk(L.wgate, z, VD, OP_STORE), mk(L.ssm_alpha, ab, 2 * NVH, OP_STORE),
                                  mk(L.ssm_beta, ab + NVH, 2 * NVH, OP_STORE)});
      }
      b.ple_ring = ple_ring_base + (size_t)s * PLE_RING * HCD; b.hcarry = hcarry_base + (size_t)s * HCD;
      b.hist = hist_base + (size_t)s * hist_stride; b.d_np = np_base + s; b.R_main = Rm_base + s;
      b.graphs.assign(2 * (TMAX + 1) * (TMAX + 1), nullptr);
    }
    qkvb = dalloc<float>((size_t)TMAX * QKV);
    for (size_t il = 0; il < W.L.size(); il++) {
      if (!W.L[il].recr) continue;
      LayerW& L = W.L[il];
      LS[il].proj_b = upload_segs({mk(L.wqkv, qkvb, QKV, OP_STORE), mk(L.wgate, z, VD, OP_STORE), mk(L.ssm_alpha, ab, 2 * NVH, OP_STORE),
                                   mk(L.ssm_beta, ab + NVH, 2 * NVH, OP_STORE)});
    }
    b_slot = dalloc<int>(BMAX); b_pos = dalloc<int>(BMAX); b_tok = dalloc<int>(BMAX); b_out = dalloc<int>(BMAX);
    brows = BRows{b_slot, b_pos};
    SENKOU_CK(cudaMallocHost(&h_bio, 4 * BMAX * sizeof(int)));
    SENKOU_CK(cudaMallocHost(&h_bcand, (size_t)BMAX * BCAND * sizeof(int))); SENKOU_CK(cudaMallocHost(&h_bcval, (size_t)BMAX * BCAND * sizeof(float)));
    if (!idx_g) smem_prepare((const void*)k_idx_select_b, (int)((size_t)(ctx / IDX_CR + 1) * 4), "k_idx_select_b");
    bgraphs.assign(BMAX + 1, nullptr);
    cur_slot = 0;
    slots[0].graphs.clear();  // スロット 0 の表は今の graphs（bind が入れ替える）
  }

  void reset_state() {
    for (size_t i = 0; i < gS.size(); i++) if (gS[i]) {
      SENKOU_CK(cudaMemsetAsync(gS[i], 0, (size_t)NVH * DS * DS * 4, st));
      SENKOU_CK(cudaMemsetAsync(gRing[i], 0, (size_t)GDN_RING * QKV * 4, st));
    }
    SENKOU_CK(cudaMemsetAsync(ple_ring, 0, (size_t)PLE_RING * HCD * 4, st));
    SENKOU_CK(cudaMemsetAsync(hcarry, 0, HCD * 4, st));
    SENKOU_CK(cudaStreamSynchronize(st));
  }

  // ---- 部品
  void gemv(int T, const SegList& L, const float* x, int ldx, int K, const int* pos, const int* xrow = nullptr) {
    launch_gemv(T, L, x, ldx, K, pos, st, xrow);
  }
  // HC（pre: RMSNorm + down + inject、mix: up + sigmoid + 平均）。--profile では name.pre / name.mix の 2 区間
  bool hc_fuse = false; HcBar hbar{};  // M5 --hc-fused
  bool moe_merge = false;              // M5 --moe-merge
  Head1 h1d{}; int* dmap = nullptr;    // M5 --draft-vocab: MTP の出力層の 1 bit 表（部分の語彙）と、行 → 語彙の番号
  void hc(int T, const SegList& L, float* resb, const float* wn, QW up, const char* name, double pre_bytes) {
    std::string n = name;
    if (hc_fuse) {
      prof.begin((n + ".fused").c_str(), pre_bytes + qwb(up));
      const bool ok = launch_hc_fused(T, L, resb, wn, rs, hpart, up, lo, inj, mixed, hbar, st);
      prof.end();
      if (ok) return;
    }
    prof.begin((n + ".pre").c_str(), pre_bytes);
    launch_hc_pre(T, L, resb, wn, rs, hpart, st);
    prof.end();
    prof.begin((n + ".mix").c_str(), qwb(up));
    launch_hc_mix(T, up, L, hpart, lo, inj, resb, rs, wn, mixed, st);
    prof.end();
  }
  // 調べる用（SENKOU_QSA_ALL=file）: 行 0..T−1（位置 p0 + t）の QSA の選択のハッシュと点数の 512 / 513 番目の差を全部
  FILE* dbg_all = nullptr; int dbg_p0 = 0;
  void qsa_all_open(int rep) {  // rep 0 だけ書く（SENKOU_MOE_ALL も）
    static FILE* f = getenv("SENKOU_QSA_ALL") ? fopen_or_die(getenv("SENKOU_QSA_ALL"), "SENKOU_QSA_ALL") : nullptr;
    static FILE* g = getenv("SENKOU_MOE_ALL") ? fopen_or_die(getenv("SENKOU_MOE_ALL"), "SENKOU_MOE_ALL") : nullptr;
    dbg_all = rep == 0 ? f : nullptr;
    dbg_moe = rep == 0 ? g : nullptr;
  }
  void qsa_all(const int* lst, const int* cnt, const float* iqb, const AttnCache& C, int p0, int T, int fa) {
    SENKOU_CK(cudaStreamSynchronize(st));
    std::vector<int> c(T); SENKOU_CK(cudaMemcpy(c.data(), cnt, T * 4, cudaMemcpyDeviceToHost));
    const int nbm = (p0 + T) / IDX_CR;
    std::vector<float> ip((size_t)nbm * IDX_D), iq((size_t)T * IDX_H * IDX_D);
    SENKOU_CK(cudaMemcpy(ip.data(), C.IP, ip.size() * 4, cudaMemcpyDeviceToHost));
    SENKOU_CK(cudaMemcpy(iq.data(), iqb, iq.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; t++) {
      if (c[t] < 0) continue;
      const int q = p0 + t, nb = (q + 1) / IDX_CR;
      std::vector<double> sc(nb);
      for (int b = 0; b < nb; b++) {
        double tot = 0;
        for (int h = 0; h < IDX_H; h++) { double a = 0; for (int d = 0; d < IDX_D; d++) a += (double)iq[((size_t)t * IDX_H + h) * IDX_D + d] * ip[(size_t)b * IDX_D + d]; tot += a > 0 ? a : 0; }
        sc[b] = tot;
      }
      std::vector<double> ss(sc); std::nth_element(ss.begin(), ss.begin() + (IDX_NB - 1), ss.end(), std::greater<double>());
      const double s512 = ss[IDX_NB - 1];
      double s513 = -1; for (int b = 0; b < nb; b++) if (sc[b] < s512 && sc[b] > s513) s513 = sc[b];
      std::vector<int> l(IDX_NB * IDX_CR); SENKOU_CK(cudaMemcpy(l.data(), lst + (size_t)t * IDX_LST, l.size() * 4, cudaMemcpyDeviceToHost));
      uint64_t hsh = 1469598103934665603ull; for (int i = 0; i < IDX_NB; i++) { hsh ^= (uint64_t)l[i * IDX_CR]; hsh *= 1099511628211ull; }
      fprintf(dbg_all, "%d %d %016llx %.3e\n", fa, q, (unsigned long long)hsh, (s512 - s513) / s512);
    }
  }
  // 調べる用（SENKOU_MOE_ALL=file）: 本体の層 il・位置 p0 + t ごとに、ルーターの上位 10 の集合のハッシュと 10 位と 11 位の logit の差
  FILE* dbg_moe = nullptr;
  void moe_all(const float* rl, int p0, int T, int il) {
    SENKOU_CK(cudaStreamSynchronize(st));
    std::vector<float> b((size_t)T * NEXP);
    SENKOU_CK(cudaMemcpy(b.data(), rl, b.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; t++) {
      std::vector<int> id(NEXP); for (int e = 0; e < NEXP; e++) id[e] = e;
      const float* v = b.data() + (size_t)t * NEXP;
      std::partial_sort(id.begin(), id.begin() + TOPK + 1, id.end(), [&](int x, int y) { return v[x] > v[y] || (v[x] == v[y] && x < y); });
      std::vector<int> s(id.begin(), id.begin() + TOPK); std::sort(s.begin(), s.end());
      uint64_t h = 1469598103934665603ull; for (int e : s) { h ^= (uint64_t)e; h *= 1099511628211ull; }
      fprintf(dbg_moe, "%d %d %016llx %.3e\n", il, p0 + t, (unsigned long long)h, (double)v[id[TOPK - 1]] - v[id[TOPK]]);
    }
  }
  void layer(int T, LayerW& L, LSeg& S, int il, float* resb, const Round* R, int fa) {
    if (L.ple) {
      prof.begin("ple", qwb(L.ple_key) + qwb(L.ple_value));
      gemv(T, S.ple, ple_emb, E, E, nullptr);
      if (bmode) {
        PleArgs a{ple_key, ple_val, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, ple_ring_base, resb};
        k_ple_b<<<dim3(HC, T), 1024, 0, st>>>(a, (size_t)PLE_RING * HCD, brows);
      } else {
        PleArgs a{ple_key, ple_val, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, ple_ring, resb};
        k_ple<<<HC, 1024, 0, st>>>(a, R, T);
      }
      prof.end();
      // 調べる用: SENKOU_DUMP_PLEK=path なら本体の PLE の key [T][HCD]、value [T][E]、PLE の後の res [T][HCD] を塊ごとに足す
      static FILE* fk = getenv("SENKOU_DUMP_PLEK") ? fopen(getenv("SENKOU_DUMP_PLEK"), "wb") : nullptr;
      if (fk && resb == res) {
        std::vector<float> b((size_t)T * (2 * HCD + E));
        SENKOU_CK(cudaMemcpyAsync(b.data(), ple_key, (size_t)T * HCD * 4, cudaMemcpyDeviceToHost, st));
        SENKOU_CK(cudaMemcpyAsync(b.data() + (size_t)T * HCD, ple_val, (size_t)T * E * 4, cudaMemcpyDeviceToHost, st));
        SENKOU_CK(cudaMemcpyAsync(b.data() + (size_t)T * (HCD + E), res, (size_t)T * HCD * 4, cudaMemcpyDeviceToHost, st));
        SENKOU_CK(cudaStreamSynchronize(st));
        fwrite(&T, 4, 1, fk); fwrite(b.data(), 4, b.size(), fk); fflush(fk);
      }
    }
    if (resb == res) dump_row(dump_sub);
    hc(T, S.hca, resb, L.hc_attn_norm, L.hc_attn_up, "hc", qwb(L.hc_attn_down) + qwb(L.hc_attn_inject));
    if (taps_f && resb == res && il < (int)tap_on.size() && tap_on[il]) dump_tap(T, il);
    if (df && resb == res && !bmode) df->cap_rows(il, mixed, T, st);
    if (L.recr) {
      prof.begin("gdn_proj", qwb(L.wqkv) + qwb(L.wgate) + qwb(L.ssm_alpha) + qwb(L.ssm_beta));
      if (bmode) gemv(T, S.proj_b, mixed, E, E, nullptr);
      else gemv(T, S.proj, mixed, E, E, &R->p0);
      prof.end();
      prof.begin("gdn", 2.0 * NVH * DS * DS * 4);  // 状態の読みと書き
      if (bmode) {
        GdnArgsB g{gS_base[il], (size_t)NVH * DS * DS, gRing_base[il], (size_t)GDN_RING * QKV, gLog_base[il], (size_t)TMAX * NVH * LOGW, Rm_base,
                   qkvb, z, ab, L.conv_w, L.dt, L.ssm_a, L.ssm_norm, gdn_o};
        k_gdn_b<<<dim3(NVH, T), 512, 0, st>>>(g, brows);
      } else {
        GdnArgs g{gS[il], gRing[il], z, ab, L.conv_w, L.dt, L.ssm_a, L.ssm_norm, gLog[il], gdn_o};
        SENKOU_T_SWITCH(T, k_gdn<TT><<<NVH, 512, 0, st>>>(g, R));
      }
      prof.end();
      prof.begin("gdn_out", qwb(L.ssm_out));
      gemv(T, S.out, gdn_o, VD, VD, nullptr);
      prof.end();
    } else {
      prof.begin("attn_proj", qwb(L.wq) + qwb(L.wk) + qwb(L.wv) + (L.qsa ? qwb(L.iq) + qwb(L.ik) : 0.0));
      gemv(T, S.proj, mixed, E, E, nullptr);
      prof.end();
      prof.begin("attn", (double)prof_pos * NKV * HD * 2 * (kv16 ? 2 : 4));  // KV。indexer の分は数えない
      AttnCache& C = kvc[fa];
      const int use_idx = L.qsa ? 1 : 0;
      if (bmode) {
        const AttnCacheB& CB = kvb[fa];
        k_attn_prep_b<<<dim3(NH + NKV + IDX_H + 1, T), 256, 0, st>>>(qf, kv, ix, L.an, CB, qbuf, iqbuf, brows, rp, use_idx);
        if (use_idx && idx_g) idx_sel_g(iqbuf, CB.IP, CB.sIP, brows.slot, brows.pos, nullptr, qsa_lst, qsa_cnt, T);
        else if (use_idx) k_idx_select_b<<<T, 1024, (ctx / IDX_CR + 1) * 4, st>>>(iqbuf, CB, qsa_lst, qsa_cnt, brows);
        if (CB.kv16) k_attn_b_t<true><<<dim3(NH, T), 256, 0, st>>>(qbuf, qf, CB, use_idx ? qsa_lst : nullptr, use_idx ? qsa_cnt : nullptr, attn_o, brows);
        else k_attn_b_t<false><<<dim3(NH, T), 256, 0, st>>>(qbuf, qf, CB, use_idx ? qsa_lst : nullptr, use_idx ? qsa_cnt : nullptr, attn_o, brows);
      } else {
        k_attn_prep<<<dim3(NH + NKV + IDX_H + 1, T), 256, 0, st>>>(qf, kv, ix, L.an, C, qbuf, iqbuf, R, rp, T, use_idx);
        if (use_idx && idx_g) idx_sel_g(iqbuf, C.IP, 0, nullptr, nullptr, R, qsa_lst, qsa_cnt, T);
        else if (use_idx) k_idx_select<<<T, 1024, (ctx / IDX_CR + 1) * 4, st>>>(iqbuf, C.IP, qsa_lst, qsa_cnt, R);
        if (use_idx && dbg_all) qsa_all(qsa_lst, qsa_cnt, iqbuf, C, dbg_p0, T, fa);
        if (C.kv16) k_attn_t<true><<<dim3(NH, T), 256, 0, st>>>(qbuf, qf, C, use_idx ? qsa_lst : nullptr, use_idx ? qsa_cnt : nullptr, attn_o, R, T);
        else k_attn_t<false><<<dim3(NH, T), 256, 0, st>>>(qbuf, qf, C, use_idx ? qsa_lst : nullptr, use_idx ? qsa_cnt : nullptr, attn_o, R, T);
      }
      prof.end();
      prof.begin("attn_out", qwb(L.wo));
      gemv(T, S.out, attn_o, NH * HD, NH * HD, nullptr);
      prof.end();
    }
    if (resb == res) dump_row(dump_sub);
    hc(T, S.hcf, resb, L.hc_ffn_norm, L.hc_ffn_up, "hc", qwb(L.hc_ffn_down) + qwb(L.hc_ffn_inject));
    // MoE: sched = ルーター（+ shgate、共有エキスパートの gate/up）+ 和集合、gu / dn = ルーティングされたエキスパート（dn は共有の down も）、comb = 合わせる
    // 共有エキスパートの gate / up は dn まで使わないので、別ストリームでルーター・sched・gu と並べる（--profile では順に、区間 moe.sh）
    const bool merged = S.router_sh.n > 0;
    const bool par = sh_par && !prof.on && in_cond == 0 && !merged;
    if (merged) {
    } else if (par) {
      SENKOU_CK(cudaEventRecord(ev_fork, st)); SENKOU_CK(cudaStreamWaitEvent(st2, ev_fork, 0));
      launch_gemv(T, S.shexp, mixed, E, E, nullptr, st2);
      SENKOU_CK(cudaEventRecord(ev_join, st2));
    } else {
      prof.begin("moe.sh", qwb(L.moe.sgate) + qwb(L.moe.sup));
      gemv(T, S.shexp, mixed, E, E, nullptr);
      prof.end();
    }
    prof.begin("moe.sched", qwb(L.router) + qwb(L.shgate) + (merged ? qwb(L.moe.sgate) + qwb(L.moe.sup) : 0.0));
    gemv(T, merged ? S.router_sh : S.router, mixed, E, E, nullptr);
    {
      MoeTopP tp = resb == res ? topp_main : topp_mtp;
      if (bmode) tp.indep = 1;  // 0062: 別の要求の行どうしでエキスパートの核を混ぜない
      k_moe_sched<<<1, NEXP, 0, st>>>(rlog, sched, T, tp);
    }
    if (dbg_moe && resb == res) moe_all(rlog, dbg_p0, T, il);
    if (dump_router && resb == res) {  // 調べる用: [il][T] + T × 512 の logit
      std::vector<float> b((size_t)T * NEXP);
      SENKOU_CK(cudaMemcpyAsync(b.data(), rlog, b.size() * 4, cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaStreamSynchronize(st));
      const int hd[2] = {il, T};
      fwrite_or_die(hd, 4, 2, dump_router, "SENKOU_DUMP_ROUTER"); fwrite_or_die(b.data(), 4, b.size(), dump_router, "SENKOU_DUMP_ROUTER");
    }
    prof.end();
    prof.begin("moe.gu");
    launch_moe_gu(T, L.moe, sched, mixed, hbuf, st, o.gu_i8);
    prof.end();
    if (par) SENKOU_CK(cudaStreamWaitEvent(st, ev_join, 0));
    prof.begin("moe.dn", qwb(L.moe.sdown));
    // M6: SENKOU_DN_COMB=1 なら combine は down の中で（既定はオフ。--profile の moe.dn は合わせた分を含む）
    const bool comb_in = moe_dn_comb_on();
    launch_moe_dn(T, L.moe, sched, hbuf, gsh, ush, part, st, comb_in ? DnComb{shg, inj, resb, true} : DnComb{});
    prof.end();
    if (!comb_in) {
      prof.begin("moe.comb");
      launch_moe_comb(T, sched, part, shg, inj, resb, st);
      prof.end();
    }
    prof.moe_nu(&sched->n_u, "moe.gu", (qwb(L.moe.gate) + qwb(L.moe.up)) / NEXP, true);
    prof.moe_nu(&sched->n_u, "moe.dn", qwb(L.moe.down) / NEXP, false);
  }
  // 出力層: x（[T][E]、xrow があればその 1 行だけ）→ 最大の行。approx > 0 なら 1 bit + 上位 approx 行（+ drafts があれば
  // その位置のドラフト drafts[t+1]）の厳密計算で、最大・候補の中の logsumexp・ドラフトの logit・上位 NCAND を返す
  // M8A: tab = 1 なら 1 bit の表、2 なら 2 bit の表（HEAD_2BIT）、0 なら lg で決める（本体 = o.head_2bit、MTP = o.draft_head_2bit）
  void head(int T, const float* x, float* lg, int* oi, float* ov, float* olse, int approx, const int* xrow = nullptr,
            const int* drafts = nullptr, float* odlog = nullptr, int* otop = nullptr, int tab = 0) {
    if (approx > 0) {
      if (tab == 0) tab = (lg == mlogits ? o.draft_head_2bit : o.head_2bit) ? 2 : 1;
      const bool sub = tab == 1 && lg == mlogits && dmap;
      const Head1& H = sub ? h1d : W.head1;
      const int rows = tab == 2 ? W.head2.rows : H.rows;
      if (rows <= 0) { fprintf(stderr, "senkou: the %d-bit output table was not built (check --head-approx / --head-2bit / --draft-head-2bit)\n", tab); exit(1); }
      // M7: 実効の候補数は 1 bit 表の行数まで（--draft-vocab で表が小さいと、足りない欄が番兵の行番号になって範囲外を読んでいた）。
      // 選択（topk）・厳密な再計算・集約（k_cand_finish）で同じ k を使う
      const int k = std::min(approx, rows);
      const int nc = k + (drafts ? 1 : 0);
      if (tab == 2) launch_head2_score(T, W.head2, x, E, xrow, score, st);
      else if (!sub && h1mma_ok(H, T, xrow)) launch_head1_mma(H, x, E, T, h1_xq, h1_sct, h1_sqt, score, st);  // 0068 Phase 3A
      else launch_head1_score(T, H, x, E, xrow, score, st);
      launch_topk(score, rows, k, nc, drafts, T, tk_key, tk_idx, cand, st);
      if (sub) k_map_cand<<<1, 256, 0, st>>>(cand, T * nc, dmap);
      k_head_exact_rows<<<dim3((nc + 7) / 8, T), 256, 0, st>>>(W.output, cand, nc, x, E, xrow, cvals);
      k_cand_finish<<<T, 32, 0, st>>>(cvals, cand, k, nc, oi, ov, olse, odlog, otop);
      return;
    }
    const SegList& s = lg == logits ? seg_out_mat : seg_mout_mat;
    gemv(T, s, x, E, E, nullptr, xrow);
    k_argmax<<<T, 1024, 0, st>>>(lg, V, oi, ov, olse);
  }
  // 0067 wave2: まとめた decode の出力層（x = hw_mix [T][E]）。1 bit の表（tab 1、--draft-vocab なし）で approx > 0 のときだけ（head_wide_ok）。
  // 1 段目の点数を H1M_NMAX 行ずつ int8 の mma で（k_head1_mma、k_head1_score とビット単位で同じ）、上位 k・厳密な再計算・集約も同じ行数で 1 回。
  // 候補は hw_cand / hw_cvals [T][nc]（nc = k）。SENKOU_HEADW=0 で前の 8 行ずつ
  bool head_wide_ok(bool mtp) const {
    static const bool on = !getenv("SENKOU_HEADW") || atoi(getenv("SENKOU_HEADW")) != 0;
    const int approx = mtp ? o.draft_head_approx : o.head_approx;
    const bool tab2 = mtp ? o.draft_head_2bit : o.head_2bit;
    return on && hw_mix && approx > 0 && !tab2 && !(mtp && dmap) && W.head1.rows > 0 && W.head1.words == E / 32;
  }
  void head_wide(int T, int approx, int* oi, float* ov, float* olse, int* otop) {
    const Head1& H = W.head1;
    const int k = std::min(approx, H.rows), nc = k;
    for (int c0 = 0; c0 < T; c0 += H1M_NMAX) {
      const int Tc = std::min(H1M_NMAX, T - c0);
      const float* x = hw_mix + (size_t)c0 * E;
      launch_head1_mma(H, x, E, Tc, hw_xq, hw_sct, hw_sqt, hw_score, st);
      launch_topk(hw_score, H.rows, k, nc, nullptr, Tc, hw_key, hw_idx, hw_cand + (size_t)c0 * nc, st);
      k_head_exact_rows<<<dim3((nc + 7) / 8, Tc), 256, 0, st>>>(W.output, hw_cand + (size_t)c0 * nc, nc, x, E, nullptr, hw_cvals + (size_t)c0 * nc);
      k_cand_finish<<<Tc, 32, 0, st>>>(hw_cvals + (size_t)c0 * nc, hw_cand + (size_t)c0 * nc, k, nc, oi + c0, ov + c0, olse ? olse + c0 : nullptr, nullptr,
                                       otop ? otop + (size_t)c0 * NCAND : nullptr);
    }
  }
  // 本体の通し（tok の T 個、位置 R->p0..）。with_head なら logits と argmax
  void main_pass(int T, bool with_head) {
    prof.begin("embed");
    k_embed<<<T, 256, 0, st>>>(W.tok_embd, tok, mixed, res);
    prof.end();
    int fa = 0;
    // 調べる用: SENKOU_DUMP_HIDDEN=path なら、最後の塊（with_head）の最後の行の res を埋め込みと各層の後で書く（[1 + 層][HCD]）
    // SENKOU_DUMP_SUB=path なら層の中（PLE の後、attn/GDN の残差の後）も [層][2][HCD] で別のファイルに
    static const char* dump_h = getenv("SENKOU_DUMP_HIDDEN");
    static const char* dump_s = getenv("SENKOU_DUMP_SUB");
    FILE* fh = (dump_h && with_head && !dumped_hidden) ? fopen(dump_h, "wb") : nullptr;
    dump_sub = (dump_s && with_head && !dumped_hidden) ? fopen(dump_s, "wb") : nullptr;
    dump_T = T;
    auto dump_res = [&]() { dump_row(fh); };
    dump_res();
    for (size_t il = 0; il < W.L.size(); il++) {
      LayerW& L = W.L[il];
      layer(T, L, LS[il], (int)il, res, R_main, L.recr ? -1 : fa);
      if (!L.recr) fa++;
      dump_res();
    }
    if (fh) { fclose(fh); dumped_hidden = true; }
    if (dump_sub) { fclose(dump_sub); dump_sub = nullptr; dumped_hidden = true; }
    if (!with_head) return;
    hc(T, seg_head, res, W.out_hc_norm, W.out_hc_up, "head.hc", qwb(W.out_hc_down));
    prof.begin("head", o.head_approx ? head_tab_bytes(o.head_2bit) : qwb(W.output));
    if (o.head_approx > 0) {
      head(T, mixed, logits, zi, zv, lse, o.head_approx, nullptr, tok, dlog, ban_n > 1 ? topc : nullptr);
      if (head_check) {  // 厳密な出力層も計算して argmax を比べる（速度の計測には使わない。prefill の最後の塊も数える）
        gemv(T, seg_out_mat, mixed, E, E, nullptr);
        k_argmax<<<T, 1024, 0, st>>>(logits, V, zx, nullptr, nullptr);
        k_head_cmp<<<1, 32, 0, st>>>(zi, zx, T, hcnt);
      }
    } else head(T, mixed, logits, zi, zv, lse, 0);
    if (ban_n > 1 && o.head_approx == 0) k_topn<<<T, 1024, 0, st>>>(logits, V, topc);
    if (head_check && !hck_K.empty()) {  // M8A: 表 × K ごとの近似の argmax を、厳密な argmax（近似なら上で zx、厳密なら zi）と比べる
      if (o.head_approx > 0) { gemv(T, seg_out_mat, mixed, E, E, nullptr); k_argmax<<<T, 1024, 0, st>>>(logits, V, zx, nullptr, nullptr); }
      head_check_k(T, o.head_approx > 0 ? zx : zi, nullptr, 0);
    }
    prof.end();
  }
  double head_tab_bytes(bool two) const {
    return two ? (double)W.head2.rows * W.head2.nb * 18 : (double)W.head1.rows * (W.head1.words * 4 + 4);
  }
  void head_check_k(int T, const int* ex, const int* xrow, int m) {
    const int nK = (int)hck_K.size();
    for (int tab = 0; tab < 2; tab++) {
      if ((tab == 0 ? W.head1.rows : W.head2.rows) <= 0) continue;
      for (int ki = 0; ki < nK; ki++) {
        head(T, mixed, logits, hzi, hzv, hlse, hck_K[ki], xrow, nullptr, nullptr, nullptr, tab + 1);
        k_head_cmp<<<1, 32, 0, st>>>(hzi, ex, T, hcnt + 2 + 2 * ((m * 2 + tab) * nK + ki));
      }
    }
  }
  // MTP の通し: 組 (h_in[t], tokp[t]) を位置 R->p0 + t に。出力層は行 *head_row（null なら 0）の 1 行だけ
  // defer_head: hc の出力層の前まで（出力層は DFlash2 の行とまとめて。round_body の df_joint）
  void mtp_pass(int T, const float* h_in, const int* tokp, const Round* R, bool with_head, const int* head_row = nullptr, bool defer_head = false) {
    prof.prefix = "mtp.";
    prof.begin("in", qwb(W.M.eh_proj) * ((T * HC + 7) / 8));
    k_embed<<<T, 256, 0, st>>>(W.tok_embd, tokp, memb, nullptr);
    k_mtp_in<<<T * HC, 1024, 0, st>>>(memb, h_in, W.M.enorm, W.M.hnorm, xin);
    const int nv = T * HC;
    for (int c = 0; c * 8 < nv; c++) gemv(std::min(8, nv - c * 8), seg_eh[c], xin + (size_t)c * 8 * 2 * E, 2 * E, 2 * E, nullptr);
    prof.end();
    const int fa = (int)kvc.size() - 1;
    layer(T, W.M, MS, -1, mres, R, fa);
    if (with_head) {
      hc(T, seg_mhead, mres, W.M.head_norm, W.M.head_up, "head.hc", qwb(W.M.head_down));
      if (defer_head) { prof.prefix.clear(); return; }
      prof.begin("head", o.draft_head_approx ? head_tab_bytes(o.draft_head_2bit) : qwb(W.output));
      head(1, mixed, mlogits, mzi, mzv, mlse, o.draft_head_approx, T > 1 ? head_row : nullptr);
      if (head_check && !hck_K.empty()) {  // M8A: MTP の出力層（1 行）も。厳密な argmax は hzx に
        head(1, mixed, mlogits, hzx, hzv, hlse, 0, T > 1 ? head_row : nullptr);
        head_check_k(1, hzx, T > 1 ? head_row : nullptr, 1);
      }
      prof.end();
    }
    prof.prefix.clear();
  }

  // ---- 1 ラウンド（検証 T = 1 + ドラフトの数）。グラフに取れる形（ホストの値に依らない）
  AcceptArgs acc_args(int T) {
    AcceptArgs A{};
    A.T = T; A.Kd = Kd; A.Rm = R_main; A.Ru = R_mupd; A.Rc = R_chain; A.tok = tok; A.zi = zi; A.zv = zv;
    A.cand = ban_n > 1 ? topc : nullptr; A.logits = logits; A.V = V; A.dlog = o.head_approx ? dlog : nullptr;
    for (int i = 0; i < TMAX; i++) A.epsd[i] = eps_list.empty() ? eps : eps_list[std::min(i, (int)eps_list.size() - 1)];
    A.eps_sum = eps_sum; A.np = d_np; A.copy_n = eps_copy; A.rep_w = rep_w; A.rep_n = rep_n;
    A.lse = pmin > 0.f ? lse : nullptr; A.pmin_log = pmin > 0.f ? logf(pmin) : -INFINITY;
    A.ban_n = ban_n; A.hist = hist; A.ctrl = ctrl; A.mtp_tok = mtp_tok; A.sel_row = sel_row; A.ctl = ctl;
    return A;
  }
  // 0068 Phase 3A: MTP の d1 の出力層を DFlash2 の行とまとめるか（同じ 1 bit 表・同じ候補数のとき。SENKOU_DF_JOINT=0 で前の別々の形）
  bool df_joint_ok() const {
    static const bool on = !getenv("SENKOU_DF_JOINT") || atoi(getenv("SENKOU_DF_JOINT")) != 0;
    if (!on || !df || !df->hybrid || df_skip || Kr != 1 || o.draft_head_approx <= 0 || o.draft_head_2bit || dmap || W.head1.rows <= 0) return false;
    if (head_check && !hck_K.empty()) return false;
    return std::min(o.draft_head_approx, W.head1.rows) == std::min(df::HEAD_K, W.head1.rows);
  }
  void round_body(int T) {
    const int hcps_sv = hcps_tmax_now();
    hcps_tmax_now() = 8;  // 0068 Phase 3A: 検証の行だけ T ≤ 8 の k_hc_pre_s（prefill・まとめた decode は前の T ≤ 4）
    main_pass(T, true);
    hcps_tmax_now() = hcps_sv;
    prof.begin("accept");
    k_accept<<<1, 256, 0, st>>>(acc_args(T));
    prof.end();
    const bool joint = df_joint_ok();
    // 0068 Phase 3A: まとめた出力層のとき、DFlash2 の ctx の追記と通し（k_accept の結果だけを読む）を別ストリームで MTP の層と並べる
    // （グラフに取るときだけ。--profile は順に）。SENKOU_DF_PAR=0 で前の順
    static const bool par_env = !getenv("SENKOU_DF_PAR") || atoi(getenv("SENKOU_DF_PAR")) != 0;
    const bool dpar = joint && par_env && capturing && in_cond == 0 && !prof.on;
    if (dpar) {
      SENKOU_CK(cudaEventRecord(ev_dfork, st)); SENKOU_CK(cudaStreamWaitEvent(st_df, ev_dfork, 0));
      df->ctx_rows(df->tap, T, ctl, R_main, 0, st_df);
      df->forward(tok, R_main, W.tok_embd, st_df);
      SENKOU_CK(cudaEventRecord(ev_djoin, st_df));
    }
    if (Kr > 0) {
      mtp_pass(T, res, mtp_tok, R_mupd, true, sel_row, joint);
      if (joint) {
        // 出力層と k_select は DFlash2 の通しの後（下）。k_select が書く tok[1] / ctl の段 0 は ctx の追記と通しでは読まない
      } else if (capturing && !vgate.empty() && Kr > 1) {
        chain_cond(0);
      } else {
        k_select<<<1, 256, 0, st>>>(mres, sel_row, 0, hchain, mzi, mzv, mlse, tok + 1, ctl, 0);
        for (int j = 1; j < Kr; j++) {
          mtp_pass(1, hchain, tok + j, R_chain + (j - 1), true);
          k_select<<<1, 256, 0, st>>>(mres, nullptr, 0, hchain, mzi, mzv, mlse, tok + j + 1, ctl, j);
        }
      }
    }
    if (dpar) {
      SENKOU_CK(cudaStreamWaitEvent(st, ev_djoin, 0));
    } else if (df) {  // 0068: 採用した行の tap → ドラフトの KV、anchor = tok[0]（位置 R_main->p0）からブロックの通し → tok[1..K]
      prof.begin("dflash2.ctx");
      df->ctx_rows(df->tap, T, ctl, R_main, 0, st);
      prof.end();
      if (!df_skip) {
        prof.begin("dflash2.fwd");
        df->forward(tok, R_main, W.tok_embd, st);
        prof.end();
      }
    }
    if (df) {
      if (!df_skip) {
        prof.begin("dflash2.sel");
        if (joint) {
          df->head_joint(W, mixed, T > 1 ? sel_row : nullptr, score, tk_key, tk_idx, cand, cvals, mzi, mzv, mlse, h1_xq, h1_sct, h1_sqt, st);
          k_select<<<1, 256, 0, st>>>(mres, sel_row, 0, hchain, mzi, mzv, mlse, tok + 1, ctl, 0);
          df->select_tail(W, cand, cvals, tok, ctl, true, st);
        } else df->select(W, score, tk_key, tk_idx, cand, cvals, tok, ctl, Kr > 0 && df->hybrid, st);
        prof.end();
      }
    }
    SENKOU_CK(cudaMemcpyAsync(h_ctl, ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(h_tok, tok, TMAX * sizeof(int), cudaMemcpyDeviceToHost, st));
  }
  // M5 --vgate: 段 j の k_select が次の段の IF の条件を立てる。IF の中身（段 j + 1）は st_cap で取り込み、その中に次の IF を入れ子にする
  bool capturing = false;
  float vg_thr(int j) const { return vgate.empty() ? 0.f : vgate[std::min<size_t>(j, vgate.size() - 1)]; }
  void chain_cond(int j) {
    // 段 j の k_select（今の取り込み先のグラフに、次の段の条件を作る）
    cudaStreamCaptureStatus cs; cudaGraph_t g; const cudaGraphNode_t* deps; size_t nd;
    SENKOU_CK(cudaStreamGetCaptureInfo(st, &cs, nullptr, &g, &deps, nullptr, &nd));
    const bool more = j + 1 < Kr;
    GateC gc{};
    if (more) {
      SENKOU_CK(cudaGraphConditionalHandleCreate(&gc.h, g, 0, cudaGraphCondAssignDefault));
      gc.thr = vg_thr(j); gc.cum = vgate_cum ? 1 : 0; gc.on = 1;
    }
    k_select<<<1, 256, 0, st>>>(mres, j == 0 ? sel_row : nullptr, 0, hchain, mzi, mzv, mlse, tok + j + 1, ctl, j, gc);
    if (!more) return;
    SENKOU_CK(cudaStreamGetCaptureInfo(st, &cs, nullptr, &g, &deps, nullptr, &nd));
    cudaGraphNodeParams cp{}; cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = gc.h; cp.conditional.type = cudaGraphCondTypeIf; cp.conditional.size = 1;
    cudaGraphNode_t node;
    SENKOU_CK(cudaGraphAddNode(&node, g, deps, nullptr, nd, &cp));
    cudaGraph_t body = cp.conditional.phGraph_out[0];
    SENKOU_CK(cudaStreamUpdateCaptureDependencies(st, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    const cudaStream_t outer = st;
    st = st_cap[j]; in_cond++;
    SENKOU_CK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    mtp_pass(1, hchain, tok + j + 1, R_chain + j, true);
    chain_cond(j + 1);
    cudaGraph_t out;
    SENKOU_CK(cudaStreamEndCapture(st, &out));
    st = outer; in_cond--;
  }
  void run_round(int T, bool use_graph) {
    if (prof.on) {
      // --profile は Graph を使わずに 1 本ずつ起動する。カーネルが速いと CPU の起動が追いつかず、区間に起動待ちが混ざる。
      // 先頭で GPU を待たせ、そのあいだにラウンドの起動をすべて積んでおく（待ちの長さは wall から引く）
      k_spin<<<1, 1, 0, st>>>(PROF_SPIN_NS);
      round_body(T);
      return;
    }
    if (!use_graph) { round_body(T); return; }
    // M8A: (検証の幅 T, このラウンドで作るドラフトの段数 Kr) ごと。0068: DFlash2 を回さないラウンド（df_skip）は後ろ半分
    cudaGraphExec_t& ge = graphs[(size_t)(df_skip ? (TMAX + 1) * (TMAX + 1) : 0) + (size_t)T * (TMAX + 1) + Kr];
    if (!ge) {
      cudaGraph_t g;
      SENKOU_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      capturing = true;
      round_body(T);
      capturing = false;
      SENKOU_CK(cudaStreamEndCapture(st, &g));
      SENKOU_CK(cudaGraphInstantiate(&ge, g, 0));
      SENKOU_CK(cudaGraphDestroy(g));
    }
    SENKOU_CK(cudaGraphLaunch(ge, st));
  }

  // ---------------------------------------------------------------- 0062: まとめた decode（行 t = スロット b_slot[t] の位置 b_pos[t] の 1 トークン）
  // 本体（T 行、重みは 1 回読む）→ 行ごとの greedy（k_b_pick）→ 候補の値（サンプリング用）→ MTP の層（スロットの hcarry と入力の組。MTP の KV を
  // 埋め、S=1 の投機に戻ったときに使う）→ hcarry とスロットの Round を進める。出力（選んだトークン、候補）は pinned へ
  int bcand_n() const {
    if (o.head_approx <= 0) return 256;
    const int rows = o.head_2bit ? W.head2.rows : W.head1.rows;
    return std::min(o.head_approx, rows > 0 ? rows : o.head_approx);
  }
  void main_pass_b(int T) {
    k_embed<<<T, 256, 0, st>>>(W.tok_embd, b_tok, mixed, res);
    int fa = 0;
    for (size_t il = 0; il < W.L.size(); il++) {
      LayerW& L = W.L[il];
      layer(T, L, LS[il], (int)il, res, R_main, L.recr ? -1 : fa);
      if (!L.recr) fa++;
    }
    hc(T, seg_head, res, W.out_hc_norm, W.out_hc_up, "head.hc", qwb(W.out_hc_down));
    if (o.head_approx > 0) head(T, mixed, logits, zi, zv, lse, o.head_approx, nullptr, nullptr, nullptr, ban_n > 1 ? topc : nullptr);
    else {
      head(T, mixed, logits, zi, zv, lse, 0);
      if (ban_n > 1) k_topn<<<T, 1024, 0, st>>>(logits, V, topc);
    }
  }
  void batch_body(int T) {
    bmode = true;
    k_b_setup<<<1, 32, 0, st>>>(hist_base, hist_stride, b_tok, brows, T);
    main_pass_b(T);
    k_b_pick<<<T, 256, 0, st>>>(zi, ban_n > 1 ? topc : nullptr, ban_n, hist_base, hist_stride, ctrl, brows, b_out);
    const int nc = bcand_n();
    if (o.head_approx == 0) {  // 厳密な出力層: logits の上位 256 を候補に
      launch_topk(logits, V, nc, nc, nullptr, T, tk_key, tk_idx, cand, st);
      k_b_cand_vals<<<T, 256, 0, st>>>(logits, V, cand, nc, cvals);
    }
    if (W.has_mtp && Kd > 0) {
      k_b_gather<<<T, 256, 0, st>>>(hcarry_base, brows, hm);
      mtp_pass(T, hm, b_tok, R_tmp, false);
      k_b_scatter<<<T, 256, 0, st>>>(res, brows, hcarry_base);
    }
    k_b_finish<<<1, 32, 0, st>>>(Rm_base, brows, T);
    SENKOU_CK(cudaMemcpyAsync(h_bio + 3 * BMAX, b_out, T * sizeof(int), cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(h_bcand, cand, (size_t)T * nc * sizeof(int), cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(h_bcval, cvals, (size_t)T * nc * sizeof(float), cudaMemcpyDeviceToHost, st));
    bmode = false;
  }
  // ---- 0064: 行の多いまとめた decode（T > TMAX、または SENKOU_WIDE_MIN ≤ T）。重みを読む部分は prefill のテンソルコアのカーネル（pf_layer16 の
  // 行モード: cuBLAS fp16 / k_moe16 / hc fused）、状態を読む部分はまとめた decode のカーネル（k_ple_b / k_gdn_b / k_attn_*_b）。
  // 作業域は常駐の小さなもの（pw、BMAX 行）を pfb / pfg / m16_h / pf_xh と入れ替えて使う（グラフにポインタを焼き込むので固定。
  // fp16 の重みのキャッシュ pfg.wc と cuBLAS のハンドルは prefill と共有。キャッシュは prefill（serve の準備運転）で埋まっている前提）
  bool pf_rows = false;
  BStreams bs_ss{}; bool bs_on = false; int bs_n = 0;  // 0064: まとめた投機のストリーム（行モードの GDN が k_gdn_bs を使う）
  int* d_bs = nullptr; int* h_bs = nullptr;            // 投機の入出力 [16][BMAX]（0 slot 1 pos 2 tok 3 m_slot 4 m_pos 5 m_hsrc 6 s_slot 7 s_r0 8 s_nr 9 s_m0 | 10 m_tok 11 s_acc 12 s_sel 13 s_hsel 14 out 15 draft）
  std::map<int, cudaGraphExec_t> sgraphs;
  float* pw_hcpart = nullptr;  // 行モードの HC の split-K の部分和（HD_SPLIT·BMAX·HD_N）
  // 0067 wave2: まとめた decode の出力層を H1M_NMAX 行ずつ一括で（head_wide）。hw_mix [BMAX][E] に hc の出力を集める
  float* hw_mix = nullptr; float* hw_score = nullptr; int8_t* hw_xq = nullptr; float* hw_sct = nullptr; int* hw_sqt = nullptr;
  uint32_t* hw_key = nullptr; int* hw_idx = nullptr; int* hw_cand = nullptr; float* hw_cvals = nullptr;
  struct PfWide {
    PfBufs b; __half* m16 = nullptr; __half* xh = nullptr;
    void* gw = nullptr; __half* gx = nullptr; float* gs = nullptr; size_t gwcap = 0, gxcap = 0, gscap = 0;
    bool ready = false;
  } pw;
  void wide_alloc() {
    if (pw.ready) return;
    if (!pf_m9 || !pf_fp16 || !FAST16) { fprintf(stderr, "senkou: --max-batch > %d needs the fast prefill (m9 fp16; not --exact) and the 35B shapes\n", TMAX); exit(1); }
    pfg.init(st);
    pw.b.m9 = true; pw.b.alloc(BMAX, ctx);
    if (getenv("SENKOU_ECNT_STAT")) { SENKOU_CK(cudaMallocManaged(&d_estat, 128 * sizeof(int))); memset(d_estat, 0, 128 * sizeof(int)); }
    SENKOU_CK(cudaMalloc(&pw.m16, (size_t)BMAX * TOPK * FF * 2));
    SENKOU_CK(cudaMalloc(&pw.xh, (size_t)BMAX * HCD * 2));
    pw.gwcap = (size_t)1 << 20; pw.gxcap = (size_t)BMAX * 2 * E * HC; pw.gscap = PfGemm::WS_ELEMS;
    SENKOU_CK(cudaMalloc(&pw.gw, pw.gwcap * 2)); SENKOU_CK(cudaMalloc(&pw.gx, pw.gxcap * 2)); SENKOU_CK(cudaMalloc(&pw.gs, pw.gscap * 4));
    SENKOU_CK(cudaMalloc(&pw_hcpart, (size_t)HD_SPLIT * BMAX * HD_N * 4));
    if (W.head1.rows > 0) {
      SENKOU_CK(cudaMalloc(&hw_mix, (size_t)BMAX * E * 4)); SENKOU_CK(cudaMalloc(&hw_score, (size_t)H1M_NMAX * W.head1.rows * 4));
      SENKOU_CK(cudaMalloc(&hw_xq, (size_t)BMAX * E)); SENKOU_CK(cudaMalloc(&hw_sct, BMAX * 4)); SENKOU_CK(cudaMalloc(&hw_sqt, BMAX * 4));
      SENKOU_CK(cudaMalloc(&hw_key, (size_t)H1M_NMAX * TOPK_WS * 4)); SENKOU_CK(cudaMalloc(&hw_idx, (size_t)H1M_NMAX * TOPK_WS * 4));
      SENKOU_CK(cudaMalloc(&hw_cand, (size_t)BMAX * 1025 * 4)); SENKOU_CK(cudaMalloc(&hw_cvals, (size_t)BMAX * 1025 * 4));
    }
    SENKOU_CK(cudaMalloc(&d_bs, 16 * BMAX * sizeof(int))); SENKOU_CK(cudaMallocHost(&h_bs, 16 * BMAX * sizeof(int)));
    pw.ready = true;
  }
  void wide_swap() {
    std::swap(pfb, pw.b); std::swap(m16_h, pw.m16); std::swap(pf_xh, pw.xh);
    std::swap(pfg.wbuf, pw.gw); std::swap(pfg.xh, pw.gx); std::swap(pfg.ws, pw.gs);
    std::swap(pfg.wcap, pw.gwcap); std::swap(pfg.xcap, pw.gxcap); std::swap(pfg.wscap, pw.gscap);
  }
  void batch_body_wide(int T) {
    bmode = true; pf_rows = true; pfg.q8hook = q8g_run;
    wide_swap();
    const bool fp16_was = pfg.fp16; pfg.fp16 = true;
    PfBufs& P = pfb;
    k_b_setup<<<1, 32, 0, st>>>(hist_base, hist_stride, b_tok, brows, T);
    k_embed<<<T, 256, 0, st>>>(W.tok_embd, b_tok, P.mixed, P.res);
    pf_xh_ok = false;
    int fa = 0;
    for (size_t il = 0; il < W.L.size(); il++) {
      LayerW& L = W.L[il];
      pf_next_wn = il + 1 < W.L.size() && !W.L[il + 1].ple ? W.L[il + 1].hc_attn_norm : nullptr;
      pf_layer16(T, L, P.res, (int)il, L.recr ? -1 : fa);
      if (!L.recr) fa++;
    }
    // 出力層は decode のカーネルで TMAX 行ずつ（候補は塊ごとに pinned へ）
    const int nc = bcand_n();
    if (head_wide_ok(false)) {  // 0067 wave2
      for (int c0 = 0; c0 < T; c0 += TMAX) {
        const int Tc = std::min(TMAX, T - c0);
        float* const msave = mixed; mixed = hw_mix + (size_t)c0 * E;  // hc の出力を hw_mix の行 c0.. へ直接
        hc(Tc, seg_head, P.res + (size_t)c0 * HCD, W.out_hc_norm, W.out_hc_up, "head.hc", qwb(W.out_hc_down));
        mixed = msave;
      }
      head_wide(T, o.head_approx, zi, zv, lse, ban_n > 1 ? topc : nullptr);
      SENKOU_CK(cudaMemcpyAsync(h_bcand, hw_cand, (size_t)T * nc * sizeof(int), cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaMemcpyAsync(h_bcval, hw_cvals, (size_t)T * nc * sizeof(float), cudaMemcpyDeviceToHost, st));
    } else
    for (int c0 = 0; c0 < T; c0 += TMAX) {
      const int Tc = std::min(TMAX, T - c0);
      hc(Tc, seg_head, P.res + (size_t)c0 * HCD, W.out_hc_norm, W.out_hc_up, "head.hc", qwb(W.out_hc_down));
      int* tp = ban_n > 1 ? topc + (size_t)c0 * NCAND : nullptr;
      if (o.head_approx > 0) head(Tc, mixed, logits, zi + c0, zv + c0, lse + c0, o.head_approx, nullptr, nullptr, nullptr, tp);
      else {
        head(Tc, mixed, logits, zi + c0, zv + c0, lse + c0, 0);
        if (tp) k_topn<<<Tc, 1024, 0, st>>>(logits, V, tp);
        launch_topk(logits, V, nc, nc, nullptr, Tc, tk_key, tk_idx, cand, st);
        k_b_cand_vals<<<Tc, 256, 0, st>>>(logits, V, cand, nc, cvals);
      }
      SENKOU_CK(cudaMemcpyAsync(h_bcand + (size_t)c0 * nc, cand, (size_t)Tc * nc * sizeof(int), cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaMemcpyAsync(h_bcval + (size_t)c0 * nc, cvals, (size_t)Tc * nc * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
    k_b_pick<<<T, 256, 0, st>>>(zi, ban_n > 1 ? topc : nullptr, ban_n, hist_base, hist_stride, ctrl, brows, b_out);
    if (W.has_mtp && Kd > 0) {  // MTP の層（組 (h_{p−1}, x_p)、KV を埋める）。本体の出力は先に hcarry へ（MTP が P.res を使う）
      k_b_gather<<<T, 256, 0, st>>>(hcarry_base, brows, hm);
      k_b_scatter<<<T, 256, 0, st>>>(P.res, brows, hcarry_base);
      k_embed<<<T, 256, 0, st>>>(W.tok_embd, b_tok, P.memb, nullptr);
      k_mtp_in<<<T * HC, 1024, 0, st>>>(P.memb, hm, W.M.enorm, W.M.hnorm, P.xin);
      pf_gemm({{&W.M.eh_proj, P.res, E}}, P.xin, 2 * E, 2 * E, T * HC);
      pf_next_wn = nullptr; pf_xh_ok = false;
      pf_layer16(T, W.M, P.res, -1, (int)kvc.size() - 1);
    }
    k_b_finish<<<1, 32, 0, st>>>(Rm_base, brows, T);
    SENKOU_CK(cudaMemcpyAsync(h_bio + 3 * BMAX, b_out, T * sizeof(int), cudaMemcpyDeviceToHost, st));
    pfg.fp16 = fp16_was;
    pf_next_wn = nullptr; pf_xh_ok = false;
    wide_swap();
    pf_rows = false; bmode = false; pfg.q8hook = nullptr;
  }
  // ---- 0064: まとめた投機（行 = ストリームごとの [最後のトークン, ドラフト]、MTP の行 = ストリームごとに nr + 1）。入力は h_bs の 0..9 を置いてから
  void batch_body_spec(int T, int nS, int Tm) {
    bmode = true; pf_rows = true; pfg.q8hook = q8g_run;
    wide_swap();
    const bool fp16_was = pfg.fp16; pfg.fp16 = true;
    PfBufs& P = pfb;
    int* q = d_bs;
    const BRows rows{q, q + BMAX}, mrows{q + 3 * BMAX, q + 4 * BMAX};
    const BStreams SS{q + 6 * BMAX, q + 7 * BMAX, q + 8 * BMAX, q + 9 * BMAX};
    int *btok = q + 2 * BMAX, *mhsrc = q + 5 * BMAX, *mtok = q + 10 * BMAX, *sacc = q + 11 * BMAX, *ssel = q + 12 * BMAX, *shsel = q + 13 * BMAX,
        *bout = q + 14 * BMAX;
    const BRows brows_save = brows;
    brows = rows; bs_ss = SS; bs_on = true; bs_n = nS;
    k_bs_setup<<<1, 64, 0, st>>>(hist_base, hist_stride, btok, rows, T);
    k_embed<<<T, 256, 0, st>>>(W.tok_embd, btok, P.mixed, P.res);
    pf_xh_ok = false;
    int fa = 0;
    for (size_t il = 0; il < W.L.size(); il++) {
      LayerW& L = W.L[il];
      pf_next_wn = il + 1 < W.L.size() && !W.L[il + 1].ple ? W.L[il + 1].hc_attn_norm : nullptr;
      pf_layer16(T, L, P.res, (int)il, L.recr ? -1 : fa);
      if (!L.recr) fa++;
    }
    bs_on = false;
    const int nc = bcand_n();
    if (head_wide_ok(false)) {  // 0067 wave2
      for (int c0 = 0; c0 < T; c0 += TMAX) {
        const int Tc = std::min(TMAX, T - c0);
        float* const msave = mixed; mixed = hw_mix + (size_t)c0 * E;  // hc の出力を hw_mix の行 c0.. へ直接
        hc(Tc, seg_head, P.res + (size_t)c0 * HCD, W.out_hc_norm, W.out_hc_up, "head.hc", qwb(W.out_hc_down));
        mixed = msave;
      }
      head_wide(T, o.head_approx, zi, zv, lse, ban_n > 1 ? topc : nullptr);
      SENKOU_CK(cudaMemcpyAsync(h_bcand, hw_cand, (size_t)T * nc * sizeof(int), cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaMemcpyAsync(h_bcval, hw_cvals, (size_t)T * nc * sizeof(float), cudaMemcpyDeviceToHost, st));
    } else
    for (int c0 = 0; c0 < T; c0 += TMAX) {
      const int Tc = std::min(TMAX, T - c0);
      hc(Tc, seg_head, P.res + (size_t)c0 * HCD, W.out_hc_norm, W.out_hc_up, "head.hc", qwb(W.out_hc_down));
      int* tp = ban_n > 1 ? topc + (size_t)c0 * NCAND : nullptr;
      if (o.head_approx > 0) head(Tc, mixed, logits, zi + c0, zv + c0, lse + c0, o.head_approx, nullptr, nullptr, nullptr, tp);
      else {
        head(Tc, mixed, logits, zi + c0, zv + c0, lse + c0, 0);
        if (tp) k_topn<<<Tc, 1024, 0, st>>>(logits, V, tp);
        launch_topk(logits, V, nc, nc, nullptr, Tc, tk_key, tk_idx, cand, st);
        k_b_cand_vals<<<Tc, 256, 0, st>>>(logits, V, cand, nc, cvals);
      }
      SENKOU_CK(cudaMemcpyAsync(h_bcand + (size_t)c0 * nc, cand, (size_t)Tc * nc * sizeof(int), cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaMemcpyAsync(h_bcval + (size_t)c0 * nc, cvals, (size_t)Tc * nc * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
    k_b_pick<<<T, 256, 0, st>>>(zi, ban_n > 1 ? topc : nullptr, ban_n, hist_base, hist_stride, ctrl, rows, bout);
    // 採用 → MTP（KV を埋め、採用した最後の行の次を予測してドラフトに）
    k_bs_gather_h<<<Tm, 256, 0, st>>>(P.res, hcarry_base, mhsrc, q + 3 * BMAX, hm);  // hcarry を書き換える前に
    k_bs_accept<<<1, 64, 0, st>>>(nS, SS, rows.pos, btok, bout, mtok, sacc, ssel, shsel, Rm_base);
    k_bs_rows<<<nS, 256, 0, st>>>(P.res, shsel, SS.slot, hcarry_base);
    if (W.has_mtp && Kd > 0) {
      k_embed<<<Tm, 256, 0, st>>>(W.tok_embd, mtok, P.memb, nullptr);
      k_mtp_in<<<Tm * HC, 1024, 0, st>>>(P.memb, hm, W.M.enorm, W.M.hnorm, P.xin);
      pf_gemm({{&W.M.eh_proj, P.res, E}}, P.xin, 2 * E, 2 * E, Tm * HC);
      brows = mrows;
      pf_next_wn = nullptr; pf_xh_ok = false;
      pf_layer16(Tm, W.M, P.res, -1, (int)kvc.size() - 1);
      k_bs_rows<<<nS, 256, 0, st>>>(P.res, ssel, nullptr, hm);
      const bool hw = head_wide_ok(true);  // 0067 wave2
      for (int c0 = 0; c0 < nS; c0 += TMAX) {
        const int Tc = std::min(TMAX, nS - c0);
        float* const msave = mixed;
        if (hw) mixed = hw_mix + (size_t)c0 * E;
        hc(Tc, seg_mhead, hm + (size_t)c0 * HCD, W.M.head_norm, W.M.head_up, "head.hc", qwb(W.M.head_down));
        mixed = msave;
        if (!hw) head(Tc, mixed, mlogits, mzi + c0, mzv + c0, mlse + c0, o.draft_head_approx);
      }
      if (hw) head_wide(nS, o.draft_head_approx, mzi, mzv, mlse, nullptr);
      SENKOU_CK(cudaMemcpyAsync(h_bs + 15 * BMAX, mzi, nS * sizeof(int), cudaMemcpyDeviceToHost, st));
    }
    SENKOU_CK(cudaMemcpyAsync(h_bs + 14 * BMAX, bout, T * sizeof(int), cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(h_bs + 11 * BMAX, sacc, nS * sizeof(int), cudaMemcpyDeviceToHost, st));
    pfg.fp16 = fp16_was;
    pf_next_wn = nullptr; pf_xh_ok = false;
    brows = brows_save;
    wide_swap();
    pf_rows = false; bmode = false; pfg.q8hook = nullptr;
  }
  void run_batch_spec(int T, int nS, int Tm, bool use_graph) {
    wide_alloc();
    SENKOU_CK(cudaMemcpyAsync(d_bs, h_bs, 10 * BMAX * sizeof(int), cudaMemcpyHostToDevice, st));
    if (!use_graph) { batch_body_spec(T, nS, Tm); return; }
    cudaGraphExec_t& ge = sgraphs[T * 64 + nS];
    if (!ge) {
      cudaGraph_t g;
      const size_t wc0 = pfg.wc.size();
      SENKOU_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      capturing = true;
      batch_body_spec(T, nS, Tm);
      capturing = false;
      SENKOU_CK(cudaStreamEndCapture(st, &g));
      if (pfg.wc.size() != wc0) { fprintf(stderr, "senkou: batch spec: fp16 weight cache grew during graph capture (run a prefill first)\n"); exit(1); }
      SENKOU_CK(cudaGraphInstantiate(&ge, g, 0));
      SENKOU_CK(cudaGraphDestroy(g));
    }
    SENKOU_CK(cudaGraphLaunch(ge, st));
    if (d_estat && ++estat_calls % 500 == 0) {  // 調べる用（SENKOU_ECNT_STAT）: 行数ごとの 1 層あたりの使ったエキスパート数の平均
      SENKOU_CK(cudaStreamSynchronize(st));
      fprintf(stderr, "senkou: ecnt stat:");
      for (int r = 0; r < 64; r++) if (d_estat[2 * r + 1]) fprintf(stderr, " n%d %.1f (%d)", r, (double)d_estat[2 * r] / d_estat[2 * r + 1], d_estat[2 * r + 1]);
      fprintf(stderr, "\n");
    }
  }
  int* d_estat = nullptr; long estat_calls = 0;
  int wide_min() const {
    static const int v = getenv("SENKOU_WIDE_MIN") ? atoi(getenv("SENKOU_WIDE_MIN")) : TMAX + 1;  // 調べる用: この行数から行モード
    return v;
  }
  // 入力（h_bio の slot / pos / tok と ple_emb）を置いてから呼ぶ。グラフは T ごと（全スロットの基底を焼き込む）
  void run_batch(int T, bool use_graph) {
    SENKOU_CK(cudaMemcpyAsync(b_slot, h_bio, T * sizeof(int), cudaMemcpyHostToDevice, st));
    SENKOU_CK(cudaMemcpyAsync(b_pos, h_bio + BMAX, T * sizeof(int), cudaMemcpyHostToDevice, st));
    SENKOU_CK(cudaMemcpyAsync(b_tok, h_bio + 2 * BMAX, T * sizeof(int), cudaMemcpyHostToDevice, st));
    const bool wide = T >= wide_min();
    if (wide) wide_alloc();
    auto body = [&]() { if (wide) batch_body_wide(T); else batch_body(T); };
    if (!use_graph) { body(); return; }
    cudaGraphExec_t& ge = bgraphs[T];
    if (!ge) {
      cudaGraph_t g;
      const size_t wc0 = pfg.wc.size();
      SENKOU_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      capturing = true;
      body();
      capturing = false;
      if (pfg.wc.size() != wc0) { fprintf(stderr, "senkou: wide batch: fp16 weight cache grew during graph capture (run a prefill first)\n"); exit(1); }
      SENKOU_CK(cudaStreamEndCapture(st, &g));
      SENKOU_CK(cudaGraphInstantiate(&ge, g, 0));
      SENKOU_CK(cudaGraphDestroy(g));
    }
    SENKOU_CK(cudaGraphLaunch(ge, st));
  }

  // ---- PLE（ホスト）: hist（ホスト）の位置 p0..p0+T−1 のトークンぶん
  // h_ple は pinned なので cudaMemcpyAsync は本当に非同期。前の塊のコピーがまだ流れていないうちに書き換えると、
  // その塊が次の塊の埋め込みを読む（prefill の塊ごとに起きていた。decode はラウンドごとに同期するので起きない）。
  // 前のコピーの完了をイベントで待ってから書く
  cudaEvent_t ple_done = nullptr;
  void upload_ple(const std::vector<int>& h, int p0, int T) {
    for (int t = 0; t < T; t++) W.ple.prefetch(h.data(), p0 + t);
    if (!ple_done) SENKOU_CK(cudaEventCreateWithFlags(&ple_done, cudaEventDisableTiming));
    else SENKOU_CK(cudaEventSynchronize(ple_done));
    for (int t = 0; t < T; t++) W.ple.embed(h.data(), p0 + t, h_ple + (size_t)t * E);
    static FILE* fple = getenv("SENKOU_DUMP_PLE") ? fopen(getenv("SENKOU_DUMP_PLE"), "wb") : nullptr;  // 調べる用: 位置ごとの n-gram 埋め込み
    if (fple && p0 + T <= (int)h.size()) { fwrite(h_ple, 4, (size_t)T * E, fple); fflush(fple); }
    SENKOU_CK(cudaMemcpyAsync(ple_emb, h_ple, (size_t)T * E * 4, cudaMemcpyHostToDevice, st));
    SENKOU_CK(cudaEventRecord(ple_done, st));
  }
  // 0062: まとめた decode の行ごとの PLE（行 t = 履歴 *hs[t] の位置 pos[t]）
  void upload_ple_rows(const std::vector<const std::vector<int>*>& hs, const int* pos, int T) {
    for (int t = 0; t < T; t++) W.ple.prefetch(hs[t]->data(), pos[t]);
    if (!ple_done) SENKOU_CK(cudaEventCreateWithFlags(&ple_done, cudaEventDisableTiming));
    else SENKOU_CK(cudaEventSynchronize(ple_done));
    for (int t = 0; t < T; t++) W.ple.embed(hs[t]->data(), pos[t], h_ple + (size_t)t * E);
    SENKOU_CK(cudaMemcpyAsync(ple_emb, h_ple, (size_t)T * E * 4, cudaMemcpyHostToDevice, st));
    SENKOU_CK(cudaEventRecord(ple_done, st));
  }
  void set_round(Round* d, int p0, int n_pend) {
    k_set_round<<<1, 1, 0, st>>>(d, p0, n_pend);
    SENKOU_CK(cudaGetLastError());
  }
  void set_int(int* d, int v) {
    k_set_int<<<1, 1, 0, st>>>(d, v);
    SENKOU_CK(cudaGetLastError());
  }

  // ---------------------------------------------------------------- M8B: まとめた prefill（prefill.cuh）
  // 位置 0..Nb−1 を B_PF トークンずつ。GDN の S は確定した値を書く（続きの通しは n_pend = 0）。FA / MTP の KV、PLE と conv の ring、
  // hcarry（MTP の次の入力 = 最後の位置の本体の出力）を decode と同じ形で残す
  PfBufs pfb; PfGemm pfg; PfProf pfp;
  bool pf_fp16 = false, pf_tc_gu = false, pf_tc_dn = false; int pf_p0 = 0;
  bool pf_m9 = false;
  Hess* hess = nullptr;  // 0061: --dump-hessian（厳密の fp32 prefill の pf_layer だけで集める）
  // M9: FA の K / V の fp16 の写し（層ごと [位置][NKV][HD] の K と V、prefill の間だけ。k_fa16 が cp.async で直接読む）
  __half* m16_h = nullptr;  // 0064: k_moe16 の gate/up の出力 H [slot][FF]（pf_run の間だけ）
  // 0064: 合わせ（k_comb_xh）が次の HC の xh = fp16((res·rs)·wn) を書く場所（union の外。pf_run の間だけ）と、それが今の res に合っているか
  __half* pf_xh = nullptr; bool pf_xh_ok = false;
  const float* pf_next_wn = nullptr;  // 層の最後の合わせの後に来る HC の norm（次の層の hc_attn_norm。ないなら nullptr）
  int* fg_list = nullptr; int* fg_cnt = nullptr;  // 0064: k_fa16g のグループごとの塊の一覧（pf_run の間だけ）
  std::vector<__half*> pf_kvh; std::vector<int> pf_kvh_valid; int pf_kvh_cap = 0;
  bool pf_kvd = false;  // 0067 wave4: --kv-fp16 では写しを作らず、fp16 の KV キャッシュを k_fa16g / k_fa16 が直接読む  // M9: 高速モード（fp16）のテンソルコア経路（INT8 MoE・FP16 FA・indexer の共有・GDN の並べ替え・HC の融合）
  float* h_pple[2] = {nullptr, nullptr}; cudaEvent_t pple_ev[2] = {nullptr, nullptr}; int pple_cap = 0, pple_cur = 0;
  // 0067 wave3: PLE の埋め込みを常駐のスレッドで、前の塊の GPU の計算と重ねて作る（ple_submit / pf_upload_ple）。SENKOU_PLE_ASYNC=0 で前の形
  // （塊ごとにスレッドを作り、その場で作る）。pple_pend_* は作りかけ（または作り終えて未転送）の塊: 位置 p0、行数 n、面 b
  std::unique_ptr<WorkPool> ple_pool;
  int pple_pend_p0 = -1, pple_pend_n = 0, pple_pend_b = 0;
  static bool ple_async_on() { static const bool on = !getenv("SENKOU_PLE_ASYNC") || atoi(getenv("SENKOU_PLE_ASYNC")) != 0; return on; }
  static unsigned grid1(size_t n) { return (unsigned)std::min<size_t>(8192, (n + 255) / 256); }
  // 8B 修正 #12: 作業域と pinned の PLE は、まとめた prefill を実際に回すとき（pf_run）に、行数 min(--pf-chunk, Nb) で用意する
  void pf_init(int B) {
    pfg.init(st); pfp.st = st;
    if (pple_cap < B) {
      for (int i = 0; i < 2; i++) {
        if (h_pple[i]) SENKOU_CK(cudaFreeHost(h_pple[i]));
        SENKOU_CK(cudaMallocHost(&h_pple[i], (size_t)B * E * sizeof(float)));
        if (!pple_ev[i]) SENKOU_CK(cudaEventCreateWithFlags(&pple_ev[i], cudaEventDisableTiming));
      }
      pple_cap = B;
    }
    smem_prepare((const void*)k_pf_attn, FA_SMEM, "k_pf_attn");
    smem_prepare((const void*)k_idx_sel3, sel3_smem(ctx / IDX_CR + 1), "k_idx_sel3");
    smem_prepare((const void*)k_idx_sel4, sel3_smem(ctx / IDX_CR + 1), "k_idx_sel4");
    if (pf_m9 && getenv("SENKOU_IDX_OLD")) {  // 0065: 比較用の前の選択を使うときだけ（共有メモリに入らない ctx でも起動できるように）
      smem_prepare((const void*)k_idx_sel16, (int)((size_t)(ctx / IDX_CR + 1) * 4), "k_idx_sel16");
    }
  }
  // ---- M9: 高速モードの層（prefill_tc.cuh）
  void pf_hc16(int n, float* resb, const float* wn, const QW& down, const QW& inject, const QW& up, bool need32 = true) {
    PfBufs& P = pfb;
    static const bool hc_old = getenv("SENKOU_PFHC_OLD") != nullptr;    // 0064: 比較用に前の 5 本
    static const bool hc_check = getenv("SENKOU_PFHC_CHECK") != nullptr;  // 0064 調べる用: 両方を回して mixed / inj の差
    if (FAST16 && !hc_old && pfg.wc_on) {
      const PfOut dn[2] = {{&down, nullptr, 0}, {&inject, nullptr, 0}}, upo[1] = {{&up, nullptr, 0}};
      const __half* Wd = pfg.wcached(dn, 2, HCD, st);
      const __half* Wu = pfg.wcached(upo, 1, LR, st);
      static const bool keep32 = getenv("SENKOU_PFHC_MIX32") != nullptr;  // 0066 比べる用: いつも fp32 の mixed も書く
      float* m32 = need32 || hc_check || keep32 ? P.mixed : nullptr;
      if (pf_pend_comb >= 0) {  // 0068 Phase 3B: 延ばした合わせ。HC と小塊ごとに重ねる（検査のときは先に全部の合わせを回す）
        if (!hc_check && wn == pf_pend_wn) { pf_comb_hc_pipe(n, resb, wn, Wd, Wu, m32); return; }
        pf_comb_flush(n, resb);
      }
      launch_hc_fused3b(resb, pf_xh_ok ? pf_xh : nullptr, wn, Wd, Wu, n, P.rs, P.lo16, P.inj, m32, P.mixed16, st, pf_rows ? pw_hcpart : nullptr, P.xh16);  // 0068 3B
      pf_xh_ok = false;
      if (!hc_check) return;
      std::vector<float> m1((size_t)n * E), i1((size_t)n * HC), m0((size_t)n * E), i0((size_t)n * HC);
      SENKOU_CK(cudaMemcpyAsync(m1.data(), P.mixed, m1.size() * 4, cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaMemcpyAsync(i1.data(), P.inj, i1.size() * 4, cudaMemcpyDeviceToHost, st));
      pf_hc16_old(n, resb, wn, down, inject, up);
      SENKOU_CK(cudaMemcpyAsync(m0.data(), P.mixed, m0.size() * 4, cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaMemcpyAsync(i0.data(), P.inj, i0.size() * 4, cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaStreamSynchronize(st));
      double dm = 0, rm = 0, di = 0, ri = 0;
      for (size_t i = 0; i < m1.size(); i++) { dm = std::max(dm, (double)std::fabs(m1[i] - m0[i])); rm = std::max(rm, (double)std::fabs(m0[i])); }
      for (size_t i = 0; i < i1.size(); i++) { di = std::max(di, (double)std::fabs(i1[i] - i0[i])); ri = std::max(ri, (double)std::fabs(i0[i])); }
      fprintf(stderr, "hc_check n %d: mixed max|d| %.3e (max|ref| %.3e), inj max|d| %.3e (max|ref| %.3e)\n", n, dm, rm, di, ri);
      return;
    }
    pf_comb_flush(n, resb);
    pf_xh_ok = false;
    pf_hc16_old(n, resb, wn, down, inject, up);
  }
  // ---- 0068 Phase 3B: 合わせ（帯域で決まる）と次の HC（k_hc_dn16 / k_hc_upmix16。mma の 2〜3 割で、読みでも計算でも決まらない）を、
  // 塊を S 個の小塊（64 の倍数）に分けて st（合わせ）と st_pf2（HC）で重ねる。各トークンの計算はトークンごとに独立で、カーネルも引数の形も前と同じ
  // （小塊の先頭をずらしたポインタを渡すだけ）なので値はビット単位で同じ。SENKOU_PF_PIPE=S（既定 0 = 使わない。S = 4 で 32K 7211 → 7298 ms と遅く、不採用。HC が合わせの帯域に飢える）、SENKOU_PF_PIPE_MIN（既定 1024 行）
  int pf_pend_comb = -1; const float* pf_pend_wn = nullptr;
  static int pf_pipe_s() { static const int s = getenv("SENKOU_PF_PIPE") ? atoi(getenv("SENKOU_PF_PIPE")) : 0; return std::min(s, (int)PF_PIPE_MAX); }
  static int pf_pipe_min() { static const int m = getenv("SENKOU_PF_PIPE_MIN") ? atoi(getenv("SENKOU_PF_PIPE_MIN")) : 1024; return m; }
  void pf_comb_launch(int mode, int t0, int m, float* resb, const float* wn_next, cudaStream_t s) {
    PfBufs& P = pfb;
    if (mode == 0)
      k_comb_xh<0><<<m, 256, 0, s>>>(resb + (size_t)t0 * HCD, P.y + (size_t)t0 * E, P.inj + (size_t)t0 * HC, nullptr, nullptr, nullptr, wn_next,
                                     pf_xh + (size_t)t0 * HCD);
    else
      k_comb_xh<1><<<m, 256, 0, s>>>(resb + (size_t)t0 * HCD, P.y + (size_t)t0 * E, P.inj + (size_t)t0 * HC, P.sel_w + (size_t)t0 * TOPK,
                                     (const __half*)P.part + (size_t)t0 * TOPK * E, P.shg + t0, wn_next, pf_xh + (size_t)t0 * HCD);
  }
  void pf_comb_flush(int n, float* resb) {
    if (pf_pend_comb < 0) return;
    pf_comb_launch(pf_pend_comb, 0, n, resb, pf_pend_wn, st);
    pf_pend_comb = -1; pf_pend_wn = nullptr;
  }
  void pf_comb_hc_pipe(int n, float* resb, const float* wn, const __half* Wd, const __half* Wu, float* m32) {
    PfBufs& P = pfb;
    const int S = pf_pipe_s(), mode = pf_pend_comb;
    pf_pend_comb = -1; pf_pend_wn = nullptr;
    const int m = ((n + S - 1) / S + HD_TT - 1) / HD_TT * HD_TT;
    SENKOU_CK(cudaEventRecord(ev_pf[PF_PIPE_MAX], st));  // st2 は st の前の仕事（y / part / inj）を見てから
    SENKOU_CK(cudaStreamWaitEvent(st_pf2, ev_pf[PF_PIPE_MAX], 0));
    int k = 0;
    for (int t0 = 0; t0 < n; t0 += m, k++) {
      const int mm = std::min(m, n - t0);
      pf_comb_launch(mode, t0, mm, resb, wn, st);
      SENKOU_CK(cudaEventRecord(ev_pf[k], st));
      SENKOU_CK(cudaStreamWaitEvent(st_pf2, ev_pf[k], 0));
      launch_hc_fused3b(resb + (size_t)t0 * HCD, pf_xh + (size_t)t0 * HCD, wn, Wd, Wu, mm, P.rs + (size_t)t0 * HC, P.lo16 + (size_t)t0 * LR,
                      P.inj + (size_t)t0 * HC, m32 ? m32 + (size_t)t0 * E : nullptr, P.mixed16 + (size_t)t0 * E, st_pf2);
    }
    SENKOU_CK(cudaEventRecord(ev_pf[PF_PIPE_MAX + 1], st_pf2));
    SENKOU_CK(cudaStreamWaitEvent(st, ev_pf[PF_PIPE_MAX + 1], 0));
    pf_xh_ok = false;
  }
  // 0064: 合わせ。wn_next があれば k_comb_xh で次の HC の xh も書く（MODE 0 = attn / GDN の後、1 = MoE の後）
  void pf_comb(int mode, int n, float* resb, const float* wn_next) {
    PfBufs& P = pfb;
    pf_comb_flush(n, resb);
    if (pf_xh && wn_next) {
      const int S = pf_pipe_s();
      if (FAST16 && S > 1 && n >= pf_pipe_min() && !pf_rows && pfg.wc_on) {  // 0068 Phase 3B: 次の pf_hc16 が HC と重ねて回す
        pf_pend_comb = mode; pf_pend_wn = wn_next; pf_xh_ok = true;
        return;
      }
      if (mode == 0) k_comb_xh<0><<<n, 256, 0, st>>>(resb, P.y, P.inj, nullptr, nullptr, nullptr, wn_next, pf_xh);
      else k_comb_xh<1><<<n, 256, 0, st>>>(resb, P.y, P.inj, P.sel_w, (const __half*)P.part, P.shg, wn_next, pf_xh);
      pf_xh_ok = true;
      return;
    }
    if (mode == 0) k_pf_hccomb<<<grid1((size_t)n * E), 256, 0, st>>>(resb, P.y, P.inj, n);
    else k_moe_comb16<<<grid1((size_t)n * E / 4), 256, 0, st>>>(P.sel_w, (const __half*)P.part, P.y, P.shg, P.inj, resb, n);
    pf_xh_ok = false;
  }
  void pf_hc16_old(int n, float* resb, const float* wn, const QW& down, const QW& inject, const QW& up) {
    PfBufs& P = pfb;
    k_hc_norm16<<<dim3(HC, n), 256, 0, st>>>(resb, wn, P.rs, P.xh16);
    pfg.run16({{&down, P.hcp, LR + HC}, {&inject, P.hcp + LR, LR + HC}}, P.xh16, HCD, n, st);
    k_hc_act16<<<grid1((size_t)n * (LR + HC)), 256, 0, st>>>(P.hcp, n, P.lo16, P.inj);
    pfg.run16({{&up, (float*)P.gate16, HCD}}, P.lo16, LR, n, st, true);
    k_hc_mix16<<<grid1((size_t)n * E / 4), 256, 0, st>>>(P.xh16, P.gate16, n, P.mixed, P.mixed16);
  }
  // 0067 wave3: GDN の gated norm と k_fa16g が次の GEMM の入力を fp16 で pfg.xh に直接書く（k_pf_to16 と fp32 の往復を省く。値はビット一致）。
  // SENKOU_PF_OUT16=0 で前の形（fp32 に書いて pf_gemm が k_pf_to16）
  bool pf_out16_on() const {
    static const bool on = !getenv("SENKOU_PF_OUT16") || atoi(getenv("SENKOU_PF_OUT16")) != 0;
    return on && pfg.fp16 && pfg.xh != nullptr;
  }
  void pf_layer16(int n, LayerW& L, float* resb, int il, int fa) {
    PfBufs& P = pfb;
    bool go16 = false, ao16 = false;
    const std::string pre = L.mtp ? "mtp." : "";
    auto B_ = [&](const char* s) { pfp.begin((pre + s).c_str()); };
    if (L.ple) {
      pf_comb_flush(n, resb);  // 0068 Phase 3B: 延ばした合わせがあれば先に（PLE の層の前は wn_next がないので、ふつうは無い）
      pf_xh_ok = false;  // PLE が res を変える
      B_("ple");
      pf_gemm({{&L.ple_key, P.pkey, HCD}, {&L.ple_value, P.pval, E}}, pf_rows ? ple_emb : P.pemb, E, E, n);
      static const bool ple_old = getenv("SENKOU_PFPLE_OLD") != nullptr;  // 0064: 比較用に前の k_ple（4 ブロックで順に）
      if (pf_rows) {  // 0064 行モード: 行ごとのスロットの ring（k_ple_b）
        PleArgs a{P.pkey, P.pval, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, ple_ring_base, resb};
        k_ple_b<<<dim3(HC, n), 1024, 0, st>>>(a, (size_t)PLE_RING * HCD, brows);
      } else if (ple_old || !FAST16) {
        PleArgs a{P.pkey, P.pval, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, ple_ring, resb};
        k_ple<<<HC, 1024, 0, st>>>(a, P.R, n);
      } else {
        k_pf16_ple_gate<<<dim3(HC, n), 256, 0, st>>>(P.pkey, P.pval, L.ple_nk, L.ple_nq, L.ple_nc, resb);
        k_pf16_ple_conv<<<grid1((size_t)n * HCD), 256, 0, st>>>(P.pkey, ple_ring, L.ple_conv, pf_p0, n, resb);
        k_pf16_ple_ring<<<grid1((size_t)std::min(n, PLE_RING) * HCD), 256, 0, st>>>(P.pkey, pf_p0, n, ple_ring);
      }
      pfp.end();
    }
    B_("hc");
    pf_hc16(n, resb, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, !L.mtp && df_tap_pf(il, n));  // 0066: attention / GDN は mixed16 だけを読む（0068: tap の層は fp32 も）
    if (!L.mtp && df_tap_pf(il, n)) df->cap_ring(il, P.mixed, E, pf_p0, n, st);
    pfp.end();
    if (L.recr) {
      B_("gdn_proj");
      pfg.run16({{&L.wqkv, P.qkv, QKV}, {&L.wgate, P.z, VD}, {&L.ssm_alpha, P.ab, 2 * NVH}, {&L.ssm_beta, P.ab + NVH, 2 * NVH}}, P.mixed16, E, n, st);
      pfp.end();
      B_("gdn");
      if (pf_rows) {  // 0064 行モード: 行ごとのスロットの状態（k_gdn_b。conv の ring と gated norm も中で）
        GdnArgsB g{gS_base[il], (size_t)NVH * DS * DS, gRing_base[il], (size_t)GDN_RING * QKV, gLog_base[il], (size_t)TMAX * NVH * LOGW, Rm_base,
                   P.qkv, P.z, P.ab, L.conv_w, L.dt, L.ssm_a, L.ssm_norm, P.go};
        if (bs_on) k_gdn_bs<<<dim3(NVH, bs_n), 512, 0, st>>>(g, brows, bs_ss);
        else k_gdn_b<<<dim3(NVH, n), 512, 0, st>>>(g, brows);
      } else {
      k_pf_gdn_prep<<<n, 512, 0, st>>>(P.qkv, gRing[il], L.conv_w, P.ab, L.dt, L.ssm_a, pf_p0, P.cb, P.gb);
      launch_gdn_rec16(gS[il], P.cb, P.gb, n, P.oraw, st);
      if (pf_out16_on()) { k_gdn_norm16h<<<(unsigned)(((size_t)n * NVH + 7) / 8), 256, 0, st>>>(P.oraw, P.z, L.ssm_norm, n, pfg.xh); go16 = true; }
      else k_gdn_norm16<<<(unsigned)(((size_t)n * NVH + 7) / 8), 256, 0, st>>>(P.oraw, P.z, L.ssm_norm, n, P.go);
      k_pf_gdn_ring<<<grid1((size_t)std::min(n, GDN_RING) * QKV), 256, 0, st>>>(P.qkv, pf_p0, n, gRing[il]);
      }
      pfp.end();
      B_("gdn_out");
      if (go16) pfg.run16({{&L.ssm_out, P.y, E}}, pfg.xh, VD, n, st);  // 0067 wave3: k_gdn_norm16h が pfg.xh に fp16 で書いた（= k_pf_to16(P.go)）
      else pf_gemm({{&L.ssm_out, P.y, E}}, P.go, VD, VD, n);
      pf_comb(0, n, resb, L.hc_ffn_norm);
      pfp.end();
    } else {
      B_("attn_proj");
      pfg.run16({{&L.wq, P.qf, NH * 2 * HD}, {&L.wk, P.kv, 2 * NKV * HD}, {&L.wv, P.kv + NKV * HD, 2 * NKV * HD}}, P.mixed16, E, n, st);
      if (L.qsa) pfg.run16({{&L.iq, P.ix, (IDX_H + 1) * IDX_D}, {&L.ik, P.ix + IDX_H * IDX_D, (IDX_H + 1) * IDX_D}}, P.mixed16, E, n, st);
      pfp.end();
      B_("attn");
      AttnCache& C = kvc[fa];
      const int use_idx = L.qsa ? 1 : 0;
      if (pf_rows) {  // 0064 行モード: 行ごとのスロットの KV（まとめた decode と同じ 3 本）
        const AttnCacheB& CB = kvb[fa];
        k_attn_prep_b<<<dim3(NH + NKV + IDX_H + 1, n), 256, 0, st>>>(P.qf, P.kv, P.ix, L.an, CB, P.qbuf, P.iqbuf, brows, rp, use_idx);
        if (use_idx && idx_g) idx_sel_g(P.iqbuf, CB.IP, CB.sIP, brows.slot, brows.pos, nullptr, P.lst, P.cnt, n);
        else if (use_idx) k_idx_select_b<<<n, 1024, (ctx / IDX_CR + 1) * 4, st>>>(P.iqbuf, CB, P.lst, P.cnt, brows);
        if (CB.kv16) k_attn_b_t<true><<<dim3(NH, n), 256, 0, st>>>(P.qbuf, P.qf, CB, use_idx ? P.lst : nullptr, use_idx ? P.cnt : nullptr, P.ao, brows);
        else k_attn_b_t<false><<<dim3(NH, n), 256, 0, st>>>(P.qbuf, P.qf, CB, use_idx ? P.lst : nullptr, use_idx ? P.cnt : nullptr, P.ao, brows);
        pfp.end();
      } else {
      k_attn_prep<<<dim3(NH + NKV + IDX_H + 1, n), 256, 0, st>>>(P.qf, P.kv, P.ix, L.an, C, P.qbuf, P.iqbuf, P.R, rp, n, use_idx);
      pfp.end();
      if (use_idx) {
        B_("attn.idx");
        if ((pf_p0 + n) / IDX_CR > IDX_NB) {  // 塊が 512 を超えるクエリがある
          static const bool idx_old = getenv("SENKOU_IDX_OLD") != nullptr;  // 0064: 比較用に前の k_idx_sel16（共有メモリで約 9.8 万位置まで）
          static const bool idx_check = getenv("SENKOU_IDX_CHECK") != nullptr;  // 0064 調べる用: 両方を回して一覧が同じか
          if (idx_old || idx_check) {  // 点数の領域は全行（PfBufs::layout）
            k_idx_score16<<<(n + IX_QT - 1) / IX_QT, 256, 0, st>>>(P.iqbuf, C.IP, P.sc, P.ldsc, P.R, n);
            if (idx_old) k_idx_sel16<<<n, 1024, (ctx / IDX_CR + 1) * 4, st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R);
            else k_idx_sel2<<<n, SEL2_T, 0, st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R);
            if (idx_check) idx_compare(n);
          } else {
            static const bool sel3 = !(getenv("SENKOU_SEL3") && atoi(getenv("SENKOU_SEL3")) == 0);  // 0066: 既定は k_idx_sel3、SENKOU_SEL3=0 で k_idx_sel2
            static const bool sel3_check = getenv("SENKOU_SEL3_CHECK") != nullptr;
            static const int kr = getenv("SENKOU_IDX_KR") ? atoi(getenv("SENKOU_IDX_KR")) / IX_KT * IX_KT : 0;  // 0066: 鍵の範囲の分け方（調べる用）
            // 0066: 圧縮鍵を先に fp16 へ（k_idx_score16h。値は k_idx_score16 と同じ）。SENKOU_IDX16H=0 で前の形
            static const bool s16h = !(getenv("SENKOU_IDX16H") && atoi(getenv("SENKOU_IDX16H")) == 0) && kr == 0;
            if (s16h) {
              if (!iph) iph = dalloc<__half>((size_t)(ctx / IDX_CR + IX_KT) * IDX_D);
              const int nbm = (pf_p0 + n) / IDX_CR;
              k_ip_to16<<<std::min(1024, (int)(((size_t)nbm * IDX_D / 4 + 255) / 256)), 256, 0, st>>>(C.IP, nbm, iph);
            }
            for (int r0 = 0; r0 < n; r0 += P.sc_rows) {  // 0065: 点数の領域（sc_rows 行）を使い回す
              const int m = std::min(P.sc_rows, n - r0);
              const int ny = kr ? ((pf_p0 + r0 + m) / IDX_CR + kr - 1) / kr : 1;
              // 0068 Phase 3B: 点数と候補の絞り込みを 1 本に（k_idx_fsc + k_idx_sel4。一覧は k_idx_sel3 と同じ）。SENKOU_IDXF=0 で前の形
              static const bool idxf = !(getenv("SENKOU_IDXF") && atoi(getenv("SENKOU_IDXF")) == 0);
              static const bool idxf_check = getenv("SENKOU_IDXF_CHECK") != nullptr;
              if (s16h && idxf && fsc_ok(P.ldsc) && !sel3_check) {
                k_idx_fsc<<<(m + IX_QT - 1) / IX_QT, 256, 0, st>>>(P.iqbuf, iph, P.sc, P.ldsc, P.R, m, r0);
                k_idx_sel4<<<m, SEL2_T, sel3_smem(P.ldsc), st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R, r0);
                if (!(idxf_check && !capturing)) continue;
                // 調べる用: 前の形（k_idx_score16h + k_idx_sel3）と一覧が同じか。書き直し（件数 −2）の行も数える
                std::vector<int> la((size_t)m * IDX_LST), ca(m), lb((size_t)m * IDX_LST), cb(m);
                std::vector<uint32_t> cn(m);
                SENKOU_CK(cudaMemcpy2DAsync(cn.data(), 4, (const uint32_t*)P.sc + P.ldsc - 1, (size_t)P.ldsc * 4, 4, m, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaMemcpyAsync(la.data(), P.lst + (size_t)r0 * IDX_LST, la.size() * 4, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaMemcpyAsync(ca.data(), P.cnt + r0, m * 4, cudaMemcpyDeviceToHost, st));
                k_idx_score16h<<<(m + IX_QT - 1) / IX_QT, 256, 0, st>>>(P.iqbuf, iph, P.sc, P.ldsc, P.R, m, r0);
                k_idx_sel3<<<m, SEL2_T, sel3_smem(P.ldsc), st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R, nullptr, r0);
                SENKOU_CK(cudaMemcpyAsync(lb.data(), P.lst + (size_t)r0 * IDX_LST, lb.size() * 4, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaMemcpyAsync(cb.data(), P.cnt + r0, m * 4, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaStreamSynchronize(st));
                long bad = 0, fb = 0, sel = 0; double cs = 0;
                for (int i = 0; i < m; i++) {
                  if (cb[i] >= 0) { sel++; if ((int)cn[i] == -2) fb++; else cs += (int)cn[i]; }
                  if (ca[i] != cb[i]) { bad++; continue; }
                  for (int j = 0; j < ca[i]; j++) if (la[(size_t)i * IDX_LST + j] != lb[(size_t)i * IDX_LST + j]) { bad++; break; }
                }
                idxf_rows += m; idxf_bad += bad; idxf_fb += fb;
                fprintf(stderr, "idxf_check il %d p0 %d r0 %d: %ld / %d rows differ, fallback %ld / %ld, mean cand %.0f (total %ld / %ld differ, %ld fallback)\n",
                        il, pf_p0, r0, bad, m, fb, sel, sel > fb ? cs / (sel - fb) : 0.0, idxf_bad, idxf_rows, idxf_fb);
                continue;
              }
              if (s16h) k_idx_score16h<<<(m + IX_QT - 1) / IX_QT, 256, 0, st>>>(P.iqbuf, iph, P.sc, P.ldsc, P.R, m, r0);
              else k_idx_score16<<<dim3((m + IX_QT - 1) / IX_QT, ny), 256, 0, st>>>(P.iqbuf, C.IP, P.sc, P.ldsc, P.R, m, r0, kr);
              if (sel3) k_idx_sel3<<<m, SEL2_T, sel3_smem(P.ldsc), st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R, nullptr, r0);
              else k_idx_sel2<<<m, SEL2_T, 0, st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R, nullptr, r0);
              if (sel3_check && sel3 && !capturing) {  // 0066 調べる用: 同じ点数で k_idx_sel2 と一覧が同じか
                std::vector<int> la((size_t)m * IDX_LST), ca(m), lb((size_t)m * IDX_LST), cb(m);
                SENKOU_CK(cudaMemcpyAsync(la.data(), P.lst + (size_t)r0 * IDX_LST, la.size() * 4, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaMemcpyAsync(ca.data(), P.cnt + r0, m * 4, cudaMemcpyDeviceToHost, st));
                k_idx_sel2<<<m, SEL2_T, 0, st>>>(P.sc, P.ldsc, P.lst, P.cnt, P.R, nullptr, r0);
                SENKOU_CK(cudaMemcpyAsync(lb.data(), P.lst + (size_t)r0 * IDX_LST, lb.size() * 4, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaMemcpyAsync(cb.data(), P.cnt + r0, m * 4, cudaMemcpyDeviceToHost, st));
                SENKOU_CK(cudaStreamSynchronize(st));
                long bad = 0;
                for (int i = 0; i < m; i++) {
                  if (ca[i] != cb[i]) { bad++; continue; }
                  for (int j = 0; j < ca[i]; j++) if (la[(size_t)i * IDX_LST + j] != lb[(size_t)i * IDX_LST + j]) { bad++; break; }
                }
                sel3_rows += m; sel3_bad += bad;
                fprintf(stderr, "sel3_check il %d p0 %d r0 %d: %ld / %d rows differ (total %ld / %ld)\n", il, pf_p0, r0, bad, m, sel3_bad, sel3_rows);
              }
            }
          }
        } else {
          k_idx_select<<<n, 1024, idx_g ? 0 : (ctx / IDX_CR + 1) * 4, st>>>(P.iqbuf, C.IP, P.lst, P.cnt, P.R);  // 全部 cnt = −1 で戻る（点数の領域は触らない）
        }
        k_pf_qsa_mask<<<n, 256, 0, st>>>(P.lst, P.cnt, P.mw, P.selm);
        if (dbg_all) qsa_all(P.lst, P.cnt, P.iqbuf, C, pf_p0, n, fa);
        static const bool qsa_stats = getenv("SENKOU_QSA_STATS") != nullptr;  // 0064 調べる用: クエリ G 個の見る塊（4 位置）/ タイル（32 位置）の和集合の大きさ
        if (qsa_stats) qsa_union_stats(n, P.cnt, P.selm, P.mw, fa);
        pfp.end();
      }
      B_("attn.fa");
      if (pf_kvh.empty() && !pf_kvd) {  // プロンプトが k_fa16 の上限（F16_MAXPOS）を超える: fp32 の KV キャッシュを直接読む既存の k_pf_attn
        k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM, st>>>(P.qbuf, P.qf, C, use_idx ? P.cnt : nullptr, P.selm, P.mw, P.ao, P.R, n);
      } else {
        __half* Kh; __half* Vh;
        if (pf_kvd) { Kh = (__half*)C.K; Vh = (__half*)C.V; }  // 0067 wave4: KV キャッシュ本体（fp16、[位置][NKV][HD]）
        else {  // fp16 の写しを位置 pf_p0 + n まで伸ばす（pf_run の中で層ごと）
          Kh = pf_kvh[fa]; Vh = Kh + (size_t)pf_kvh_cap * NKV * HD;
          const int a = pf_kvh_valid[fa], b = pf_p0 + n;
          if (b > a) k_kv_to16<<<grid1((size_t)(b - a) * NKV * HD / 4), 256, 0, st>>>(C.K, C.V, a, b, Kh, Vh);
          pf_kvh_valid[fa] = std::max(a, b);
        }
        static const bool fa_old = getenv("SENKOU_FA_OLD") != nullptr;      // 0064: 比較用に前の k_fa16（65,536 位置まで）
        static const bool fa_check = getenv("SENKOU_FA_CHECK") != nullptr;  // 0064 調べる用: 両方を回して差を出す
        if ((fa_old || !FAST16) && pf_kvh_cap <= F16_MAXPOS) launch_fa16(P.qbuf, P.qf, Kh, Vh, use_idx ? P.cnt : nullptr, P.selm, P.mw, P.ao, P.R, n, pf_kvh_cap, st);
        else {
          if (!use_idx) k_pf_cnt_dense<<<(n + 255) / 256, 256, 0, st>>>(P.cnt, n);  // QSA のない層: 全部見る
          ao16 = pf_out16_on() && !fa_check;  // 0067 wave3: 出力を fp16 で pfg.xh へ（= k_pf_to16(P.ao)）
          launch_fa16g(P.qbuf, P.qf, Kh, Vh, P.cnt, P.selm, P.mw, fg_list, fg_cnt, P.ao, P.R, n, st, ao16 ? pfg.xh : nullptr);
          if (fa_check && pf_kvh_cap <= F16_MAXPOS) fa_compare(n, use_idx, Kh, Vh, fa);
        }
      }
      pfp.end();
      }  // 行モードでない
      B_("attn_out");
      if (ao16) pfg.run16({{&L.wo, P.y, E}}, pfg.xh, NH * HD, n, st);
      else pf_gemm({{&L.wo, P.y, E}}, P.ao, NH * HD, NH * HD, n);
      pf_comb(0, n, resb, L.hc_ffn_norm);
      pfp.end();
    }
    B_("hc");
    {  // 0066: NVFP4 の k_moe16 / k_moe16s は mixed16 だけを読む。int8 の t8（MTP の q4 など）と比べる用の経路は fp32 の mixed を読む
      static const bool moe_old_ = getenv("SENKOU_MOE_OLD") != nullptr, moe_check_ = getenv("SENKOU_MOE_CHECK") != nullptr;
      const bool m16 = !moe_old_ && !moe_check_ && m16_h && L.moe.gate.fmt == FMT_NVFP4 && L.moe.up.fmt == FMT_NVFP4 && L.moe.down.fmt == FMT_NVFP4;
      pf_hc16(n, resb, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, !m16);
    }
    pfp.end();
    B_("moe.router");
    pfg.run16({{&L.router, P.rlog, NEXP}, {&L.shgate, P.shg, 1}, {&L.moe.sgate, P.gsh, FF}, {&L.moe.sup, P.ush, FF}}, P.mixed16, E, n, st);
    SENKOU_CK(cudaMemsetAsync(P.ecnt, 0, NEXP * sizeof(int), st));
    k_pf_route<<<(n + 7) / 8, 256, 0, st>>>(P.rlog, n, P.sel_e, P.sel_w, P.ecnt);
    if (dbg_moe && !L.mtp) moe_all(P.rlog, pf_p0, n, il);
    if (pf_rows && d_estat) k_ecnt_stat<<<1, NEXP, 0, st>>>(P.ecnt, n, d_estat);
    static const bool dump_ecnt = getenv("SENKOU_DUMP_ECNT") != nullptr;  // 調べる用: エキスパートごとのトークン数の偏り
    if (dump_ecnt) {
      std::vector<int> c(NEXP);
      SENKOU_CK(cudaMemcpyAsync(c.data(), P.ecnt, NEXP * 4, cudaMemcpyDeviceToHost, st));
      SENKOU_CK(cudaStreamSynchronize(st));
      std::sort(c.begin(), c.end());
      int used = 0, i64 = 0, i128 = 0;
      for (int v : c) { used += v > 0; i64 += (v + 63) / 64; i128 += (v + 127) / 128; }
      fprintf(stderr, "ecnt il %d n %d: used %d max %d p50 %d p90 %d | items TR64 %d TR128 %d\n", il, n, used, c[NEXP - 1], c[NEXP / 2], c[NEXP * 9 / 10], i64, i128);
    }
    static const bool moe_old = getenv("SENKOU_MOE_OLD") != nullptr;  // 0064: 比較用に前の int8 の t8
    if (!moe_old && m16_h && L.moe.gate.fmt == FMT_NVFP4 && L.moe.up.fmt == FMT_NVFP4 && L.moe.down.fmt == FMT_NVFP4) {
      static const int s_max = getenv("SENKOU_MOE16S_MAX") ? atoi(getenv("SENKOU_MOE16S_MAX")) : 64;  // 0065: この行数までは k_moe16s
      if (n <= s_max) {
        pfp.end();
        B_("moe.gu");
        launch_moe16s(L.moe, P.ecnt, P.sel_e, n, P.eoff, P.ecur, P.items, P.elist, P.rec, P.mixed16, m16_h, (__half*)P.part, st);
        static const bool s_check = getenv("SENKOU_MOE16S_CHECK") != nullptr;  // 0065 調べる用: k_moe16 との part の差（グラフの外だけ）
        if (s_check && !capturing) {
          const size_t N = (size_t)n * TOPK * E;
          std::vector<__half> a(N), b(N);
          SENKOU_CK(cudaMemcpyAsync(a.data(), P.part, N * 2, cudaMemcpyDeviceToHost, st));
          t8_tables(2, P.ecnt, P.sel_e, n, P.eoff, P.ecur, P.items, P.eoff2, P.ecur2, P.items2, P.elist, st);
          const int im = t8_items_max(n * TOPK, M16_TR);
          launch_moe16(L.moe, P.ecnt, P.eoff, P.elist, P.items, im, P.eoff2, P.items2, im, P.mixed16, m16_h, (__half*)P.part, st);
          SENKOU_CK(cudaMemcpyAsync(b.data(), P.part, N * 2, cudaMemcpyDeviceToHost, st));
          SENKOU_CK(cudaStreamSynchronize(st));
          double md = 0, mr = 0; size_t nd = 0;
          for (size_t i = 0; i < N; i++) {
            const double x = __half2float(a[i]), y = __half2float(b[i]);
            md = std::max(md, std::fabs(x - y)); mr = std::max(mr, std::fabs(y)); nd += memcmp(&a[i], &b[i], 2) != 0;
          }
          fprintf(stderr, "moe16s_check il %d n %d: max|d| %.3e max|ref| %.3e, %zu / %zu differ\n", il, n, md, mr, nd, N);
        }
      } else {
      t8_tables(2, P.ecnt, P.sel_e, n, P.eoff, P.ecur, P.items, P.eoff2, P.ecur2, P.items2, P.elist, st);
      pfp.end();
      B_("moe.gu");  // gate/up と down を 1 つの区間に（moe.dn は 0）
      const int im = t8_items_max(n * TOPK, M16_TR);
      launch_moe16(L.moe, P.ecnt, P.eoff, P.elist, P.items, im, P.eoff2, P.items2, im, P.mixed16, m16_h, (__half*)P.part, st);
      if (getenv("SENKOU_M16_OCC") && !capturing) {  // 0065 調べる用: 128 トークンのタイルの埋まり方
        std::vector<int> ec(NEXP);
        SENKOU_CK(cudaMemcpyAsync(ec.data(), P.ecnt, NEXP * 4, cudaMemcpyDeviceToHost, st)); SENKOU_CK(cudaStreamSynchronize(st));
        long tot = 0, tiles = 0, used = 0, mx = 0;
        for (int v : ec) { tot += v; tiles += (v + M16_TR - 1) / M16_TR; used += v > 0; mx = std::max<long>(mx, v); }
        fprintf(stderr, "m16occ il %d n %d: slots %ld, experts %ld, tiles %ld (im %d), fill %.3f, max %ld\n", il, n, tot, used, tiles, im, (double)tot / (tiles * M16_TR), mx);
      }
      }
      static const bool moe_check = getenv("SENKOU_MOE_CHECK") != nullptr;  // 0064 調べる用: 前の int8 の t8 と part の差
      if (moe_check) {
        const size_t N = (size_t)n * TOPK * E;
        std::vector<__half> a(N), b(N);
        SENKOU_CK(cudaMemcpyAsync(a.data(), P.part, N * 2, cudaMemcpyDeviceToHost, st));
        const int ww = t8_pick_ww(n);
        t8_tables(ww, P.ecnt, P.sel_e, n, P.eoff, P.ecur, P.items, P.eoff2, P.ecur2, P.items2, P.elist, st);
        k_t8_quant<<<(unsigned)(((size_t)n * (E / 64) + 7) / 8), 256, 0, st>>>(P.mixed, E, E, n, P.xa);
        launch_t8_gu(L.moe, P.ecnt, P.eoff, P.elist, P.items, t8_items_max(n * TOPK, t8_tr(ww)), P.xa, P.hq, ww, st);
        launch_t8_dn(L.moe, P.ecnt, P.eoff2, P.elist, P.items2, t8_items_max(n * TOPK, t8_tr(2)), P.hq, (__half*)P.part, 2, st);
        SENKOU_CK(cudaMemcpyAsync(b.data(), P.part, N * 2, cudaMemcpyDeviceToHost, st));
        SENKOU_CK(cudaStreamSynchronize(st));
        SENKOU_CK(cudaMemcpyAsync(P.part, a.data(), N * 2, cudaMemcpyHostToDevice, st));  // 新しい方の値に戻す
        double md = 0, mr = 0, sd = 0, sr = 0;
        for (size_t i = 0; i < N; i++) {
          const double x = __half2float(a[i]), y = __half2float(b[i]);
          md = std::max(md, std::fabs(x - y)); mr = std::max(mr, std::fabs(y)); sd += (x - y) * (x - y); sr += y * y;
        }
        SENKOU_CK(cudaStreamSynchronize(st));
        fprintf(stderr, "moe_check il %d n %d: max|d| %.3e max|ref| %.3e rel-rms %.3e\n", il, n, md, mr, std::sqrt(sd / std::max(sr, 1e-30)));
      }
      pfp.end();
      B_("moe.dn");
    } else {
    const int ww = t8_pick_ww(n);
    t8_tables(ww, P.ecnt, P.sel_e, n, P.eoff, P.ecur, P.items, P.eoff2, P.ecur2, P.items2, P.elist, st);
    k_t8_quant<<<(unsigned)(((size_t)n * (E / 64) + 7) / 8), 256, 0, st>>>(P.mixed, E, E, n, P.xa);
    pfp.end();
    const int imax = t8_items_max(n * TOPK, t8_tr(ww));
    B_("moe.gu");
    launch_t8_gu(L.moe, P.ecnt, P.eoff, P.elist, P.items, imax, P.xa, P.hq, ww, st);
    pfp.end();
    B_("moe.dn");
    launch_t8_dn(L.moe, P.ecnt, P.eoff2, P.elist, P.items2, t8_items_max(n * TOPK, t8_tr(2)), P.hq, (__half*)P.part, 2, st);
    static const int t8rep = getenv("SENKOU_T8_REP") ? atoi(getenv("SENKOU_T8_REP")) : -2;  // 調べる用: 層 t8rep の gu / dn を実データで計り直す
    if (il == t8rep && n >= 1024) {
      cudaEvent_t e0, e1; SENKOU_CK(cudaEventCreate(&e0)); SENKOU_CK(cudaEventCreate(&e1));
      for (int mode = 0; mode < 4; mode++) {
        const bool og = g_t8w_gu, od = g_t8w_dn;
        g_t8w_gu = g_t8w_dn = mode < 2;
        const int w2 = (mode & 1) ? 2 : 4;
        launch_t8_scan(w2, P.ecnt, P.eoff, P.ecur, P.items, st);
        k_pf_fill<<<(n * TOPK + 255) / 256, 256, 0, st>>>(P.sel_e, n * TOPK, P.ecur, P.elist);
        const int im2 = t8_items_max(n * TOPK, t8_tr(w2));
        float tg = 0, td = 0, ms;
        for (int r = 0; r < 3; r++) {
          SENKOU_CK(cudaEventRecord(e0, st)); launch_t8_gu(L.moe, P.ecnt, P.eoff, P.elist, P.items, im2, P.xa, P.hq, w2, st); SENKOU_CK(cudaEventRecord(e1, st));
          SENKOU_CK(cudaEventSynchronize(e1)); SENKOU_CK(cudaEventElapsedTime(&ms, e0, e1)); tg += ms / 3;
          SENKOU_CK(cudaEventRecord(e0, st)); launch_t8_dn(L.moe, P.ecnt, P.eoff, P.elist, P.items, im2, P.hq, (__half*)P.part, w2, st); SENKOU_CK(cudaEventRecord(e1, st));
          SENKOU_CK(cudaEventSynchronize(e1)); SENKOU_CK(cudaEventElapsedTime(&ms, e0, e1)); td += ms / 3;
        }
        fprintf(stderr, "t8rep il %d n %d %s ww %d (gu %s dn %s): gu %.3f ms dn %.3f ms\n", il, n, mode < 2 ? "t8w" : "old", w2, fmt_name(L.moe.gate.fmt),
                fmt_name(L.moe.down.fmt), tg, td);
        g_t8w_gu = og; g_t8w_dn = od;
      }
      launch_t8_scan(ww, P.ecnt, P.eoff, P.ecur, P.items, st);  // 元の表に戻す（elist の並びは変わるが中身は同じ集合）
      k_pf_fill<<<(n * TOPK + 255) / 256, 256, 0, st>>>(P.sel_e, n * TOPK, P.ecur, P.elist);
      launch_t8_scan(2, P.ecnt, P.eoff2, P.ecur2, P.items2, st);
      launch_t8_gu(L.moe, P.ecnt, P.eoff, P.elist, P.items, imax, P.xa, P.hq, ww, st);
      launch_t8_dn(L.moe, P.ecnt, P.eoff2, P.elist, P.items2, t8_items_max(n * TOPK, t8_tr(2)), P.hq, (__half*)P.part, 2, st);
      SENKOU_CK(cudaEventDestroy(e0)); SENKOU_CK(cudaEventDestroy(e1));  // M9 修正 #9
    }
    }
    pfp.end();
    B_("moe.sh");
    k_silu_mul16<<<grid1((size_t)n * FF), 256, 0, st>>>(P.gsh, P.ush, n * FF, P.hsh16);
    pfg.run16({{&L.moe.sdown, P.y, E}}, P.hsh16, FF, n, st);
    pf_comb(1, n, resb, pf_next_wn);
    pfp.end();
  }
  // 0064: k_idx_sel2 と k_idx_sel16 の一覧が同じか（調べる用）
  // 0065: QSA の選択（点数を global に。BMAX 行ずつ）。k_idx_select / k_idx_select_b と同じ一覧
  void idx_sel_g(const float* iq, const float* IP0, size_t sIP, const int* slot, const int* pos, const Round* R, int* lst, int* cnt, int n) {
    for (int t0 = 0; t0 < n; t0 += BMAX) {
      const int m = std::min(BMAX, n - t0);
      k_idx_score_g<<<dim3((idx_ldg + ISG_B - 1) / ISG_B, m), 256, 0, st>>>(iq, IP0, sIP, slot, pos, R, t0, idx_gsc, idx_ldg);
      k_idx_sel2<<<m, SEL2_T, 0, st>>>(idx_gsc, idx_ldg, lst, cnt, R, pos, t0);
    }
  }
  void idx_compare(int n) {
    PfBufs& P = pfb;
    int *l2, *c2;
    SENKOU_CK(cudaMallocAsync(&l2, (size_t)n * IDX_LST * 4, st)); SENKOU_CK(cudaMallocAsync(&c2, (size_t)n * 4, st));
    k_idx_sel16<<<n, 1024, (ctx / IDX_CR + 1) * 4, st>>>(P.sc, P.ldsc, l2, c2, P.R);
    std::vector<int> la((size_t)n * IDX_LST), lb((size_t)n * IDX_LST), ca(n), cb(n);
    SENKOU_CK(cudaMemcpyAsync(la.data(), P.lst, la.size() * 4, cudaMemcpyDeviceToHost, st)); SENKOU_CK(cudaMemcpyAsync(lb.data(), l2, lb.size() * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(ca.data(), P.cnt, n * 4, cudaMemcpyDeviceToHost, st)); SENKOU_CK(cudaMemcpyAsync(cb.data(), c2, n * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaStreamSynchronize(st));
    SENKOU_CK(cudaFree(l2)); SENKOU_CK(cudaFree(c2));
    int bad = 0, first = -1;
    for (int t = 0; t < n; t++) {
      bool ok = ca[t] == cb[t];
      for (int i = 0; ok && ca[t] > 0 && i < ca[t]; i++) ok = la[(size_t)t * IDX_LST + i] == lb[(size_t)t * IDX_LST + i];
      if (!ok) { bad++; if (first < 0) first = t; }
    }
    fprintf(stderr, "idx_check p0 %d n %d: %d rows differ (first %d)\n", pf_p0, n, bad, first);
  }
  // 0064: k_fa16g と前の k_fa16 の出力の差（調べる用。P.ao は k_fa16g の値のまま）
  void fa_compare(int n, int use_idx, const __half* Kh, const __half* Vh, int fa) {
    PfBufs& P = pfb;
    const size_t N = (size_t)n * NH * HD;
    float* tmp; SENKOU_CK(cudaMallocAsync(&tmp, N * 4, st));
    launch_fa16(P.qbuf, P.qf, Kh, Vh, use_idx ? P.cnt : nullptr, P.selm, P.mw, tmp, P.R, n, pf_kvh_cap, st);
    std::vector<float> a(N), b(N);
    SENKOU_CK(cudaMemcpyAsync(a.data(), P.ao, N * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(b.data(), tmp, N * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaStreamSynchronize(st));
    SENKOU_CK(cudaFree(tmp));
    double md = 0, ma = 0, sd = 0; size_t bad = 0, iw = 0;
    for (size_t i = 0; i < N; i++) {
      const double d = std::fabs((double)a[i] - b[i]);
      if (!(d <= 1e30)) { bad++; continue; }
      if (d > md) { md = d; iw = i; }
      ma = std::max(ma, (double)std::fabs(b[i])); sd += d;
    }
    fprintf(stderr, "fa_check fa %d p0 %d n %d: max|d| %.3e (at t %zu h %zu) mean|d| %.3e max|ref| %.3e nonfinite %zu\n", fa, pf_p0, n, md,
            iw / (NH * HD), (iw / HD) % NH, sd / N, ma, bad);
  }
  // 0064: QSA の選択の重なり。クエリ G 個（連続）で、どれかが見る塊の数（キー = 4 × 塊）とタイル（8 塊）の数の平均を、1 クエリの見る数と比べる
  void qsa_union_stats(int n, const int* cnt_d, const uint32_t* selm_d, int mw, int fa) {
    std::vector<int> cnt(n); std::vector<uint32_t> sm((size_t)n * mw);
    SENKOU_CK(cudaMemcpyAsync(cnt.data(), cnt_d, n * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaMemcpyAsync(sm.data(), selm_d, sm.size() * 4, cudaMemcpyDeviceToHost, st));
    SENKOU_CK(cudaStreamSynchronize(st));
    for (int G : {1, 2, 4, 8, 16, 64}) {
      double blk = 0, til = 0; long ng = 0;
      for (int t0 = 0; t0 + G <= n; t0 += G) {
        bool dense = false;
        for (int t = t0; t < t0 + G; t++) dense |= cnt[t] < 0;
        if (dense) continue;
        const int q = pf_p0 + t0 + G - 1, nb = (q + 1) / IDX_CR;
        std::vector<uint32_t> u(mw, 0u);
        for (int t = t0; t < t0 + G; t++) {
          const int nbt = (pf_p0 + t + 1) / IDX_CR;
          for (int w = 0; w < mw; w++) u[w] |= sm[(size_t)t * mw + w];
          for (int b = nbt; b < nb + 1; b++) u[b >> 5] |= 1u << (b & 31);  // 末尾の塊
        }
        int nbk = 0, ntl = 0;
        for (int w = 0; w < mw; w++) {
          nbk += __builtin_popcount(u[w]);
          for (int k = 0; k < 4; k++) ntl += ((u[w] >> (8 * k)) & 0xFFu) != 0;
        }
        blk += nbk; til += ntl; ng++;
      }
      if (ng) fprintf(stderr, "qsa_stats fa %d p0 %d n %d G %2d: groups %ld, keys/group %.0f (blocks x4), tile keys/group %.0f (tiles x32), per query %.0f / %.0f\n",
                      fa, pf_p0, n, G, ng, 4 * blk / ng, 32 * til / ng, 4 * blk / ng / G, 32 * til / ng / G);
    }
  }
  void pf_gemm(std::initializer_list<PfOut> outs, const float* X, int ldx, int K, int n) { pfg.run(outs, X, ldx, K, n, st); }
  void pf_hc(int n, float* resb, const float* wn, const QW& down, const QW& inject, const QW& up, int hs_il = 0, int hs_slot = -1) {
    PfBufs& P = pfb;
    static const bool sub = getenv("SENKOU_PF_PROF_HC") != nullptr;  // 調べる用: hc を段ごとに（呼び出し側の "hc" は 0 に近くなる）
    auto S = [&](const char* nm) { if (sub) { pfp.end(); pfp.begin(nm); } };
    S("hc.norm");
    k_pf_hc_norm<<<dim3(HC, n), 256, 0, st>>>(resb, wn, P.xn);
    if (hess && hs_slot >= 0) hess->add(hs_il, hs_slot, P.xn, HCD, HCD, n);  // 0061
    S("hc.down");
    pf_gemm({{&down, P.hcp, LR + HC}, {&inject, P.hcp + LR, LR + HC}}, P.xn, HCD, HCD, n);
    S("hc.act");
    k_pf_hc_act<<<grid1((size_t)n * (LR + HC)), 256, 0, st>>>(P.hcp, n, P.lo, P.inj);
    if (hess && hs_slot >= 0) hess->add(hs_il, hs_slot + 1, P.lo, LR, LR, n);
    S("hc.up");
    pf_gemm({{&up, P.gate, HCD}}, P.lo, LR, LR, n);
    S("hc.mix");
    k_pf_hc_mix<<<grid1((size_t)n * E), 256, 0, st>>>(P.xn, P.gate, n, P.mixed);
  }
  void pf_layer(int n, LayerW& L, float* resb, int il, int fa) {
    PfBufs& P = pfb;
    const std::string pre = L.mtp ? "mtp." : "";
    auto B_ = [&](const char* s) { pfp.begin((pre + s).c_str()); };
    if (L.ple) {
      B_("ple");
      pf_gemm({{&L.ple_key, P.pkey, HCD}, {&L.ple_value, P.pval, E}}, P.pemb, E, E, n);
      PleArgs a{P.pkey, P.pval, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, ple_ring, resb};
      k_ple<<<HC, 1024, 0, st>>>(a, P.R, n);
      pfp.end();
    }
    B_("hc");
    pf_hc(n, resb, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_inject, L.hc_attn_up, il, HS_HC_ATTN_DOWN);
    if (!L.mtp && df_tap(il)) df->cap_ring(il, P.mixed, E, pf_p0, n, st);
    pfp.end();
    if (hess) hess->add(il, HS_ATTN_IN, P.mixed, E, E, n);
    if (L.recr) {
      B_("gdn_proj");
      pf_gemm({{&L.wqkv, P.qkv, QKV}, {&L.wgate, P.z, VD}, {&L.ssm_alpha, P.ab, 2 * NVH}, {&L.ssm_beta, P.ab + NVH, 2 * NVH}}, P.mixed, E, E, n);
      pfp.end();
      B_("gdn");
      k_pf_gdn_prep<<<n, 512, 0, st>>>(P.qkv, gRing[il], L.conv_w, P.ab, L.dt, L.ssm_a, pf_p0, P.cb, P.gb);
      k_pf_gdn_rec<<<NVH, 512, 0, st>>>(gS[il], P.cb, P.gb, P.z, L.ssm_norm, n, P.go);
      k_pf_gdn_ring<<<grid1((size_t)std::min(n, GDN_RING) * QKV), 256, 0, st>>>(P.qkv, pf_p0, n, gRing[il]);
      pfp.end();
      B_("gdn_out");
      if (hess) hess->add(il, HS_OUT_IN, P.go, VD, VD, n);
      pf_gemm({{&L.ssm_out, P.y, E}}, P.go, VD, VD, n);
      k_pf_hccomb<<<grid1((size_t)n * E), 256, 0, st>>>(resb, P.y, P.inj, n);
      pfp.end();
    } else {
      B_("attn_proj");
      pf_gemm({{&L.wq, P.qf, NH * 2 * HD}, {&L.wk, P.kv, 2 * NKV * HD}, {&L.wv, P.kv + NKV * HD, 2 * NKV * HD}}, P.mixed, E, E, n);
      if (L.qsa) pf_gemm({{&L.iq, P.ix, (IDX_H + 1) * IDX_D}, {&L.ik, P.ix + IDX_H * IDX_D, (IDX_H + 1) * IDX_D}}, P.mixed, E, E, n);
      pfp.end();
      B_("attn");
      AttnCache& C = kvc[fa];
      const int use_idx = L.qsa ? 1 : 0;
      k_attn_prep<<<dim3(NH + NKV + IDX_H + 1, n), 256, 0, st>>>(P.qf, P.kv, P.ix, L.an, C, P.qbuf, P.iqbuf, P.R, rp, n, use_idx);
      if (use_idx) {
        if (idx_g) idx_sel_g(P.iqbuf, C.IP, 0, nullptr, nullptr, P.R, P.lst, P.cnt, n);
        else k_idx_select<<<n, 1024, (ctx / IDX_CR + 1) * 4, st>>>(P.iqbuf, C.IP, P.lst, P.cnt, P.R);
        k_pf_qsa_mask<<<n, 256, 0, st>>>(P.lst, P.cnt, P.mw, P.selm);
        if (dbg_all) qsa_all(P.lst, P.cnt, P.iqbuf, C, pf_p0, n, fa);
      }
      k_pf_attn<<<dim3(NH, (n + FA_QT - 1) / FA_QT), 256, FA_SMEM, st>>>(P.qbuf, P.qf, C, use_idx ? P.cnt : nullptr, P.selm, P.mw, P.ao, P.R, n);
      pfp.end();
      B_("attn_out");
      if (hess) hess->add(il, HS_OUT_IN, P.ao, NH * HD, NH * HD, n);
      pf_gemm({{&L.wo, P.y, E}}, P.ao, NH * HD, NH * HD, n);
      k_pf_hccomb<<<grid1((size_t)n * E), 256, 0, st>>>(resb, P.y, P.inj, n);
      pfp.end();
    }
    B_("hc");
    pf_hc(n, resb, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_inject, L.hc_ffn_up, il, HS_HC_FFN_DOWN);
    pfp.end();
    if (hess) hess->add(il, HS_MOE_IN, P.mixed, E, E, n);
    B_("moe.router");
    pf_gemm({{&L.router, P.rlog, NEXP}, {&L.shgate, P.shg, 1}, {&L.moe.sgate, P.gsh, FF}, {&L.moe.sup, P.ush, FF}}, P.mixed, E, E, n);
    SENKOU_CK(cudaMemsetAsync(P.ecnt, 0, NEXP * sizeof(int), st));
    k_pf_route<<<(n + 7) / 8, 256, 0, st>>>(P.rlog, n, P.sel_e, P.sel_w, P.ecnt);
    if (dbg_moe && !L.mtp) moe_all(P.rlog, pf_p0, n, il);
    k_pf_scan<<<1, NEXP, 0, st>>>(P.ecnt, P.eoff, P.ecur, P.items);
    k_pf_fill<<<(n * TOPK + 255) / 256, 256, 0, st>>>(P.sel_e, n * TOPK, P.ecur, P.elist);
    pfp.end();
    B_("moe.gu");
    launch_pf_gu(L.moe, P.ecnt, P.eoff, P.elist, P.items, n, P.mixed, P.hb, st, pf_tc_gu);
    if (hess) hess->add_exp(il, P.hb, P.elist, P.eoff, P.ecnt);
    pfp.end();
    B_("moe.dn");
    launch_pf_dn(L.moe, P.ecnt, P.eoff, P.elist, P.items, n, P.hb, P.part, st, pf_tc_dn);
    pfp.end();
    B_("moe.sh");
    k_pf_silu_mul<<<grid1((size_t)n * FF), 256, 0, st>>>(P.gsh, P.ush, n * FF, P.hsh);
    if (hess) hess->add(il, HS_SH_DOWN_IN, P.hsh, FF, FF, n);
    pf_gemm({{&L.moe.sdown, P.part + (size_t)TOPK * E, (TOPK + 1) * E}}, P.hsh, FF, FF, n);
    k_pf_moe_comb<<<grid1((size_t)n * E), 256, 0, st>>>(P.sel_w, P.part, P.shg, P.inj, resb, n);
    pfp.end();
  }
  // 0067 wave3: 位置 p0..p0+n−1 の PLE の埋め込みを pinned の面 pple_cur に作り始める（作業スレッドで。すぐ戻る）。
  // 書く前にその面の前の転送の終わりを待つ（作業スレッドが cudaEventSynchronize）。pf0..pf1−1 の行のページも頼む（1 本のスレッドで、まとめて）
  void ple_submit(const std::vector<int>& h, int p0, int n, int pf0, int pf1) {
    if (!ple_pool) {
      const int nth = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
      ple_pool = std::make_unique<WorkPool>();
      ple_pool->start(nth + 1);
    }
    const int b = pple_cur; pple_cur ^= 1;
    pple_pend_p0 = p0; pple_pend_n = n; pple_pend_b = b;
    const int nth = std::max(1, std::min({ple_pool->size() - 1, (n + 31) / 32}));
    const bool pf = pf1 > pf0;
    float* dst = h_pple[b];
    const cudaEvent_t ev = pple_ev[b];
    const int* hd = h.data();
    const PleTable* T = &W.ple;
    ple_pool->submit([=](int k) {
      if (k == nth) { T->prefetch_many(hd, pf0, pf1); return; }
      SENKOU_CK(cudaEventSynchronize(ev));  // この面の前の転送（2 塊前）が終わってから書く
      for (int t = n * k / nth; t < n * (k + 1) / nth; t++) T->embed(hd, p0 + t, dst + (size_t)t * E);
    }, nth + (pf ? 1 : 0));
  }
  // PLE の n-gram 埋め込み（ホスト、スレッドで分ける）→ pinned の 2 枚を交互に使って GPU へ
  void pf_upload_ple(const std::vector<int>& h, int p0, int n) {
    if (pple_pend_p0 >= 0) {  // 0067 wave3: 先に作り始めた塊（ple_submit）
      ple_pool->wait();
      if (pple_pend_p0 != p0 || pple_pend_n != n) { fprintf(stderr, "senkou: PLE pipeline: built %d+%d, wanted %d+%d\n", pple_pend_p0, pple_pend_n, p0, n); exit(1); }
      const int b = pple_pend_b;
      pple_pend_p0 = -1;
      SENKOU_CK(cudaMemcpyAsync(pfb.pemb, h_pple[b], (size_t)n * E * 4, cudaMemcpyHostToDevice, st));
      SENKOU_CK(cudaEventRecord(pple_ev[b], st));
      return;
    }
    const int b = pple_cur; pple_cur ^= 1;
    SENKOU_CK(cudaEventSynchronize(pple_ev[b]));
    float* dst = h_pple[b];
    const int nth = std::max(1, std::min({16, (int)std::thread::hardware_concurrency(), (n + 31) / 32}));
    auto job = [&](int k) { for (int t = n * k / nth; t < n * (k + 1) / nth; t++) W.ple.embed(h.data(), p0 + t, dst + (size_t)t * E); };
    if (nth == 1) job(0);
    else { std::vector<std::thread> th; for (int k = 0; k < nth; k++) th.emplace_back(job, k); for (auto& x : th) x.join(); }
    SENKOU_CK(cudaMemcpyAsync(pfb.pemb, dst, (size_t)n * E * 4, cudaMemcpyHostToDevice, st));
    SENKOU_CK(cudaEventRecord(pple_ev[b], st));
  }
  // nxt_p0 / nxt_n: 次の塊（nxt_n > 0 なら、この塊の転送を積んだ直後に作業スレッドで作り始める。0067 wave3）
  void pf_chunk(const std::vector<int>& h, int p0, int n, bool mtp, int nxt_p0 = -1, int nxt_n = 0, int pf_end = 0) {
    PfBufs& P = pfb;
    pf_p0 = p0;
    SENKOU_CK(cudaMemcpyAsync(P.tok, h.data() + p0, (size_t)n * 4, cudaMemcpyHostToDevice, st));
    set_round(P.R, p0, 0);
    pfp.begin("ple_host");
    pf_upload_ple(h, p0, n);
    // 次の塊の PLE をここで作り始める（この塊の層のカーネルを積む間・GPU が計算する間に）。ページは次の次の塊の行を頼む
    if (nxt_n > 0) ple_submit(h, nxt_p0, nxt_n, nxt_p0 + nxt_n, std::min(pf_end, nxt_p0 + 2 * nxt_n));
    pfp.end();
    pfp.begin("embed");
    k_embed<<<n, 256, 0, st>>>(W.tok_embd, P.tok, P.mixed, P.res);
    pfp.end();
    int fa = 0;
    pf_xh_ok = false;  // 埋め込みが res を書いた
    for (size_t il = 0; il < W.L.size(); il++) {
      LayerW& L = W.L[il];
      // 次の層の HC の norm（PLE のある層は PLE が res を変えるので渡さない。最後の層の後は出力 / MTP）
      pf_next_wn = il + 1 < W.L.size() && !W.L[il + 1].ple ? W.L[il + 1].hc_attn_norm : nullptr;
      if (pf_m9) pf_layer16(n, L, P.res, (int)il, L.recr ? -1 : fa);
      else pf_layer(n, L, P.res, (int)il, L.recr ? -1 : fa);
      if (!L.recr) fa++;
    }
    pf_comb_flush(n, P.res);  // 0068 Phase 3B: 最後の層の合わせは wn_next がないので延ばさない（念のため）
    if (mtp) {
      pfp.begin("mtp.in");
      k_embed<<<n, 256, 0, st>>>(W.tok_embd, P.tok, P.memb, nullptr);
      k_pf_mtp_in<<<n * HC, 1024, 0, st>>>(P.memb, hcarry, P.res, W.M.enorm, W.M.hnorm, P.xin);
      if (hess && !pf_m9) hess->add(-1, HS_EH_IN, P.xin, 2 * E, 2 * E, n * HC);
      SENKOU_CK(cudaMemcpyAsync(hcarry, P.res + (size_t)(n - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, st));
      pf_gemm({{&W.M.eh_proj, P.res, E}}, P.xin, 2 * E, 2 * E, n * HC);  // mres は res の領域を使う（本体の出力は上で読み終えた）
      pfp.end();
      pf_next_wn = nullptr; pf_xh_ok = false;
      if (pf_m9) pf_layer16(n, W.M, P.res, -1, (int)kvc.size() - 1);
      else pf_layer(n, W.M, P.res, -1, (int)kvc.size() - 1);
    }
  }
  // 位置 0..Nb−1。作業域は呼ぶたびに確保して最後に放す（常駐の使用量を増やさない）
  // 0062: start > 0 なら位置 start から（prefix cache で 0..start−1 の状態を戻した後。塊の切れ目は start + k·B）
  // Codex 0062 #12: fa_ref > 0 なら FA の経路（fp16 の k_fa16 か fp32 の k_pf_attn）を Nb でなく fa_ref（要求全体の長さ）で決める。
  // serve が途中のスナップショットの位置で止めるとき、止めずに回したときと同じ経路にする
  // 0065: stops（昇順、塊の切れ目）の位置で塊を終えるたびに on_stop(位置) を呼ぶ（serve が prefix cache の状態を退避する。前は pf_run をそこで止めて
  // 呼び直していて、作業域と fp16 の KV の写しを作り直すぶん 128K で約 0.24 s 遅かった）
  void pf_run(const std::vector<int>& h, int Nb, int B, bool mtp, int start = 0, int fa_ref = -1, const std::vector<int>* stops = nullptr,
              const std::function<void(int)>& on_stop = {}) {
    const int fa_n = fa_ref > 0 ? std::max(fa_ref, Nb) : Nb;  // 0064: 35B（k_fa16g）は位置の上限がない。80B は前の k_fa16（F16_MAXPOS まで）
    B = std::max(1, std::min(B, Nb));  // #12: 短いプロンプトでは塊の行数 = Nb
    pf_init(B);
    pfb.m9 = pf_m9;
    // 0065: 点数（sc: B 行 × 位置/4）と選択のマスクは、この prefill の最後の位置までで足りる（前はエンジンの ctx で、1M だと sc が 8.6 GB）
    pfb.alloc(B, std::min(ctx, std::max(fa_n, Nb) + 8));
    pfg.fp16 = pf_fp16;
    pfg.alloc((size_t)16 << 20 << (pf_fp16 ? 1 : 0), (size_t)B * 2 * E * HC);
    size_t kvh_bytes = 0;
    pf_kvh.clear(); pf_kvh_valid.clear(); pf_kvh_cap = 0; pf_kvd = false;
    if (pf_m9) {  // 写しは位置 0..Nb−1（pf_run は位置 0 から）。0064: k_fa16g は位置の上限がない（前の k_fa16 は 65,536 まで）
      SENKOU_CK(cudaMalloc(&m16_h, (size_t)B * TOPK * FF * 2));
      static const bool xh_off = getenv("SENKOU_PFHC_OLD") != nullptr || (getenv("SENKOU_PF_XH") != nullptr && atoi(getenv("SENKOU_PF_XH")) == 0);  // SENKOU_PF_XH=0 で前の合わせ
      if (FAST16 && !xh_off && pfg.wc_on) SENKOU_CK(cudaMalloc(&pf_xh, (size_t)B * HCD * 2));
      SENKOU_CK(cudaMalloc(&fg_list, fg_list_elems(B) * 4)); SENKOU_CK(cudaMalloc(&fg_cnt, fg_cnt_elems(B) * 4));
      if (FAST16 || fa_n <= F16_MAXPOS) {  // 80B で上限を超えるときは作らず k_pf_attn に戻す
      pf_kvh_cap = Nb;
      if (kv16) pf_kvd = true;  // 0067 wave4: 写しは要らない（1M で 22.9 GB の重複が消える）
      else {
      pf_kvh.assign(kvc.size(), nullptr); pf_kvh_valid.assign(kvc.size(), 0);
      for (auto& p : pf_kvh) { kvh_bytes += (size_t)2 * Nb * NKV * HD * 2; SENKOU_CK(cudaMalloc(&p, (size_t)2 * Nb * NKV * HD * 2)); }
      }
      }
    }
    const bool ple_async = ple_async_on();
    if (ple_async) {  // 0067 wave3: 最初の塊はここで作る（次の塊のページを頼むのも一緒に）
      const int n0 = std::min(B, Nb - start);
      ple_submit(h, start, n0, start + n0, std::min(Nb, start + n0 + B));
    }
    for (int p = start; p < Nb; p += B) {
      const int n = std::min(B, Nb - p);
      if (ple_async) {
        const int q = p + n, nq = std::min(B, Nb - q);
        pf_chunk(h, p, n, mtp, q, q < Nb ? nq : 0, Nb);
      } else {
        pf_chunk(h, p, n, mtp);
      }
      if (stops && on_stop && std::binary_search(stops->begin(), stops->end(), p + n)) on_stop(p + n);
      // 次の塊の n-gram 表の行を先に頼む（GPU がこの塊を処理している間に）
      if (!ple_async) for (int t = p + n; t < std::min(Nb, p + n + B); t++) W.ple.prefetch(h.data(), t);
    }
    if (ple_pool) ple_pool->wait();
    pple_pend_p0 = -1;
    SENKOU_CK(cudaStreamSynchronize(st));
    SENKOU_CK(cudaGetLastError());
    pfp.collect();
    if (pfp.on) {
      const size_t gb = pfg.wcap * (pf_fp16 ? 2 : 4) + (pf_fp16 ? pfg.xcap * 2 : 0) + pfg.wscap * 4;
      fprintf(stderr, "senkou: pf workspace (freed after prefill): bufs %.1f MB + gemm %.1f MB; pinned PLE %.1f MB (kept)\n", pfb.size / 1e6, gb / 1e6,
              2.0 * pple_cap * E * 4 / 1e6);
    }
    pfb.release();
    pfg.release();
    for (auto& p : pf_kvh) if (p) { SENKOU_CK(cudaFree(p)); p = nullptr; }
    if (fg_list) { SENKOU_CK(cudaFree(fg_list)); SENKOU_CK(cudaFree(fg_cnt)); fg_list = fg_cnt = nullptr; }
    if (m16_h) { SENKOU_CK(cudaFree(m16_h)); m16_h = nullptr; }
    if (pf_xh) { SENKOU_CK(cudaFree(pf_xh)); pf_xh = nullptr; }
    pf_xh_ok = false; pf_next_wn = nullptr;
    pf_kvh.clear(); pf_kvh_valid.clear(); pf_kvh_cap = 0; pf_kvd = false;
    if (pfp.on && kvh_bytes) fprintf(stderr, "senkou: pf fp16 KV copies (freed after prefill) %.1f MB\n", kvh_bytes / 1e6);
  }
};

// ---------------------------------------------------------------- CLI
struct Args {
  std::string model, mtp, prompt_file, prompt_ids, dump_logits, sweep;
  int n = 128, repeat = 1, draft = 0, head_approx = 0, draft_head_approx = 0, ban = 0, ctx = 8192;
  Dense dense = Dense::Keep;  // Codex #14: --dense-q4 / --dense-q8 の後ろに書いた方
  bool eps_allow_ctrl = false, head_check = false, exact = false, hc_q8q4 = false, hc_q4 = false, router_q8 = false, mtp_q4 = false, dump_tokens = false, profile = false, no_graph = false, quiet = false;
  bool hc_dn_q8 = false, hc_up_q8 = false;  // 0067: --hc-q8（両方）/ --hc-dn-q8 / --hc-up-q8
  float eps = 0.f, eps_sum = 0.f;
  int eps_copy = 0;
  std::vector<float> gate, eps_list;
  bool exp_down_q4 = false, gu_i8 = false;
  // M5
  bool hc_fused = false, moe_merge = false;
  std::string draft_vocab; int draft_head_words = 0;
  int rep_w = 0, rep_n = 3, pf_chunk = -1; float pmin = 0.f;
  std::vector<int> tf_from;  // 題材ごと（足りなければ最後の値）
  float topp = 1.f, tail_topp = -1.f, mtp_topp = 1.f; int mink = 4;
  std::vector<float> vgate; bool gate_cum = false;
  std::string tf_dump;
  std::string dump_taps; std::vector<int> tap_layers = {20, 24, 28, 32, 36};  // 0068
  std::string tf_mtp;  // 0068 Phase 2: --tf-mtp path（teacher forcing で MTP の 1 段目の argmax と conf を位置ごとに）
  std::string dflash2, dflash2_check; bool dflash2_bf16 = false; int dflash_k = 5, dflash_hybrid = -1, dflash_gate = 1; float dflash_tau = 0.45f;  // 0068 Phase 2（既定 K 5 / τ 0.45 は Phase 3A の掃引）
  // M8A
  bool head2 = false, dhead2 = false;  // --head-2bit K / --draft-head-2bit K
  std::vector<int> hck_K;              // --head-check-k K1,K2,..
  bool adapt = false, adapt_max_set = false; int adapt_min = 1, adapt_max = 0; std::vector<float> adapt_cost; float adapt_ema = 0.1f, adapt_prior = 0.8f;
  // M8B
  bool pf_m8 = false;  // M9: 高速モードでも M8 の fp16 経路（比較用）
  bool pf_fp16 = false;  // 0064: dense の精度と別に fp16 / テンソルコアの prefill（std の段。--exact では無視）
  bool kv16 = false;     // 0067 wave4: --kv-fp16（K / V を fp16 で。--exact では無視）、--kv-fp32 で戻す
  int long_ctx = 0;      // 0067 wave4: --long-ctx N（serve: 最後のスロットだけ N 位置、他は --ctx）
  bool pf_batch_set = false;  // --pf-chunk を書いた（M9 修正 #1: 既定の塊を fp16 の有無で変えない）
  bool fast_pf = true, pf_profile = false; int pf_batch = 512, pf_min = 48;
  // 0061
  std::string dump_hess; int hess_l0 = 0, hess_l1 = 1 << 30;
  std::string cal; std::vector<std::string> cal_skip;  // 48: 27 トークンではまとめた方が遅く、46 以上で同じか速い（M8B の計測）
  // 0062: 常駐（--serve）
  bool serve = false, ctx_set = false, no_warmup = false;
  std::string serve_sock, prefix_ssd_dir;
  int max_batch = 8, prefix_ram_mb = 4096, prefix_ssd_mb = 16384, serve_s1_max = 1;
  std::vector<std::string> argv_all;  // prefix cache の印（モデルと設定）に使う
};
static void usage() {
  fprintf(stderr,
          "usage: senkou --model <shard1.gguf> [--mtp <mtp.gguf>] (--prompt-file p.i32 | --prompt-ids 1,2,3) [--n N] [--repeat R]\n"
          "       senkou --model ... --serve --serve-sock PATH [--max-batch 8] [--serve-s1-max 1] [--ctx 16384] [--prefix-ram-mb 4096] [--prefix-ssd-dir DIR --prefix-ssd-mb 16384] [--no-warmup]\n"
          "  0067: [--kv-fp16 | --kv-fp32]  K / V を fp16 で持つ（--exact では無視）。[--long-ctx N]（serve）最後のスロットだけ N 位置、他は --ctx\n"
          "  M7: [--preset exact|ja100|fast]  よく使う組（後ろに書いた個別のフラグで上書きできる）\n"
#ifdef SENKOU_ARCH_35B
          "        exact: --exact --draft 4 --draft-head-approx 64 --adapt-draft --adapt-cost 18.87,21.80,24.33,27.81（出力は投機なしの greedy と同じ）\n"
          "        ja100: 日本語の文章で 100 tok/s を品質つきで（hc-q4、draft 1、eps 5、pmin 0.0248 ほか。実験 0059）\n"
          "        fast : ja100 に --dense-q4（速度優先）\n"
          "        --model が HF のフォルダ（RadixArk の NVFP4、実験 0060）: exact の --adapt-cost 45.50,49.08,53.36,57.23、ja100 は --dense-q8 と eps 3、fast は 0059 の fast と同じ\n"
          "        std  : HF の NVFP4 だけ。SGLang の精度以下の段（0064〜0067: --dense-q8 --mtp-q4 --moe-merge --head-approx 256 --draft-head-approx 128\n"
          "               --pf-fp16 --draft 1 --eps 0 --pf-chunk 8192 --kv-fp16）\n"
#else
          "        exact: --exact --draft 4 --draft-head-approx 64 --adapt-draft --adapt-cost 35.99,41.72,46.21,53.88（出力は投機なしの greedy と同じ）\n"
          "        ja100: 日本語の文章で 100 tok/s を品質つきで（eps 5、pmin 0.0248 ほか。実験 0056）\n"
          "        fast : ja100 から --eps 4 --eps-pmin 0（速度最優先）\n"
#endif
          "           [--draft K(0..7)] [--exact] [--dense-q4] [--dense-q8] [--hc-q8q4] [--hc-q4] [--hc-q8] [--hc-dn-q8] [--hc-up-q8] [--router-q8] [--mtp-q4]\n"
          "           [--head-approx K] [--draft-head-approx K] [--eps E] [--gate c0,c1,..] [--ban-ngram N]\n"
          "           [--ctx N] [--dump-tokens] [--dump-logits path] [--profile] [--no-graph] [--quiet]\n"
          "           [--sweep \"draft/eps/gate/ban;...\"]  重みを変えない設定を 1 回の読み込みで順に（gate は c0,c1,.. か空）\n"
          "           [--eps-list e0,e1,..]  ドラフトの深さごとの eps（足りない段は最後の値）  [--eps-sum S]  1 ラウンドの差の和の上限\n"
          "           [--eps-copy N]  緩く受け入れるドラフトが直前 N−1 個と合わせてプロンプトの N-gram と同じなら緩く受け入れない\n"
          "           [--exp-down-q4]  Q5_0 の down_exps を Q4F に詰め直す  [--gu-i8]  MoE の gate/up を int8 の x と __dp4a で\n"
          "  0061: [--cal FILE.senkoucal]  較正済み（GPTQ）の Q4F / Q3F のテンソルを GGUF の代わりに読む（--exact とは組めない）\n"
          "        [--cal-skip S1,S2]  名前に S を含む項目は .senkoucal から読まない（例: _exps で dense だけ）\n"
          "        [--dump-hessian DIR [--hess-layers A:B]]  --exact のまとめた prefill で GPTQ 用の H = XᵀX を集めて DIR へ（MTP の層 = 本体の層数）\n"
          "           [--eps-allow-ctrl]  緩い採用で制御トークン（EOS など）も受け入れる（3B より前の動き）\n"
          "           [--head-check]  --head-approx の argmax を厳密な出力層と比べる（遅くなる。計測用）\n"
          "  M5: [--eps-rep W] [--eps-rep-n N(3)]  ドラフトと直前 N−1 個が、本文の直近 W 位置の N-gram と同じなら緩く受け入れない\n"
          "      [--eps-pmin P]  緩く受け入れるドラフトの確率（本体の出力層の候補の中の softmax）が P 未満なら受け入れない（sweep: pmin=）\n"
          "      [--moe-topp t] [--moe-mink M(4)] [--moe-tail-topp t]  和集合を意識した top-p のルーティング（本体の層）  [--mtp-topp t]  MTP の層\n"
          "      [--vgate c0,c1,..]  MTP の連鎖を GPU 側で打ち切る（IF ノード）+ 次のラウンドの T を選ぶ  [--gate-cum]  確信度を累積の積で\n"
          "      [--draft-vocab ja]  MTP の出力層の近似を日本語の文章の文字だけのトークンに絞る（ドラフトだけ。出力は変わらない）\n"
          "      [--draft-head-words 48|32]  MTP の出力層の 1 bit 表を先頭の 32·W 次元に縮める（ドラフトだけ）\n"
          "      [--moe-merge]  ルーターと共有エキスパートの gate/up を 1 回の起動で（値は同じ）  [--hc-fused]  hc_pre + hc_mix を 1 回の起動で（値は同じ）  [--pf-chunk C]  prefill の塊の長さ  [--tf-dump path --tf-from N]  位置 N−1.. の厳密な出力層の logits を書く（teacher forcing）\n"
          "      [--dump-taps path [--tap-layers 20,24,28,32,36]]  --tf-dump の prefill で、層の入口の HC 混合を {il, p0, T, f32[T][E]} で書く（0068 DFlash2。--tf-from 1 と）\n"
          "      --sweep の各項目の後ろに |key=val,..（dha topp mink tailp mtpp rep repn vg（c0:c1）gc）\n"
          "  M8A: [--head-2bit K]  本体の出力層の 1 段目を 2 bit の表（64 要素ごとに 4 水準 + fp16 スケール、178.8 MB）+ 上位 K 行の厳密計算に\n"
          "       [--draft-head-2bit K]  MTP の出力層の 1 段目を 2 bit の表に（ドラフトだけ。--exact でも使える）\n"
          "       [--head-check-k K1,K2,..]  1 bit / 2 bit の表 × K で argmax の一致率を本体・MTP ごとに数える（遅い。計測用）\n"
          "       [--dflash2 DIR] [--dflash2-bf16] [--dflash-k K(5)] [--dflash-tau t(0.45)] [--dflash-hybrid 0|1] [--dflash-gate 0|1(1)] [--dflash2-check REFDIR]（0068、S = 1）\n"
          "       [--adapt-draft] [--adapt-min D(1)] [--adapt-max D(--draft)] [--adapt-cost c | t1,t2,..] [--adapt-ema a(0.1)] [--adapt-prior q(0.8)]\n"
          "         ドラフトの深さをラウンドごとに選ぶ（採用率の移動平均 q で (1 − q^(d+1)) / (1 − q) ÷ コスト(d) が最大の d。Hibana の AcceptanceDepth）\n"
          "  M8B: プロンプトが --pf-min N(48) 以上なら、最後の 1 トークンより前を --pf-chunk B（既定: fp16 の prefill は 4096、fp32 と --exact は 512）トークンずつまとめて処理する（cuBLAS の GEMM、\n"
          "       エキスパートごとにまとめた MoE、flash attention。--dense-q4 なら dense を fp16 のテンソルコア、なければ fp32）\n"
          "  M9: 高速モードのまとめた prefill は INT8 テンソルコアの融合 MoE・fp16 の flash attention・indexer の読みの共有など（prefill_tc.cuh）\n"
          "       [--pf-m8]  M8 の fp16 経路（比較用。SENKOU_PF_M9=0/1 でも切り替え）\n"
          "       [--no-fast-prefill]  前の 8 トークンずつの経路（--pf-chunk は 1..8）  [--pf-profile]  まとめた prefill の段ごとの GPU 時間\n"
          "       --exact では --pf-chunk を検証済みの 512 以下に分ける（B 1024 以上は MoE / QSA の選択の反転で 1e-3 を超えた。実験 0057）\n"
          "       --moe-topp / --moe-tail-topp / --mtp-topp は decode で読むバイトを減らす設定なので、まとめた prefill（エキスパートをまとめて読む）\n"
          "       では使わず、品質優先で全 top-10 を使う（全区間に当てるなら --no-fast-prefill）。--gu-i8 と SENKOU_DUMP_ROUTER のときは前の経路で\n");
  exit(1);
}
// M7: 数の引数は全体が数として読めることを確かめる（atoi は "12x" や "" を黙って 12 / 0 にしていた）
static long long parse_ll(const std::string& v, const char* what) {
  errno = 0; char* e = nullptr;
  const long long x = strtoll(v.c_str(), &e, 10);
  if (v.empty() || errno != 0 || !e || *e != '\0') { fprintf(stderr, "senkou: %s: not an integer: '%s'\n", what, v.c_str()); exit(1); }
  return x;
}
static int parse_int(const std::string& v, const char* what) {
  const long long x = parse_ll(v, what);
  if (x < INT_MIN || x > INT_MAX) { fprintf(stderr, "senkou: %s: out of range: %s\n", what, v.c_str()); exit(1); }
  return (int)x;
}
static float parse_float(const std::string& v, const char* what) {
  errno = 0; char* e = nullptr;
  const float x = strtof(v.c_str(), &e);
  if (v.empty() || errno != 0 || !e || *e != '\0' || !std::isfinite(x)) { fprintf(stderr, "senkou: %s: not a number: '%s'\n", what, v.c_str()); exit(1); }
  return x;
}
// 8B 修正 #8: カンマ区切りの数の並びを厳密に（各項目を parse_int / parse_float。"16.9" や "inf"、空の項目を拒む）
static std::vector<std::string> split_list(const std::string& g, const char* what) {
  std::vector<std::string> v; size_t p = 0;
  if (g.empty()) { fprintf(stderr, "senkou: %s: empty list\n", what); exit(1); }
  while (true) {
    const size_t q = g.find(',', p);
    v.push_back(g.substr(p, q == std::string::npos ? std::string::npos : q - p));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return v;
}
static std::vector<int> parse_int_list(const std::string& g, const char* what) {
  std::vector<int> v; for (const std::string& x : split_list(g, what)) v.push_back(parse_int(x, what)); return v;
}
static std::vector<float> parse_float_list(const std::string& g, const char* what) {
  std::vector<float> v; for (const std::string& x : split_list(g, what)) v.push_back(parse_float(x, what)); return v;  // parse_float は std::isfinite も見る
}
static std::vector<std::string> expand_presets(int argc, char** argv) {
  const std::string model = model_arg(argc, argv);
  const bool hf_dir = !model.empty() && hf::is_hf_dir(model);  // 0060: --model が HF のフォルダなら NVFP4 用の preset
  return expand_preset_list(std::vector<std::string>(argv + 1, argv + argc), hf_dir);
}
static std::vector<float> parse_floats_cli(const std::string& g) {
  std::vector<float> v; size_t p = 0;
  while (p < g.size()) { size_t q = g.find_first_of(",:", p); if (q == std::string::npos) q = g.size(); if (q > p) v.push_back((float)atof(g.substr(p, q - p).c_str())); p = q + 1; }
  return v;
}
static Args parse(int argc0, char** argv0) {
  Args a;
  const std::vector<std::string> av = expand_presets(argc0, argv0);
  const int argc = (int)av.size();
  for (int i = 0; i < argc; i++) {
    std::string s = av[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) usage(); return av[++i]; };
    if (s == "--model") a.model = nx(); else if (s == "--mtp") a.mtp = nx();
    else if (s == "--prompt-file") a.prompt_file = nx(); else if (s == "--prompt-ids") a.prompt_ids = nx();
    else if (s == "--n") a.n = parse_int(nx(), s.c_str()); else if (s == "--repeat") a.repeat = parse_int(nx(), s.c_str());
    else if (s == "--draft") a.draft = parse_int(nx(), s.c_str()); else if (s == "--exact") a.exact = true;
    else if (dense_flag(s, a.dense)) {} else if (s == "--hc-q8q4") a.hc_q8q4 = true; else if (s == "--hc-q4") a.hc_q4 = true;
    else if (s == "--hc-q8") a.hc_dn_q8 = a.hc_up_q8 = true; else if (s == "--hc-dn-q8") a.hc_dn_q8 = true; else if (s == "--hc-up-q8") a.hc_up_q8 = true;
    else if (s == "--router-q8") a.router_q8 = true; else if (s == "--mtp-q4") a.mtp_q4 = true;
    else if (s == "--head-approx") a.head_approx = parse_int(nx(), s.c_str()); else if (s == "--draft-head-approx") a.draft_head_approx = parse_int(nx(), s.c_str());
    else if (s == "--eps") a.eps = parse_float(nx(), s.c_str());
    else if (s == "--eps-copy") a.eps_copy = parse_int(nx(), s.c_str());
    else if (s == "--eps-list") a.eps_list = parse_floats_cli(nx()); else if (s == "--eps-sum") a.eps_sum = parse_float(nx(), s.c_str());
    else if (s == "--exp-down-q4") a.exp_down_q4 = true; else if (s == "--gu-i8") a.gu_i8 = true;
    else if (s == "--gate") { std::string g = nx(); size_t p = 0; while (p < g.size()) { size_t q = g.find(',', p); if (q == std::string::npos) q = g.size(); a.gate.push_back(parse_float(g.substr(p, q - p), "--gate")); p = q + 1; } }
    else if (s == "--ban-ngram") a.ban = parse_int(nx(), s.c_str()); else if (s == "--ctx") { a.ctx = parse_int(nx(), s.c_str()); a.ctx_set = true; }
    else if (s == "--serve") a.serve = true; else if (s == "--serve-sock") a.serve_sock = nx(); else if (s == "--max-batch") a.max_batch = parse_int(nx(), s.c_str());
    else if (s == "--serve-s1-max") a.serve_s1_max = parse_int(nx(), s.c_str());
    else if (s == "--prefix-ram-mb") a.prefix_ram_mb = parse_int(nx(), s.c_str()); else if (s == "--prefix-ssd-dir") a.prefix_ssd_dir = nx();
    else if (s == "--prefix-ssd-mb") a.prefix_ssd_mb = parse_int(nx(), s.c_str()); else if (s == "--no-warmup") a.no_warmup = true;
    else if (s == "--dump-tokens") a.dump_tokens = true; else if (s == "--dump-logits") a.dump_logits = nx();
    else if (s == "--sweep") a.sweep = nx(); else if (s == "--head-check") a.head_check = true;
    else if (s == "--eps-allow-ctrl") a.eps_allow_ctrl = true;
    else if (s == "--eps-rep") a.rep_w = parse_int(nx(), s.c_str()); else if (s == "--eps-rep-n") a.rep_n = parse_int(nx(), s.c_str());
    else if (s == "--eps-pmin") a.pmin = parse_float(nx(), s.c_str());
    else if (s == "--moe-topp") a.topp = parse_float(nx(), s.c_str()); else if (s == "--moe-mink") a.mink = parse_int(nx(), s.c_str());
    else if (s == "--moe-tail-topp") a.tail_topp = parse_float(nx(), s.c_str()); else if (s == "--mtp-topp") a.mtp_topp = parse_float(nx(), s.c_str());
    else if (s == "--vgate") a.vgate = parse_floats_cli(nx()); else if (s == "--gate-cum") a.gate_cum = true;
    else if (s == "--pf-chunk") a.pf_chunk = parse_int(nx(), s.c_str()); else if (s == "--hc-fused") a.hc_fused = true;
    else if (s == "--moe-merge") a.moe_merge = true; else if (s == "--draft-vocab") a.draft_vocab = nx(); else if (s == "--draft-head-words") a.draft_head_words = parse_int(nx(), s.c_str());
    else if (s == "--dump-taps") a.dump_taps = nx(); else if (s == "--tap-layers") a.tap_layers = parse_int_list(nx(), s.c_str());
    else if (s == "--tf-mtp") a.tf_mtp = nx();
    else if (s == "--dflash2") a.dflash2 = nx(); else if (s == "--dflash2-bf16") a.dflash2_bf16 = true; else if (s == "--dflash2-check") a.dflash2_check = nx();
    else if (s == "--dflash-k") a.dflash_k = parse_int(nx(), s.c_str()); else if (s == "--dflash-tau") a.dflash_tau = parse_float(nx(), s.c_str());
    else if (s == "--dflash-hybrid") a.dflash_hybrid = parse_int(nx(), s.c_str()); else if (s == "--dflash-gate") a.dflash_gate = parse_int(nx(), s.c_str());
    else if (s == "--tf-dump") a.tf_dump = nx(); else if (s == "--tf-from") { for (float x : parse_floats_cli(nx())) a.tf_from.push_back((int)x); }
    else if (s == "--profile") a.profile = true; else if (s == "--no-graph") a.no_graph = true; else if (s == "--quiet") a.quiet = true;
    else if (s == "--head-2bit") { a.head_approx = parse_int(nx(), s.c_str()); a.head2 = true; }
    else if (s == "--draft-head-2bit") { a.draft_head_approx = parse_int(nx(), s.c_str()); a.dhead2 = true; }
    else if (s == "--head-check-k") { a.hck_K = parse_int_list(nx(), s.c_str()); a.head_check = true; }
    else if (s == "--adapt-draft") a.adapt = true;
    else if (s == "--no-fast-prefill") a.fast_pf = false; else if (s == "--fast-prefill") a.fast_pf = true;
    else if (s == "--pf-min") a.pf_min = parse_int(nx(), s.c_str()); else if (s == "--pf-profile") a.pf_profile = true;
    else if (s == "--pf-m8") a.pf_m8 = true;
    else if (s == "--pf-fp16") a.pf_fp16 = true;
    else if (s == "--kv-fp16") a.kv16 = true; else if (s == "--kv-fp32") a.kv16 = false;
    else if (s == "--long-ctx") a.long_ctx = parse_int(nx(), s.c_str());
    else if (s == "--dump-hessian") a.dump_hess = nx();
    else if (s == "--cal") a.cal = nx();
    else if (s == "--cal-skip") a.cal_skip = split_list(nx(), s.c_str());
    else if (s == "--hess-layers") {
      const std::string v = nx(); const size_t c = v.find(':');
      if (c == std::string::npos) { a.hess_l0 = a.hess_l1 = parse_int(v, s.c_str()); }
      else { a.hess_l0 = parse_int(v.substr(0, c), s.c_str()); a.hess_l1 = parse_int(v.substr(c + 1), s.c_str()); }
    }
    else if (s == "--adapt-min") a.adapt_min = parse_int(nx(), s.c_str()); else if (s == "--adapt-max") { a.adapt_max = parse_int(nx(), s.c_str()); a.adapt_max_set = true; }
    else if (s == "--adapt-cost") { a.adapt_cost = parse_float_list(nx(), s.c_str()); }
    else if (s == "--adapt-ema") a.adapt_ema = parse_float(nx(), s.c_str()); else if (s == "--adapt-prior") a.adapt_prior = parse_float(nx(), s.c_str());
    else { fprintf(stderr, "unknown arg %s\n", s.c_str()); usage(); }
  }
  a.argv_all = av;
  if (a.model.empty() || (!a.serve && a.prompt_file.empty() && a.prompt_ids.empty())) usage();
  if (a.serve) {
    if (a.serve_sock.empty()) { fprintf(stderr, "senkou: --serve needs --serve-sock PATH\n"); exit(1); }
    if (a.max_batch < 1 || a.max_batch > BMAX / 2) { fprintf(stderr, "senkou: --max-batch must be 1..%d\n", BMAX / 2); exit(1); }
    if (!a.ctx_set) a.ctx = 16384;
    if (!a.sweep.empty() || !a.tf_dump.empty() || !a.dump_logits.empty() || !a.dump_hess.empty() || a.profile) {
      fprintf(stderr, "senkou: --serve cannot be combined with --sweep / --tf-dump / --dump-logits / --dump-hessian / --profile\n"); exit(1);
    }
  }
  // 0068: --dump-taps は --tf-dump の prefill（T ≤ 8 の通しを eager で）だけ。--tf-from 1 でまとめた prefill を通さない
  if (!a.dflash2.empty()) {
    if (a.dflash_k < 1 || a.dflash_k > TMAX - 1) { fprintf(stderr, "senkou: --dflash-k must be 1..%d\n", TMAX - 1); exit(1); }
    if (!a.tf_dump.empty() || !a.sweep.empty()) { fprintf(stderr, "senkou: --dflash2 cannot be combined with --tf-dump / --sweep\n"); exit(1); }
    // --preset exact / std に入っている --adapt-draft（MTP の深さ選び）は、DFlash2 では Π conf ≥ τ（--dflash-tau）が深さを選ぶので外す
    if (a.adapt) { fprintf(stderr, "senkou: --adapt-draft is turned off because --dflash2 picks the depth by --dflash-tau\n"); a.adapt = false; }
  }
  if (!a.dflash2_check.empty() && a.dflash2.empty()) { fprintf(stderr, "senkou: --dflash2-check needs --dflash2\n"); exit(1); }
  if (!a.tf_mtp.empty() && a.tf_dump.empty()) { fprintf(stderr, "senkou: --tf-mtp needs --tf-dump and --draft >= 1\n"); exit(1); }
  if (!a.dump_taps.empty() && (a.tf_dump.empty() || a.serve)) { fprintf(stderr, "senkou: --dump-taps needs --tf-dump (use --tf-from 1 so that every position is tapped)\n"); exit(1); }
  // M7: 範囲の検査（--n が負だと ctx の計算が小さくなり、範囲外に書いていた）
  if (a.n < 0) { fprintf(stderr, "senkou: --n must be >= 0 (got %d)\n", a.n); exit(1); }
  // 0061: --cal は値を変える（較正済みの Q4F / Q3F）ので、出力が greedy と同じであることを保証する --exact とは組めない
  if (!a.cal.empty() && a.exact) { fprintf(stderr, "senkou: --cal cannot be combined with --exact (the calibrated weights change the values; --exact keeps the GGUF weights)\n"); exit(1); }
  // 0061: --dump-hessian は厳密の fp32 のまとめた prefill（元の重みのまま）で集める
  if (!a.dump_hess.empty() && (!a.exact || !a.fast_pf || a.gu_i8)) { fprintf(stderr, "senkou: --dump-hessian needs --exact with the batch prefill (no --no-fast-prefill / --gu-i8)\n"); exit(1); }
  if (a.repeat < 1) { fprintf(stderr, "senkou: --repeat must be >= 1 (got %d)\n", a.repeat); exit(1); }
  if (a.ctx < 1) { fprintf(stderr, "senkou: --ctx must be >= 1 (got %d)\n", a.ctx); exit(1); }
  if (a.head_approx < 0 || a.draft_head_approx < 0) { fprintf(stderr, "senkou: --head-approx / --draft-head-approx must be >= 0\n"); exit(1); }
  if (a.draft < 0) a.draft = 0;
  if (a.draft > TMAX - 1) { fprintf(stderr, "senkou: --draft %d は検証の幅 %d を超えるので %d にする\n", a.draft, a.draft + 1, TMAX - 1); a.draft = TMAX - 1; }
  // 0059: --mtp がなくても本体の GGUF に MTP（blk.n_layer の nextn）があれば使える。無いことは読み込みの後（main の「MTP がない」）で止める
  // --exact: 本体の値と採用を厳密に（出力は投機なしの greedy と同じ）。ドラフトの出し方（--draft-head-approx、--gate）は出力を変えないので残す
  if (a.exact) { a.dense = Dense::Keep; a.hc_q8q4 = a.hc_q4 = a.router_q8 = a.mtp_q4 = false; a.hc_dn_q8 = a.hc_up_q8 = false; a.head_approx = 0; a.eps = 0.f; a.ban = 0; a.eps_list.clear(); a.eps_sum = 0.f; a.exp_down_q4 = false; a.gu_i8 = false;
                 a.topp = 1.f; a.tail_topp = -1.f; a.mtp_topp = 1.f; a.rep_w = 0;
                 if (a.kv16) fprintf(stderr, "senkou: --exact: ignoring --kv-fp16 (fp32 KV)\n");
                 a.kv16 = false; }
  // 0067: S = 1 の hc（k_hc_pre_s / k_hc_mix_s）は足す順が前と違うので --exact では前のカーネル（SENKOU_HCS=0/1 で上書き）
  if (!hc_s_env_set()) hc_s_flag() = a.exact ? 0 : 1;
  // M8B: --pf-chunk はまとめた prefill の塊（B_PF、既定 512）。--no-fast-prefill のときは前の T ≤ 8 の塊の長さ（既定 8）
  // M9: 高速モード（--exact でない）の既定の塊は 4096（doc-8192 で 2048: 1335 / 4096: 2166 / 8192: 2078 tok/s、doc-32768 で 1520 / 1773 / 1829。
  // 8192 は作業域が 2 倍で 8K では遅い。m9/result-chunk*.csv）。--exact は下で 512 に分ける
  // M9 修正 #1: 既定の 4096 は fp16 の prefill が実際に有効なとき（main で pf_fp16 を決めた後）だけ。--pf-chunk を書いたらその値を使う
  if (a.fast_pf) { if (a.pf_chunk > 0) { a.pf_batch = a.pf_chunk; a.pf_batch_set = true; } a.pf_chunk = TMAX; }
  else if (a.pf_chunk < 1 || a.pf_chunk > TMAX) a.pf_chunk = TMAX;
  // 0068 Phase 3B: 上限を 8192 → 16384 に（0068 の実測）
  if (a.pf_batch < 1 || a.pf_batch > 16384) { fprintf(stderr, "senkou: --pf-chunk %d is outside 1..16384\n", a.pf_batch); exit(1); }
  // 8B 修正 #5: --exact のまとめた prefill は塊 512 以下だけを検証済み（B 1024 以上は fp32 の丸めの差で MoE の上位 10 / QSA の上位 512 の選択が
  // 反転して後へ広がり、旧経路との logits の差が 1e-3 を超えた。実験 0057）。大きい値は 512 ずつに分けて回す（値は --pf-chunk 512 と同じ）
  constexpr int PF_EXACT_MAX = 512;
  if (a.exact && a.fast_pf && a.pf_batch > PF_EXACT_MAX) {
    fprintf(stderr, "senkou: --exact: --pf-chunk %d -> %d (verified chunk size for exact prefill)\n", a.pf_batch, PF_EXACT_MAX);
    a.pf_batch = PF_EXACT_MAX;
  }
  if (a.pf_min < 2) a.pf_min = 2;
  if (a.head_approx > 1024) a.head_approx = 1024;
  if (a.draft_head_approx > 1024) a.draft_head_approx = 1024;
  for (int k : a.hck_K) if (k < 1 || k > 1024) { fprintf(stderr, "senkou: --head-check-k: K %d is outside 1..1024\n", k); exit(1); }
  if (a.dhead2 && (!a.draft_vocab.empty() || a.draft_head_words)) { fprintf(stderr, "senkou: --draft-vocab / --draft-head-words は 1 bit の表だけ（--draft-head-2bit とは組めない）\n"); exit(1); }
  // --adapt-draft は --gate / --vgate / --sweep と組めない（グラフと深さの選び方が別）。--preset exact に入っているので、それらがあれば外して知らせる
  // 8B 修正 #4: --draft 0（投機なし）なら深さを選ぶものがないので --adapt-draft を外す（--preset exact --draft 0 がエラーで止まっていた）
  if (a.adapt && a.draft == 0) {
    fprintf(stderr, "senkou: --adapt-draft is turned off because --draft 0 (no speculation)\n");
    a.adapt = false;
  }
  if (a.adapt && (!a.gate.empty() || !a.vgate.empty() || !a.sweep.empty())) {
    fprintf(stderr, "senkou: --adapt-draft is turned off because --gate / --vgate / --sweep is given (fixed depth --draft %d)\n", a.draft);
    a.adapt = false;
  }
  if (a.adapt) {
    if (a.adapt_max <= 0) a.adapt_max = a.draft;
    if (a.draft < 1 || a.adapt_min < 1 || a.adapt_min > a.adapt_max || a.adapt_max > a.draft) {
      fprintf(stderr, "senkou: --adapt-draft needs 1 <= --adapt-min (%d) <= --adapt-max (%d) <= --draft (%d)\n", a.adapt_min, a.adapt_max, a.draft); exit(1);
    }
    // 既定の c = 0.16: M8A の実測で 1 段あたり exact 0.14、ja100 0.18（draft 1 → 3 の ms/round）の間
    if (a.adapt_cost.empty()) a.adapt_cost = {0.16f};
    for (float c : a.adapt_cost) if (!(c > 0.f)) { fprintf(stderr, "senkou: --adapt-cost must be > 0\n"); exit(1); }
    // 8B 修正 #7: 実測の表（2 個以上）は深さ 1..len のコスト。表より深い深さは選ばない（前は末尾の値を使い回し、深さ 5..7 を深さ 4 と同じコストと見ていた）。
    // --adapt-max を明示して表より深いときはエラー、--draft から決めた既定なら表の長さに丸める
    if (a.adapt_cost.size() > 1 && a.adapt_max > (int)a.adapt_cost.size()) {
      if (a.adapt_max_set) {
        fprintf(stderr, "senkou: --adapt-max %d needs %d cost entries but --adapt-cost has %zu\n", a.adapt_max, a.adapt_max, a.adapt_cost.size()); exit(1);
      }
      fprintf(stderr, "senkou: --adapt-draft: depth limited to %zu (length of the --adapt-cost table; --draft %d)\n", a.adapt_cost.size(), a.draft);
      a.adapt_max = (int)a.adapt_cost.size();
      if (a.adapt_min > a.adapt_max) { fprintf(stderr, "senkou: --adapt-min %d exceeds the --adapt-cost table (%d)\n", a.adapt_min, a.adapt_max); exit(1); }
    }
    if (!(a.adapt_ema > 0.f && a.adapt_ema <= 1.f) || !(a.adapt_prior > 0.f && a.adapt_prior < 1.f)) { fprintf(stderr, "senkou: --adapt-ema in (0, 1], --adapt-prior in (0, 1)\n"); exit(1); }
  }
  return a;
}
// --prompt-file はカンマ区切りで複数（1 回の読み込みで題材を順に回す）
static std::vector<std::string> prompt_files(const Args& a) {
  std::vector<std::string> v;
  size_t q = 0; const std::string& s = a.prompt_file;
  while (q < s.size()) { size_t r = s.find(',', q); if (r == std::string::npos) r = s.size(); v.push_back(s.substr(q, r - q)); q = r + 1; }
  return v;
}
// M7: .i32 は 4 B の倍数であること（端数のバイトは拒否）、テキストは各項目が整数として全体を読めること。語彙の範囲は check_prompt で
static std::vector<int> load_prompt(const Args& a, const std::string& file) {
  std::vector<int> p;
  if (!file.empty()) {
    FILE* f = fopen(file.c_str(), "rb");
    if (!f) { perror(file.c_str()); exit(1); }
    std::vector<uint8_t> buf;
    uint8_t tmp[65536]; size_t n;
    while ((n = fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + n);
    const bool err = ferror(f) != 0;
    fclose(f);
    if (err) { fprintf(stderr, "senkou: %s: read error\n", file.c_str()); exit(1); }
    if (buf.size() % 4 != 0) { fprintf(stderr, "senkou: %s: %zu bytes is not a multiple of 4 (int32 token ids)\n", file.c_str(), buf.size()); exit(1); }
    p.resize(buf.size() / 4);
    if (!buf.empty()) memcpy(p.data(), buf.data(), buf.size());
  } else {
    size_t q = 0; const std::string& s = a.prompt_ids;
    while (q <= s.size()) {
      size_t r = s.find(',', q); if (r == std::string::npos) r = s.size();
      p.push_back(parse_int(s.substr(q, r - q), "--prompt-ids"));
      q = r + 1;
    }
  }
  if (p.empty()) { fprintf(stderr, "senkou: empty prompt\n"); exit(1); }
  return p;
}
static void check_prompt(const std::vector<int>& p, int vocab, const std::string& name) {
  for (size_t i = 0; i < p.size(); i++)
    if (p[i] < 0 || p[i] >= vocab) { fprintf(stderr, "senkou: %s: token id %d at index %zu is outside [0, %d)\n", name.c_str(), p[i], i, vocab); exit(1); }
}

// M8A --adapt-draft: Hibana の engine/depth.AcceptanceDepth（Hibana の docs/flashnext.md「The MTP draft」の Depth、per request）と同じ式。
// 採用したドラフトの数 a と調べた位置の数 t（= a + (a < d)）の移動平均（重み alpha / ラウンド、初期値 prior / 1）から q = a / t、
// 深さ d の 1 ラウンドの期待トークン数 (1 − q^(d+1)) / (1 − q) をコスト（1 + c·(d − 1)、または実測の比 t_d / t_1 の表）で割った値が最大の d を選ぶ。
// 選ぶのはドラフトを作る前（前のラウンドまでの結果だけ）。選んだ d はそのラウンドで作るドラフトの段数 = 次のラウンドの検証の幅 − 1
struct AdaptDepth {
  bool on = false; int dmin = 1, dmax = 1; std::vector<float> cost; double alpha = 0.1, prior = 0.8, a = 0.8, t = 1.0;
  void reset() { a = prior; t = 1.0; }
  double cost_of(int d) const {  // 表のときは d ≤ 表の長さ（parse で dmax を丸めてある。#7）
    if (cost.size() == 1) return 1.0 + cost[0] * (d - 1);
    if (d < 1 || d > (int)cost.size()) { fprintf(stderr, "senkou: AdaptDepth: depth %d outside the cost table (%zu)\n", d, cost.size()); exit(1); }
    return (double)cost[d - 1] / cost[0];
  }
  int choose() const {
    const double q = std::min(a / t, 0.999);
    int bd = dmin; double bv = -1.0;
    for (int d = dmin; d <= dmax; d++) {
      const double v = (1.0 - pow(q, d + 1)) / (1.0 - q) / cost_of(d);
      if (v > bv) { bv = v; bd = d; }
    }
    return bd;
  }
  void observe(int depth, int acc) {
    const double tested = acc + (acc < depth ? 1 : 0);
    a = (1.0 - alpha) * a + alpha * acc; t = (1.0 - alpha) * t + alpha * tested;
  }
};

// --sweep: 重みを変えない設定（ドラフトの段数、緩い採用、gate、繰り返しの禁止）の組。読み込み（約 135 s）を 1 回で済ませる
struct RunCfg { int draft = 0; float eps = 0.f; std::vector<float> gate; int ban = 0; int head_approx = 0; std::vector<float> eps_list; float eps_sum = 0.f; int eps_copy = 0;
                // M5
                int dha = 0, rep_w = 0, rep_n = 3, mink = 4; float pmin = 0.f, topp = 1.f, tail_topp = -1.f, mtp_topp = 1.f; std::vector<float> vgate; bool gate_cum = false; };
static void cfg_m5_defaults(const Args& a, RunCfg& c) {
  c.dha = a.draft_head_approx; c.pmin = a.pmin; c.rep_w = a.rep_w; c.rep_n = a.rep_n; c.mink = a.mink; c.topp = a.topp; c.tail_topp = a.tail_topp; c.mtp_topp = a.mtp_topp;
  c.vgate = a.vgate; c.gate_cum = a.gate_cum;
}
// "key=val,key=val"（vg と gate の値の区切りは ':'）
static void cfg_m5_kv(const Args& a, const std::string& kvs, RunCfg& c) {
  size_t p = 0;
  while (p < kvs.size()) {
    size_t q = kvs.find(',', p); if (q == std::string::npos) q = kvs.size();
    const std::string kv = kvs.substr(p, q - p); p = q + 1;
    const size_t e = kv.find('='); if (e == std::string::npos) continue;
    const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
    if (k == "dha") c.dha = std::min(1024, atoi(v.c_str()));
    else if (k == "topp") c.topp = (float)atof(v.c_str()); else if (k == "mink") c.mink = atoi(v.c_str());
    else if (k == "tailp") c.tail_topp = (float)atof(v.c_str()); else if (k == "mtpp") c.mtp_topp = (float)atof(v.c_str());
    else if (k == "pmin") c.pmin = (float)atof(v.c_str());
    else if (k == "rep") c.rep_w = atoi(v.c_str()); else if (k == "repn") c.rep_n = atoi(v.c_str());
    else if (k == "vg") c.vgate = parse_floats_cli(v); else if (k == "gc") c.gate_cum = atoi(v.c_str()) != 0;
    else if (k == "gate") c.gate = parse_floats_cli(v);
    else { fprintf(stderr, "senkou: --sweep の不明なキー %s\n", k.c_str()); exit(1); }
  }
  if (c.dha > 0 && a.head_approx == 0 && a.draft_head_approx == 0) { fprintf(stderr, "senkou: --sweep の dha には --head-approx か --draft-head-approx が要る（1 bit の表）\n"); exit(1); }
  if (a.exact) { c.topp = 1.f; c.tail_topp = -1.f; c.mtp_topp = 1.f; c.rep_w = 0; c.pmin = 0.f; }
}
static std::vector<float> parse_floats(const std::string& g) {
  std::vector<float> v; size_t p = 0;
  while (p < g.size()) { size_t q = g.find(',', p); if (q == std::string::npos) q = g.size(); if (q > p) v.push_back((float)atof(g.substr(p, q - p).c_str())); p = q + 1; }
  return v;
}
static std::vector<RunCfg> run_cfgs(const Args& a) {
  std::vector<RunCfg> v;
  if (a.sweep.empty()) { RunCfg c; c.draft = a.draft; c.eps = a.eps; c.gate = a.gate; c.ban = a.ban; c.head_approx = a.head_approx; c.eps_list = a.eps_list; c.eps_sum = a.eps_sum; c.eps_copy = a.eps_copy; cfg_m5_defaults(a, c); v.push_back(c); return v; }
  size_t p = 0; const std::string& s = a.sweep;
  while (p < s.size()) {
    size_t q = s.find(';', p); if (q == std::string::npos) q = s.size();
    std::string item = s.substr(p, q - p); p = q + 1;
    if (item.empty()) continue;
    std::string kvs;
    { const size_t bar = item.find('|'); if (bar != std::string::npos) { kvs = item.substr(bar + 1); item = item.substr(0, bar); } }
    std::vector<std::string> f; size_t i = 0;
    while (true) { size_t j = item.find('/', i); f.push_back(item.substr(i, j == std::string::npos ? std::string::npos : j - i)); if (j == std::string::npos) break; i = j + 1; }
    RunCfg c;
    cfg_m5_defaults(a, c);
    c.draft = f.size() > 0 && !f[0].empty() ? atoi(f[0].c_str()) : a.draft;
    // 2 番目: eps。"e0:e1:.." なら深さごと（--eps-list）
    c.eps = a.eps; c.eps_list = a.eps_list;
    if (f.size() > 1 && !f[1].empty()) {
      if (f[1].find(':') != std::string::npos) { c.eps_list = parse_floats_cli(f[1]); c.eps = c.eps_list.empty() ? 0.f : c.eps_list[0]; }
      else { c.eps = (float)atof(f[1].c_str()); c.eps_list.clear(); }
    }
    // 6 番目: 1 ラウンドの差の和の上限（--eps-sum）
    c.eps_sum = f.size() > 5 && !f[5].empty() ? (float)atof(f[5].c_str()) : a.eps_sum;
    // 7 番目: --eps-copy の N
    c.eps_copy = f.size() > 6 && !f[6].empty() ? atoi(f[6].c_str()) : a.eps_copy;
    c.gate = f.size() > 2 ? parse_floats(f[2]) : a.gate;
    c.ban = f.size() > 3 && !f[3].empty() ? atoi(f[3].c_str()) : a.ban;
    // 5 番目: 本体の出力層の近似 K（1 bit の表は --head-approx か --draft-head-approx が 0 でないときだけ作られる）
    c.head_approx = f.size() > 4 && !f[4].empty() ? std::min(1024, atoi(f[4].c_str())) : a.head_approx;
    c.draft = std::max(0, std::min(TMAX - 1, c.draft));
    if (a.exact) { c.eps = 0.f; c.ban = 0; c.head_approx = 0; c.eps_list.clear(); c.eps_sum = 0.f; }
    if (c.head_approx > 0 && a.head_approx == 0 && a.draft_head_approx == 0) { fprintf(stderr, "senkou: --sweep の出力層の近似には --head-approx か --draft-head-approx が要る（1 bit の表）\n"); exit(1); }
    cfg_m5_kv(a, kvs, c);
    v.push_back(c);
  }
  return v;
}

// 0059: GGUF の embedding_length がこのバイナリの形（E）と違えば、同じフォルダの別の版（2560 → senkou、2048 → senkou_35b）に execv で
// 切り替える（引数はそのまま）。SENKOU_ARCH_EXEC で 1 回だけ（行き来しない）。メタデータはシャード 1 にだけあるので 1 本だけ開く
static void exec_other_arch(char** argv, const std::string& model) {
  if (model.empty()) return;
  double e = 0;
  if (hf::is_hf_dir(model)) e = hf::hidden_size(model);  // 0060: HF の safetensors のフォルダは config.json の hidden_size
  else {
    gguf::File g;
    gguf::open_one(g, model);
    e = g.n_or("qwen4exp.embedding_length", 0);
    for (auto& sh : g.shards) munmap((void*)sh.base, sh.size);  // 本の読み込みは open_meta で開き直す
  }
  if (e == 0 || e == E) return;
  const char* name = e == 2560 ? "senkou" : e == 2048 ? "senkou_35b" : nullptr;
  if (!name || getenv("SENKOU_ARCH_EXEC")) {
    fprintf(stderr, "senkou: qwen4exp.embedding_length = %g (this binary is built for %d)\n", e, E);
    exit(1);
  }
  char self[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n <= 0) { fprintf(stderr, "senkou: readlink /proc/self/exe failed\n"); exit(1); }
  self[n] = 0;
  std::string dir(self);
  dir = dir.substr(0, dir.rfind('/') + 1);
  const std::string path = dir + name;
  setenv("SENKOU_ARCH_EXEC", "1", 1);
  fprintf(stderr, "senkou: embedding_length %g -> %s\n", e, path.c_str());
  execv(path.c_str(), argv);
  fprintf(stderr, "senkou: execv %s: %s\n", path.c_str(), strerror(errno));
  exit(1);
}

#include "serve.hpp"

// 0068 Phase 2: --dflash2-check DIR（Python の参照で書き出したフォルダ）。Python の参照（fp32、BF16 の重み）と、
// ctx の K / V（全位置・全層）、anchor 8 個のブロックの各層の h・最後の norm、候補（top-16）、選んだ 7 トークンを比べる
static int dflash2_check(Engine& eng, const std::string& dir) {
  DFlash2& D = *eng.df;
  D.K = 7;
  const Npy taps = npy_load(dir + "/taps.npy"), seq = npy_load(dir + "/seq.npy");
  const int N = (int)taps.shape[0];
  std::string man; { FILE* f = fopen((dir + "/manifest.json").c_str(), "rb"); if (!f) { perror("manifest.json"); return 1; } char b[4096]; size_t r; while ((r = fread(b, 1, sizeof b, f)) > 0) man.append(b, r); fclose(f); }
  std::vector<int> anchors;
  { size_t p = man.find('[', man.find("\"anchors_pos\"")); const size_t e = man.find(']', p); p++;
    while (p < e) { while (p < e && !isdigit((unsigned char)man[p])) p++; if (p >= e) break; anchors.push_back(atoi(man.c_str() + p)); while (p < e && isdigit((unsigned char)man[p])) p++; } }
  printf("dflash2-check: %s, ctx %d positions, anchors %zu (%d..%d), weights %s\n", dir.c_str(), N, anchors.size(), anchors.front(), anchors.back(), D.bf16 ? "BF16" : "quantized");
  // tap → 環（位置 j の欄 j）→ ctx の K / V
  SENKOU_CK(cudaMemcpy(D.tap_ring, taps.raw.data(), (size_t)N * df::IN * 4, cudaMemcpyHostToDevice));
  D.build_ctx(N, eng.st);
  SENKOU_CK(cudaStreamSynchronize(eng.st));
  auto relerr = [](const float* a, const Npy& b, int64_t off, int64_t n, double* maxabs = nullptr) {
    double d = 0, m = 0;
    for (int64_t i = 0; i < n; i++) { d = std::max(d, (double)std::fabs(a[i] - b.f(off + i))); m = std::max(m, (double)std::fabs(b.f(off + i))); }
    if (maxabs) *maxabs = d;
    return m > 0 ? d / m : d;
  };
  double worst = 0;
  {
    std::vector<float> K((size_t)df::L * df::WIN * df::NKV * df::HD), V(K.size());
    SENKOU_CK(cudaMemcpy(K.data(), D.Kr, K.size() * 4, cudaMemcpyDeviceToHost)); SENKOU_CK(cudaMemcpy(V.data(), D.Vr, V.size() * 4, cudaMemcpyDeviceToHost));
    for (int l = 0; l < df::L; l++) {
      const Npy rk = npy_load(dir + "/ctx_k_l" + std::to_string(l) + ".npy"), rv = npy_load(dir + "/ctx_v_l" + std::to_string(l) + ".npy");
      const size_t n = (size_t)N * df::NKV * df::HD, o = (size_t)l * df::WIN * df::NKV * df::HD;
      const double ek = relerr(K.data() + o, rk, 0, n), ev = relerr(V.data() + o, rv, 0, n);
      printf("  ctx layer %d: K rel %.3e, V rel %.3e\n", l, ek, ev);
      worst = std::max({worst, ek, ev});
    }
  }
  std::vector<Npy> lay;
  for (int l = 0; l < df::L; l++) lay.push_back(npy_load(dir + "/block_layer" + std::to_string(l) + ".npy"));
  const Npy fin = npy_load(dir + "/block_final_norm.npy"), dt = npy_load(dir + "/draft_tokens.npy"), dt1 = npy_load(dir + "/draft_tokens_1bit128.npy"), rc = npy_load(dir + "/cand.npy");
  int tok_ok = 0, tok1_ok = 0, cand_ok = 0, cand_n = 0;
  double wl = 0, wf = 0;
  for (size_t ai = 0; ai < anchors.size(); ai++) {
    const int s0 = anchors[ai];
    eng.set_round(eng.R_tmp, s0, 0);
    eng.set_int(eng.tok, (int)seq.i(s0));
    std::vector<float> tr;
    D.forward(eng.tok, eng.R_tmp, eng.W.tok_embd, eng.st, &tr);
    std::vector<float> out((size_t)df::BS * df::H);
    SENKOU_CK(cudaMemcpy(out.data(), D.out, out.size() * 4, cudaMemcpyDeviceToHost));
    const int64_t blk = (int64_t)df::BS * df::H;
    double el = 0;
    for (int l = 0; l < df::L; l++) el = std::max(el, relerr(tr.data() + (size_t)l * blk, lay[l], (int64_t)ai * blk, blk));
    const double ef = relerr(out.data(), fin, (int64_t)ai * blk, blk);
    wl = std::max(wl, el); wf = std::max(wf, ef);
    D.select(eng.W, eng.score, eng.tk_key, eng.tk_idx, eng.cand, eng.cvals, eng.tok, eng.ctl, false, eng.st);
    SENKOU_CK(cudaStreamSynchronize(eng.st));
    int tk[TMAX]; Ctl c;
    std::vector<int> c16((size_t)7 * df::TOPK);
    SENKOU_CK(cudaMemcpy(tk, eng.tok, sizeof tk, cudaMemcpyDeviceToHost)); SENKOU_CK(cudaMemcpy(&c, eng.ctl, sizeof c, cudaMemcpyDeviceToHost));
    SENKOU_CK(cudaMemcpy(c16.data(), D.c16, c16.size() * 4, cudaMemcpyDeviceToHost));
    std::string a1, a2, a3; int m1 = 0, m2 = 0;
    for (int e = 0; e < 7; e++) {
      m1 += tk[1 + e] == (int)dt.i((int64_t)ai * 7 + e); m2 += tk[1 + e] == (int)dt1.i((int64_t)ai * 7 + e);
      a1 += std::to_string(tk[1 + e]) + " "; a2 += std::to_string(dt.i((int64_t)ai * 7 + e)) + " "; a3 += std::to_string(dt1.i((int64_t)ai * 7 + e)) + " ";
      std::vector<int> ref; for (int k = 0; k < df::TOPK; k++) ref.push_back((int)rc.i(((int64_t)ai * 7 + e) * df::TOPK + k));
      for (int k = 0; k < df::TOPK; k++) { cand_n++; cand_ok += std::find(ref.begin(), ref.end(), c16[e * df::TOPK + k]) != ref.end(); }
    }
    tok_ok += m1 == 7; tok1_ok += m2 == 7;
    printf("  anchor %d: layers rel %.3e, final norm rel %.3e | draft %s| ref exact %s(%d/7) | ref 1bit %s(%d/7) | conf", s0, el, ef, a1.c_str(), a2.c_str(), m1, a3.c_str(), m2);
    for (int e = 0; e < 7; e++) printf(" %.3f", c.conf[e]);
    printf("\n");
  }
  worst = std::max({worst, wl, wf});
  printf("dflash2-check: max rel err ctx %s, block layers %.3e, final norm %.3e; drafts equal to the exact-head reference %d/%zu, to the 1-bit reference %d/%zu; top-16 candidates in the exact set %d/%d\n",
         "(above)", wl, wf, tok_ok, anchors.size(), tok1_ok, anchors.size(), cand_ok, cand_n);
  printf("dflash2-check: worst rel err %.3e\n", worst);
  return 0;
}

int main(int argc, char** argv) {
  // Codex #13: 形（embedding_length）に合うバイナリへの切り替えを、--preset の展開と引数の検査より先に（preset はアーキテクチャごとに違う。
  // 前は senkou_35b に 125B を渡すと 35B の ja100（draft 1）で --adapt-max 2 を検査して、切り替える前に止まっていた）
  exec_other_arch(argv, model_arg(argc, argv));
  Args a = parse(argc, argv);
  std::vector<std::string> pfiles = a.serve ? std::vector<std::string>{} : prompt_files(a);
  if (pfiles.empty() && !a.serve) pfiles.push_back("");
  std::vector<std::vector<int>> prompts;
  size_t maxp = 0;
  for (auto& f : pfiles) { prompts.push_back(load_prompt(a, f)); maxp = std::max(maxp, prompts.back().size()); }
  Engine eng;
  Opts o;
  o.dense = a.dense; o.hc_q8q4 = a.hc_q8q4; o.hc_q4 = a.hc_q4; o.hc_dn_q8 = a.hc_dn_q8; o.hc_up_q8 = a.hc_up_q8; o.router_q8 = a.router_q8; o.mtp_q4 = a.mtp_q4; o.exp_down_q4 = a.exp_down_q4; o.gu_i8 = a.gu_i8;
  o.head_approx = a.head_approx; o.draft_head_approx = a.draft_head_approx; o.ctx = a.ctx;
  o.head_2bit = a.head2; o.draft_head_2bit = a.dhead2; o.head_check_2bit = !a.hck_K.empty();
  o.cal = a.cal; o.cal_skip = a.cal_skip;
  const std::vector<RunCfg> cfgs = run_cfgs(a);
  int maxd = 0; for (auto& c : cfgs) maxd = std::max(maxd, c.draft);
  o.want_mtp = maxd > 0;  // Codex #12: 投機（--draft / --sweep のドラフト）がなければ MTP の層も KV も作らない
  eng.o = o; eng.hck_K = a.hck_K;
  eng.W.open_meta(a.model, a.mtp, o);
  // M7: プロンプトのトークンは [0, vocab)（重みを読む前に）。--tf-from は 1..N
  for (size_t i = 0; i < prompts.size(); i++) check_prompt(prompts[i], eng.W.vocab, pfiles[i].empty() ? std::string("--prompt-ids") : pfiles[i]);
  for (size_t i = 0; i < a.tf_from.size(); i++) {
    const size_t ci = std::min(i, prompts.size() - 1);
    if (a.tf_from[i] < 1 || a.tf_from[i] > (int)prompts[ci].size()) { fprintf(stderr, "senkou: --tf-from %d is outside 1..%zu\n", a.tf_from[i], prompts[ci].size()); exit(1); }
  }
  // 8B 修正 #6: 全設定（--sweep の head / dha も）を走査して、使う出力層の表（1 bit / 2 bit）を全部作る
  for (auto& c : cfgs) {
    if (c.head_approx > 0) (a.head2 ? eng.W.o.need_head2 : eng.W.o.need_head1) = true;
    if (c.dha > 0) (a.dhead2 ? eng.W.o.need_head2 : eng.W.o.need_head1) = true;
  }
  if (maxd > 0 && !eng.W.has_mtp) { fprintf(stderr, "senkou: MTP がない（--draft / --sweep のドラフトには --mtp か、GGUF の中の MTP の層が要る）\n"); exit(1); }
  // M7: --dump-logits は全語彙の logits を書く。近似の出力層（--head-approx）は候補の行しか計算しないので組み合わせられない
  if (!a.dump_logits.empty())
    for (auto& c : cfgs)
      if (c.head_approx > 0) { fprintf(stderr, "senkou: --dump-logits needs the full output layer; add --head-approx 0 (the preset or --sweep set head %d)\n", c.head_approx); exit(1); }
  // M7: 文脈の長さ = プロンプト + 生成 + 投機の余白を 64 bit で数え、溢れと共有メモリの上限（k_idx_select）を重みの確保の前に確かめる
  const long long need_ctx = (long long)maxp + (long long)a.n + 2LL * TMAX + 8;
  const long long ctx_ll = std::max<long long>(a.ctx, need_ctx);
  if (ctx_ll > (long long)INT_MAX / 64) { fprintf(stderr, "senkou: context %lld (prompt %zu + n %d + speculation) is too large\n", ctx_ll, maxp, a.n); exit(1); }
  // 0065: k_idx_select の共有メモリに入らない長さは、点数を global に置く（Engine の idx_g）。前はここで止めていた（約 98K）
  // 出力層の近似の上位 K 選び（k_topk_a / k_topk_b）の共有メモリも先に
  std::vector<int> ks_all = a.hck_K;
  if (a.serve) ks_all.push_back(256);  // 0062: サンプリングの候補（厳密な出力層の上位 256）
  if (!a.dflash2.empty()) { ks_all.push_back(df::HEAD_K); eng.W.o.need_head1 = true; }  // 0068: DFlash2 の候補は本体の 1 bit 表 + 上位 128 行
  for (auto& c : cfgs) { ks_all.push_back(c.head_approx); ks_all.push_back(c.dha); }
  {
    for (int K : ks_all) {
      if (K <= 0) continue;
      const int kk = std::min(K, eng.W.vocab), nb = topk_nb(kk), slice = (eng.W.vocab + nb - 1) / nb;
      smem_prepare((const void*)k_topk_a, slice * 4, "k_topk_a (--head-approx)");
      smem_prepare((const void*)k_topk_b, (2 * nb * kk + kk) * 4, "k_topk_b (--head-approx)");
    }
  }
  // 書き出し先は重みを読む前に開く（開けないときに読み込みの 100 秒を待たせない）
  FILE* flog = a.dump_logits.empty() ? nullptr : fopen_or_die(a.dump_logits, "--dump-logits");
  FILE* tf_f = nullptr; FILE* router_f = nullptr; bool tf_lp = false;
  if (!a.tf_dump.empty()) {
    if (a.tf_from.empty()) { fprintf(stderr, "senkou: --tf-dump には --tf-from が要る\n"); exit(1); }
    tf_f = fopen_or_die(a.tf_dump, "--tf-dump");
    tf_lp = a.tf_dump.size() > 3 && a.tf_dump.compare(a.tf_dump.size() - 3, 3, ".lp") == 0;  // 名前が .lp なら log p と順位だけ
    if (getenv("SENKOU_DUMP_ROUTER")) router_f = fopen_or_die(getenv("SENKOU_DUMP_ROUTER"), "SENKOU_DUMP_ROUTER");
  }
  eng.W.load();
  Vocab vocab; vocab.init(eng.W.f);
  FILE* tfm_f = a.tf_mtp.empty() ? nullptr : fopen_or_die(a.tf_mtp, "--tf-mtp");
  if (!a.dump_taps.empty()) {  // 0068
    eng.taps_f = fopen_or_die(a.dump_taps, "--dump-taps");
    eng.tap_on.assign(eng.W.L.size(), 0);
    for (int l : a.tap_layers) {
      if (l < 0 || l >= (int)eng.W.L.size()) { fprintf(stderr, "senkou: --tap-layers %d is out of range (0..%zu)\n", l, eng.W.L.size() - 1); exit(1); }
      eng.tap_on[l] = 1;
    }
  }
  eng.prof.on = a.profile; eng.head_check = a.head_check; eng.hc_fuse = a.hc_fused; eng.moe_merge = a.moe_merge;
  if (!a.eps_allow_ctrl) {  // 制御トークン（token_type 3: <|im_end|> など）の表。緩い採用で EOS を受け入れて文の途中で止まるのを防ぐ（3B）
    std::vector<uint8_t> cf(eng.W.vocab, 0);
    int nctl = 0;
    for (size_t i = 0; i < vocab.type.size() && i < cf.size(); i++) if (vocab.type[i] == 3) { cf[i] = 1; nctl++; }
    uint8_t* d; SENKOU_CK(cudaMalloc(&d, cf.size())); SENKOU_CK(cudaMemcpy(d, cf.data(), cf.size(), cudaMemcpyHostToDevice));
    eng.ctrl = d;
    fprintf(stderr, "senkou: eps acceptance excludes %d control tokens\n", nctl);
  }
  const int ctx = (int)ctx_ll;
  eng.maxb = a.serve ? a.max_batch : 1;  // 0062: スロットの数（CLI は 1 = 前と同じ確保）
  eng.want_slots = a.serve;
  eng.kv16 = a.kv16;
  int ctx_init = ctx;
  if (a.serve && a.long_ctx > ctx) {  // 0067 wave4: 最後のスロットだけ長い（1 スロットなら全体が長い）
    if ((long long)a.long_ctx > (long long)INT_MAX / 64) { fprintf(stderr, "senkou: --long-ctx %d is too large\n", a.long_ctx); exit(1); }
    ctx_init = a.long_ctx;
    eng.ctx_s = eng.maxb > 1 ? ctx : 0;
  }
  eng.init(ctx_init, cfgs[0].draft);
  DFlash2 dfl;
  if (!a.dflash2.empty()) {  // 0068 Phase 2
    dfl.bf16 = a.dflash2_bf16; dfl.K = a.dflash_k; dfl.tau = a.dflash_tau; dfl.gate = a.dflash_gate != 0;
    dfl.hybrid = a.dflash_hybrid < 0 ? (maxd > 0 && eng.W.has_mtp) : a.dflash_hybrid != 0;
    if (dfl.hybrid && !(maxd > 0 && eng.W.has_mtp)) { fprintf(stderr, "senkou: --dflash-hybrid 1 needs MTP (--draft >= 1)\n"); exit(1); }
    dfl.load(a.dflash2, {20, 24, 28, 32, 36}, (int)eng.W.L.size());
    eng.df = &dfl;
    if (!a.dflash2_check.empty()) return dflash2_check(eng, a.dflash2_check);
  }
  {
    size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
    const double kvt = (double)eng.kvb.size() * ((double)NKV * HD * 2 * (eng.kv16 ? 2 : 4) + IDX_D * 4 + IDX_D * 4.0 / IDX_CR);
    if (!a.quiet) fprintf(stderr, "senkou: KV %s, %.1f KB/token; slots %d x ctx %d%s; free after alloc %.1f GiB\n", eng.kv16 ? "fp16" : "fp32", kvt / 1e3,
                          eng.ctx_s > 0 ? eng.maxb - 1 : eng.maxb, eng.ctx_s > 0 ? eng.ctx_s : eng.ctx,
                          eng.ctx_s > 0 ? (" + 1 x ctx " + std::to_string(eng.ctx)).c_str() : "", fb / 1073741824.0);
  }
  // M8B: dense の GEMM は --dense-q4（高速）なら fp16、そうでなければ fp32（SENKOU_PF_FP16=0/1 で上書き。比較用）
  eng.pf_fp16 = a.dense == Dense::Q4 || a.pf_fp16;  // Codex #14: 最後に書いた dense の精度が Q4F のとき。0064: --pf-fp16 でも
  if (const char* e = getenv("SENKOU_PF_FP16")) eng.pf_fp16 = atoi(e) != 0;
  // fp16 のとき、エキスパートの down は tensor core（gate/up は SIMT の fp32 の方が速さ同じで値が正確）。SENKOU_PF_TC=0: どちらも SIMT、2: gate/up も TC
  {
    const char* e = getenv("SENKOU_PF_TC");
    const int m = e ? atoi(e) : 1;
    eng.pf_tc_dn = eng.pf_fp16 && m >= 1;
    eng.pf_tc_gu = eng.pf_fp16 && m >= 2;
  }
  // M9: 高速モード（fp16）では既定でテンソルコアの経路（SENKOU_PF_M9=0 / --pf-m8 で M8 の fp16 経路。比較用）
  // M9 修正 #6: --pf-m8 は SENKOU_PF_M9 の後に当てる（前は SENKOU_PF_M9=1 が --pf-m8 を打ち消していた）
  eng.pf_m9 = eng.pf_fp16;
  if (const char* e = getenv("SENKOU_PF_M9")) eng.pf_m9 = eng.pf_fp16 && atoi(e) != 0;
  if (a.pf_m8) eng.pf_m9 = false;
  // --exact では比較用の環境変数（SENKOU_PF_FP16 / SENKOU_PF_TC / SENKOU_PF_M9 / SENKOU_PF_SPLITK）を無視し、常に厳密な fp32 の経路にする
  if (a.exact) {
    if (eng.pf_fp16 || getenv("SENKOU_PF_SPLITK")) fprintf(stderr, "senkou: --exact: ignoring SENKOU_PF_FP16 / SENKOU_PF_TC / SENKOU_PF_M9 / SENKOU_PF_SPLITK (exact fp32 prefill)\n");
    eng.pf_fp16 = eng.pf_tc_dn = eng.pf_tc_gu = eng.pf_m9 = false;
    eng.pfg.strict = true;
  }
  // M9 修正 #1: 高速モードの既定の塊 4096 は fp16 の prefill が有効なときだけ（fp32 の経路では 4096 を検証していないので 512 のまま）
  if (a.fast_pf && !a.pf_batch_set && eng.pf_fp16) a.pf_batch = 4096;
  if (a.fast_pf && !a.quiet)
    fprintf(stderr, "senkou: prefill path %s, chunk %d%s\n",
            eng.pf_m9 ? "m9 (fp16, int8 tensor-core MoE, fp16 FA)" : eng.pf_fp16 ? "m8 (fp16)" : "fp32", a.pf_batch, a.pf_batch_set ? " (--pf-chunk)" : "");
  eng.pfp.on = a.pf_profile || getenv("SENKOU_PF_PROF") != nullptr;
  // 8B 修正 #12: 作業域・pinned は pf_run で（行数 min(--pf-chunk, Nb)）。cuBLAS のハンドルだけは先に作る（最初の題の prefill の時間に入れない）
  if (a.fast_pf) { eng.pfg.init(eng.st); eng.pfp.st = eng.st; }
  Hess hess;  // 0061
  if (!a.dump_hess.empty()) {
    hess.dir = a.dump_hess; hess.l0 = a.hess_l0; hess.l1 = a.hess_l1; hess.n_layer = eng.W.n_layer;
    hess.init(eng.st);
    eng.hess = &hess;
    fprintf(stderr, "senkou: hess: collecting layers %d..%d (MTP = %d) into %s\n", hess.l0, std::min(hess.l1, eng.W.n_layer), eng.W.n_layer, hess.dir.c_str());
  }
  int* d_first = nullptr; SENKOU_CK(cudaMalloc(&d_first, 2 * sizeof(int)));  // M7: 生成の先頭トークン（--ban-ngram を当てた後）と、全部禁止の回数
  // 調べる用の SENKOU_DUMP_PLEK は層の中で GPU を待つので、CUDA Graph の取り込みとは両立しない（グラフなしで回す）
  const bool use_graph = !a.no_graph && !getenv("SENKOU_DUMP_PLEK");
  if (!a.no_graph && !use_graph) fprintf(stderr, "senkou: SENKOU_DUMP_PLEK is set: running without CUDA Graph\n");
  // --draft-vocab ja | ja:N | N: MTP の 1 bit 表を部分の語彙に（ja = 日本語の文章で使う文字だけのトークン、N = 番号が N 未満。制御トークンは常に含める）
  // --draft-head-words 48 | 32: MTP の 1 bit 表を先頭の 32·W 次元だけに（ドラフトの候補の出し方だけが変わる。本体の検証は変わらない）
  if (!a.draft_vocab.empty() || a.draft_head_words) {
    if (a.draft_vocab.empty()) a.draft_vocab = "all";
    if (!eng.W.head1.rows) { fprintf(stderr, "senkou: --draft-vocab には --draft-head-approx が要る\n"); exit(1); }
    const std::string& dv = a.draft_vocab;
    const bool ja = dv.rfind("ja", 0) == 0;
    const size_t colon = dv.find(':');
    const int lim = dv == "all" ? eng.W.vocab : ja ? (colon == std::string::npos ? eng.W.vocab : atoi(dv.c_str() + colon + 1)) : atoi(dv.c_str());
    const int dw = a.draft_head_words ? a.draft_head_words : eng.W.head1.words;
    if (dw != eng.W.head1.words && dw != 48 && dw != 32) { fprintf(stderr, "senkou: --draft-head-words は 48 か 32\n"); exit(1); }
    if (lim <= 0) { fprintf(stderr, "senkou: --draft-vocab %s が読めない\n", dv.c_str()); exit(1); }
    std::vector<int> sub;
    for (int id = 0; id < eng.W.vocab; id++) {
      const bool ctl = id < (int)vocab.type.size() && (vocab.type[id] == 3 || vocab.type[id] == 4);
      if (ctl || (id < lim && (!ja || ja_text_ok(vocab.decode(id))))) sub.push_back(id);
    }
    const int n = (int)sub.size();
    int* dsub; SENKOU_CK(cudaMalloc(&dsub, n * 4)); SENKOU_CK(cudaMemcpy(dsub, sub.data(), n * 4, cudaMemcpyHostToDevice));
    uint32_t* bits; float* sc;
    SENKOU_CK(cudaMalloc(&bits, (size_t)n * dw * 4)); SENKOU_CK(cudaMalloc(&sc, (size_t)n * 4));
    k_head1_gather<<<1024, 256>>>(eng.W.head1, dsub, n, dw, bits, sc);
    SENKOU_CK(cudaDeviceSynchronize());
    eng.h1d = Head1{n, eng.W.head1.K, dw, bits, sc}; eng.dmap = dsub;
    fprintf(stderr, "senkou: draft vocab %s: %d / %d tokens, %d words\n", dv.c_str(), n, eng.W.vocab, dw);
  }
  const int eos = (int)eng.W.f.n_or("tokenizer.ggml.eos_token_id", -1);
  if (a.serve) return serve_main(eng, a, cfgs[0], vocab, eos, use_graph, d_first);
  std::vector<float> lrow;
  for (size_t gi = 0; gi < cfgs.size(); gi++) {
  const RunCfg& cfg = cfgs[gi];
  const int Kd = cfg.draft;
  eng.Kd = Kd; eng.eps = cfg.eps; eng.eps_list = cfg.eps_list; eng.eps_sum = cfg.eps_sum; eng.eps_copy = cfg.eps_copy; eng.ban_n = cfg.ban; eng.o.head_approx = cfg.head_approx;
  eng.o.draft_head_approx = cfg.dha; eng.rep_w = cfg.rep_w; eng.rep_n = std::max(2, cfg.rep_n); eng.pmin = cfg.pmin;
  eng.topp_main = MoeTopP{cfg.topp, cfg.tail_topp < 0.f ? cfg.topp : cfg.tail_topp, cfg.mink};
  eng.topp_mtp = MoeTopP{cfg.mtp_topp, cfg.mtp_topp, cfg.mink};
  eng.vgate = cfg.vgate; eng.vgate_cum = cfg.gate_cum;
  // 次のラウンドのドラフト数: 段 j の確信度がしきい値を下回ったら j 個（--vgate のときは GPU と同じ判定）
  const std::vector<float>& gthr = cfg.vgate.empty() ? cfg.gate : cfg.vgate;
  auto pick_nd = [&](const Ctl& c) {
    if (gthr.empty()) return Kd;
    for (int j = 0; j < Kd; j++) {
      const float th = cfg.vgate.empty() ? (j < (int)gthr.size() ? gthr[j] : -1.f) : gthr[std::min<size_t>(j, gthr.size() - 1)];
      if ((cfg.gate_cum ? c.cum[j] : c.conf[j]) < th) return j;
    }
    return Kd;
  };
  if (eng.head_check) SENKOU_CK(cudaMemset(eng.hcnt, 0, (2 + 8 * std::max<size_t>(1, eng.hck_K.size())) * sizeof(unsigned long long)));
  AdaptDepth ad; ad.on = a.adapt && Kd > 0; ad.dmin = a.adapt_min; ad.dmax = std::min(a.adapt_max, Kd); ad.cost = a.adapt_cost; ad.alpha = a.adapt_ema; ad.prior = a.adapt_prior;
  eng.Kr = Kd;
  for (auto& g : eng.graphs) if (g) { SENKOU_CK(cudaGraphExecDestroy(g)); g = nullptr; }  // 採用の引数（Kd、eps、ban）はグラフに焼き込まれる
  {
    std::string gs; for (size_t j = 0; j < cfg.gate.size(); j++) { char b[32]; snprintf(b, sizeof b, "%s%g", j ? "," : "", cfg.gate[j]); gs += b; }
    std::string es; if (cfg.eps_list.empty()) { char b[32]; snprintf(b, sizeof b, "%g", cfg.eps); es = b; }
    else for (size_t j = 0; j < cfg.eps_list.size(); j++) { char b[32]; snprintf(b, sizeof b, "%s%g", j ? ":" : "", cfg.eps_list[j]); es += b; }
    if (cfg.eps_sum > 0.f) { char b[32]; snprintf(b, sizeof b, " sum %g", cfg.eps_sum); es += b; }
    if (cfg.eps_copy > 1) { char b[32]; snprintf(b, sizeof b, " copy %d", cfg.eps_copy); es += b; }
    if (cfg.rep_w > 0) { char b[48]; snprintf(b, sizeof b, " rep %d/%d", cfg.rep_w, cfg.rep_n); es += b; }
    if (cfg.pmin > 0.f) { char b[32]; snprintf(b, sizeof b, " pmin %g", cfg.pmin); es += b; }
    if (cfg.topp < 1.f) { char b[64]; snprintf(b, sizeof b, " topp %g/%g mink %d", cfg.topp, cfg.tail_topp < 0.f ? cfg.topp : cfg.tail_topp, cfg.mink); es += b; }
    if (cfg.mtp_topp < 1.f) { char b[32]; snprintf(b, sizeof b, " mtpp %g", cfg.mtp_topp); es += b; }
    if (!cfg.vgate.empty()) { es += " vgate"; for (float x : cfg.vgate) { char b[16]; snprintf(b, sizeof b, " %g", x); es += b; } }
    if (cfg.gate_cum) es += " cum";
    { char b[16]; snprintf(b, sizeof b, " dha %d", cfg.dha); es += b; }
    if (cfgs.size() > 1 || !a.sweep.empty()) {
      fprintf(stderr, "senkou: cfg draft %d eps %s gate %s ban %d head %d\n", Kd, es.c_str(), gs.empty() ? "-" : gs.c_str(), cfg.ban, cfg.head_approx);
      fprintf(stdout, "### cfg draft %d eps %s gate %s ban %d head %d\n", Kd, es.c_str(), gs.empty() ? "-" : gs.c_str(), cfg.ban, cfg.head_approx); fflush(stdout);
    }
  }
  for (size_t ci = 0; ci < prompts.size(); ci++) {
  const std::vector<int>& prompt = prompts[ci];
  const int N = (int)prompt.size();
  if (prompts.size() > 1) { fprintf(stderr, "senkou: case %s\n", pfiles[ci].c_str()); if (!a.quiet) { fprintf(stdout, "### case %s\n", pfiles[ci].c_str()); fflush(stdout); } }
  for (int rep = 0; rep < a.repeat; rep++) {
    eng.reset_state();
    std::vector<int> hist(prompt);
    hist.reserve(ctx + 16);
    SENKOU_CK(cudaMemcpyAsync(eng.hist, prompt.data(), N * 4, cudaMemcpyHostToDevice, eng.st));
    eng.set_int(eng.d_np, N);
    // ---- prefill（8 トークンずつ）。MTP の KV も (h_{p−1}, x_p) の組で埋める（h_{−1} = 0。common/speculative.cpp の pending_h）
    auto t0 = std::chrono::steady_clock::now();
    int prevT = 0;
    const int PC = a.pf_chunk;
    const bool tf = tf_f != nullptr;
    const int tf_from = tf ? a.tf_from[std::min(ci, a.tf_from.size() - 1)] : 0;
    if (tf) eng.o.head_approx = 0;  // logits の全行が要る
    eng.dump_router = tf && gi == 0 && rep == 0 ? router_f : nullptr;
    if (eng.dump_router) { const int hd[2] = {-1, (int)ci}; fwrite_or_die(hd, 4, 2, eng.dump_router, "SENKOU_DUMP_ROUTER"); }
    // M8B: まとめた prefill（最後の 1 トークンと、--tf-dump で logits の要る位置からは下の T ≤ 8 の通しで）
    int pstart = 0, lastT = 0;
    // 8B 修正 #2 / #11: --gu-i8（エキスパートの gate/up を int8 で）と SENKOU_DUMP_ROUTER（全位置のルーターを書く）は、まとめた prefill に
    // 同じ経路がないので前の T ≤ 8 の通しに戻す（前は --gu-i8 を黙って無視し、ルーターの記録はまとめた区間が抜けていた）
    const bool pf_ok = a.fast_pf && !a.gu_i8 && router_f == nullptr;
    // Codex2 #13: --dump-hessian は 48 トークン未満の題もまとめた prefill に通す（T ≤ 8 の通しでは集めない。前は短い題だけだと標本 0 で正常終了した）
    if (eng.df) eng.df->cap_from = N - df::WIN;
    if (pf_ok && N >= (eng.hess ? 2 : a.pf_min)) {
      int Nb = N - 1;
      if (tf) Nb = std::min(Nb, tf_from - 1);
      if (Nb >= 1) {
        eng.qsa_all_open(rep);
        eng.pf_run(prompt, Nb, a.pf_batch, Kd > 0);
        pstart = Nb;
      }
    }
    const double t_pf_batch = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (int p = pstart; p < N; p += PC) {
      const int T = std::min(PC, N - p);
      lastT = T;
      SENKOU_CK(cudaMemcpyAsync(eng.tok, prompt.data() + p, T * 4, cudaMemcpyHostToDevice, eng.st));
      eng.set_round(eng.R_main, p, prevT);
      eng.upload_ple(hist, p, T);
      const bool last = p + T >= N;
      eng.dbg_p0 = p;
      eng.qsa_all_open(rep);
      const bool tfh = tf && p + T - 1 >= tf_from - 1;  // この塊に、生成した位置を予測する行がある
      eng.main_pass(T, last || tfh);
      if (eng.df) eng.df->tap_to_ring(p, T, eng.st);
      if (tfh && rep == 0) {  // 行 t（位置 p + t）の logits は位置 p + t + 1 の予測。位置 tf_from − 1 .. N − 2 を書く
        for (int t = 0; t < T; t++) {
          const int q = p + t;
          if (q < tf_from - 1 || q > N - 2) continue;
          lrow.resize(eng.V);
          SENKOU_CK(cudaMemcpyAsync(lrow.data(), eng.logits + (size_t)t * eng.V, eng.V * 4, cudaMemcpyDeviceToHost, eng.st));
          SENKOU_CK(cudaStreamSynchronize(eng.st));
          if (tf_lp) {  // M5 品質: 書いたトークン prompt[q+1] の log p、順位（0 = 最大）、最大の log p だけ（[N][3] float）
            const int y = prompt[q + 1];
            float mx = -INFINITY; for (int v = 0; v < eng.V; v++) mx = std::max(mx, lrow[v]);
            double se = 0; int rank = 0;
            for (int v = 0; v < eng.V; v++) { se += exp((double)(lrow[v] - mx)); rank += lrow[v] > lrow[y]; }
            const float lse = mx + (float)log(se), o[3] = {lrow[y] - lse, (float)rank, mx - lse};
            fwrite_or_die(o, 4, 3, tf_f, "--tf-dump");
          } else fwrite_or_die(lrow.data(), 4, eng.V, tf_f, "--tf-dump");
        }
      }
      if (Kd > 0) {
        SENKOU_CK(cudaMemcpyAsync(eng.hm, eng.hcarry, HCD * 4, cudaMemcpyDeviceToDevice, eng.st));
        if (T > 1) SENKOU_CK(cudaMemcpyAsync(eng.hm + HCD, eng.res, (size_t)(T - 1) * HCD * 4, cudaMemcpyDeviceToDevice, eng.st));
        SENKOU_CK(cudaMemcpyAsync(eng.hcarry, eng.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, eng.st));
        eng.set_round(eng.R_tmp, p, 0);
        eng.mtp_pass(T, eng.hm, eng.tok, eng.R_tmp, false);
        if (tfm_f && tfh && rep == 0) {  // 0068: 行 t = 組 (h_{p+t−1}, x_{p+t}) → x_{p+t+1} の予測。{q, argmax, conf} を q = tf_from − 1..N − 2 で
          eng.hc(T, eng.seg_mhead, eng.mres, eng.W.M.head_norm, eng.W.M.head_up, "head.hc", 0);
          eng.head(T, eng.mixed, eng.mlogits, eng.mzi, eng.mzv, eng.mlse, 0);
          int zi_h[TMAX]; float zv_h[TMAX], ls_h[TMAX];
          SENKOU_CK(cudaMemcpyAsync(zi_h, eng.mzi, T * 4, cudaMemcpyDeviceToHost, eng.st));
          SENKOU_CK(cudaMemcpyAsync(zv_h, eng.mzv, T * 4, cudaMemcpyDeviceToHost, eng.st));
          SENKOU_CK(cudaMemcpyAsync(ls_h, eng.mlse, T * 4, cudaMemcpyDeviceToHost, eng.st));
          SENKOU_CK(cudaStreamSynchronize(eng.st));
          for (int t = 0; t < T; t++) {
            const int q = p + t;
            if (q < tf_from - 1 || q > N - 2) continue;
            const float cf = expf(zv_h[t] - ls_h[t]);
            int rec[3]; rec[0] = q; rec[1] = zi_h[t]; memcpy(&rec[2], &cf, 4);
            fwrite_or_die(rec, 4, 3, tfm_f, "--tf-mtp");
          }
        }
      }
      eng.prof.collect();
      prevT = T;
    }
    // 8B 修正 #3: SENKOU_QSA_ALL / SENKOU_MOE_ALL は prefill だけ（decode のグラフの取り込み中に同期して失敗し、dbg_p0 が古いまま配列外を読んでいた）
    eng.dbg_all = nullptr; eng.dbg_moe = nullptr;
    if (tf) { fprintf(stderr, "senkou: tf-dump rep %d: %d rows\n", rep, N - tf_from); eng.dump_router = nullptr; continue; }
    int y0;
    const int last_row = lastT - 1;
    int ban_fb = 0;  // M7: --ban-ngram で候補がすべて禁止され、argmax に戻した回数
    if (cfg.ban > 1) {
      // M7: 生成の先頭トークンにも --ban-ngram を当てる（前は prefill の argmax をそのまま使い、禁止の判定を通っていなかった）
      SENKOU_CK(cudaMemsetAsync(d_first + 1, 0, sizeof(int), eng.st));
      k_ban_first<<<1, 256, 0, eng.st>>>(eng.hist, N - 1, cfg.ban, eng.topc + (size_t)last_row * NCAND, eng.ctrl, d_first, d_first + 1);
      SENKOU_CK(cudaGetLastError());
      int h2[2];
      SENKOU_CK(cudaMemcpyAsync(h2, d_first, 2 * sizeof(int), cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      y0 = h2[0]; ban_fb += h2[1];
    } else {
      SENKOU_CK(cudaMemcpyAsync(&y0, eng.zi + last_row, 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
    }
    {
      if (flog) { lrow.resize(eng.V); SENKOU_CK(cudaMemcpy(lrow.data(), eng.logits + (size_t)(lastT - 1) * eng.V, eng.V * 4, cudaMemcpyDeviceToHost)); fwrite_or_die(lrow.data(), 4, eng.V, flog, "--dump-logits"); }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::vector<int> gen = {y0};
    hist.push_back(y0);
    eng.set_int(eng.hist + N, y0);
    // ---- 最初のドラフト: (h_{N−1}, y0) を位置 N に、そこから K−1 段
    eng.set_int(eng.tok, y0);
    int nd = 0;
    ad.reset();
    DfGate dg; dg.reset(eng.df && eng.df->hybrid && eng.df->gate); eng.df_skip = false;  // 0068 ゲート（題ごと）
    std::vector<int> dcount(TMAX + 1, 0);  // M8A: --adapt-draft で選んだ深さの回数
    const int d0 = ad.on ? ad.choose() : eng.df ? (eng.df->hybrid ? 1 : 0) : Kd;
    if (eng.df) eng.df->build_ctx(N, eng.st);  // 0068: prefill の tap → ドラフトの KV（最初のトークンの後）
    if (eng.df) {
      eng.set_round(eng.R_tmp, N, 0);
      if (d0 > 0) {
        eng.mtp_pass(1, eng.hcarry, eng.tok, eng.R_tmp, true);
        k_select<<<1, 256, 0, eng.st>>>(eng.mres, nullptr, 0, eng.hchain, eng.mzi, eng.mzv, eng.mlse, eng.tok + 1, eng.ctl, 0);
      }
      eng.df->forward(eng.tok, eng.R_tmp, eng.W.tok_embd, eng.st);
      eng.df->select(eng.W, eng.score, eng.tk_key, eng.tk_idx, eng.cand, eng.cvals, eng.tok, eng.ctl, d0 > 0, eng.st);
      SENKOU_CK(cudaMemcpyAsync(eng.h_ctl, eng.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaMemcpyAsync(eng.h_tok, eng.tok, TMAX * 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      eng.prof.collect();
      nd = eng.df->pick(*eng.h_ctl);
      eng.Kr = d0;
    } else if (Kd > 0) {
      // 調べる用 SENKOU_DUMP_MTP=path（rep 0、--draft-head-approx 0 のとき）: 最初のドラフトの連鎖の入力 h（hcarry、[HC·E]）と、
      // 段 j ごとに MTP の logits [V]・次の段へ渡す残差（hchain、[HC·E]）・選んだトークンを書く（fp32 の参照との照合。実験 0059 の深さの調査）
      static FILE* fmtp = getenv("SENKOU_DUMP_MTP") ? fopen_or_die(getenv("SENKOU_DUMP_MTP"), "SENKOU_DUMP_MTP") : nullptr;
      FILE* const fm = rep == 0 && eng.o.draft_head_approx == 0 ? fmtp : nullptr;
      std::vector<float> dm;
      auto dump_mtp = [&](const float* d, size_t n) {
        dm.resize(n);
        SENKOU_CK(cudaMemcpyAsync(dm.data(), d, n * 4, cudaMemcpyDeviceToHost, eng.st));
        SENKOU_CK(cudaStreamSynchronize(eng.st));
        fwrite_or_die(dm.data(), 4, n, fm, "SENKOU_DUMP_MTP");
      };
      if (fm) dump_mtp(eng.hcarry, HCD);
      eng.set_round(eng.R_tmp, N, 0);
      eng.mtp_pass(1, eng.hcarry, eng.tok, eng.R_tmp, true);
      k_select<<<1, 256, 0, eng.st>>>(eng.mres, nullptr, 0, eng.hchain, eng.mzi, eng.mzv, eng.mlse, eng.tok + 1, eng.ctl, 0);
      if (fm) { dump_mtp(eng.mlogits, eng.V); dump_mtp(eng.hchain, HCD); }
      for (int j = 1; j < d0; j++) {
        eng.set_round(eng.R_chain + (j - 1), N + j, 0);
        eng.mtp_pass(1, eng.hchain, eng.tok + j, eng.R_chain + (j - 1), true);
        k_select<<<1, 256, 0, eng.st>>>(eng.mres, nullptr, 0, eng.hchain, eng.mzi, eng.mzv, eng.mlse, eng.tok + j + 1, eng.ctl, j);
        if (fm) { dump_mtp(eng.mlogits, eng.V); dump_mtp(eng.hchain, HCD); }
      }
      if (fm) { int tk[TMAX]; SENKOU_CK(cudaMemcpy(tk, eng.tok, sizeof tk, cudaMemcpyDeviceToHost)); fwrite_or_die(tk, 4, d0 + 1, fm, "SENKOU_DUMP_MTP"); fflush(fm); }
      SENKOU_CK(cudaMemcpyAsync(eng.h_ctl, eng.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaMemcpyAsync(eng.h_tok, eng.tok, TMAX * 4, cudaMemcpyDeviceToHost, eng.st));
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      eng.prof.collect();
      nd = ad.on ? d0 : pick_nd(*eng.h_ctl);
      if (ad.on) dcount[d0]++;
    } else {
      eng.h_tok[0] = y0;
    }
    eng.set_round(eng.R_main, N, prevT);
    eng.prof.reset();  // --profile は decode のラウンドだけを数える
    int pos = N;  // 次の検証の先頭の位置
    int rounds = 0, drafted = 0, accepted = 0;
    if (!a.quiet && rep == 0) { fprintf(stdout, "%s", vocab.decode(y0).c_str()); fflush(stdout); }
    bool stop = y0 == eos;
    while (!stop && (int)gen.size() < a.n) {
      const int T = nd + 1;
      for (int t = 1; t < T; t++) hist.push_back(eng.h_tok[t]);  // PLE はドラフトも含めた n-gram で引く
      eng.upload_ple(hist, pos, T);
      hist.resize(hist.size() - (T - 1));
      eng.prof_pos = pos;
      // 調べる用: SENKOU_TRACE=1 ならラウンドごとにドラフト、本体の argmax と logit、ドラフトの logit、採用を stderr に（rep 0 だけ）
      static const bool trace = getenv("SENKOU_TRACE") != nullptr;
      std::vector<int> drafts_used(eng.h_tok, eng.h_tok + T);
      if (ad.on) { eng.Kr = ad.choose(); dcount[eng.Kr]++; }  // このラウンドで作るドラフトの段数（ドラフトの前に、前のラウンドまでの採用から）
      const auto tr0 = std::chrono::steady_clock::now();
      eng.run_round(T, use_graph);
      SENKOU_CK(cudaStreamSynchronize(eng.st));
      eng.prof.collect();
      const Ctl& c = *eng.h_ctl;
      const bool skipped = eng.df_skip;
      if (dg.on) { dg.observe(c.n_out, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count(), nd, c.a); eng.df_skip = dg.skip(); }
      if (trace && rep == 0) {
        int zi_h[TMAX]; float zv_h[TMAX], dl_h[TMAX], lse_h[TMAX];
        SENKOU_CK(cudaMemcpy(zi_h, eng.zi, T * 4, cudaMemcpyDeviceToHost)); SENKOU_CK(cudaMemcpy(zv_h, eng.zv, T * 4, cudaMemcpyDeviceToHost));
        SENKOU_CK(cudaMemcpy(dl_h, eng.dlog, T * 4, cudaMemcpyDeviceToHost)); SENKOU_CK(cudaMemcpy(lse_h, eng.lse, T * 4, cudaMemcpyDeviceToHost));
        fprintf(stderr, "senkou-trace: pos %d T %d a %d |", pos, T, c.a);
        for (int i = 0; i < T; i++)
          fprintf(stderr, " [d%d %d z %d zv %.2f lse %.2f dl %.2f out %d]", i + 1, i + 1 < T ? drafts_used[i + 1] : -1, zi_h[i], zv_h[i], lse_h[i],
                  eng.o.head_approx ? dl_h[i] : 0.f, i < c.n_out ? c.out[i] : -1);
        fprintf(stderr, "\n");
      }
      rounds++; drafted += nd; accepted += c.a; ban_fb += c.ban_fb;
      int n_push = 0;
      for (int i = 0; i < c.n_out && (int)gen.size() < a.n; i++) {
        gen.push_back(c.out[i]); hist.push_back(c.out[i]); n_push++;
        if (!a.quiet && rep == 0) { fprintf(stdout, "%s", vocab.decode(c.out[i]).c_str()); fflush(stdout); }
        if (c.out[i] == eos) { stop = true; break; }
      }
      if (flog && n_push > 0) {  // M7: 書く行は実際に出したトークンの数だけ（--n や EOS で切った分は書かない）
        lrow.resize((size_t)n_push * eng.V);
        SENKOU_CK(cudaMemcpy(lrow.data(), eng.logits, (size_t)n_push * eng.V * 4, cudaMemcpyDeviceToHost));
        fwrite_or_die(lrow.data(), 4, lrow.size(), flog, "--dump-logits");
      }
      pos += c.n_out;
      if (ad.on) { ad.observe(nd, c.a); nd = eng.Kr; }
      else nd = eng.df ? (skipped ? std::min(eng.Kr, 1) : eng.df->pick(c)) : pick_nd(c);
    }
    auto t2 = std::chrono::steady_clock::now();
    if (dg.on && !a.quiet) fprintf(stderr, "senkou: dflash2 gate: %ld/%ld rounds without DFlash2 (rate DF %.3f, skip %.3f tok/ms)\n", dg.skip_rounds, dg.rounds, dg.rate_df(), dg.rate_skip());
    eng.df_skip = false;
    const double tp = std::chrono::duration<double>(t1 - t0).count(), td = std::chrono::duration<double>(t2 - t1).count();
    if (!a.quiet && rep == 0) fprintf(stdout, "\n");
    if (a.profile && rounds) {
      // ラウンドあたりの GPU 時間（成分ごと）と読むバイト。理論 = バイト / 240 GB/s（0001）
      double tms = 0, tb = 0;
      fprintf(stderr, "senkou profile (decode, per round; rounds %d, %.2f tok/round, wall %.3f ms/round excl. spin)\n", rounds,
              (double)(gen.size() - 1) / rounds, std::chrono::duration<double>(t2 - t1).count() * 1e3 / rounds - PROF_SPIN_NS * 1e-6);
      fprintf(stderr, "  %-14s %9s %9s %9s %9s %7s\n", "part", "ms", "MB", "ideal_ms", "c_ms", "calls");
      for (auto& kv : eng.prof.acc) {
        const double ms = kv.second / rounds, mb = eng.prof.bytes[kv.first] / rounds / 1e6, id = mb / 240.0;
        tms += ms; tb += mb;
        fprintf(stderr, "  %-14s %9.3f %9.1f %9.3f %9.3f %7.1f\n", kv.first.c_str(), ms, mb, id, ms - id, (double)eng.prof.calls[kv.first] / rounds);
      }
      fprintf(stderr, "  %-14s %9.3f %9.1f %9.3f %9.3f\n", "TOTAL", tms, tb, tb / 240.0, tms - tb / 240.0);
      for (auto& kv : eng.prof.nu_sum) fprintf(stderr, "  %s: union experts %.2f / layer\n", kv.first.c_str(), kv.second / eng.prof.nu_n[kv.first]);
    }
    if (a.dump_tokens) { fflush(stdout); printf("tokens:"); for (int v : gen) printf(" %d", v); printf("\n"); }
    fprintf(stderr, "senkou: rep %d prompt %d tok %.1f ms (%.1f tok/s) | gen %zu tok %.1f ms (%.2f tok/s) | rounds %d, accept %.2f/round (%d/%d drafts)",
            rep, N, tp * 1e3, N / tp, gen.size(), td * 1e3, (gen.size() - 1) / td, rounds, rounds ? (double)(accepted + rounds) / rounds : 0.0, accepted, drafted);
    if (pstart > 0) fprintf(stderr, " | pf batch %d tok %.1f ms (B %d, %s)", pstart, t_pf_batch * 1e3, a.pf_batch,
                            eng.pf_m9 ? "m9 fp16 tc" : eng.pf_fp16 ? (eng.pf_tc_gu ? "fp16, experts tc" : eng.pf_tc_dn ? "fp16, expert down tc" : "fp16") : "fp32");
    if (cfg.ban > 1) fprintf(stderr, " | ban fallback %d", ban_fb);
    if (ad.on) { fprintf(stderr, " | adapt"); for (int d = ad.dmin; d <= ad.dmax; d++) fprintf(stderr, " d%d %d", d, dcount[d]); fprintf(stderr, " q %.3f", ad.a / ad.t); }
    fprintf(stderr, "\n");
  }
  }  // 題材
  if (eng.head_check && cfg.head_approx > 0) {
    unsigned long long c[2];
    SENKOU_CK(cudaMemcpy(c, eng.hcnt, sizeof c, cudaMemcpyDeviceToHost));
    fprintf(stderr, "senkou: head-check K=%d: argmax agree %llu / %llu rows (%.4f)\n", cfg.head_approx, c[1], c[0], c[0] ? (double)c[1] / c[0] : 0.0);
  }
  if (eng.head_check && !eng.hck_K.empty()) {
    const int nK = (int)eng.hck_K.size();
    std::vector<unsigned long long> c(2 + 8 * nK);
    SENKOU_CK(cudaMemcpy(c.data(), eng.hcnt, c.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    for (int m = 0; m < 2; m++)
      for (int tab = 0; tab < 2; tab++)
        for (int ki = 0; ki < nK; ki++) {
          const unsigned long long* p = c.data() + 2 + 2 * ((m * 2 + tab) * nK + ki);
          if (!p[0]) continue;
          fprintf(stderr, "senkou: head-check-k %s %d-bit K=%d: argmax agree %llu / %llu rows (%.4f)\n", m ? "mtp " : "main", tab + 1, eng.hck_K[ki], p[1], p[0], (double)p[1] / p[0]);
        }
  }
  }  // 設定（--sweep）
  if (eng.pfp.on && !eng.pfp.acc.empty()) {
    double tot = 0; for (auto& kv : eng.pfp.acc) tot += kv.second;
    fprintf(stderr, "senkou pf-profile (batch prefill, all chunks and repeats; GPU ms):\n");
    for (auto& kv : eng.pfp.acc) fprintf(stderr, "  %-14s %10.2f ms %6.1f%% %7ld calls\n", kv.first.c_str(), kv.second, 100.0 * kv.second / tot, eng.pfp.calls[kv.first]);
    fprintf(stderr, "  %-14s %10.2f ms\n", "TOTAL", tot);
  }
  if (eng.hess) hess.write(eng.W.has_mtp && eng.Kd > 0);  // MTP の層は --draft ≥ 1 のときだけ通る
  fclose_or_die(flog, "--dump-logits");
  fclose_or_die(tf_f, "--tf-dump");
  if (eng.taps_f) fclose_or_die(eng.taps_f, "--dump-taps");
  if (tfm_f) fclose_or_die(tfm_f, "--tf-mtp");
  fclose_or_die(router_f, "SENKOU_DUMP_ROUTER");
  return 0;
}
