// senkou の採用（k_accept）と MTP の連鎖の選び（k_select）。senkou.cu と senkou_test.cu（M5）から使う
#pragma once
#include "model.hpp"

namespace senkou {
// ---------------------------------------------------------------- 採用（1 ブロック）
struct Ctl {
  int a;               // 採用したドラフトの数
  int n_out;           // このラウンドで確定したトークンの数（= a + 1）
  int out[TMAX];       // d1..da, z_a
  float conf[TMAX];    // ドラフト d'_{j+1} の確率（MTP の softmax の最大）
  float cum[TMAX];     // M5: conf[0..j] の積
  int ban_fb;          // M7: --ban-ngram で候補 NCAND 個がすべて禁止され、argmax（候補の先頭）に戻した回数（このラウンド）
};
// M5 --vgate: MTP の連鎖の段 j の確信度（単段 conf か累積 cum）がしきい値を下回ったら、次の段からを CUDA Graph の IF ノードで飛ばす
struct GateC { cudaGraphConditionalHandle h; float thr; int cum; int on; };
struct AcceptArgs {
  int T, Kd;           // 検証の幅、ドラフトの段数
  Round* Rm; Round* Ru; Round* Rc;  // 本体、MTP の組の通し、MTP の連鎖（Kd − 1 個）
  int* tok;            // [TMAX] 本体の入力（tok[0] = y0、tok[1..] = ドラフト）。次のラウンドの入力をここに書く
  const int* zi;       // [T] 本体の argmax
  const float* zv;     // [T] その logit
  const int* cand;     // [T][NCAND]（--ban-ngram のときだけ）
  const float* logits; int V;
  const float* dlog;   // [T] ドラフトの logit（近似の出力層のとき。null なら logits から）
  float epsd[TMAX];    // 緩い採用の幅（ドラフトの深さ i ごと。0 = 厳密。M4: --eps-list）
  float eps_sum;       // 1 ラウンドで緩く受け入れた差（zv − logit）の和の上限（0 = 上限なし。M4: --eps-sum）
  const int* np;       // プロンプトの長さ（GPU。M4: --eps-copy）
  int copy_n;          // 緩く受け入れるドラフト d と直前 copy_n − 1 個が、プロンプトの中の copy_n-gram と同じなら緩く受け入れない（0 = なし）
  int rep_w, rep_n;    // M5: d と直前 rep_n − 1 個が、生成した本文の直近 rep_w 位置の rep_n-gram と同じなら緩く受け入れない（0 = なし）
  const float* lse;    // M5: [T] 本体の logsumexp（近似の出力層では候補の中で）。null なら pmin を見ない
  float pmin_log;      // M5 --eps-pmin: 緩く受け入れるドラフトの log p の下限（logit − lse。-inf = なし）
  int ban_n;           // N-gram の繰り返しの禁止（0 = なし）
  int* hist;           // [ctx] 位置ごとのトークン
  const uint8_t* ctrl; // [V] 制御トークン（EOS など）なら 1。緩い採用では受け入れない（null なら制限なし。3B）
  int* mtp_tok;        // [TMAX] MTP の組のトークン
  int* sel_row;        // MTP の組の通しのうち、連鎖を始める行（= a）
  Ctl* ctl;
};
// ---- --ban-ngram の判定（ブロック全体で呼ぶ。M7: 履歴の打ち切りをやめ、調べたいトークンごとに全履歴から判定する）
// 位置 q の次に置くトークン x が禁止 ⇔ ある s（N1 ≤ s ≤ q）で hist[s − N1..s − 1] == hist[q − N1 + 1..q] かつ hist[s] == x（N1 = ban_n − 1）。
// toks[0..ntok) のうち禁止のものをビットで返す（全スレッドに同じ値）。sh は 1 個の共有メモリの作業域
__device__ __forceinline__ unsigned ban_mask_block(const int* __restrict__ hist, int q, int ban_n, const int* toks, int ntok, unsigned* sh) {
  if (threadIdx.x == 0) *sh = 0u;
  __syncthreads();
  const int N1 = ban_n - 1;
  unsigned m = 0u;
  if (ban_n > 1 && q - N1 + 1 >= 0)
    for (int s = N1 + threadIdx.x; s <= q; s += blockDim.x) {
      bool mt = true;
      for (int j = 0; j < N1 && mt; j++) mt = hist[s - N1 + j] == hist[q - N1 + 1 + j];
      if (mt) { const int h = hist[s]; for (int k = 0; k < ntok; k++) if (toks[k] == h) m |= 1u << k; }
    }
  m = __reduce_or_sync(0xffffffffu, m);
  if ((threadIdx.x & 31) == 0 && m) atomicOr(sh, m);
  __syncthreads();
  const unsigned r = *sh;
  __syncthreads();
  return r;
}
// 候補 c[0..NCAND)（c[0] = argmax）のうち、禁止でなく、先頭以外なら制御トークンでもない最初のもの。すべて駄目なら c[0]（*fb = 1）
__device__ __forceinline__ int ban_pick(const int* c, unsigned mask, const uint8_t* ctrl, int* fb) {
  for (int k = 0; k < NCAND; k++) {
    // 禁止の置き換えに制御トークン（EOS など）は選ばない（3B: プロンプトの言い回しをなぞると次の語が禁止され、次点の EOS で文の途中で止まっていた）
    if (k > 0 && ctrl && ctrl[c[k]]) continue;
    if (!((mask >> k) & 1u)) { *fb = 0; return c[k]; }
  }
  *fb = 1;
  return c[0];
}
__global__ void __launch_bounds__(256) k_accept(AcceptArgs A) {
  __shared__ unsigned s_ban;
  __shared__ int s_tok[NCAND + 1];
  const int tid = threadIdx.x;
  const int n = A.Rm->p0;
  const bool ban = A.ban_n > 1 && A.cand;
  float reg = 0.f;  // このラウンドで緩く受け入れた差の和（スレッド 0 だけが使う）
  int nfb = 0;      // スレッド 0 だけが使う
  for (int i = 0; i < A.T; i++) {
    const int q = n + i;
    const int d = i < A.T - 1 ? A.tok[i + 1] : -1;
    // 行 i の選択（禁止なら次の候補）。ドラフト d も同じ文脈で禁止かを調べ、緩い採用で禁止のトークンを通さない（M7）
    int z = A.zi[i];
    bool d_banned = false;
    if (ban) {
      if (tid <= NCAND) s_tok[tid] = tid < NCAND ? A.cand[(size_t)i * NCAND + tid] : d;
      __syncthreads();
      const unsigned m = ban_mask_block(A.hist, q, A.ban_n, s_tok, NCAND + (d >= 0 ? 1 : 0), &s_ban);
      int fb = 0;
      z = ban_pick(s_tok, m, A.ctrl, &fb);
      nfb += fb;
      d_banned = d >= 0 && ((m >> NCAND) & 1u);
    }
    // M4: プロンプトの写し。ドラフト d（= tok[i + 1]）が hist[q − K + 1..q] に続く形でプロンプトにあるか（K = copy_n − 1）
    bool copy_hit = false;
    if (A.copy_n > 1 && A.np) {
      const int K = A.copy_n - 1, np = *A.np;
      int f = 0;
      if (d >= 0 && q - K + 1 >= 0)
        for (int e = K - 1 + tid; e + 1 < np; e += blockDim.x) {  // e: プロンプトの中の文脈の終わり、e + 1 が d の位置
          bool m = A.hist[e + 1] == d;
          for (int j = 0; j < K && m; j++) m = A.hist[e - K + 1 + j] == A.hist[q - K + 1 + j];
          f |= m;
        }
      copy_hit = __syncthreads_or(f) != 0;  // M7: 共有メモリへの書き込み競合をやめ、ブロック全体の OR で
    }
    // M5: 生成した本文の繰り返し。(hist[q − K + 1..q], d) が、本文（プロンプトの後）の直近 rep_w 位置で終わる rep_n-gram と同じか（K = rep_n − 1）
    bool rep_hit = false;
    if (A.rep_w > 0 && A.np) {
      const int K = A.rep_n - 1, np = *A.np;
      const int lo = max(np + K, q + 1 - A.rep_w);  // s: 一致を調べる n-gram の終わり（hist[s − K..s] はすべて本文）
      int f = 0;
      if (d >= 0)
        for (int s = lo + tid; s <= q; s += blockDim.x) {
          bool m = A.hist[s] == d;
          for (int j = 0; j < K && m; j++) m = A.hist[s - K + j] == A.hist[q - K + 1 + j];
          f |= m;
        }
      rep_hit = __syncthreads_or(f) != 0;
    }
    int stop = 0;
    if (tid == 0) {
      const bool last = i == A.T - 1;
      bool ok = !last && d == z;
      if (!last && !ok && A.epsd[i] > 0.f && !d_banned && !(A.ctrl && A.ctrl[d]) && !copy_hit && !rep_hit) {
        const float gap = fmaxf(A.zv[i] - (A.dlog ? A.dlog[i] : A.logits[(size_t)i * A.V + d]), 0.f);
        const float dl = A.zv[i] - gap;
        if (gap <= A.epsd[i] && (A.eps_sum <= 0.f || reg + gap <= A.eps_sum) && !(A.lse && dl - A.lse[i] < A.pmin_log)) { ok = true; reg += gap; }
      }
      if (ok) {
        A.ctl->out[i] = d; A.hist[n + i + 1] = d; A.mtp_tok[i] = d;
      } else {
        A.ctl->out[i] = z; A.hist[n + i + 1] = z; A.mtp_tok[i] = z; stop = 1;
        A.ctl->a = i; A.ctl->n_out = i + 1;
        A.tok[0] = z;
      }
    }
    if (__syncthreads_or(stop)) break;  // hist[n + i + 1] の書き込みもここで全スレッドに見える
  }
  if (tid == 0) {
    const int a = A.ctl->a;
    A.ctl->ban_fb = nfb;
    for (int i = a + 1; i < A.T; i++) A.mtp_tok[i] = A.zi[i];
    *A.sel_row = a;
    A.Rm->p0 = n + a + 1; A.Rm->n_pend = a + 1;
    A.Ru->p0 = n + 1; A.Ru->n_pend = 0;
    for (int j = 1; j < A.Kd; j++) { A.Rc[j - 1].p0 = n + a + 1 + j; A.Rc[j - 1].n_pend = 0; }
  }
}
// M7: 生成の先頭トークン（prefill の最後の行の argmax）にも --ban-ngram を当てる。位置 q の次を cand[0..NCAND) から選び *out に。
// 全部禁止なら cand[0]（*fb_cnt に 1 を足す）
__global__ void __launch_bounds__(256) k_ban_first(const int* __restrict__ hist, int q, int ban_n, const int* __restrict__ cand,
                                                   const uint8_t* __restrict__ ctrl, int* __restrict__ out, int* __restrict__ fb_cnt) {
  __shared__ unsigned s_ban;
  __shared__ int s_tok[NCAND];
  if (threadIdx.x < NCAND) s_tok[threadIdx.x] = cand[threadIdx.x];
  __syncthreads();
  const unsigned m = ban_mask_block(hist, q, ban_n, s_tok, NCAND, &s_ban);
  if (threadIdx.x == 0) { int fb = 0; *out = ban_pick(s_tok, m, ctrl, &fb); if (fb_cnt) *fb_cnt += fb; }
}
// MTP の連鎖: 行 row の h とドラフトを次の段の入力へ（出力層は選んだ行だけで計算してあるので、amax などは 0 番）
__global__ void k_select(const float* __restrict__ mres, const int* __restrict__ row_ptr, int row_const, float* __restrict__ hchain,
                         const int* __restrict__ amax, const float* __restrict__ amv, const float* __restrict__ lse,
                         int* __restrict__ tok_dst, Ctl* ctl, int j, GateC g = GateC{}) {
  const int row = row_ptr ? *row_ptr : row_const;
  for (int i = threadIdx.x; i < HCD; i += blockDim.x) hchain[i] = mres[(size_t)row * HCD + i];
  if (threadIdx.x == 0) {
    *tok_dst = amax[0];
    const float c = expf(amv[0] - lse[0]);
    const float cu = (j > 0 ? ctl->cum[j - 1] : 1.f) * c;
    ctl->conf[j] = c; ctl->cum[j] = cu;
    if (g.on) cudaGraphSetConditional(g.h, (g.cum ? cu : c) >= g.thr ? 1u : 0u);
  }
}

}  // namespace senkou
