// 0061: 較正（外部の GPTQ 較正スクリプト（未同梱））の補助。GGUF のテンソルを ggml の式（ref_dequant_row）で fp32 に戻して stdout へ流す、
// 指紋（calfile.hpp）を出す、.senkoucal を CPU の式で照合する。
//   senkou_cal fp   GGUF                       → 指紋（16 進）
//   senkou_cal info GGUF NAME                  → "type K rows"
//   senkou_cal list GGUF                       → "name type K rows"（全テンソル）
//   senkou_cal deq  GGUF NAME [R0 NR]          → 行 [R0, R0 + NR) の fp32（行優先）を stdout へ
//   senkou_cal check CAL GGUF [MTP_GGUF]       → 指紋（不一致は失敗）、各テンソルの行 0 の和（chk）と CPU の式の値、全行の有限性
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
#include "quants.cuh"
#include "gguf.hpp"
#include "calfile.hpp"

using namespace senkou;

static int64_t rows_of(const gguf::Tensor& t) { return t.ne[1] * t.ne[2] * t.ne[3]; }
// Codex2 #6: 符号なしの 10 進だけ（"-1"、"1x"、空、桁あふれは弾く）
static bool parse_u64(const char* s, uint64_t& v) {
  if (!s || !*s) return false;
  v = 0;
  for (const char* p = s; *p; p++) {
    if (*p < '0' || *p > '9') return false;
    if (__builtin_mul_overflow(v, (uint64_t)10, &v) || __builtin_add_overflow(v, (uint64_t)(*p - '0'), &v)) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: senkou_cal fp|info|list|deq|check ...\n"); return 1; }
  const std::string cmd = argv[1];
  if (cmd == "fp") {
    gguf::File f; gguf::open_split(f, argv[2]);
    printf("%016llx\n", (unsigned long long)cal::fingerprint(f.shards));
    return 0;
  }
  if (cmd == "list") {
    gguf::File f; gguf::open_split(f, argv[2]);
    for (auto& kv : f.tensors) printf("%s %s %lld %lld\n", kv.first.c_str(), gguf::type_name(kv.second.type), (long long)kv.second.ne[0], (long long)rows_of(kv.second));
    return 0;
  }
  if (cmd == "info" && argc >= 4) {
    gguf::File f; gguf::open_split(f, argv[2]);
    const gguf::Tensor& t = f.t(argv[3]);
    printf("%s %lld %lld\n", gguf::type_name(t.type), (long long)t.ne[0], (long long)rows_of(t));
    return 0;
  }
  if (cmd == "deq" && argc >= 4) {
    gguf::File f; gguf::open_split(f, argv[2]);
    const gguf::Tensor& t = f.t(argv[3]);
    const int64_t rows = rows_of(t), K = t.ne[0];
    uint64_t ur0 = 0, unr = (uint64_t)rows;
    if (argc >= 6 && (!parse_u64(argv[4], ur0) || !parse_u64(argv[5], unr))) { fprintf(stderr, "senkou_cal: R0 / NR must be unsigned integers\n"); return 1; }
    if (rows < 1 || unr < 1 || ur0 > (uint64_t)rows || unr > (uint64_t)rows - ur0) { fprintf(stderr, "senkou_cal: rows out of range\n"); return 1; }
    const int64_t r0 = (int64_t)ur0, nr = (int64_t)unr;
    const size_t rb = ggml_row_bytes(t.type, K);
    const int64_t CH = std::max<int64_t>(1, ((int64_t)64 << 20) / (K * 4));  // 64 MB ずつ
    std::vector<float> a((size_t)CH * K), b((size_t)CH * K);
    const int nth = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::thread writer;
    for (int64_t c0 = 0; c0 < nr; c0 += CH) {
      const int64_t n = std::min(CH, nr - c0);
      std::vector<std::thread> th;
      for (int k = 0; k < nth; k++)
        th.emplace_back([&, k]() {
          for (int64_t r = n * k / nth; r < n * (k + 1) / nth; r++) ref_dequant_row(t.type, t.data + (size_t)(r0 + c0 + r) * rb, K, a.data() + (size_t)r * K);
        });
      for (auto& x : th) x.join();
      if (writer.joinable()) writer.join();
      std::swap(a, b);
      writer = std::thread([&b, n, K]() {
        if (fwrite(b.data(), 4, (size_t)n * K, stdout) != (size_t)n * K) { fprintf(stderr, "senkou_cal: write failed\n"); exit(1); }
      });
    }
    if (writer.joinable()) writer.join();
    fflush(stdout);
    return 0;
  }
  if (cmd == "check" && argc >= 4) {
    cal::File c; c.open(argv[2]);
    gguf::File f, fm; gguf::open_split(f, argv[3]);
    const bool has_m = argc >= 5;
    if (has_m) gguf::open_split(fm, argv[4]);
    const uint64_t fp = cal::fingerprint(f.shards), fpm = has_m ? cal::fingerprint(fm.shards) : 0;
    printf("fingerprint model %016llx (cal %016llx) %s\n", (unsigned long long)fp, (unsigned long long)c.h.fp_model, fp == c.h.fp_model ? "OK" : "MISMATCH");
    if (has_m) printf("fingerprint mtp   %016llx (cal %016llx) %s\n", (unsigned long long)fpm, (unsigned long long)c.h.fp_mtp, fpm == c.h.fp_mtp ? "OK" : "MISMATCH");
    printf("note: %.200s\n", c.h.note);
    // Codex2 #9: 指紋の不一致は失敗（形が合っても別のファイルの値かもしれない）。MTP の指紋は src 1 の項目があり MTP を渡したときだけ
    bool any_m = false, any_t = false; for (const cal::Entry& e : c.ent) { any_m = any_m || e.src == 1; any_t = any_t || e.src == 0; }
    int bad = 0;
    if (any_t && fp != c.h.fp_model) { bad++; printf("BAD fingerprint model\n"); }
    if (any_m && has_m && fpm != c.h.fp_mtp) { bad++; printf("BAD fingerprint mtp\n"); }
    if (any_m && !has_m) printf("note: the MTP entries (src 1) are not checked against a GGUF (no MTP_GGUF given)\n");
    size_t tot = 0;
    const int nth = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (const cal::Entry& e : c.ent) {
      const gguf::File& g = e.src ? fm : f;
      const gguf::Tensor* t = (e.src && !has_m) ? nullptr : g.find(e.name);
      std::vector<float> y(e.K);
      soa_dequant_row(e.fmt, c.q(e), c.aux(e), c.d(e), e.K, e.q_rs, e.aux_rs, e.d_rs, 0, y.data());
      double s = 0; for (float v : y) s += v;
      // Codex2 #9: 全行が有限か（d と行の値。前は 64 行ほどの抜き取りだった）。スレッドに行を分ける
      std::vector<int64_t> nonfin(nth, 0);
      {
        std::vector<std::thread> th;
        for (int k = 0; k < nth; k++)
          th.emplace_back([&, k]() {
            std::vector<float> z(e.K);
            for (int64_t r = e.nr * k / nth; r < e.nr * (k + 1) / nth; r++) {
              soa_dequant_row(e.fmt, c.q(e), c.aux(e), c.d(e), e.K, e.q_rs, e.aux_rs, e.d_rs, r, z.data());
              for (float v : z) if (!std::isfinite(v)) { nonfin[k]++; break; }
            }
          });
        for (auto& x : th) x.join();
      }
      int64_t nf = 0; for (int64_t v : nonfin) nf += v;
      const bool fin = nf == 0;
      const bool shape = t && t->ne[0] == e.K && e.r0 <= rows_of(*t) && e.nr <= rows_of(*t) - e.r0;
      // Codex2 #8: 和と chk の両方が有限であること（Inf ≤ Inf で通さない）
      const bool sum_ok = cal::chk_ok(s, e.chk);
      const bool ok = fin && sum_ok && (shape || (e.src && !has_m));
      if (!ok) { bad++; printf("BAD %s src %d fmt %s K %d rows %lld chk %g cpu %g nonfinite_rows %lld shape %d\n", e.name, e.src, fmt_name(e.fmt), e.K, (long long)e.nr, e.chk, s, (long long)nf, shape); }
      tot += (size_t)e.nr * (e.q_rs + e.aux_rs + 2 * e.d_rs);
    }
    printf("%zu tensors, %.3f GiB, %d bad\n", c.ent.size(), tot / 1073741824.0, bad);
    return bad ? 2 : 0;
  }
  fprintf(stderr, "senkou_cal: unknown command\n");
  return 1;
}
