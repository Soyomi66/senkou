// senkou の CLI の部品（--preset の展開）。senkou.cu と単体テスト（senkou_test.cu）で同じものを使う
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace senkou {

// M7 --preset: 組の引数を先頭に展開する（後ろの個別のフラグが上書き）。ja100 / fast の値は実験 0056
inline std::vector<std::string> preset_args(const std::string& name, bool hf_dir) {
#ifdef SENKOU_ARCH_35B
  // 0060: RadixArk の NVFP4（HF のフォルダ）。dense が BF16 なので、exact のラウンドの重さ（--adapt-cost。exact の draft 1..4 の 19 題の
  // ms/round）が違い、ja100 は dense を Q8_0 にして（--dense-q8）eps 3（0059 の eps 5 のままだと p<0.01 19.3/1k）。fast は 0059 と同じ組。
  // 値は実験 0060 の計測
  if (hf_dir) {
    std::vector<std::string> j = {"--dense-q8", "--hc-q4", "--mtp-q4", "--moe-merge", "--draft", "1",
                                  "--eps", "3", "--eps-pmin", "0.0248", "--eps-copy", "3", "--eps-rep", "40", "--eps-rep-n", "2",
                                  "--ban-ngram", "6", "--head-approx", "256", "--draft-head-approx", "128"};
    if (name == "exact") return {"--exact", "--draft", "4", "--draft-head-approx", "64", "--adapt-draft", "--adapt-cost", "45.50,49.08,53.36,57.23"};
    if (name == "ja100") return j;
    if (name == "fast") { j[0] = "--dense-q4"; j[7] = "5"; return j; }
    // 0067 wave4: std 段（SGLang の精度以下で速い段。値は 0064〜0066、KV の fp16 は 0067 wave4）
    if (name == "std") return {"--dense-q8", "--mtp-q4", "--moe-merge", "--head-approx", "256", "--draft-head-approx", "128", "--pf-fp16",
                               "--draft", "1", "--eps", "0", "--pf-chunk", "8192", "--kv-fp16"};
  }
  // 0069: GGUF（Unsloth の各グレード）の std 段。dense は量子化済み（Q8_0 / Q5_K / Q6_K）なので --dense-q8 は付けない（本体が BF16 の
  // グレード（BF16）は後ろに --dense-q8 を書けば足せる）。残りは NVFP4 の std と同じ（--mtp-q4、prefill の fp16、KV の fp16、ドラフト 1 段 eps 0）
  if (name == "std") return {"--mtp-q4", "--moe-merge", "--head-approx", "256", "--draft-head-approx", "128", "--pf-fp16",
                             "--draft", "1", "--eps", "0", "--pf-chunk", "8192", "--kv-fp16"};
  // 0059（Qwen4-35B-A3B）: 125B の組をそのまま使うと品質が崩れる。--router-q8 は ja-advice を簡体字混じりにし（簡体字 3 → 30）、
  // --moe-topp 0.65 は eps 0 でも teacher forcing の p<0.01 を 2.3 → 100/1k にした。--dense-q4 は 14.6、--hc-q4 は 8.3 を足す。
  // ドラフトは 1 段が最速（深さ 2 以降の採用が 125B の約半分）。値は実験 0059 の計測
  const std::vector<std::string> ja100 = {"--hc-q4", "--mtp-q4", "--moe-merge", "--draft", "1",
                                          "--eps", "5", "--eps-pmin", "0.0248", "--eps-copy", "3", "--eps-rep", "40", "--eps-rep-n", "2",
                                          "--ban-ngram", "6", "--head-approx", "256", "--draft-head-approx", "128"};
  if (name == "exact") return {"--exact", "--draft", "4", "--draft-head-approx", "64", "--adapt-draft", "--adapt-cost", "18.87,21.80,24.33,27.81"};
  if (name == "ja100") return ja100;
  if (name == "fast") { std::vector<std::string> v = ja100; v.insert(v.begin(), "--dense-q4"); return v; }
#else
  (void)hf_dir;
  const std::vector<std::string> ja100 = {"--dense-q4", "--hc-q4", "--router-q8", "--exp-down-q4", "--mtp-q4", "--moe-merge", "--draft", "3",
                                          "--eps", "5", "--eps-pmin", "0.0248", "--eps-copy", "3", "--eps-rep", "40", "--eps-rep-n", "2",
                                          "--ban-ngram", "6", "--head-approx", "256", "--draft-head-approx", "128", "--moe-topp", "0.65", "--moe-mink", "4"};
  // M8A: exact はドラフトの深さを 1..4 からラウンドごとに選ぶ（--adapt-draft。出力は変わらない。コストは exact の draft 1..4 の実測 ms/round。
  // 18 題 + code の 2 回平均で 8 題 +0.5%、15 題 +1.2%、code +3.3%。M8A の計測）
  if (name == "exact") return {"--exact", "--draft", "4", "--draft-head-approx", "64", "--adapt-draft", "--adapt-cost", "35.99,41.72,46.21,53.88"};
  if (name == "ja100") return ja100;
  if (name == "fast") { std::vector<std::string> v = ja100; v.insert(v.end(), {"--eps", "4", "--eps-pmin", "0"}); return v; }
#endif
  fprintf(stderr, "senkou: --preset %s: unknown (exact | ja100 | fast | std)\n", name.c_str());
  exit(1);
}
// args（argv[1..] の並び）の --preset を展開して先頭に置き、残りをその後ろに（後ろの個別のフラグが上書き）。hf_dir: --model が HF のフォルダ
inline std::vector<std::string> expand_preset_list(const std::vector<std::string>& args, bool hf_dir) {
  std::vector<std::string> pre, rest;
  for (size_t i = 0; i < args.size(); i++) {
    if (args[i] == "--preset") {
      if (i + 1 >= args.size()) { fprintf(stderr, "senkou: --preset needs a name (exact | ja100 | fast | std)\n"); exit(1); }
      const std::vector<std::string> v = preset_args(args[++i], hf_dir);
      pre.insert(pre.end(), v.begin(), v.end());
    } else rest.push_back(args[i]);
  }
  pre.insert(pre.end(), rest.begin(), rest.end());
  return pre;
}
// Codex #13: --model の値（最後のもの。無ければ空）。preset の展開より前に、アーキテクチャの切り替え（execv）を決めるのに使う
inline std::string model_arg(int argc, char** argv) {
  std::string m;
  for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == "--model") m = argv[i + 1];
  return m;
}

}  // namespace senkou
