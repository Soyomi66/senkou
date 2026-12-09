<div align="center">

# ⚡ Senkou (閃光)

**Qwen4-35B-A3B（と Qwen3.8-Flash-Next 125B）向けに、ゼロから書いた単一バイナリの C++/CUDA 推論エンジン。<br>NVIDIA DGX Spark（GB10、128 GB ユニファイドメモリ）での単一ストリームの decode 速度に合わせて調整しています。**

[English](README.md) | **日本語** | [中文](README.zh.md)

[![CUDA 13](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)](#ビルドの詳細)
[![Blackwell sm_121](https://img.shields.io/badge/Blackwell-sm__121%20%28GB10%29-76B900)](#ビルドの詳細)
[![Runtime deps: CUDA toolkit only](https://img.shields.io/badge/runtime%20deps-CUDA%20toolkit%20only-2ea44f)](#特徴)
[![1M context](https://img.shields.io/badge/context-1M%20tokens-f7b500)](#ベンチマーク)
[![OpenAI / Anthropic API](https://img.shields.io/badge/API-OpenAI%20%2F%20Anthropic-412991)](#3-起動して問い合わせる)
[![MIT License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

## ハイライト

- 🚀 **単一ストリームで SGLang の 2.8 倍**（同じ NVFP4 の重み）: 日本語 **100.1 対 35.6 tok/s**、コード **139.4 対 49.9 tok/s**。
- 📈 **測ったすべての負荷で速い**: 同時 4 / 8 / 16 リクエストでも、8K〜512K の最初のトークンまでの時間（TTFT）でも上回ります。
- 📚 **1M トークンのプロンプトを 1 スロットで処理**: TTFT 276.76 s。SGLang は約 560K トークンでメモリ不足になりました。
- 🎯 **参照にもより近い**: 1k トークンあたりの argmax 不一致が 57.8 対 89.7（NVFP4 の `--preset exact` で採点）。
- 🧩 **公開されている重みをそのまま読む**: RadixArk NVFP4、公式 FP8 / BF16、Unsloth の GGUF 13 グレード。PyTorch も事前変換も不要です。

<p align="center">
  <img src="assets/bench-sglang.svg" alt="DGX Spark での Senkou と SGLang の比較: 単一ストリーム 日本語 100.1 対 35.6 tok/s、コード 139.4 対 49.9 tok/s。同時 4/8/16 で 186.9/283.7/389.4 対 123.1/206.3/326.7 tok/s。TTFT 128K/256K/512K で 28.63/60.33/125.98 s 対 31.81/69.83/162.12 s。1M は 276.76 s、SGLang はメモリ不足" width="100%">
</p>

## 目次

- [特徴](#特徴)
- [ベンチマーク](#ベンチマーク)
- [クイックスタート](#クイックスタート)
- [対応モデル](#対応モデル)
- [プリセット: `exact` と `std`](#プリセット-exact-と-std)
- [CLI の使い方とテスト](#cli-の使い方とテスト)
- [注意事項とライセンス](#注意事項とライセンス)

## 特徴

- **実行時の依存は CUDA ツールキット（cuBLAS）だけ**。PyTorch は使わず、エンジンに Python は入っていません。HTTP サーバーは標準ライブラリだけで書いた Python 3.10+ のファイル 1 つです。
- **公開されている重みをそのまま読む**: GGUF（Unsloth）と Hugging Face の safetensors フォルダ（RadixArk NVFP4、公式 FP8 / BF16）を直接読み込みます。事前の変換は要りません。
- **モデルのグラフ全体を自前のカーネルで実装**: Gated DeltaNet（線形 attention）層、学習済みインデクサを使う QSA 疎 attention、Hyper-Connections（複数ストリームの残差混合）、PLE（層ごとの n-gram 埋め込み）の表はホストメモリに置き（mmap）、GPU の計算中に CPU で集める、gate/up を融合した MoE カーネル、decode 1 ラウンドにつき CUDA Graph 1 つ。
- **ハイブリッドの投機的デコード**: モデル内蔵の MTP ヘッドが深さ 1 を、**DFlash2** のブロックドラフトモデル（`RadixArk/Qwen4-35B-A3B-Dflash2`）が深さ 2..K を下書きし、実行時のゲートがリクエストごとに速いほうを選びます。検証は厳密（greedy の受理）なので、投機によって `--preset exact` の出力が変わることはありません。
- **最大 1M トークンの長い文脈**を 1 スロットで扱えます（`--long-ctx 1048576`）。その間もほかのスロットは通常のリクエストを処理します。
- **OpenAI / Anthropic 互換の HTTP サーバー**（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、ストリーミング、ツール呼び出し、thinking のオン/オフ）。最大 16 リクエストの continuous batching、RAM と SSD のプレフィックスキャッシュ。

## ベンチマーク

> [!NOTE]
> **計測条件（DGX Spark / GB10、128 GB）**: 数値はすべて DGX Spark 1 台での 1 回の計測です（負荷時の SM クロック ≈ 2.40 GHz）。thinking はオフ、greedy（temperature 0）。「tok/s」は最初のトークン以降の decode 速度です。プロンプトは日本語の文章（CLI は 18 題、HTTP は 6 題）、コード（2 題）、英語・エージェント風のもので、生成長は 256 トークン（CLI）または 512 トークン（HTTP）。速度の数値は `--preset std` です。何が変わるかは[プリセット](#プリセット-exact-と-std)を参照してください。

### Senkou 対 SGLang（同じ NVFP4 の重み、同じマシン、HTTP）

SGLang `0.5.24.dev1`（`lmsysorg/sglang:qwen4` イメージ）を DGX Spark × NVFP4 の cookbook の設定で動かしました。MTP（NEXTN）の投機的デコードも含み、試した設定のうち最良の値を載せています。senkou はすべてを 1 つのサーバープロセスで計測しました。

| 指標 | SGLang | senkou（`std` + DFlash2） | 倍率 |
|---|---:|---:|---:|
| 単一ストリーム、日本語（tok/s） | 35.6 | **100.1** | **2.81×** |
| 単一ストリーム、コード（tok/s） | 49.9 | **139.4** | **2.79×** |
| 同時 4、合計（tok/s） | 123.1 | **186.9** | **1.52×** |
| 同時 8、合計 | 206.3 | **283.7** | **1.38×** |
| 同時 16、合計 | 326.7 | **389.4** | **1.19×** |
| TTFT 8K | 2.44 s | **1.78 s** | **1.37×** |
| TTFT 32K | 8.04 s | **7.21 s** | **1.12×** |
| TTFT 128K | 31.81 s | **28.63 s** | **1.11×** |
| TTFT 256K | 69.83 s | **60.33 s** | **1.16×** |
| TTFT 512K | 162.12 s | **125.98 s** | **1.29×** |
| TTFT 1M | 約 560K トークンでメモリ不足 | **276.76 s** | — |

倍率は tok/s では senkou ÷ SGLang、TTFT では SGLang ÷ senkou です。

同じ日本語 15 題での精度（NVFP4 の `--preset exact` で採点、1k トークンあたり）: MTP なしの SGLang は argmax 不一致 89.7、p < 0.01 のトークン 1.3。senkou の `std` + DFlash2 は 57.8 / 0.3。

### Qwen4-35B-A3B の 5 種類の重み（`--preset std --dflash2`）

<p align="center">
  <img src="assets/bench-models.svg" alt="Qwen4-35B-A3B の 5 種類の重み（--preset std --dflash2、CLI）: decode tok/s 日本語/コードは NVFP4 87.0/110.1、FP8 75.3/110.6、BF16 44.0/60.3、UD-IQ4_XS 99.6/157.4、UD-Q5_K_M 83.5/134.9。GPU 上の重み 21.6/35.5/64.6/19.4/25.3 GiB。1k トークンあたりの BF16 argmax 不一致 121.4/71.7/59.1/119.9/84.2" width="100%">
</p>

| | RadixArk NVFP4 | 公式 FP8 | 公式 BF16 | Unsloth UD-IQ4_XS | Unsloth UD-Q5_K_M |
|---|---|---|---|---|---|
| GPU 上の重み（exact / std） | 23.9 / 21.6 GiB | 37.1 / 35.5 GiB | 66.9 / 64.6 GiB | 19.5 / 19.4 GiB | 25.5 / 25.3 GiB |
| CLI `exact`（MTP のみ）、日本語 / コード | 42.4 / 50.1 | 41.4 / 61.0 | 27.7 / 40.6 | 80.4 / 98.8 | 68.8 / 105.5 |
| CLI `std` + DFlash2、日本語 / コード / 英語 / エージェント | 87.0 / 110.1 / 111.3 / 112.1 | 75.3 / 110.6 / 94.9 / 102.6 | 44.0 / 60.3 / 49.4 / 51.4 | 99.6 / 157.4 / 121.3 / 132.4 | 83.5 / 134.9 / 105.4 / 118.2 |
| HTTP 単一ストリーム、日本語 / コード | 100.1 / 139.4 | 74.4 / 115.7 | — | 96.8 / 154.4 | 85.7 / 123.3 |
| HTTP 合計、同時 4 / 8 / 16 | 187 / 281 / 389 | 122 / 171 / 251 | — | 153（4 のみ） | 118（4 のみ） |
| TTFT 8K / 32K | 1.78 / 7.21 s | 2.0–2.4 / 8.2 s | — | 1.90 / 7.47 s | 2.15 / 8.08 s |
| TTFT 128K / 256K / 512K / 1M | 28.6 / 60.3 / 126.0 / 276.8 s | 42.7 / 73.1 / 148.5 / 316.1 s | — | — | — |

HTTP の数値は、`--preset std --dflash2 DIR --ban-ngram 0 --max-batch 16 --ctx 16384 --long-ctx 1048576` で起動した 1 つのサーバープロセスで測りました（GGUF は `--max-batch 4 --ctx 16384 --long-ctx 65536`）。FP8 の 8K TTFT はウォームアップ後の値です（起動直後の最初のリクエストは 9.5 s）。

**重みの選び方**

| 目的 | 選ぶ重み |
|---|---|
| 同時リクエストと長い文脈（1M まで計測済み） | **RadixArk NVFP4** |
| BF16 に最も近い出力 | **公式 FP8** |
| 速度・サイズ・精度のバランス | **Unsloth UD-Q5_K_M** |
| 最速の単一ストリーム（CLI と HTTP のコード） | **Unsloth UD-IQ4_XS** |
| 基準 | **公式 BF16** |

### 公式 BF16 モデルに対する精度

各構成で日本語 15 題 × 最大 1024 トークンを `--preset std --dflash2` で生成し、その文章を **公式 BF16 の重みの `--preset exact`** に teacher forcing で通しました。値が小さいほど BF16 に近い結果です。

| | RadixArk NVFP4 | 公式 FP8 | 公式 BF16 | Unsloth UD-IQ4_XS | Unsloth UD-Q5_K_M |
|---|---|---|---|---|---|
| BF16 の argmax でないトークン（1k あたり） | 121.4 | 71.7 | 59.1 | 119.9 | 84.2 |
| BF16 での確率が 0.01 未満のトークン（1k あたり） | 3.8 | 1.0 | 0.8 | 4.6 | 1.4 |
| BF16 での平均 NLL | 0.443 | 0.346 | 0.315 | 0.432 | 0.366 |

速度はトークンあたりに読むバイト数の順（UD-IQ4_XS > NVFP4 > UD-Q5_K_M > FP8 > BF16）、BF16 への近さは FP8 > UD-Q5_K_M > NVFP4 ≈ UD-IQ4_XS の順です。

### Qwen3.8-Flash-Next 125B

<details>
<summary><b>Unsloth UD-IQ4_XS GGUF + 共有 MTP、llama.cpp との比較（51.50 / 94.14 tok/s 対 38.88）</b></summary>

日本語 3 題、単一ストリーム。同じ GGUF を llama.cpp の CUDA 版と比べました。

| エンジン | 設定 | tok/s |
|---|---|---:|
| llama.cpp | 投機なし | 30.96 |
| llama.cpp | 共有 Q8_0 MTP、ドラフト 1 トークン | 38.88 |
| senkou | `--preset exact`（greedy と同一） | 51.50 |
| senkou | `--preset ja100` | 94.14 |

</details>

## クイックスタート

### 1. ビルド

必要なもの: CUDA 13（13.0 で確認）、CMake ≥ 3.24、Ninja、C++20 のホストコンパイラ、NVIDIA Blackwell GPU。

```sh
git clone https://github.com/Soyomi66/senkou.git
cd senkou
cmake -S . -B build -G Ninja            # default: sm_121 (DGX Spark / GB10)
cmake --build build
```

フルビルドには数分かかります。ほかの GPU やビルドターゲットは[ビルドの詳細](#ビルドの詳細)を参照してください。

### 2. ダウンロード

重みは `huggingface-cli download`（または `hf download`）で取得します。例:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
# GGUF users: the tokenizer only (tokenizer-compat/ from the official repo)
hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' --local-dir models/Qwen4-35B-A3B
```

### 3. 起動して問い合わせる

HTTP サーバー（OpenAI / Anthropic 互換）はエンジンを自分で起動し（`--` より後ろがエンジンのコマンド）、トークナイズ、チャットテンプレート、ツール呼び出しの解析を受け持ちます。

```sh
NV=models/Qwen4-35B-A3B-NVFP4
DF=models/Qwen4-35B-A3B-Dflash2

# NVFP4 + DFlash2, up to 16 concurrent requests, one 1M-token slot
python3 tools/senkou_server.py --port 8000 -- ./build/senkou_35b --model $NV --preset std --dflash2 $DF \
    --ban-ngram 0 --max-batch 16 --ctx 16384 --long-ctx 1048576
```

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"senkou","messages":[{"role":"user","content":"Explain speculative decoding in two sentences."}],"chat_template_kwargs":{"enable_thinking":false}}'
```

<details>
<summary><b>ほかの重み: 公式 FP8、Unsloth GGUF</b></summary>

```sh
# Official FP8 (same flags)
python3 tools/senkou_server.py --port 8000 -- ./build/senkou_35b --model models/Qwen4-35B-A3B-FP8 --preset std --dflash2 $DF \
    --ban-ngram 0 --max-batch 16 --ctx 16384

# Unsloth GGUF (built-in MTP). GGUF files carry no tokenizer.json: pass one from the official repo
python3 tools/senkou_server.py --port 8000 --tokenizer models/Qwen4-35B-A3B/tokenizer-compat -- \
    ./build/senkou_35b --model models/Qwen4-35B-A3B-GGUF/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf \
    --preset std --dflash2 $DF --ban-ngram 0 --max-batch 4 --ctx 65536
```

</details>

> [!TIP]
> ツール呼び出しやコードを扱うときは必ず `--ban-ngram 0` を付けてください。

トークナイザは `--tokenizer DIR`、`SENKOU_TOKENIZER_QWEN4` / `SENKOU_TOKENIZER_QWEN38`、エンジンの `--model` の隣にある `tokenizer.json`（フォルダ自体、`tokenizer-compat/`、`tokenizer/`）の順に探します。すべてのオプション（`--api-key`、`--thinking`、`--max-tokens` など）は `python3 tools/senkou_server.py --help` で、エンジンのフラグ（`--prefix-ram-mb`、`--prefix-ssd-dir` など）は引数なしの `./build/senkou` で確認できます。

## 対応モデル

`./build/senkou` は GGUF の `embedding_length` / HF の `hidden_size` からモデルの形を判定し、35B のモデルなら自動で `./build/senkou_35b` を起動し直します。

| モデル | 形式 | 入手元 | 状態 |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | HF safetensors フォルダ | `RadixArk/Qwen4-35B-A3B-NVFP4` | ⭐ 主な対象、計測済み |
| Qwen4-35B-A3B FP8 | HF safetensors フォルダ | `Qwen/Qwen4-35B-A3B-FP8` | ✅ 計測済み |
| Qwen4-35B-A3B BF16 | HF safetensors フォルダ | `Qwen/Qwen4-35B-A3B` | ✅ 計測済み |
| Qwen4-35B-A3B GGUF（MTP 内蔵） | GGUF | `unsloth/Qwen4-35B-A3B-GGUF`、UD-IQ4_XS から BF16 までの 13 グレード | ✅ UD-IQ4_XS と UD-Q5_K_M は実際の重みで計測済み。残りの 11 グレードは読み込みと実行を確認済み（ヘッダを正確に再現し中身をゼロで埋めたファイルで試験）。出力の正しさは形式ごとの単体テストで確認 |
| Qwen4-35B-A3B 用 DFlash2 ドラフト | HF safetensors フォルダ | `RadixArk/Qwen4-35B-A3B-Dflash2` | ➕ 任意、`--dflash2 DIR` |
| Qwen3.8-Flash-Next 125B | GGUF + 共有 MTP Q8_0 GGUF | `unsloth/Qwen3.8-Flash-Next-GGUF`（UD-IQ4_XS） | ✅ 計測済み |

テキストのみ対応です。Qwen4 の vision エンコーダは実装して**いません**。

## プリセット: `exact` と `std`

> [!IMPORTANT]
> 数値を比べる前に読んでください。senkou には 2 系統の設定があり、上の速度表にはどちらを使ったかを書いてあります。

**`--preset exact`** — 参照モード。
- 重みはファイルに入っているとおりに使い、量子化し直しません。
- KV キャッシュは fp32（`--kv-fp16` は無視）、prefill も fp32。
- 出力層は語彙全体を省略せずに計算します。
- 投機的デコード（MTP、指定すれば DFlash2 も）は厳密な greedy 受理です。出力のトークン列は `--dflash2` の有無にかかわらず**投機なしの greedy デコードと同一**です（モデルごとに 19〜25 題 × 256 トークンで確認）。logits は fp32 の参照実装と KL ≤ 1.3e-10 で一致します。

**`--preset std`** — 公開している速度の数値に使った速度モード。数値計算は次の点で変わります。
- HF フォルダ（NVFP4 / FP8 / BF16）の dense（expert 以外）の重みは、**読み込み時に Q8_0 へ量子化し直します**（`--dense-q8`）。GGUF の dense の重みは格納されたまま使います。MTP のドラフトヘッドは 4 bit に量子化し直します（ドラフトのみ）。
- **KV キャッシュは fp16**（`--kv-fp16`）、prefill は fp16 の tensor core。
- 出力層はまず**1 bit 近似**で語彙全体を採点し、上位 256 候補（と検証中のドラフトトークン）だけを厳密に計算します（`--head-approx 256`）。本当の argmax が近似の上位 256 に入らなければ、結果は exact と異なります。
- ドラフトの受理は厳密なまま（`--eps 0`）ですが、近似ヘッドのため `std` の出力はドラフトや実行時ゲートのタイミングに左右されることがあり、ドラフトの設定が違うとビット単位では再現しません。
- 精度は仮定せず検証しています: 日本語 15 題 × 1024 トークンで `std` + DFlash2 は SGLang より参照に近く（上の表）、BF16 で採点した表で重みの形式ごとのコストを示しています。

> [!NOTE]
> ほかのプリセット（`ja100`、`fast`）はさらにドラフトの受理を緩めており、日本語の文章向けに調整してあります。フラグの一覧は引数なしの `./build/senkou` で確認できます。

## CLI の使い方とテスト

エンジンの CLI はトークン ID を受け取ります（`--prompt-ids 1,2,3` または `--prompt-file ids.i32`。リトルエンディアンの int32 をそのまま並べたもの）。同梱のトークナイザでプロンプトファイルを作るには:

```sh
python3 - <<'EOF'
import sys, array; sys.path.insert(0, 'tools')
import senkou_server as U
tok = U.Tokenizer('models/Qwen4-35B-A3B-NVFP4/tokenizer-compat')
text = U.render_qwen4([{'role': 'user', 'content': 'Why is the sunset red?'}], enable_thinking=False)
array.array('i', tok.encode(text)).tofile('prompt.i32')
EOF

./build/senkou --model $NV --prompt-file prompt.i32 --preset exact --n 256                 # reference output
./build/senkou --model $NV --prompt-file prompt.i32 --preset std --dflash2 $DF --n 256     # fast
./build/senkou --model $NV --prompt-file prompt.i32 --preset std --dflash2 $DF --n 256 --dump-tokens
```

<details>
<summary><b>125B Qwen3.8-Flash-Next（外部の共有 MTP）</b></summary>

```sh
./build/senkou --model Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
            --mtp mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --prompt-file prompt.i32 --preset ja100 --n 256
```

</details>

### テスト

テスト（モデルファイルは不要）:

```sh
./build/senkou_35b_test && ./build/senkou_test     # GPU kernels vs CPU references, prints ALL PASS
python3 tools/test_senkou_server.py             # HTTP server against a fake engine
# optional: point at tokenizer folders to also run the tokenizer / chat-template tests
SENKOU_TOKENIZER_QWEN4=/path/to/Qwen4-35B-A3B/tokenizer-compat python3 tools/test_senkou_server.py
```

### ビルドの詳細

<details>
<summary><b>ほかの Blackwell GPU、ビルドターゲット、レジスタ使用量</b></summary>

ほかの Blackwell GPU:

```sh
cmake -S . -B build -G Ninja -DSENKOU_CUDA_ARCH=120          # RTX 5090 / RTX PRO 6000 Blackwell
cmake -S . -B build -G Ninja -DSENKOU_CUDA_ARCH="120;121"    # both
```

試験と調整をしたのは sm_121（GB10）だけです。ほかのアーキテクチャでもコンパイルはできますが、カーネルのパラメータは GB10 のメモリ系に合わせて選んであります。モデルは GPU メモリに収まる必要があります。

ターゲット: `senkou`、`senkou_35b`（エンジン）、`senkou_test`、`senkou_35b_test`（カーネルの単体テスト）、`senkou_kbench`、`senkou_35b_kbench`（カーネルのマイクロベンチマーク）、`senkou_cal`（キャリブレーションファイルの補助）。フルビルドには数分かかります。`-DSENKOU_PTXAS_VERBOSE=ON` を付けるとカーネルごとのレジスタ使用量を表示します。

</details>

## 注意事項とライセンス

> [!WARNING]
> **サーバーの公開について**: 既定では `127.0.0.1` で待ち受けます。ほかのマシンから使う場合も `--host 127.0.0.1` のままにし、TLS 付きのリバースプロキシを前に置いて、`--api-key`（または `SENKOU_API_KEY`）を設定してください。クライアントは `Authorization: Bearer KEY` か `x-api-key: KEY` を送ります。このサーバーはインターネットに直接さらす前提の堅牢化をしていません。

- **vision には対応していません**（テキストのみ）。
- DFlash2 を使うのは実行中のリクエストが 1 つのとき（S = 1）だけです。同時に 2 つ以上あるときは、バッチ化した MTP の投機を使います。
- GB10 では CPU と GPU が DRAM を共有しています。ベンチマーク中にビルドやほかの GPU プロセスが動いていると、数値が数 % 下がります。
- ソースのコメントは主に日本語で、内部の実験番号（例: `0068`）を参照しています。これは開発記録のタグで、コードを使ううえでは必要ありません。

**ライセンス**: MIT。[LICENSE](LICENSE) を参照してください。サードパーティのコンポーネントと参考文献: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
