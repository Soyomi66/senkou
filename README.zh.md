<div align="center">

# ⚡ Senkou (閃光)

**为 Qwen4-35B-A3B（以及 Qwen3.8-Flash-Next 125B）从零编写的单二进制 C++/CUDA 推理引擎，<br>针对 NVIDIA DGX Spark（GB10，128 GB 统一内存）上的单流 decode 速度调优。**

[English](README.md) | [日本語](README.ja.md) | **中文**

[![CUDA 13](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)](#构建细节)
[![Blackwell sm_121](https://img.shields.io/badge/Blackwell-sm__121%20%28GB10%29-76B900)](#构建细节)
[![Runtime deps: CUDA toolkit only](https://img.shields.io/badge/runtime%20deps-CUDA%20toolkit%20only-2ea44f)](#特性)
[![1M context](https://img.shields.io/badge/context-1M%20tokens-f7b500)](#基准测试)
[![OpenAI / Anthropic API](https://img.shields.io/badge/API-OpenAI%20%2F%20Anthropic-412991)](#3-启动服务并发送请求)
[![MIT License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

## 亮点

- 🚀 **单流速度是 SGLang 的 2.8 倍**（相同的 NVFP4 权重）：日语 **100.1 对 35.6 tok/s**，代码 **139.4 对 49.9 tok/s**。
- 📈 **在我们测过的所有负载下都更快**：4 / 8 / 16 路并发，以及从 8K 到 512K 的首 token 延迟（TTFT）。
- 📚 **单个槽位处理 1M token 的提示词**：TTFT 276.76 s；SGLang 在约 560K token 时内存不足。
- 🎯 **也更接近参考结果**：每 1k token 的 argmax 不一致数为 57.8 对 89.7（以 NVFP4 `--preset exact` 评分）。
- 🧩 **直接读取原样发布的权重**：RadixArk NVFP4、官方 FP8 / BF16，以及 Unsloth 的 13 种 GGUF 量化等级。无需 PyTorch，也无需离线转换。

<p align="center">
  <img src="assets/bench-sglang.svg" alt="DGX Spark 上 Senkou 与 SGLang 的对比：单流日语 100.1 对 35.6 tok/s，代码 139.4 对 49.9 tok/s；4/8/16 路并发 186.9/283.7/389.4 对 123.1/206.3/326.7 tok/s；TTFT 128K/256K/512K 为 28.63/60.33/125.98 s 对 31.81/69.83/162.12 s；1M 为 276.76 s，SGLang 内存不足" width="100%">
</p>

## 目录

- [特性](#特性)
- [基准测试](#基准测试)
- [快速开始](#快速开始)
- [支持的模型](#支持的模型)
- [预设：`exact` 与 `std`](#预设exact-与-std)
- [CLI 用法与测试](#cli-用法与测试)
- [说明与许可证](#说明与许可证)

## 特性

- **运行时除 CUDA 工具包（cuBLAS）外没有任何依赖**。不用 PyTorch，引擎中没有 Python。HTTP 服务器是单个 Python 3.10+ 文件，只使用标准库。
- **直接读取原样发布的权重**：GGUF（Unsloth）和 Hugging Face safetensors 文件夹（RadixArk NVFP4、官方 FP8 / BF16）都可直接加载，无需离线转换。
- **整个模型计算图都由自研内核实现**：Gated DeltaNet（线性 attention）层、带学习型索引器的 QSA 稀疏 attention、Hyper-Connections（多流残差混合）；PLE（逐层 n-gram 嵌入）表保存在主机内存中（mmap），在 GPU 计算的同时由 CPU 收集；MoE 使用融合 gate/up 的内核；每轮 decode 一个 CUDA Graph。
- **混合投机解码**：模型自带的 MTP 头起草深度 1，**DFlash2** 块草稿模型（`RadixArk/Qwen4-35B-A3B-Dflash2`）起草深度 2..K，运行时门控按请求选择更快的一方。验证是精确的（greedy 接受），因此投机永远不会改变 `--preset exact` 的输出。
- **单个槽位支持最长 1M token 的上下文**（`--long-ctx 1048576`），同时其他槽位照常处理普通请求。
- **兼容 OpenAI 与 Anthropic 的 HTTP 服务器**（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`，流式输出、工具调用、thinking 开/关），最多 16 路并发的 continuous batching，RAM 与 SSD 上的前缀缓存。

## 基准测试

> [!NOTE]
> **测试条件（DGX Spark / GB10，128 GB）**：所有数字均为在一台 DGX Spark 上的单次测量（负载下 SM 时钟 ≈ 2.40 GHz），thinking 关闭，greedy（temperature 0）。“tok/s” 指首个 token 之后的 decode 速度。提示词包括日语文章（CLI 18 条，HTTP 6 条）、代码（2 条）以及英语 / agent 风格的提示词，生成 256 token（CLI）或 512 token（HTTP）。速度数字均使用 `--preset std`，它改变了什么请见[预设](#预设exact-与-std)。

### Senkou 对 SGLang（相同 NVFP4 权重，同一台机器，HTTP）

SGLang `0.5.24.dev1`（`lmsysorg/sglang:qwen4` 镜像），采用 DGX Spark × NVFP4 cookbook 中的设置，包括其 MTP（NEXTN）投机解码；取我们尝试过的各配置中的最佳值。senkou 的所有项目都在同一个服务器进程中运行。

| 指标 | SGLang | senkou（`std` + DFlash2） | 加速比 |
|---|---:|---:|---:|
| 单流，日语（tok/s） | 35.6 | **100.1** | **2.81×** |
| 单流，代码（tok/s） | 49.9 | **139.4** | **2.79×** |
| 4 路并发，总吞吐（tok/s） | 123.1 | **186.9** | **1.52×** |
| 8 路并发，总吞吐 | 206.3 | **283.7** | **1.38×** |
| 16 路并发，总吞吐 | 326.7 | **389.4** | **1.19×** |
| TTFT 8K | 2.44 s | **1.78 s** | **1.37×** |
| TTFT 32K | 8.04 s | **7.21 s** | **1.12×** |
| TTFT 128K | 31.81 s | **28.63 s** | **1.11×** |
| TTFT 256K | 69.83 s | **60.33 s** | **1.16×** |
| TTFT 512K | 162.12 s | **125.98 s** | **1.29×** |
| TTFT 1M | 约 560K token 时内存不足 | **276.76 s** | — |

加速比：tok/s 为 senkou ÷ SGLang，TTFT 为 SGLang ÷ senkou。

同样 15 条日语提示词上的精度（以 NVFP4 `--preset exact` 评分，每 1k token）：不带 MTP 的 SGLang argmax 不一致 89.7、p < 0.01 的 token 1.3；senkou `std` + DFlash2 为 57.8 / 0.3。

### Qwen4-35B-A3B 的五种权重（`--preset std --dflash2`）

<p align="center">
  <img src="assets/bench-models.svg" alt="Qwen4-35B-A3B 的五种权重（--preset std --dflash2，CLI）：decode tok/s 日语/代码 NVFP4 87.0/110.1、FP8 75.3/110.6、BF16 44.0/60.3、UD-IQ4_XS 99.6/157.4、UD-Q5_K_M 83.5/134.9；GPU 上的权重 21.6/35.5/64.6/19.4/25.3 GiB；每 1k token 中非 BF16 argmax 的 token 121.4/71.7/59.1/119.9/84.2" width="100%">
</p>

| | RadixArk NVFP4 | 官方 FP8 | 官方 BF16 | Unsloth UD-IQ4_XS | Unsloth UD-Q5_K_M |
|---|---|---|---|---|---|
| GPU 上的权重（exact / std） | 23.9 / 21.6 GiB | 37.1 / 35.5 GiB | 66.9 / 64.6 GiB | 19.5 / 19.4 GiB | 25.5 / 25.3 GiB |
| CLI `exact`（仅 MTP），日语 / 代码 | 42.4 / 50.1 | 41.4 / 61.0 | 27.7 / 40.6 | 80.4 / 98.8 | 68.8 / 105.5 |
| CLI `std` + DFlash2，日语 / 代码 / 英语 / agent | 87.0 / 110.1 / 111.3 / 112.1 | 75.3 / 110.6 / 94.9 / 102.6 | 44.0 / 60.3 / 49.4 / 51.4 | 99.6 / 157.4 / 121.3 / 132.4 | 83.5 / 134.9 / 105.4 / 118.2 |
| HTTP 单流，日语 / 代码 | 100.1 / 139.4 | 74.4 / 115.7 | — | 96.8 / 154.4 | 85.7 / 123.3 |
| HTTP 总吞吐，4 / 8 / 16 路并发 | 187 / 281 / 389 | 122 / 171 / 251 | — | 153（仅 4 路） | 118（仅 4 路） |
| TTFT 8K / 32K | 1.78 / 7.21 s | 2.0–2.4 / 8.2 s | — | 1.90 / 7.47 s | 2.15 / 8.08 s |
| TTFT 128K / 256K / 512K / 1M | 28.6 / 60.3 / 126.0 / 276.8 s | 42.7 / 73.1 / 148.5 / 316.1 s | — | — | — |

HTTP 数字来自同一个服务器进程，启动参数为 `--preset std --dflash2 DIR --ban-ngram 0 --max-batch 16 --ctx 16384 --long-ctx 1048576`（GGUF：`--max-batch 4 --ctx 16384 --long-ctx 65536`）。FP8 的 8K TTFT 是预热后的值（新进程的第一个请求为 9.5 s）。

**如何选择权重**

| 需求 | 选用 |
|---|---|
| 并发与长上下文（已测到 1M） | **RadixArk NVFP4** |
| 最接近 BF16 的输出 | **官方 FP8** |
| 速度、体积与精度的平衡 | **Unsloth UD-Q5_K_M** |
| 最快的单流（CLI，以及 HTTP 代码） | **Unsloth UD-IQ4_XS** |
| 基准参考 | **官方 BF16** |

### 相对官方 BF16 模型的精度

每种配置用 `--preset std --dflash2` 生成 15 条日语提示词 × 最多 1024 token，然后将生成的文本以 teacher forcing 方式输入 **官方 BF16 权重的 `--preset exact`**。数值越低越接近 BF16。

| | RadixArk NVFP4 | 官方 FP8 | 官方 BF16 | Unsloth UD-IQ4_XS | Unsloth UD-Q5_K_M |
|---|---|---|---|---|---|
| 不是 BF16 argmax 的 token（每 1k） | 121.4 | 71.7 | 59.1 | 119.9 | 84.2 |
| BF16 概率 < 0.01 的 token（每 1k） | 3.8 | 1.0 | 0.8 | 4.6 | 1.4 |
| BF16 下的平均 NLL | 0.443 | 0.346 | 0.315 | 0.432 | 0.366 |

速度与每个 token 读取的字节数一致（UD-IQ4_XS > NVFP4 > UD-Q5_K_M > FP8 > BF16）；与 BF16 的接近程度为 FP8 > UD-Q5_K_M > NVFP4 ≈ UD-IQ4_XS。

### Qwen3.8-Flash-Next 125B

<details>
<summary><b>Unsloth UD-IQ4_XS GGUF + 共享 MTP，与 llama.cpp 对比（51.50 / 94.14 tok/s 对 38.88）</b></summary>

三条日语提示词，单流，与 llama.cpp CUDA 在同一个 GGUF 上对比：

| 引擎 | 配置 | tok/s |
|---|---|---:|
| llama.cpp | 无投机 | 30.96 |
| llama.cpp | 共享 Q8_0 MTP，1 个草稿 token | 38.88 |
| senkou | `--preset exact`（与 greedy 完全一致） | 51.50 |
| senkou | `--preset ja100` | 94.14 |

</details>

## 快速开始

### 1. 构建

环境要求：CUDA 13（已在 13.0 上测试）、CMake ≥ 3.24、Ninja、支持 C++20 的主机编译器、NVIDIA Blackwell GPU。

```sh
git clone https://github.com/Soyomi66/senkou.git
cd senkou
cmake -S . -B build -G Ninja            # default: sm_121 (DGX Spark / GB10)
cmake --build build
```

完整构建需要几分钟。其他 GPU 与构建目标见[构建细节](#构建细节)。

### 2. 下载

用 `huggingface-cli download`（或 `hf download`）下载权重，例如：

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
# GGUF users: the tokenizer only (tokenizer-compat/ from the official repo)
hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' --local-dir models/Qwen4-35B-A3B
```

### 3. 启动服务并发送请求

HTTP 服务器（兼容 OpenAI / Anthropic）会自行启动引擎（`--` 之后的内容就是引擎命令），并负责分词、聊天模板和工具调用解析。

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
<summary><b>其他权重：官方 FP8、Unsloth GGUF</b></summary>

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
> 只要会用到工具调用或代码，请务必加上 `--ban-ngram 0`。

分词器的查找顺序：`--tokenizer DIR`，然后是 `SENKOU_TOKENIZER_QWEN4` / `SENKOU_TOKENIZER_QWEN38`，最后是引擎 `--model` 旁边的 `tokenizer.json`（文件夹本身、`tokenizer-compat/`、`tokenizer/`）。运行 `python3 tools/senkou_server.py --help` 可查看全部选项（`--api-key`、`--thinking`、`--max-tokens` 等）；不带参数运行 `./build/senkou` 可列出引擎参数（`--prefix-ram-mb`、`--prefix-ssd-dir` 等）。

## 支持的模型

`./build/senkou` 根据 GGUF 的 `embedding_length` / HF 的 `hidden_size` 判断模型结构，遇到 35B 模型时会自动改为执行 `./build/senkou_35b`。

| 模型 | 格式 | 来源 | 状态 |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | HF safetensors 文件夹 | `RadixArk/Qwen4-35B-A3B-NVFP4` | ⭐ 主要目标，已测量 |
| Qwen4-35B-A3B FP8 | HF safetensors 文件夹 | `Qwen/Qwen4-35B-A3B-FP8` | ✅ 已测量 |
| Qwen4-35B-A3B BF16 | HF safetensors 文件夹 | `Qwen/Qwen4-35B-A3B` | ✅ 已测量 |
| Qwen4-35B-A3B GGUF（内置 MTP） | GGUF | `unsloth/Qwen4-35B-A3B-GGUF`，从 UD-IQ4_XS 到 BF16 共 13 种等级 | ✅ UD-IQ4_XS 与 UD-Q5_K_M 已用真实权重测量；其余 11 种等级可加载并运行（用文件头精确、内容填零的文件测试），输出正确性由各格式的单元测试覆盖 |
| Qwen4-35B-A3B 的 DFlash2 草稿模型 | HF safetensors 文件夹 | `RadixArk/Qwen4-35B-A3B-Dflash2` | ➕ 可选，`--dflash2 DIR` |
| Qwen3.8-Flash-Next 125B | GGUF + 共享 MTP Q8_0 GGUF | `unsloth/Qwen3.8-Flash-Next-GGUF`（UD-IQ4_XS） | ✅ 已测量 |

仅支持文本：**未**实现 Qwen4 的视觉编码器。

## 预设：`exact` 与 `std`

> [!IMPORTANT]
> 比较数字之前请先阅读本节。senkou 有两类设置，上面的速度表都注明了使用的是哪一类。

**`--preset exact`** — 参考模式。
- 权重完全按文件中存储的方式使用，不做任何重新量化。
- KV 缓存为 fp32（忽略 `--kv-fp16`），prefill 为 fp32。
- 输出层对整个词表做完整计算。
- 投机解码（MTP，以及指定时的 DFlash2）使用严格的 greedy 接受。无论是否使用 `--dflash2`，输出的 token 序列都**与不投机的 greedy 解码完全相同**（每个模型用 19–25 条提示词 × 256 token 验证）。logits 与 fp32 参考实现的 KL ≤ 1.3e-10。

**`--preset std`** — 公布的速度数字所用的速度模式。它在以下方面改变了数值计算：
- HF 文件夹（NVFP4 / FP8 / BF16）中的 dense（非 expert）权重在**加载时重新量化为 Q8_0**（`--dense-q8`）；GGUF 的 dense 权重按存储方式使用。MTP 草稿头重新量化为 4 bit（仅用于起草）。
- **KV 缓存为 fp16**（`--kv-fp16`），prefill 使用 fp16 tensor core。
- 输出层先用 **1 bit 近似**为整个词表打分，再对前 256 个候选（以及正在验证的草稿 token）做精确计算（`--head-approx 256`）。若真正的 argmax 不在近似的前 256 内，结果会与 exact 不同。
- 草稿接受仍是严格的（`--eps 0`），但由于近似输出头，`std` 的输出可能取决于草稿和运行时门控的时机，因此在不同的草稿设置之间不能逐位复现。
- 精度经过验证而非假设：在 15 条日语提示词 × 1024 token 上，`std` + DFlash2 比 SGLang 更接近参考结果（见上表），以 BF16 评分的表格则展示了每种权重格式的代价。

> [!NOTE]
> 其他预设（`ja100`、`fast`）还会放宽草稿接受条件，并针对日语文章做了调优；不带参数运行 `./build/senkou` 可查看完整的参数列表。

## CLI 用法与测试

引擎 CLI 接受 token id（`--prompt-ids 1,2,3` 或 `--prompt-file ids.i32`，即原始的小端 int32）。用随附的分词器生成提示词文件：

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
<summary><b>125B Qwen3.8-Flash-Next（外部共享 MTP）</b></summary>

```sh
./build/senkou --model Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
            --mtp mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --prompt-file prompt.i32 --preset ja100 --n 256
```

</details>

### 测试

测试（不需要模型文件）：

```sh
./build/senkou_35b_test && ./build/senkou_test     # GPU kernels vs CPU references, prints ALL PASS
python3 tools/test_senkou_server.py             # HTTP server against a fake engine
# optional: point at tokenizer folders to also run the tokenizer / chat-template tests
SENKOU_TOKENIZER_QWEN4=/path/to/Qwen4-35B-A3B/tokenizer-compat python3 tools/test_senkou_server.py
```

### 构建细节

<details>
<summary><b>其他 Blackwell GPU、构建目标、寄存器用量</b></summary>

其他 Blackwell GPU：

```sh
cmake -S . -B build -G Ninja -DSENKOU_CUDA_ARCH=120          # RTX 5090 / RTX PRO 6000 Blackwell
cmake -S . -B build -G Ninja -DSENKOU_CUDA_ARCH="120;121"    # both
```

只有 sm_121（GB10）经过测试和调优。其他架构可以编译，但内核参数是按 GB10 的内存系统选定的；模型必须能装入 GPU 内存。

构建目标：`senkou`、`senkou_35b`（引擎）、`senkou_test`、`senkou_35b_test`（内核单元测试）、`senkou_kbench`、`senkou_35b_kbench`（内核微基准测试）、`senkou_cal`（校准文件辅助工具）。完整构建需要几分钟。加上 `-DSENKOU_PTXAS_VERBOSE=ON` 可打印每个内核的寄存器用量。

</details>

## 说明与许可证

> [!WARNING]
> **对外暴露服务器**：默认监听 `127.0.0.1`。如果其他机器需要访问，请保持 `--host 127.0.0.1`，在前面放置带 TLS 的反向代理，并设置 `--api-key`（或 `SENKOU_API_KEY`）；客户端发送 `Authorization: Bearer KEY` 或 `x-api-key: KEY`。该服务器没有针对直接暴露在互联网上做加固。

- **不支持视觉输入**（仅文本）。
- 只有在只有一个请求运行时（S = 1）才使用 DFlash2；有 2 个及以上并发请求时，引擎使用批量化的 MTP 投机。
- GB10 上 CPU 与 GPU 共享 DRAM：基准测试期间如果在构建或运行其他 GPU 进程，数字会下降几个百分点。
- 源码注释大多为日语，并引用内部实验编号（例如 `0068`）；这些是开发日志的标签，使用代码时不需要理会。

**许可证**：MIT，见 [LICENSE](LICENSE)。第三方组件与参考资料：[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
