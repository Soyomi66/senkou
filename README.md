# Senkou (閃光)

A from-scratch, single-binary C++/CUDA inference engine for **Qwen4-35B-A3B** (and Qwen3.8-Flash-Next 125B), tuned for single-stream decode speed on **NVIDIA DGX Spark (GB10, 128 GB unified memory)**.

- **No runtime dependencies** beyond the CUDA toolkit (cuBLAS). No PyTorch, no Python in the engine. The HTTP server is a single Python 3.10+ file using only the standard library.
- **Reads weights as published**: GGUF (Unsloth) and Hugging Face safetensors folders (RadixArk NVFP4, official FP8 / BF16) are loaded directly; nothing has to be converted offline.
- **Full model graph in custom kernels**: Gated DeltaNet (linear attention) layers, QSA sparse attention with a learned indexer, Hyper-Connections (multi-stream residual mixing), PLE (per-layer n-gram embedding) tables kept in host memory (mmap) and gathered on the CPU while the GPU runs, MoE with fused gate/up kernels, one CUDA Graph per decode round.
- **Hybrid speculative decoding**: the model's built-in MTP head drafts depth 1, the **DFlash2** block draft model (`RadixArk/Qwen4-35B-A3B-Dflash2`) drafts depths 2..K, a runtime gate picks per request whichever is faster. Verification is exact (greedy acceptance), so speculation never changes the output of `--preset exact`.
- **Long context up to 1M tokens** in a single slot (`--long-ctx 1048576`) while other slots serve normal requests.
- **OpenAI- and Anthropic-compatible HTTP server** (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, streaming, tool calls, thinking on/off), continuous batching up to 16 concurrent requests, prefix cache in RAM and on SSD.

## Supported models

`./build/senkou` detects the model geometry from the GGUF `embedding_length` / HF `hidden_size` and re-executes `./build/senkou_35b` automatically for 35B models.

| Model | Format | Source | Status |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | HF safetensors folder | `RadixArk/Qwen4-35B-A3B-NVFP4` | main target, measured |
| Qwen4-35B-A3B FP8 | HF safetensors folder | `Qwen/Qwen4-35B-A3B-FP8` | measured |
| Qwen4-35B-A3B BF16 | HF safetensors folder | `Qwen/Qwen4-35B-A3B` | measured |
| Qwen4-35B-A3B GGUF (built-in MTP) | GGUF | `unsloth/Qwen4-35B-A3B-GGUF`, 13 grades from UD-IQ4_XS to BF16 | UD-IQ4_XS and UD-Q5_K_M measured on real weights; the other 11 grades load and run (tested with header-accurate zero-filled files), output correctness covered by per-format unit tests |
| DFlash2 draft for Qwen4-35B-A3B | HF safetensors folder | `RadixArk/Qwen4-35B-A3B-Dflash2` | optional, `--dflash2 DIR` |
| Qwen3.8-Flash-Next 125B | GGUF + shared MTP Q8_0 GGUF | `unsloth/Qwen3.8-Flash-Next-GGUF` (UD-IQ4_XS) | measured |

Text only: the vision encoder of Qwen4 is **not** implemented.

## Benchmarks (DGX Spark / GB10, 128 GB)

All numbers are single runs on one DGX Spark (SM clock under load ≈ 2.40 GHz), thinking off, greedy (temperature 0). "tok/s" is decode speed after the first token. Prompts are Japanese prose (18 prompts for the CLI, 6 for HTTP), code (2 prompts) and English / agent-style prompts, generating 256 tokens (CLI) or 512 tokens (HTTP).

### Qwen4-35B-A3B, five weight sets, `--preset std --dflash2`

| | RadixArk NVFP4 | Official FP8 | Official BF16 | Unsloth UD-IQ4_XS | Unsloth UD-Q5_K_M |
|---|---|---|---|---|---|
| GPU weights (exact / std) | 23.9 / 21.6 GiB | 37.1 / 35.5 GiB | 66.9 / 64.6 GiB | 19.5 / 19.4 GiB | 25.5 / 25.3 GiB |
| CLI `exact` (MTP only), Japanese / code | 42.4 / 50.1 | 41.4 / 61.0 | 27.7 / 40.6 | 80.4 / 98.8 | 68.8 / 105.5 |
| CLI `std` + DFlash2, Japanese / code / English / agent | 87.0 / 110.1 / 111.3 / 112.1 | 75.3 / 110.6 / 94.9 / 102.6 | 44.0 / 60.3 / 49.4 / 51.4 | 99.6 / 157.4 / 121.3 / 132.4 | 83.5 / 134.9 / 105.4 / 118.2 |
| HTTP single stream, Japanese / code | 100.1 / 139.4 | 74.4 / 115.7 | — | 96.8 / 154.4 | 85.7 / 123.3 |
| HTTP aggregate, 4 / 8 / 16 concurrent | 187 / 281 / 389 | 122 / 171 / 251 | — | 153 (4 only) | 118 (4 only) |
| TTFT 8K / 32K | 1.78 / 7.21 s | 2.0–2.4 / 8.2 s | — | 1.90 / 7.47 s | 2.15 / 8.08 s |
| TTFT 128K / 256K / 512K / 1M | 28.6 / 60.3 / 126.0 / 276.8 s | 42.7 / 73.1 / 148.5 / 316.1 s | — | — | — |

HTTP numbers come from one server process launched with `--preset std --dflash2 DIR --ban-ngram 0 --max-batch 16 --ctx 16384 --long-ctx 1048576` (GGUF: `--max-batch 4 --ctx 16384 --long-ctx 65536`). The FP8 8K TTFT is after warm-up (first request in a fresh process: 9.5 s).

### Accuracy against the official BF16 model

Each configuration generates 15 Japanese prompts × up to 1024 tokens with `--preset std --dflash2`; the generated text is then teacher-forced through the **official BF16 weights in `--preset exact`**. Lower is closer to BF16.

| | RadixArk NVFP4 | Official FP8 | Official BF16 | Unsloth UD-IQ4_XS | Unsloth UD-Q5_K_M |
|---|---|---|---|---|---|
| tokens that are not the BF16 argmax (per 1k) | 121.4 | 71.7 | 59.1 | 119.9 | 84.2 |
| tokens with BF16 probability < 0.01 (per 1k) | 3.8 | 1.0 | 0.8 | 4.6 | 1.4 |
| mean NLL under BF16 | 0.443 | 0.346 | 0.315 | 0.432 | 0.366 |

Speed follows bytes read per token (UD-IQ4_XS > NVFP4 > UD-Q5_K_M > FP8 > BF16); closeness to BF16 is FP8 > UD-Q5_K_M > NVFP4 ≈ UD-IQ4_XS.

### Comparison with SGLang (same NVFP4 weights, same machine, HTTP)

SGLang `0.5.24.dev1` (`lmsysorg/sglang:qwen4` image) with the DGX Spark × NVFP4 cookbook settings, including its MTP (NEXTN) speculative decoding; best value over the configurations we tried. senkou runs everything from a single server process.

| Metric | SGLang | senkou (`std` + DFlash2) |
|---|---:|---:|
| Single stream, Japanese (tok/s) | 35.6 | **100.1** |
| Single stream, code (tok/s) | 49.9 | **139.4** |
| 4 concurrent, aggregate (tok/s) | 123.1 | **186.9** |
| 8 concurrent, aggregate | 206.3 | **283.7** |
| 16 concurrent, aggregate | 326.7 | **389.4** |
| TTFT 8K | 2.44 s | **1.78 s** |
| TTFT 32K | 8.04 s | **7.21 s** |
| TTFT 128K | 31.81 s | **28.63 s** |
| TTFT 256K | 69.83 s | **60.33 s** |
| TTFT 512K | 162.12 s | **125.98 s** |
| TTFT 1M | out of memory at ~560K tokens | **276.76 s** |

Accuracy on the same 15 Japanese prompts, scored by NVFP4 `--preset exact` (per 1k tokens): SGLang without MTP 89.7 non-argmax / 1.3 with p < 0.01; senkou `std` + DFlash2 57.8 / 0.3.

### Qwen3.8-Flash-Next 125B (Unsloth UD-IQ4_XS GGUF + shared MTP)

Three Japanese prompts, single stream, vs. llama.cpp CUDA on the same GGUF:

| Engine | Configuration | tok/s |
|---|---|---:|
| llama.cpp | no speculation | 30.96 |
| llama.cpp | shared Q8_0 MTP, 1 draft token | 38.88 |
| senkou | `--preset exact` (identical to greedy) | 51.50 |
| senkou | `--preset ja100` | 94.14 |

## Presets: `exact` vs `std` (read this before comparing numbers)

senkou has two families of settings, and the speed tables above say which one was used.

**`--preset exact`** — reference mode.
- Weights are used exactly as stored in the file; nothing is re-quantized.
- KV cache in fp32 (`--kv-fp16` is ignored), fp32 prefill.
- The output layer is computed in full over the whole vocabulary.
- Speculative decoding (MTP, and DFlash2 if given) uses strict greedy acceptance. The output token sequence is **identical to non-speculative greedy decoding**, with and without `--dflash2` (verified on 19–25 prompts × 256 tokens per model). Logits match an fp32 reference implementation to KL ≤ 1.3e-10.

**`--preset std`** — the speed mode used for the published speed numbers. It changes numerics in these ways:
- Dense (non-expert) weights of HF folders (NVFP4 / FP8 / BF16) are re-quantized to **Q8_0 at load time** (`--dense-q8`); GGUF dense weights are used as stored. The MTP draft head is re-quantized to 4 bit (draft only).
- **KV cache in fp16** (`--kv-fp16`), fp16 tensor-core prefill.
- The output layer first scores the vocabulary with a **1-bit approximation**, then computes the top 256 candidates (plus any draft tokens being verified) exactly (`--head-approx 256`). If the true argmax falls outside the approximate top 256, the result differs from exact.
- Draft acceptance is still strict (`--eps 0`), but because of the approximate head the `std` output can depend on the drafts and on the runtime gate's timing, so it is not bit-reproducible across draft settings.
- Accuracy is validated, not assumed: on 15 Japanese prompts × 1024 tokens `std` + DFlash2 is closer to the reference than SGLang (table above), and the BF16-scored table shows the cost of each weight format.

Other presets (`ja100`, `fast`) additionally use relaxed draft acceptance and are tuned for Japanese prose; see `./build/senkou` without arguments for the full flag list.

## Build

Requirements: CUDA 13 (tested with 13.0), CMake ≥ 3.24, Ninja, a C++20 host compiler, an NVIDIA Blackwell GPU.

```sh
git clone https://github.com/Soyomi66/senkou.git
cd senkou
cmake -S . -B build -G Ninja            # default: sm_121 (DGX Spark / GB10)
cmake --build build
```

Other Blackwell GPUs:

```sh
cmake -S . -B build -G Ninja -DSENKOU_CUDA_ARCH=120          # RTX 5090 / RTX PRO 6000 Blackwell
cmake -S . -B build -G Ninja -DSENKOU_CUDA_ARCH="120;121"    # both
```

Only sm_121 (GB10) has been tested and tuned. Other architectures compile, but kernel parameters were chosen for GB10's memory system; models must fit in GPU memory.

Targets: `senkou`, `senkou_35b` (the engines), `senkou_test`, `senkou_35b_test` (kernel unit tests), `senkou_kbench`, `senkou_35b_kbench` (kernel microbenchmarks), `senkou_cal` (calibration-file helper). A full build takes several minutes. Add `-DSENKOU_PTXAS_VERBOSE=ON` to print per-kernel register usage.

Tests (no model files needed):

```sh
./build/senkou_35b_test && ./build/senkou_test     # GPU kernels vs CPU references, prints ALL PASS
python3 tools/test_senkou_server.py             # HTTP server against a fake engine
# optional: point at tokenizer folders to also run the tokenizer / chat-template tests
SENKOU_TOKENIZER_QWEN4=/path/to/Qwen4-35B-A3B/tokenizer-compat python3 tools/test_senkou_server.py
```

## Quick start

Download the weights with `huggingface-cli download` (or `hf download`), e.g.

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
# GGUF users: the tokenizer only (tokenizer-compat/ from the official repo)
hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' --local-dir models/Qwen4-35B-A3B
```

### HTTP server (OpenAI / Anthropic compatible)

The server starts the engine itself (everything after `--` is the engine command) and handles tokenization, chat templates and tool-call parsing.

```sh
NV=models/Qwen4-35B-A3B-NVFP4
DF=models/Qwen4-35B-A3B-Dflash2

# NVFP4 + DFlash2, up to 16 concurrent requests, one 1M-token slot
python3 tools/senkou_server.py --port 8000 -- ./build/senkou_35b --model $NV --preset std --dflash2 $DF \
    --ban-ngram 0 --max-batch 16 --ctx 16384 --long-ctx 1048576

# Official FP8 (same flags)
python3 tools/senkou_server.py --port 8000 -- ./build/senkou_35b --model models/Qwen4-35B-A3B-FP8 --preset std --dflash2 $DF \
    --ban-ngram 0 --max-batch 16 --ctx 16384

# Unsloth GGUF (built-in MTP). GGUF files carry no tokenizer.json: pass one from the official repo
python3 tools/senkou_server.py --port 8000 --tokenizer models/Qwen4-35B-A3B/tokenizer-compat -- \
    ./build/senkou_35b --model models/Qwen4-35B-A3B-GGUF/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf \
    --preset std --dflash2 $DF --ban-ngram 0 --max-batch 4 --ctx 65536

curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"senkou","messages":[{"role":"user","content":"Explain speculative decoding in two sentences."}],"chat_template_kwargs":{"enable_thinking":false}}'
```

Tokenizer lookup order: `--tokenizer DIR`, then `SENKOU_TOKENIZER_QWEN4` / `SENKOU_TOKENIZER_QWEN38`, then `tokenizer.json` next to the engine's `--model` (folder itself, `tokenizer-compat/`, `tokenizer/`). Use `--ban-ngram 0` whenever tool calls or code are expected. Run `python3 tools/senkou_server.py --help` for all options (`--api-key`, `--thinking`, `--max-tokens`, ...); `./build/senkou` without arguments lists the engine flags (`--prefix-ram-mb`, `--prefix-ssd-dir`, ...).

### CLI

The engine CLI takes token ids (`--prompt-ids 1,2,3` or `--prompt-file ids.i32`, raw little-endian int32). To make a prompt file with the bundled tokenizer:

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

125B Qwen3.8-Flash-Next (external shared MTP):

```sh
./build/senkou --model Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
            --mtp mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --prompt-file prompt.i32 --preset ja100 --n 256
```

## Notes

- **Exposing the server**: it listens on `127.0.0.1` by default. If other machines need access, keep `--host 127.0.0.1`, put a reverse proxy with TLS in front, and set `--api-key` (or `SENKOU_API_KEY`); clients send `Authorization: Bearer KEY` or `x-api-key: KEY`. The server is not hardened for direct exposure to the internet.
- **Vision is not supported** (text only).
- DFlash2 is used only when one request is running (S = 1); with 2+ concurrent requests the engine uses batched MTP speculation.
- On GB10 the CPU and GPU share DRAM: building or other GPU processes running during a benchmark lower the numbers by a few percent.
- Comments in the source are mostly in Japanese and refer to internal experiment numbers (e.g. `0068`); these are development-log tags and are not needed to use the code.

## License

MIT, see [LICENSE](LICENSE). Third-party components and references: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
