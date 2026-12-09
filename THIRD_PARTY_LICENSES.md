# Third-party code and references

## Code derived from third-party sources

### ggml / llama.cpp — MIT License

- `src/senkou/iq_tables.inc`: lookup tables for the IQ2/IQ3/IQ4 quantization formats, extracted mechanically (values unchanged) from `ggml/src/ggml-common.h`.
- The block layouts and dequantization formulas in `src/senkou/quants.cuh` and `src/senkou/legacy_quants.cuh` follow `ggml/src/ggml-common.h` and `ggml/src/ggml-quants.c`; the CPU reference dequantizers in `src/senkou/senkou_test.cu` transcribe `ggml-quants.c`.
- The Qwen4 / Qwen3.8 computation graph (operation order) follows `src/models/qwen4exp.cpp` and the GGUF tensor naming follows the `conversion/` scripts of llama.cpp.

Source: https://github.com/ggml-org/llama.cpp, https://github.com/ggml-org/ggml

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Strata — MIT License

- The fused INT8 tensor-core MoE prefill kernel (`k_t8_moe` in `src/senkou/prefill_tc.cuh`) uses the same arithmetic and parts of the structure of `src/prefill/moe_fused_iq.cu` from Strata.

Source: https://github.com/Niko1221/Strata

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Design references (no code copied)

- Hibana (`docs/flashnext.md`): the 1-bit draft-only output head idea and the acceptance-depth formula used by `--adapt-draft`.
- SGLang: the DFlash2 draft model graph (`DFlash2DraftModel`) that `src/senkou/dflash2.cuh` reimplements; also the baseline for the benchmarks.
- The GGUF specification (`ggml/docs/gguf.md`).

## Model weights

Model weights are not distributed with this repository. Each model (Qwen, RadixArk, Unsloth) is subject to its own license; check the model card before use.
