<!-- SPDX-License-Identifier: MIT -->
# DS4 Spark decode source

Independently fetched from <https://github.com/matrixfede/ds4>, branch
`spark-top5-experts`, commit `31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e`.
`UPSTREAM.json` records SHA256 of the unmodified source and MIT license.
This snapshot is persistent reference source, not a linked DS4 engine.

`kernels/cuda/ds4_spark_decode.cuh` imports `matvec_f16_split` and `hc_mix`
with their `sum` and F16/Q8 `value4` dependencies. Retained execution structure:
four-wide original-weight loads, eight-warp interleaved K split with ordered
reduction for N4, and four warps per CTA/eight lanes per stream/shared rank
activation/XOR reduction for HC. No original model bytes are converted.

LIE boundary adaptations:

- N4 loads the caller's BF16 input instead of F32. An F32 instantiation is
  retained as a numerical oracle using exactly expanded BF16 input values.
- HC reads the BF16 activation already produced by LIE's activation/injection
  operator instead of repeating upstream's F32 SiLU. It preserves LIE's BF16
  projection, sigmoid, product and output boundaries. The source XOR reduction
  is retained and can differ from the former reduction's rounding.
- LIE's C17 owner validates and lends the buffers and CUDA stream; the wrappers
  allocate nothing, do not synchronize the host, and preserve graph capture.
- The HC wrapper is restricted to the model's D2560/S4/R320 single-row decode.
  Original F16 and Q8_0 are supported. Other row counts retain the Spark path.

Runtime callers are `cuda_qwen4exp_linear.c` for N4 and
`cuda_qwen4exp_hc_readout.c` for HC. See the existing SP10/SP11 entries in
`docs/DGX-SPARK.md` for validation and measured status. This import does not
claim parity with DS4's entire F32 state pipeline, MTP, or quantization options.
