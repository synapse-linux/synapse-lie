<!-- SPDX-License-Identifier: MIT -->
# Selected MLX final projection: source correspondence

Reference: the recipe-patched TensorFold source in
`third_party/tensorfold-v061-path/manifest.json` (`17c73e18`, recipe
`4c0dea8e`). Scope: one-GPU affine4/group32, five-stream AR without MTP;
physical token IDs, prompt-only, decode-only and converged mixed rounds.
This is a source operation/caller ledger. It does not assert generated-code,
model-value, fault or performance acceptance.

| Ordered original operation | Selected native operation and precision boundary |
| --- | --- |
| `forward.py::layer_forward` returns the final MoE pending `(mode, branch, weights, inject)`; `compute_mixed` keeps separate pending tuples for decode and prompt and calls `finish` in that order. | `src/cuda_qwen_collective_forward.c::lie_qcol_layer` saves each role's pending descriptor, with decode/prompt slices of the one expert result. `lie_qcol_finish` visits role 0 then role 1. |
| `finish` copies `b.h[:R]` to `b.streams[:R]`, then `_writeback` consumes the pending branch and writes BF16 streams plus F32 PSS partials. | `finish_batch` copies the complete BF16 H window into STREAMS, then queues the pending `lie_cuda_hc_writeback_guard_enqueue` with H/HOUT both STREAMS. `hc.cu::writeback` uses F32 branch accumulation and BF16 publication, then F32 PSS. Native mode 3 handles original mode 4's ordered F32 K-slice summation; both original modes 3/4 enter the same summation branch in `glue.py::_hc_writeback`. Mode 2 is the original ordered MoE slot/weight reduction. |
| Prompt `finish`: if several endings, gather PSS and STREAMS at each ending row in piece order; if zero/one ending, use the last row or the only ending. The readout runs even when `logits=False`. | `begin` appends each ending row in segment order, and `gather` uploads that list. `finish_batch` gathers both planes into disjoint scratch before replacing the PSS prefix; the single-row path slices STREAMS and copies one PSS row. With no ending it selects the final row and queues HC readout without head projection. |
| `_readout(mixer)` normalizes from F32 PSS, rounds normalized streams to BF16, applies the selected down/activation/up/mix path, and produces BF16 MIXED plus F32 group sums. | `hc_args(..., mixer, has_inject=0)` binds STREAMS, PSS, scale, NORMED, MIXED and MIX_SUMS. `lie_cuda_hc_prompt_guard_enqueue` selects the fused decode or eligible prompt up/mix path; otherwise `lie_cuda_hc_guard_enqueue` queues norm, down, act, up and mix. Detailed HC numerical-body/layout correspondence is tracked in the separate HC prefill/decode source gates. |
| If `logits=True`, `_mm(b.mixed, w.head, b.xs_mixed, b.logits)` selects prompt/decode QMM. With `f32=False`, the ordered F32 accumulator/split-K reduction rounds once to BF16 output. If `logits=False`, return after readout. | `finish_batch` binds MIXED and MIX_SUMS to the selected global head QMM, with `mode=prefill`, `m=selected rows`, `n=vocab`, `k=hidden`, and BF16 LOGITS. `lie_cuda_head_prompt_enqueue` runs HC then summed QMM; `lie_cuda_head_readout_enqueue` runs HC without QMM. |
| `compute_mixed` returns decode logits and only the prompt ending logits. | `lie_qcol_finish` records all decode head rows and exactly `ends_count` prompt head rows. `snapshot` publishes only those BF16 row spans; sampling reads decode then prompt rows. |

The mapping above closes only the final-projection caller and precision-boundary
source item in `SOURCE-CONVERSION-GATE.md`. It does not close the HC numerical
body gates, MoE/QMM operator gates, sampling gate or later State/logit checks.
