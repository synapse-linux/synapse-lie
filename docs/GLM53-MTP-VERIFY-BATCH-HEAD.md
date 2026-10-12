<!-- SPDX-License-Identifier: MIT -->
# GLM MTP verification output head

The original GLM Q2 target verifies up to three draft positions per burst.
Before this experiment, `prefill.inc` projected each verified hidden row
separately through the shared 154,880-row Q8_0 output head. The rows and
their logit destinations are already contiguous and token-major. Kyojin's
pinned [generator](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/generator/generator.py)
passes the short verification batch through one target forward; LIE now has an
opt-in adaptation that calls its existing original-Q8 batched projection
once for two or three rows. It does not import Kyojin's EXL3 weight format,
change the predictor, or alter plain autoregressive decode.

`LIE_GLM53_MTP_VERIFY_BATCH_HEAD` defaults OFF and requires MTP and Qwen
MMQ. A single verified row still uses the original matrix call. The
batched path uses the existing 4096-by-154880 Q8 dense planner and scratch
budget; the shared-head weight type and shape are checked before dispatch.
The selected `synapse-lie-bench` build ID carries `mtp-verify-batch-head`.

Two full Kyojin-candidate Release executables compile on `.155` with the GPU
masked. Their CMake boolean flags differ only in this selector. The batch
graph and session-lifetime CTests pass 2/2, and the masked `--build-info`
command exits 0. [Hashes, flags, and binary paths](../config/glm53-mtp-verify-batch-head-build-20261012.json)
preserve the matched pair. This verifies source integration, not GPU
execution or speed. The next performance comparison is the fixed original-Q2
16K C1/chunk2048/TG128/cache-off `synapse-lie-bench` workload on `.157`,
with both arms running the same physical token IDs. Record PP, TG, drafted
and accepted counts, decode calls and all request exits. A changed output
sequence is diagnostic; a failed request has no rate. Keep the option OFF
until that comparison establishes a useful gain.
