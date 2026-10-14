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

The benchmark passes the same original `GLM-5.3-Flash-Q2.gguf` path as both
`--model` and `--model-mtp`. `lie_backend_open_mtp` checks that target and
predictor resolve to the same device/inode, opens the model once, and admits
MTP only when its embedded layer-45 predictor is ready. The retained draft
and acceptance counters confirm that the embedded predictor ran. The
paired-head DSA experiment instead runs in AR mode with `--model-mtp` absent,
so its decode result does not depend on these predictor files or counters.

`LIE_GLM53_MTP_VERIFY_BATCH_HEAD` defaults OFF and requires MTP and Qwen
MMQ. A single verified row still uses the original matrix call. The
batched path uses the existing 4096-by-154880 Q8 dense planner and scratch
budget; the shared-head weight type and shape are checked before dispatch.
The selected `synapse-lie-bench` build ID carries `mtp-verify-batch-head`.
The explicit `KyojinCandidate.cmake` profile selects it after the matched
original-model test; the general default remains OFF.

Two full Kyojin-candidate Release executables compile on `.155` with the GPU
masked. Their CMake boolean flags differ only in this selector. The batch
graph and session-lifetime CTests pass 2/2, and the masked `--build-info`
command exits 0. [Hashes, flags, and binary paths](../config/glm53-mtp-verify-batch-head-build-20261012.json)
preserve the matched pair. The original-Q2 comparison on `.157` used 16K
physical IDs, C1, chunk2048, TG128, cache off, and MTP draft3, in
candidate/control/control/candidate order. All four requests and the
independent review exited 0. Candidate MTP decode averaged **6.213367**
versus **6.104718 tokens/s (+1.779753%)**; both candidate samples exceeded
both controls. Prefill averaged 417.536526 versus 417.309204 tokens/s
(+0.054473%), with identical prefill dispatch. Every request emitted 128
tokens with `length` finish; each used 71 decode calls, drafted 209 tokens,
and accepted 57. The gain therefore reflects faster verification work,
not a changed draft-acceptance rate. Numerical/output differences were
diagnostic rather than a performance veto.

The independent reviewer passed; 46/46 collected artifact hashes matched.
Strong closure under five original leases, release, and two external scans
passed, with no owned GPU client or held lease. This is a two-sample-per-arm
16K result, not a full context curve or an AR decode improvement.
[Full samples and receipts](../config/glm53-mtp-verify-batch-head-core16k-157-20261012-r1-results.json).
