<!-- SPDX-License-Identifier: MIT -->
# GLM predictor accepted-prefix history

`LIE_GLM53_MTP_PREDICTOR_HISTORY` is an opt-in C17 state optimization for
the original GLM-5.3-Flash predictor. It leaves the generic and named Kyojin
candidate profiles OFF until an original-model comparison is available.
The predictor remains a separate layer-45 DSA state with the existing original
GGUF weights and numerical kernels.

The draft loop consumes the pending frontier input, then up to two preceding
proposals. Each of its three possible steps already computes the DSA rolling
tail needed after that consumed input prefix. The option saves the 4 KiB tail
after every successful draft step. When verification emits one to three
tokens, reconciliation selects the corresponding saved tail (or retains the
current tail for the full draft prefix), advances the predictor position, and
updates the pending hidden and carry buffers. It avoids checkpoint restore,
GPU-to-host reads of those two buffers, and the repeated predictor forward
for that accepted prefix. The append-only latent/pool arrays remain governed
by the accepted position. A zero-token result restores the checkpoint;
the accepted-all-plus-bonus case still uses the existing replay path because
the predictor has not consumed its final accepted proposal.

This adds three 4 KiB GPU tail buffers per MTP session. The GPU memory estimate
also now counts the existing 4 KiB predictor checkpoint tail, which the prior
estimate omitted. The option is rejected at configure time without MTP.
Cancellation, failed GPU operations and ownership retain the existing
transaction/poisoning behavior. No public ABI, reactive policy, cache format
or serving route changes.

The source and CMake option compile locally with MTP enabled. Focused
session-lifetime, executor-contract and batch-graph CTests pass in Debug and
ASan/UBSan. The first sanitizer run failed solely because LeakSanitizer cannot
operate under the test environment's ptrace; rerunning with
`ASAN_OPTIONS=detect_leaks=0` passed all three. These are CPU/fake-GPU checks:
they cover allocation/teardown and host contracts, **not** the GPU tail
contents or model performance. [Exact validation exits](../config/glm53-mtp-predictor-history-cpu-20261012-validation.json).

Matched Release `synapse-lie-bench` binaries are saved locally with only this
option changed across 59 GLM boolean CMake settings. Both masked identity
commands exit 0. [Build receipt, hashes and paths](../config/glm53-mtp-predictor-history-build-20261012.json).
These builds do not establish device MTP support or a performance gain.
The MTP comparison must use `--suite core --model-mtp PREDICTOR.gguf`;
the direct benchmark suite reports MTP as unavailable. Both binaries expose
the core MTP CLI in masked `--suite core --help` checks.

Next device evaluation should compare saved OFF and ON MTP binaries with the
same original antirez model and physical IDs, recording draft/accept counts,
TG, predictor work and memory separately from plain AR. A focused device
state check should cover correction after zero, one and two accepted drafts,
full acceptance plus bonus, EOS and cancellation. Output differences are
diagnostic; failed requests do not supply rate evidence. No `.157` window was
started for this source change.
