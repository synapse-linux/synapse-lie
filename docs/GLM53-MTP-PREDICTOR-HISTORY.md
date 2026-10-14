<!-- SPDX-License-Identifier: MIT -->
# GLM predictor accepted-prefix history

`LIE_GLM53_MTP_PREDICTOR_HISTORY` is an opt-in C17 state optimization for
the original GLM-5.3-Flash predictor. It leaves the generic and named Kyojin
candidate profiles OFF until an original-model comparison is available.
The predictor remains a separate layer-45 DSA state with the existing original
GGUF weights and numerical kernels.

The first draft consumes the pending target token and hidden state. Its DSA
tail is therefore the exact state needed when verification emits one token,
including a first-token correction. The option saves that 4 KiB tail and
reuses it for one-token reconciliation, avoiding checkpoint restore, two
GPU-to-host reads and one predictor prime row. Later drafts consume predictor
hidden states, whereas the verified replay consumes target hidden states;
their tails can differ. Zero output and two or more emitted tokens therefore
use the existing rollback/replay path. The append-only latent/pool arrays
remain governed by the accepted position.

This adds one 4 KiB GPU tail buffer per MTP session. The GPU memory estimate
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

The initial three-tail implementation compiled locally, but source review
found the hidden-state mismatch above before any device run. Its saved Release
ON/OFF binaries are obsolete and must not be used for rate claims.
[Superseded build receipt and hashes](../config/glm53-mtp-predictor-history-build-20261012.json).
The MTP comparison must use `--suite core --model-mtp PREDICTOR.gguf`;
the direct benchmark suite reports MTP as unavailable. Both binaries expose
the core MTP CLI in masked `--suite core --help` checks.

The corrected one-tail ON/OFF Release executables are now saved with only the
history switch differing across 59 GLM boolean CMake settings. Their hashes,
build exits and masked core CLI checks are in the
[current build receipt](../config/glm53-mtp-first-tail-build-20261012.json).

The first device comparison uses rebuilt OFF and ON MTP binaries with the same
original antirez model and physical IDs. A focused state check is still needed
for correction after zero, one and two accepted drafts, full acceptance plus
bonus, EOS and cancellation. Output differences are diagnostic; failed
requests do not supply rate evidence.

The matched `.157` 16K C1 MTP comparison has now completed. Four ON/OFF/OFF/ON
requests and independent review exited 0, and 46/46 artifact hashes verified.
ON decode averaged **5.393 t/s** versus **6.091 t/s** OFF (−11.468%). ON
accepted 48 of 238 drafted tokens per request versus 57 of 209 OFF and needed
80 versus 71 decode calls to emit 128 tokens. The two samples in each arm
repeated exactly; generated IDs first diverged at index 117. This is a rate
regression regardless of whether that output difference affects task quality.
The option remains OFF. Single-step predictor draft state and batched replay
state may differ numerically or in a cache side effect; that cause is not yet
established. [Full result and closure](../config/glm53-mtp-first-tail-core16k-157-20261012-r1-results.json).
