<!-- SPDX-License-Identifier: MIT -->
# R839: shared model selection for the qualified indexer word mark

## What changed

The shared C17 selector now exposes a private word-mark qualification point.
It requires the existing ordinary-prefill guard, batch2048, rows512,
heads4/dim128, ratio4, budget512, mask_words2050, max_blocks65600,
parent context end262144 and first_token1536. The last512 queries therefore
have the same absolute positions as the measured R838 operator. Other three
subcalls, other depths, middle/decode, captured, MTP, vision and unqualified
targets retain their existing paths. No context interpolation is introduced.

The common transitional model recipe serves both bench and server. Its three
reversible edits add the header, a process-immutable private request flag and
the enqueue choice. The complete inverse recovers the actual selected R757
executor bytes; no executor/session signature or numerical body changes.
The existing ordinary-session gate remains authoritative.

The new HIP translation unit includes the existing four-query F32 scorer and
adds two enqueue entries sharing that scorer. One publishes with the native
mark; the other calls the retained R830 word-mark object. There is no HIP launch
interceptor in this model path. The CMake private composition imports only the
exact object SHA256
`84c5b5d0a3846cbe910390e81837c12c02473bbc869418ebf18c56628d4e5458`.
The parent builder forwards the private option and object identity into the
runtime builder. Normal selection stays unchanged.

This prepares a model comparison. It does **not** establish that the new HIP
translation unit compiles, that its machine function matches the retained
scorer, or that an original-model request reaches the new mark.

## Actual local checks

All45 recorded commands exit0, with GPU visibility masked. Ten CPU executables
perform28 test executions in normal and ASan/UBSan/LSan modes. Peak observed
CPU temperature is77.375C under the local98C guard.

- C17 policy: one admitted physical-context/subcall point and264218 native
  cases per mode, including every corpus frontier through258K, all possible
  subcall offsets, null requests, overflow and unsupported geometry.
- Actual HIP host entry body under a CPU recorder:90 accepted and44 refused
  entries per mode. Every argument, grid, block, stream and score/mark ordering
  is checked. Refused spans submit nothing. These are recorder calls, not GPU
  launches or numerical results.
- Actual emitted model expressions:529 cases per process, across private,
  normal and unqualified builds and four request-flag values. An accepted
  producer failure returns the original error without retrying another
  producer. Unsupported clients link atO0 without HIP entry definitions.
- Thirteen composition mutations are rejected. The original selected
  four-query object and qualified word object hashes remain exact.

264 actual compiler dependency files are rehashed. Thirty focused CTests are
declared for the masked target build; **zero CTests were executed locally**,
because CMake/CTest are unavailable. No dependencies were installed.

## Performance evidence and remaining work

R838 remains the last GPU result: complete-operator mean4.489827ms native versus
4.460593ms word at256K, latency−0.651134%, with both order strata favorable.
This is an operator result, not a new model PP/TG result. Short/mixed points
remain retained as negative or inconclusive evidence.

- [x] Shared C17 policy and private bench/server recipe.
- [x] Direct two-entry HIP host binding, without qualification interception.
- [x] Actual normal/sanitized CPU policy, ABI and composed-caller checks.
- [x] Actual target CTest execution and full shared-model compile/link,R840.
- [ ] Exact compiled scorer function/ABI/numerical-control audit and complete
  linked/loaded image identities. R840 closes compiled/linked checks;actual
  model loaded-image/dispatch evidence remains pending.
- [ ] Actual eager model route proof, including native short-context fallback.
- [ ] Matched original-model warmup/ABBA corpus walk, PP2048/chunk2048/TG128,
  same physical IDs/cache protocol, through256K; retain all samples.
- [ ] Default delivery only if the full-model evidence supports it.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r839-indexer-word-model-integration/analysis.json`,
`attempt1-host/commands.json`, `attempt1-host/result.json`, source-bound
`caller.inc`, normal/sanitized outputs and `attempt1-thermal/result.json`.
This step creates no remote stage, GPU/model work, lease, reservation or future
grant. The latest actual strong/release remains R838; R757 stays selected and
MTP optimization stays paused.
