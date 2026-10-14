<!-- SPDX-License-Identifier: MIT -->
# Flash prefill: Qwen dense Q8 WMMA

The opt-in GLM prefill now calls the retained LIE/Qwen dense matrix paths for
all 417 rank-two Q8 projections, including the 68 K128 low-rank projections.
The original 22 per-head Q8 MMQs and final-token vocabulary vector remain
separate. The actual model trace verifies 121 F16 and 296 I8 WMMA launches,
788 logical prefill projections in 746 matrix kernels, and 810 projections per
decode step. This closes another dispatch gap; it does not complete Qwen reuse.

## Measured result

One new original-weight run uses the existing, unchanged `synapse-lie-bench`
on the owner-reserved .155: physical input 2048, chunk 2048, capacity 4096,
C1, greedy AR, 128 generated tokens, cache off, zero warmups and one repetition.
Installed ROCm trace settings match the saved compact-expert parent. That
parent is neither rebuilt nor rerun. These are instrumented diagnostic times,
not canonical .157 performance or a matched comparison with Qwen.

| Metric | Retained compact parent | Dense Q8 candidate |
|---|---:|---:|
| Executor prefill, seconds | 12.468642 | 12.054312 |
| Equivalent diagnostic PP, tokens/s | 164.252 | 169.898 |
| Executor decode, 128 tokens, seconds | 14.770148 | 14.292222 |
| Equivalent diagnostic TG, tokens/s | 8.666 | 8.956 |
| Q8 prefill kernel sum, including unchanged heads, seconds | 2.095083 | 0.953597 |
| DSA attention kernel sum, seconds | 4.020135 | 4.048208 |
| IQ2 expert kernel sum, seconds | 1.361396 | 1.393055 |
| Q2 expert kernel sum, seconds | 0.841786 | 1.066356 |
| KDA kernel sum, seconds | 1.084119 | 1.362999 |
| BF16 plus F32 router kernel sum, seconds | 1.725249 | 1.783138 |
| Activation packing kernel sum, seconds | 0.270497 | 0.226384 |
| Prefill gap outside GPU busy union, seconds | 0.018796 | 0.154460 |
| Decode kernel sum, seconds | 12.407256 | 12.390219 |
| Setup `hipHostRegister`, seconds | 3.473204 | 7.103894 |
| Complete core job, seconds | 33.390346 | 35.603823 |

Q8 kernel time falls 54.484%, but complete prefill time falls only 3.323%
(equivalent rate +3.437%). The expert/KDA/gap variations are retained, without
outlier removal or normalization. Complete job time increases as setup grows.
Decode implementation is unchanged; its elapsed variation is not attributed
to this prefill change. The observed prefill remains far below the retained
Qwen rates and does not justify attributing the whole difference to model size.

Both outputs reach 128 tokens and finish by length. Their first 18 IDs match;
token 18 differs, 576 versus 9641. Full continuations are retained, decoded
offline using the existing bounded tokenizer header and cross-checked against
saved parent text. There is no independent task-quality or logit qualification.
The preceding compact expert synthetic threshold failures remain preserved.

## Implementation and source

`tools/prepare-glm53-qwen-dense.py` selects and verifies six small files from
the independently retained owned LIE/Qwen snapshot based on Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. The source snapshot includes LIE
changes; it is not pristine upstream. Exact source/extract hashes and MIT
license are recorded in `config/glm53-qwen-dense-port.json`.

The C17 planner applies Qwen's shape rule: F16 activations for M >= 2048 and
K <= 2560, otherwise tiled I8 activations. It bounds K/M/T, vector alignment
and scratch. The selected F16 body removes inactive attention/SSM/mHC branches
and optional arguments; Q8 loading, accumulation and stores are retained.
The W8A8 body and both tiled quantizers are selected unchanged. No upstream
executor, scheduler, allocator or model state is imported.

Private HIP wrappers validate every descriptor before writes, including late
short/unaligned buffers, writable aliases and live map overlap. Matching
gate/up pairs prepare one input in the existing FIFO scope. All prefill tails
remain PREFILL. Existing `GB_SCRATCH` is bounded for both formats; the 44-buffer
ownership structure and persistent KDA/DSA state remain the same. No public
ABI or metrics fields are added. Small token capacities include 16-token I8
tile padding in scratch accounting. The existing build trees are reused and
both parent and candidate binaries are retained separately.

Original Q8 weight bytes stay unchanged. F16 input/weight expansion and I8
activation preparation differ numerically from the prior generic MMQ/direct
F32 route. Passing synthetic tests therefore does not prove unchanged model
quality. FIFO reuse is not an isolated measurement of reactive speedup.

## Validation and evidence

Five focused Release CTests and native ASan/UBSan/LSan counterparts pass:
dense/batch layouts, full graph bindings, session lifetime and executor
contract. Single/paired dense failures exercise drain/poison/publication.
The offline trace analyzer's nine checks pass, including refusal of one
generic fallback even when the total projection count still matches.

The existing GPU numerical fixture adds eight new-only cases, including
K/M 4096/4096, 128/8192 and 1536/16384 at T2048, short/tail geometries and
both quantizer branches. Every live activation is checked independently;
packing differences are zero. Grouped and separate outputs match in full,
all outputs are finite, input/weight bytes and guards survive, and invalid
buffer/map cases refuse before mutation. All 30,672 independent FP64 dots
pass the unchanged `8e-5 + 5e-5*abs(expected)` threshold. Small outputs are
exhaustive; large outputs use samples. Maximum absolute delta is 0.000137407.
The large elementary assertion count is not a quality sample count.

Functional and model child/runner exits are zero. The model CPU peak is
92.875 C. Its 504 frozen files, unchanged 333-file benchmark core and original
six-stat model identity verify. Release 17:37:54.464517 UTC and independent
closure 17:38:10.171283 UTC verify retired processes/groups, empty global KFD,
collected hashes and the free original lease. All four final notices succeed.
No own GPU job, lease, waiter or other-host intent remains. Raw traces are
retained; a verified 14,080,580-byte lossless archive is included in the checkpoint.

An offline archive verifier initially required an installed profiler binary
as a source-archive member. Its exit 1 is preserved; installed tool hashes
are checked separately and repository members verify. No model replay occurs.

[Operator qualification](../config/glm53-qwen-dense-functional-qualification.json),
[complete-model comparison](../config/glm53-qwen-dense-model-qualification.json),
[trace attribution](../config/glm53-qwen-dense-attribution-155-r1.json).

## Next high-cost work

DSA attention still costs 4.05 seconds: adjacent lanes read different latent
rows while each accumulates 512 dimensions serially. Reuse of key tiles and
coalesced access should be investigated before another expert micro-change.
BF16/router prefill costs 1.78 seconds and still groups only four tokens;
wide matrix execution remains missing. KDA costs 1.36 seconds and needs a
Flash-specific state-loop review. Dedicated/fused decode and independent
quality/state/long-context qualification remain open.
