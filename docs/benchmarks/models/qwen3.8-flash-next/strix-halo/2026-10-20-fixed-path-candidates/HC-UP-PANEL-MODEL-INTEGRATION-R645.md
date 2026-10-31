<!-- SPDX-License-Identifier: MIT -->
# R645: shared C17 HC panel ownership and actual model caller integration

The private R644 HC panel consumers are now connected to the real common model
engine. Actual DeviceModel, Executor and engine sources compile; bench, server
and captured bench link the same C17 owner and identical HIP images. Thirteen
focused CPU CTests pass, including ASan/UBSan/LSan and the actual adapter bodies
with fake vendor leaves. No GPU workload or original-model inference ran in
R645. Model launches, real memory fit, outputs and PP/TG remain unverified.
Normal R627 stays selected; MTP optimization remains paused.

## Implementation and ownership

The existing Q2 mirror lifetime is extracted into
`src/gpu_weight_mirror_owner.c`; the existing Q2 public policy API delegates to
it. HC and Q2 share allocation, creator-thread checks, source-root pinning,
queue completion before publication, immutable seal, borrower tickets, sticky
failure and close-only retry. Memory admission uses the same extracted C17
budget calculation and existing integrated-host reserve. Q2's previous tests
pass unchanged. No second C++ ownership map or numerical body is introduced.

The HC policy requires original AND uploaded F16, actual M10240/K320 metadata,
one expert and the unchanged 6,553,600-byte panel layout. F32/BF16 narrowing
cannot qualify. Before allocation the model inspects the actual two mixer
weights of each layer. It admits their complete mirror footprint alongside
future session memory, deferred scratch and the existing host reserve.
Unknown memory, unsupported original types/geometry or target use an explicit
native fallback. Allocation/pack/drain failures abort construction and remain
owned until cleanup; there is no inference retry over partially prepared data.

Preparation happens once at model construction, before capture. Both private
comparison modes prepare and retain the same original weights and mirrors:
`LIE_DIAG_HC_UP_PANEL=prepared-native` selects native consumers;
`LIE_DIAG_HC_UP_PANEL=1` selects the two panel consumers in ordinary PP2048.
These are private diagnostic choices, not public switches or default admission.
Both modes query all five native/private preparation/consumer functions before
capture, so the planned comparison does not deliberately defer private image
loading to the candidate. Actual device residency is a later GPU gate.

Every executor, including ones created after model construction, borrows the
same model mirror owner. Its ticket drops only after the existing execution
resource close succeeds. A sorted source-address index is built once at seal;
forward lookup does not allocate, prepare or scan the model. DeviceTensor,
DeviceMixer and DeviceLayer layouts stay byte-for-byte unchanged, including
for the retained batch.cpp object. The original source weights stay pinned.

| Reference | Shared candidate | Actual caller / scope |
|---|---|---|
| R644 `lie_qualify_hcp_pack` | Existing exact GPU object; C17 immutable mirror prepare callback | `DeviceModel::LiePrepareHcUpPanels` at common engine construction finish |
| Native `HcMixDeferredNorm` | Exact R644 deferred panel image, including optional original injection | Deferred branch of `Executor::HcMixPrepared`; PP2048 only |
| Native `lie_hip_qwen_hc_q8_norm_view_mix` | Exact R644 normalized-view panel image | Existing normalized-view branch; same consumed view/scales/outputs |
| Q2 model mirror owner | Common C17 immutable mirror owner and budget, Q2 policy wrappers retained | Same bench/server model root; no new numerical default |

Original packed bits, numerical plans, reductions, F32 chains, epilogues and
other native branches remain unchanged. No additional precision conversion,
CPU model forward, context cutoff or minimum gain floor is introduced.

## Actual checks

| Check | Result |
|---|---|
| Existing Q2 owner/resource suite | 7/7 pass, including normal/sanitized Q2, Q8 owner and GPU-resource contracts |
| Existing Q2 model policy suite | 2/2 normal/sanitized pass |
| New HC owner and actual adapter-body suite | 4/4 normal/sanitized pass |
| Synthetic ownership coverage | 96 unsorted source slots, eight clients, exact accounting, one preparation per source, no forward allocation, stale/unknown source refusal, outstanding-borrow refusal and partial-release recovery |
| Actual adapter bodies with fake vendor leaves | Both prepared modes, original-type/MTP/headroom fallback, deferred with injection, normalized view, failed pack/consumer and model-before-executor close refusal pass |
| Reversible source composition | Five actual files, 14 edits, 28 missing/duplicate-anchor refusals; exact inverse |
| Actual current host compilation | 16 C17/C++ commands; current-source recompilation yields byte-identical retained objects |
| Three product links and masked preflights | Bench, server and captured bench pass; common owner/policy links once from the core archive |
| Complete embedded GPU images | All three qualified images exact; every other original image exact; 36 original images become 37 after replacing two and adding the raw packer |
| Selected normal artifacts | R627 bench/server/captured and archives unchanged |

The 96-slot test is synthetic lifetime evidence, not an observation of the
loaded original model. Likewise, fake vendor callbacks and masked preflights
establish no GPU execution, model memory fit or throughput. Local monitored
work stayed below the declared 98 C bound; the observed maximum was 94.5 C.

The historical linked resource archive lacked the already implemented
`lie_gpu_resources_validate_span`. The private composition therefore refreshes
that C17 member. Removing its additive span-validator block from the current
source reproduces the preceding source exactly; existing resource contracts
pass. Omitting the ownership check or silently accepting unknown spans is not
a workaround used here.

Retained failures: the first fake backend lacked its required zero callback
(CTest exit8); the initial adapter fixture omitted `<cstdint>` (build exit1);
the link helper initially rejected the retained relative-library working
directory (exit1); and the first actual link exposed the missing resource
member (exit1). Raw outputs and initial sources remain retained. All final
checks pass; no failed GPU/model attempt is hidden because none ran here.

## Remaining model milestone

- [x] Share C17 mirror ownership, fit/accounting and original-F16 policy.
- [x] Connect actual common engine construction, both consumers and executor
  retirement; build/link all three real clients with the qualified GPU images.
- [x] Pass focused lifetime, policy, compatibility and adapter tests/sanitizers.
- [ ] Freeze and admit the matched original-Q2 model window with fresh live
  checks; record actual tensor inventory, preparation/memory and residency.
- [ ] Verify actual private launches and original-model outputs, then measure
  C1 PP2048/chunk2048/TG128 corpus walks with warmup and all ABBA samples.
- [ ] Qualify the complete context envelope and any normal delivery from model
  evidence. R644's operator gains are not global PP gains.

[Bound source/test/link receipt](../../../../../development/validation/qwen-hc-up-panel-model-integration-r645-2026-10-31.json).
[R644 actual GPU operator results](HC-UP-PANEL-COMPONENT-R644.md).
[Latest actual tests](LATEST-EXPERIMENT-TESTS.md).
