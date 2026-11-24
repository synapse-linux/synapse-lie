<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 output shared-model preparation — R599

The private comparison now reaches the real model's existing dense C ABI. Bench,
server and captured bench link the same C17 selector and identical complete GPU
composition. No kernel is recompiled. Normal selected R584 remains unchanged;
actual original-model launch, output and PP/TG acceptance are still pending.

## One shared policy and unchanged numerical code

The bounded original-Q8 address/shape arithmetic moves without changes from the
qualification header into `include/lie/qwen_output_q8_address.h`. The old include
forwards to that single definition. `src/models/qwen_output_q8_address.c` owns
the exact measured2048-row/M2560/K6144 policy, checked source/input/output spans,
alignment and nonoverlap. Its predicate never reads device pointers. Unmeasured
rows, narrow/AR/speculative rows, tails and other tensor shapes use the retained
native route. Rejected plans leave the caller's plan unchanged.

The immutable R596 object is reused from the R598 actual GPU qualification.
`objcopy` renames one host C symbol and its relocations to
`lie_hip_qwen_dense_f16_retained`. The existing public C entry is implemented by
`output-q8-model-entry.cpp`, which invokes the shared C17 predicate, then either
the already-qualified buffer enqueue or that retained native entry. There is no
linker wrap, kernel import, GPU compiler invocation or duplicated numerical body.
The diagnostic `LIE_DIAG_OUTPUT_Q8_BUFFER` is private, OFF when unset/invalid;
both arms use the exact same binary, not different kernel compositions.
A candidate enqueue failure is returned directly, without retrying native work.

## Actual linked caller and invariant evidence

| Boundary | Evidence |
| --- | --- |
| Provider caller | Existing recurrent executor calls `DenseF16Gemm` for `ssm_out`; actual selected archive's `kernels.hip.cpp.o` references the public dense C entry. All original provider members except the bound numerical member remain byte-exact. |
| C17 owner | Both core116existing members and matrix47existing members remain byte-exact; only the new selector object is added. Actual link maps select the single core definition. |
| Numerical image | Complete27-function image matches R598 exactly: `1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7`. All25normal functions/fullmetadata and all12original host entries, including the renamed native entry, match R584. |
| Remaining GPU code | All other35complete images match; total36images in both retained normal and private products. |
| Clients | Bench, server and captured client share the same HIP fatbin and selector. Masked build-info/help pass; inherited build IDs are not presented as new source identities. |
| Model selection | Static caller and linked products established; runtime selection remains unverified until a separate original-model trace. |

## Focused host checks

14 CTests pass, including ASan/UBSan. Ten normal/sanitized environment cases
exercise201 actual entry/forwarding cases each, including unchanged false
returns without fallback retry. Null/misaligned/overflowing/overlapping spans,
other shapes, AR and partial rows stay native. Four retained qualifier tests
recheck128 accepted shape/alignment/arm bindings,2304 pre-enqueue refusals and
128 sticky HIP failure checks per mode;491520 reached offsets agree with the
independent original64-bit oracle per mode. These are host contracts, not new
GPU or task-quality evidence.

An initial publication extractor exits1because it only reads records beginning
with a `passed` key, omitting four existing records beginning with `GPU_used`.
The exact failed reader is retained; corrected extraction checks all14 actual
JSON proofs and individual CTest pass records. No source/test/numerical gate
was changed or rerun to hide that error. Local CPU peak74.75C, limit98C, GPU
visibility masked throughout. No .157stage/job/model/FD/lease/waiter/reservation.

## Remaining gate

Freeze one new live scope against the verified R598 release. Use the same R599
bench binary in OFF/ON ABBA, original fixed physical corpus IDs, canonical
PP2048/chunk2048/TG128 C1 AR, cache settings and process lifetimes matched.
Keep existing output-tile alternatives OFF; explicitly verify the reached output
kernel and complete loaded images in separate diagnostic profiles. Retain full
outputs and every measurement/order stratum. Report PP and unchanged-dispatch
AR separately. No MTP, numerical narrowing or automatic admission is inferred.

The small R598 complete-operator aggregate positive remains order-dependent;
no model speedup is claimed by this preparation. Broader P01/P05 and2300PP/37AR
work remain open. Last actual release stays R598; no future grant.

[Receipt](../../../../../development/validation/qwen-output-q8-address-model-preparation-2026-10-30.json).
