<!-- SPDX-License-Identifier: MIT -->
# HC MoE clock-free compiler-boundary control — R500 preparation

No new GPU execution, normal selection or model speed result. R499 found
qualified wave intervals and a negative instrumentation delta in all six
pairs: 1.794242 to 1.717646 ms/call. That does not identify a cause or admit
timer/stamp stores into production. This control removes every timer and
diagnostic store while retaining the compiler issue/memory boundaries at the
same six positions. Its effect must be measured against the current parent.

The private kernel includes the original shared MoE register-even numerical
body. Expert/shared FMA order, runtime norm width, residual/square-sum
rounding, four original roots/barriers, half publication and next-injection
dot/fold order remain in source. There is no new dtype, quantization,
reassociation, hardware memory fence or runtime buffer. Original 112-byte,
16-argument ABI and borrowed-span/in-place-alias contract remain.

| Role | Static packets | VGPR | SGPR | LDS bytes | CTA barriers | Timer instructions |
|---|---:|---:|---:|---:|---:|---:|
| Selected register-even | 2945 | 91 | 38 | 20992 | 4 | 0 |
| Clock-free issue boundaries | 2947 | 91 | 36 | 20992 | 4 | 0 |

Both spill counters and scratch are zero. The candidate body is distinct;
all eleven parent functions and complete metadata in the private module match
selected R482. No existing production source or default is edited. All normal
R482 executable hashes remain exact; the earlier complete23function identity
proof remains R498. No fresh whole-normal compilation is claimed here.
Actual launch is256threads/wave32; metadata1024 is an inherited maximum.
Static counts do not prove speed, physical traffic, stalls or occupancy.

The exact existing16argument entry and actual graph validator are reused
through explicit symbol aliases. Twelve focused CTest cases pass, including
binding/policy/entry/graph checks in normal and ASan/UBSan/LSan builds, with
leak detection enabled outside ptrace. The new timing-label adapter retains
the original strict numerical/graph/timing reader, including mixed-label
refusals and all slow samples. The full96array/FP64/in-place/changed-input
fixture is linked to the audited12function image. No reduced oracle or
timing-only substitute is used. Build and preflight are GPU-masked, nice10,
at most two jobs, CPU98C ceiling.

Remaining: fresh frozen scope against R499 release; complete GPU numerical
arrays and FP64 witnesses, actual graph arguments/geometry/loaded image,
matched complete-operator AB/BA timings, every sample, independent full saved-
array replay, strong owned closure/release and two external scans. Numerical
and timing gates are separate. Only a favorable qualified operator proceeds
to shared C17 model integration and canonical PP2048/chunk2048/TG128 C1
qualification. MTP stays paused; normal R482 and2300PP/37AR objective remain.

[Sources, actual commands, images and pending gates](../../../../../development/validation/qwen-hc-moe-issue-fence-preparation-2026-10-28.json).
