<!-- SPDX-License-Identifier: MIT -->
# R786: current decode intake and private generic-Q8 CU preparation

The two already closed R785 original-model profiles are read-only inputs.
Both profile case reviews and complete trace hashes are checked before and
again after extraction. All 36 decode names are classified; zero duration is
unknown. Embed, 48 routers, 48 Q2-down and 36 GDN calls establish exactly one
diagnostic decode step per arm at 256K. Nine accounting defects are refused.
No live model-walk samples or new GPU commands are used by this intake.

| Control family | Kernel ms per diagnostic step | Kernel share |
|---|---:|---:|
| Q8 and small dense projection | 18.903373 | 50.5642% |
| HC projection and mixing | 7.094579 | 18.9771% |
| routed experts and preparation | 4.783831 | 12.7962% |
| attention and indexer | 4.064646 | 10.8724% |
| GDN and PLE recurrent state | 1.334721 | 3.5702% |
| Q8 activation quantization | 0.448184 | 1.1988% |
| expert router | 0.286912 | 0.7675% |
| expert counts and combine | 0.174872 | 0.4678% |
| activation and casts | 0.147355 | 0.3942% |
| normalization | 0.131157 | 0.3508% |
| runtime buffer operations | 0.007720 | 0.0207% |
| embedding | 0.007520 | 0.0201% |

Kernel sum 37.384870 ms, instrumented span
57.185835 ms and gaps 19.800965 ms close exactly.
These are instrumentation costs, not sustained AR throughput or production
scheduler overhead. Physical DRAM traffic, occupancy and hardware ceilings
remain unmeasured; logical source-byte rates cannot substitute for them.

The already selected cooperative Q8 CU body takes 8.723042 ms/48 calls.
The distinct generic ungated Q8 body takes **4.531560 ms/122 calls**. Its
six historically reached shapes are M2560/K6144, M2560/K640, M2560/K2560,
M10240/K2560, M512/K2560 and M128/K2560. The generic symbol does not resolve
all K values; do not assign its full time to K6144 from a logical byte share.
[Retained reached-shape/source price](Q8-CURRENT-SHAPE-PRICE-R703.md).

## One distinct compiler-mode hypothesis

Prepare CU execution for that generic singleton leaf, separately from the
already selected K2560 cooperative body. The private HIP TU directly includes
the unchanged original generic body and its exact native helper/template;
only its symbol and explicit `-mcumode` option differ. No second maintained
numerical body, new layout, quantization, precision change, load/FMA/reduction
rewrite or global compiler option is introduced. Expected resources remain
unverified until actual HIP compilation and descriptor/ISA inspection.

The private actual enqueue uses the real C17 native planner, retaining its
32-thread launch, eight device arguments, padded input stride and caller-owned
stream. Explicit ordinary-AR semantics exclude prefill/MTP; native policy
excludes HC/ahead/multi-row leaves; the existing cooperative and planar-vocab
eligibility functions exclude those separately selected paths. Like the native
raw-pointer API, this entry borrows spans already validated by its caller.
It has no byte lengths and does not claim to validate them or execute on GPU.

Actual C17/C++20 normal and ASan/UBSan/LSan builds and both recorder runs pass:
18 enqueues and 594 pre-enqueue refusals per mode, with six reached shapes,
three numerical corners, default/private streams and sticky launch errors.
Eight source-drift controls pass, including reduction-helper mutation. An
initial ambiguous extraction-marker refusal remains exit1; the corrected
function-specific boundary preserves the full native declaration hash.
No local CMake/CTest or HIP execution is claimed. Local CPU peaks remain
below98C, all GPU visibility masked; no .157 build or inference was added.

## Remaining gates

- [x] Refresh phase attribution from the actual current closed profiles.
- [x] Prepare exact-source private leaf and real-planner enqueue; CPU checks.
- [ ] Compile the isolated gfx1151 TU; verify complete native/control images,
  compiler mode, eight-argument ABI, resources and machine instructions.
- [ ] Full fixed-operand GPU numerics/FP64/guards/graphs and matched operator
  timing, importing the retained native object without rebuilding it.
- [ ] If beneficial, integrate through shared C17 selection and qualify the
  normal artifact/model at the frozen corpus-walk protocol.

The owner-requested Terminal Bench Mini nothink+MTP window takes priority
after current R785 closes; this preparation grants no later GPU window.
Normal R757 remains selected, MTP optimization paused, 2300 PP/37 AR open.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r786-q8-generic-cu-preparation/`.
