<!-- SPDX-License-Identifier: MIT -->
# R786: current decode intake and private generic-Q8 CU preparation

The future component's borrowed-span and actual eight-argument graph contract
now compiles as C17. The existing actual enqueue recorder checks36graph
contracts and684invalid graph/span cases per normal/sanitized run, in addition
to18entries/594existing pre-enqueue refusals. Exact weights/null gate/input/
output pointers, K/M/padded input stride/valid-token count,32threads,grid,
zero dynamicLDS and disjoint aligned bounded spans are required. Tail cases
K96/K544 and M1/M13/M17 remain included. Source-independent C17 planners are
linked; ASan/UBSan/LSan stay enabled. No HIP/device graph/array/performance
qualification is claimed. Initial -Wtype-limits failure and its corrected
portable checked-size products are retained under graph-host[-corrected]-thermal.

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


## Selected native machine-code baseline, read-only CPU audit

The exact selected R757 captured binary and all39embedded images are verified
against its strong-bound build receipt. Reuse an existing identical full
vector image instead of extracting another module copy. Its complete bytes
also match the sole code object inside the original selected archive member
`vector.hip.o`; the member SHA is retained for later control import without
recompilation. Bench/server/captured use the same exact fatbin. All96native
kernel metadata records remain; the selected generic symbol occurs uniquely
and matches the actual122calls in both current closed profiles.

| Actual selected generic kernel property | Value |
|---|---:|
| Whole function, byte-checked | 464 bytes / 82 static instruction packets |
| VGPR / SGPR | 14 / 12 |
| LDS / scratch / spills | 0 / 0 / 0 |
| Explicit device arguments / kernarg bytes | 8 / 48 |
| Wave / maximum workgroup | 32 / 32 |
| WGP mode descriptor | 1 |
| CTA barriers / DS operations | 0 / 0 |

Full function hash`228f1ab72200e24ebdceb7a36ae895d3d275cfe8c88a5297848fa2baba6a7b96`;
whole native module hash`c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e`.
The inventory includes the full loop and return, not just a prefix or first
end instruction. Two integer dot4 packets, one F32 multiply and one mixed
F32 FMA packet implement its original quantized scale/accumulator path.
Five static load/dependency wait packets remain; these are distinct from
block barriers and cannot be removed without preserving the actual data
dependencies. Static packet counts are not dynamic executions or timings.

Ten wrong metadata/symbol/argument/mode/code-byte/coverage controls fail.
This audit performs no GPU API, model payload read, compilation or new timing.
The unique embedded image plus matching trace symbol is the stated binding;
a new live capture of the vector module is not claimed. CU candidate emitted
bytes/resources/numerics/performance remain unverified. The native WGP flag
confirms the proposed compiler-mode axis is distinct; low native registers
and absent barriers alone predict neither a CU gain nor a hardware ceiling.

R793 adds a reusable strict C17/C++20 encoded FP64 witness for every output
row, separate from the existing sampled helper. Normal and ASan/UBSan/LSan
host runs cover45fixtures/92955positive rows/243counted refusals per mode,
plus a hand-priced dot and row-swap checks. This closes checker preparation
only; actual candidate HIP/device arrays, graphs and timing stay open.
[Full-row witness](Q8-GENERIC-NUMERICAL-WITNESS-R793.md).

R795 now prepares the complete operator client with the exact imported native
object, shared C17 operands and intended90full numerical/reference pairs,
changed-input graphs and both eager/graph rotating-bank timing. Actual host
type checks use43exact SDK headers; CPU normal/sanitized fixtures pass.
Device compilation/execution, independent archive review and admission remain
open. [Operator preparation and checklist](Q8-GENERIC-CU-OPERATOR-PREPARATION-R795.md).
