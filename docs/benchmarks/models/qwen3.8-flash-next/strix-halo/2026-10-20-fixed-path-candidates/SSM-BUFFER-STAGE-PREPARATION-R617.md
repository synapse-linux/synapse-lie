<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer SSM observation: source preparation R617

This delivery is CPU/static preparation only. No new GPU/model command,remote
build or device admission occurs. R584 stays selected,MTP stays paused. R616's
actual numerical pass/timing negative/strong release are unchanged.

## A failed instrument is not a diagnosis

The proposed eight-marker instrument sampled a middle K64 stage to separate
commit/barrier,lookahead issue and matrix work. Static qualification rejects
it:the initial version gains hidden grid arguments,a424byte kernarg segment,
1116bytes scratch and406spilled VGPR. Explicit bounded grid addressing and a
runtime sample index remove hidden arguments,but still leave1084bytes scratch
and390spills. Neither instrument is run on GPU;their source,metadata,objects'
SHAs and failed audit remain retained. No threshold was relaxed to admit them.

The first external-marker ISA reader also refused because it counted a
non-realtime s_sendmsg instruction alongside four s_sendmsg_rtn_b64 instructions.
The correction checks the exact realtime opcode and all four
MSG_RTN_GET_REALTIME operands. That reader failure is preserved separately.

The saved R191 known-work experiment already disproves reliable LDS-counter
persistence after a host gap. Definitions in the installed counter catalog do
not qualify them. Reusing those counts without a new control would manufacture
an apparent zero-stall result. No counter or hardware-bandwidth claim follows.

## Bounded four-marker instrument

A reversible three-edit build projection adds four external markers to the
single canonical numerical body without removing any native guard or adding
another numerical source owner. The canonical body bytes are unchanged.
Selected original-Q8 buffer-mode2,original values,F16 reconstruction,ordered
WMMA/F32 math,convolution/history/tails and both CTA barriers remain.

| Mark | Source boundary | Interpretation limit |
|---:|---|---|
| 0 | Before first lookahead | Setup before this point is excluded |
| 1 | After first lookahead | Issue boundary,not proof of memory completion |
| 2 | After full K loop and its final CTA barrier | Includes cooperative decode,LDS,lookahead,WMMA and waits |
| 3 | After convolution/transpose/store issue | Excludes global-store retirement |

Intervals from concurrent waves cannot be summed into operator time. This
instrument cannot isolate pure WMMA latency from reconstruction or identify a
resource cause. It will require independent event/clock calibration and a
predeclared complete-operator perturbation gate before any interpretation.

The final27-function module retains all25 selected native functions/full
metadata byte for byte. The private entry appends one explicit stamp pointer:
13arguments/168bytes,no hidden grid arguments. It derives bounded grid extent
from the already validated row count. Used VGPR211to212,reserved248unchanged,
LDS49,152unchanged,zero scratch;3868to3968static packets. Four realtime reads,
64WMMA and two CTA barrier sites verify over full ELF extents. These are static
facts,not timer accuracy,observed occupancy,numerical GPU or speed evidence.

Seven focused CPU tests pass,normally and under ASan/UBSan/leak checks.
Per mode:1026valid shapes,8206binding refusals,35actual pre-enqueue refusals,
16sticky launch failures and184000owned marker coordinates. The existing
implicit-grid and row-only marker modes retain their CPU index contract;the new
explicit-grid path ignores a deliberately wrong built-in extent. Four wrong
HIP envelopes and six wrong/duplicate composition anchors are rejected.

## R616 CPU wave-identity correction

The R616 output-coordinate test covered all65536tile outputs but assigned
wave identities using a permuted wave-row/token mapping. Correct coordinates
use wave_row=wave_id/WN and wave_tok=wave_id%WN withWN=2. The added independent
inverse owner check rejects57344permuted assignments that coverage alone misses.
Both corrected normal/sanitizer tests pass. Actual R616 device code,22bit-exact
GPU array pairs,44FP64 witnesses,loaded image,full replay and timing negative
are unchanged. The original weaker test/result are preserved in commit1f515b1e8;
they are not relabeled as having checked this inverse owner condition.

Remaining:link the immutable four-marker object to the original complete
numerical/graph/loaded-image harness;qualify calibration and perturbation on
GPU before using its intervals. No GPU scope is frozen or admitted by R617.
Broader P01/P05/E/F and2300PP/37AR remain open.
