<!-- SPDX-License-Identifier: MIT -->
# HC fixed-surface qualifier — R454 CPU preparation

The synthetic qualifier is built at
`build/hc-fixed-surface-component-r454/lie-hc-fixed-surface-qualify`, SHA256
`5be30174ba1cd25ff17bdeb204439c2d079a89d57085d30084636024fea8bcfa`.
Both complete linked modules and target functions match the selected native
object and [R453 private preparation](HC-FIXED-SURFACE-R453.md) exactly.
GPU-masked build-info succeeds. No GPU fixture, numerical qualification,
operator speed, model inference or default selection is claimed here.

## Complete numerical and graph scope

The existing typed HC harness/archive/oracles are reused, with one distinct
fixed-surface protocol. Eight unsupported/tail cases keep the native fallback;
random, signed, zero and subnormal patterns at2048rows use the private entry.
Three changed-input graph replays verify new work rather than stale buffers.
Both full F32/F16 outputs, inactive rows/canaries and immutable inputs are kept.

The60-record archive contains120complete array pairs:104private-candidate pairs
and16native-fallback pairs. The216FP64 witnesses include120on private-candidate
operands; fallback results are not presented as qualification of the new kernel.
The device fixture also refuses27invalid/out-of-envelope bindings. Fourteen
alternating AB/BA timing rounds retain two warmups and twelve measured pairs;
each arm performs48calls over three distinct encoded-input banks per round.
Timing is for the complete original operator with both publications.

One shared graph observer replaces repeated HC qualifier inspection code.
Typed C17 policy checks the old ten-argument and new four-pointer ABI only
after exact function-name matching. Three graphs/eight nodes carry56actual
arguments and five chain edges. All pointers, scalar bytes, grids, block,
dynamic LDS, bank pairing and dependencies are independently rechecked from
the raw log. The existing token-width protocols retain their80-argument shape.
No benchmark, Harbor, Terminal Bench or model behavior is changed.

## CPU checks and remaining gate

Six CTest cases pass: normal/sanitized graph validators, legacy full-chain,
half-only, token-width and new fixed-surface readers. The new graph validator
rejects57defects in both normal and ASan/UBSan builds. The independent new
reader consumes a complete typed CPU fixture and rejects213schema/ABI/scope/
failure defects. These CPU data are labelled fixtures, not GPU numerics.
Both existing native/matched token-width harness modes compile after the
observer extraction. Local GPU visibility is masked; peak CPU93.875C<98C.

The initial misspelled HIP node-type API and the first retry's reused extraction
directory errors are retained, then corrected without changing gates or hiding
failed exits. The final build, all tests, masked preflight and linked-module
audit pass. All14active R450 inputs rehash unchanged.

Actual GPU execution still requires a separately frozen scope after R450's
strong closure/release/external checks, exact saved-array CPU replay and
complete-operator timing review. Original-model integration and the256K corpus
comparison remain later gates; compilation alone cannot promote this candidate.
Normal R420/R421 and paused MTP remain. No new GPU scope or future grant.

[Structured preparation](../../../../../development/validation/qwen-hc-fixed-surface-qualifier-2026-10-27.json).
