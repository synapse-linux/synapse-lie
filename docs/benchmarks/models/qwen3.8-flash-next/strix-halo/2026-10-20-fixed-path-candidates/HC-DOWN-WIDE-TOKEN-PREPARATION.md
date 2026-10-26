<!-- SPDX-License-Identifier: MIT -->
# HC down wider token tile: R404 CPU preparation

The next private P05 candidate implements the already priced 64-feature,
64-token tile with BK128 and one LDS buffer. Eight wave32 groups retain the
original F16 operands, two ordered K16/F32 accumulation chains, F32 rounding
before SiLU and the existing F32 plus F16 output publications. No weight or
activation precision reduction is added. R393 remains selected; neither bench
nor server dispatch changes. MTP stays paused.

The current HC family accounts for 308.158 ms at 2K and 315.063 ms at 256K in
the retained R396 diagnostic; the down matrix accounts for 87.242 ms at 2K.
These are [classified diagnostic costs](CURRENT-LATE-STAGE-INTAKE.md), not
new throughput observations. R396's original qualification failure remains.
R397 and R399 have since completed; R399 retains the qualified native-late
policy. R403 is the separate active indexer comparison and its frozen sources,
inputs and workload are unchanged by this preparation.

The source calculation requests one third fewer operand-vector bytes per
HC-down operator. Physical DRAM traffic and latency have not been measured.
The two private fixtures compare the candidate against both the actual native
BK256 operator and a matched BK128/32-token intermediate. The earlier BK128
regression remains evidence; beating only that slower intermediate is not
sufficient to replace the native operator.

| Compiled resource | Native 64x32/BK256 | Matched 64x32/BK128 | Candidate 64x64/BK128 |
|---|---:|---:|---:|
| VGPR | 138 | 97 | 143 |
| SGPR | 26 | 24 | 22 |
| LDS bytes | 50,688 | 26,112 | 34,816 |
| Scratch / register spills | 0 / 0 | 0 / 0 | 0 / 0 |
| Wave width / threads | 32 / 256 | 32 / 256 | 32 / 256 |

Both selected native GPU functions and their ABI/resources are byte-identical
in both fixtures; their complete HC image also matches the selected R393 and
active R402 executables. The two added functions use the same shared arithmetic body;
all linked GPU images match their input objects. The candidate ISA has four
WMMA instruction sites, two per independent token fragment, versus two in the
native and matched bodies. Vector global/LDS loads and separate F32/F16 stores
remain. Three static barrier sites are not three executed barriers: the source
loops imply 81 barriers per native CTA and 161 per BK128 CTA. Fewer CTAs and
lower LDS do not establish occupancy or a speedup.

Six CPU tests pass. The integer proof checks unique output ownership, all
operand chunks, both K16 update orders and tail handling from 96 to 8192 rows.
It rejects four invalid geometries. The new reader consumes complete synthetic
60-record archives for both reference types and rejects 425 corrupt graph,
argument, plan, exit and archive cases. The retained full and half-publication
readers also pass with 28 and 219 rejecting controls. The shared C17 graph-ABI
validator covers 16,194 row/tile geometries and 258 refusals in normal and
ASan/UBSan/LSan executions with leak detection. The fixture checks function
identity before reading that function's argument array. These CPU tests do not
qualify the new GPU arithmetic.

The prepared GPU fixtures retain 15 asymmetric/corner/tail and changed-input
graph cases, 18 invalid bindings, complete F32/F16 outputs, FP64 witnesses and
three distinct timing operand banks. Actual graph enumeration records all ten
arguments, function names, tile geometry and dependency edges for changed-input
and timing graphs. Independent CPU review requires those observations and full
arrays before accepting the complete-operator timings. None has run on a GPU
in R404; static linking is not runtime launch evidence.

The first local build exited 1 because the fixture lacked the macro exposing
the existing native declaration. Its script, command, compiler log and exit
are retained. The corrected definition changes only the fixture build; the
resume exits 0, with two GPU-masked build-info checks and CPU peak 93.125 C
under 98 C; the final ABI validation peaks at 88.5 C. No remote build,
GPU/model work, conversion or normal promotion
occurred.

Provenance: the reused numerical body retains the MIT ggml/GSQHalo notice and
`Aristo94/GSQHalo.cpp@5fc881b114c1ea130f5df6a30a98be2f8d397de6`,
`ggml/src/ggml-cuda/mmb.cu:mmb_hcd_kernel`. The private candidate entry is
`tools/qualification/hc-down-tokens-probe.hip:lie_qualify_hc_down_tokens64`;
its sole caller is the synthetic `hc-down-chain-gpu.cpp` fixture. The current
model operator still calls `lie_hip_qwen_hc_down_silu_half`.

Next: after R403 closes, separately qualify GPU numerical behavior and actual
launch/module identities, then compare full operator cost against both
controls. Only qualified improvement proceeds to shared model delivery and
PP2048/TG128 corpus walks. Original precision/task quality, serving/concurrency
and the 2300 PP / 37 AR targets remain open.

[Preparation receipt, exact hashes and remaining gates](../../../../../development/validation/qwen-hc-down-wide-token-preparation-2026-10-26.json).
