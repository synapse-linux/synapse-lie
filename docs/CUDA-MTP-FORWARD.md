<!-- SPDX-License-Identifier: MIT -->
# Complete original MTP compute composition in C17

The shared CUDA collective core now composes the full pinned TensorFold
v0.6.1 `qwen4_exp/cuda/mtp.py` compute sequence on staged next-token IDs and
main-model residual streams: embedding, whole-row norms and both FCs, BF16
stream addition, attention HC, attention over the MTP cache, MLP HC, routed/
shared MoE, final writeback/readout and the selected vocabulary projection.
The default reduced head/map use the separately qualified loading owner.

This is a private core entry, not a new HTTP/client MTP capability. Production
benchmark request selection still invokes AR. An additive core entry now selects
[original staged prompt absorption](CUDA-MTP-ABSORB.md). Synthetic warmup/partial
cut, chained drafts and sampling/acceptance must select this computation at
their original frontiers before integrated MTP
or whole algorithm parity can be claimed. No new GPU measurement follows from
the HOST controls below.

## Preserved numerical branches

Attention borrows `head_cache` and `mtp_pos`, never a main decoder cache/position.
Concurrent draft tables have one attention layer and their own segments,
position/capacity loans, pinned upload area and device allocations. Actual
context ends come from those tables, as in original concurrent `AttnStep`;
prefill keeps the original per-segment/tile positions and ends.

The held draft buffer's default experts use decode arithmetic and F32 slot
outputs. The prefill buffer uses BF16 slots. MoE binding uses the buffer's
resolved `moe_prefill`; pending HC writeback preserves its `y_f32` and byte
stride. Routing/shared-expert algorithms and numerical kernels are unchanged.
Forcing draft experts to the AR collective's BF16 path would change arithmetic.

Final residual streams survive the mixer. Prefill readout mixes the last global
row into row0. `logits=False` stops there without a vocabulary projection;
`last_only=False` projects the original `mixed[:n]`/sums through the full head,
including the original prefill behavior. `last_only=True` projects the default
reduced head: one mixed row for prefill, the last row at C1 decode, or both
materialized mixed/sum `index_select` results at C>1. Logits occupy a contiguous
`projected_rows * head_vocab` prefix, not full-vocabulary strides. Original
residual/normalized scratch that is dead after finish holds those gathers.

## Ownership and reactive boundary

Capturable compute adds no allocation, stream wait, worker, completion event,
State commit or `mtp_len` advance. It uses the existing ordered model queue and
retained tensor/weight loans. Four input statuses chain into the held sticky
guard; the guard is not reset during an absorb of a preceding AR candidate.
An error after numerical submission poisons the enclosing owner, without
publishing accepted positions or releasing pending storage.

Decode table preparation is separate from compute. It packs/uploads dedicated
metadata, refuses already-borrowed tables and retains partial allocations until
checked retirement. The caller must finish the original staging-copy frontier
before repacking HOST memory and retain every table/cache loan through actual
consumer completion or failure drain. Original whole-stage selection is still
required; these helpers do not introduce a completion boundary into a round.

Collective planning accounts additional draft flags, pinned/table device extents
and owned metadata. Existing public options/status layouts are unchanged.
Head-cache growth retains `mtp_positions`; policy accounting observes that
frontier and reset clears both main and MTP host positions. Compute itself
changes neither. Existing AR finish behavior shares the same readout helper.

## Evidence and remaining work

Two focused CTests pass Debug and ASan/UBSan/LeakSanitizer outside ptrace: the
existing actual AR owner controls and twelve MTP compute-wiring cases across
BF16/KV8 cache, draft/prefill, one/two segments and last/all/skipped projection.
Actual C17 contracts validate every submitted descriptor against inert numerical
endpoints. Tests check independent cache/table bindings, whole-wide normalization,
FC hidden reshape, F32/BF16 slots, both last-row gathers, contiguous head output,
unchanged State frontiers, pre-submit refusal and partial-submission poisoning/
checked close. These are HOST ownership/geometry checks, not CPU model forward.
[Exact source, binaries, commands and scope](benchmarks/2026-10-06/mtp-forward/verification.json).

CUDA SDK compilation, equal-input arithmetic/intermediate State/logits and GPU
fault cases remain open for this source. Original warmup/cut,
chained draft sampling/acceptance, prefix and pressure integration, nondefault
vocabulary branches and matched repeated performance remain open. Existing
C1/C2 GPU results retain their preceding source identities.
