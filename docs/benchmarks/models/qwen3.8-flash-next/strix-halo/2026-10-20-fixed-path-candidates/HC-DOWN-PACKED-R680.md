<!-- SPDX-License-Identifier: MIT -->
# R680: actual current-parent packed HC operator test

Complete correctness passes; both actual GPU comparisons regress in all12
measured pairs and both orders. Keep the current normal R654 kernel. The private
wide candidate stays OFF; no unchanged model benchmark or production integration.

| Reference comparison | Reference ms/operator | Packed-wide ms/operator | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| native-wide | 0.731317891 | 0.775850885 | +6.089417% | 0/12 |
| matched-wide | 0.731698685 | 0.769290964 | +5.137672% | 0/12 |

Each comparison retains two warmup and12balanced measured AB/BA pairs,three
distinct original-F16 operand banks,500ms equal idle plus64three-bank conditioning
graph replays before each arm (outside events),48complete operators per event.
All28pairs remain in the CSV. Allocation,copies,oracles,graphs and archiving are
outside the GPU events. These are operator milliseconds,not original-model PP/TG.

## What was changed and what was preserved

Current M320/K10240/T2048 HC-down uses original F16 weights and activations,
scale0.25,SiLU,F32 then RN-half stores,two alternating ascending K16/F32 chains.
The selected64x32/BK256 control is function-byte/full-metadata/descriptor exact
to normal R654. A reversible5-edit composition permutes whole eight-half LDS
packets; it does not duplicate the numerical body. A packed64x32 matched control
isolates the candidate's64x64token reuse at identical BK256. Original40Kstages
and81barriers per CTA remain. The wider grid5x32 replaces5x64,halving logical
weight requests while activation requests stay unchanged:629145600to419430400
source operand bytes per operator. This is not a physical DRAM measurement.

The old R40564x64/BK128 and R497160x64/BK128 negatives remain;neither is retried.
This instance keeps BK256 through packed LDS. The actual result rejects its
concrete resource/reuse tradeoff without vetoing the HC family. No cause-specific
bank-conflict,occupancy,cache or bandwidth conclusion follows.

| Body | Used / descriptor-reserved VGPR | SGPR | LDS bytes | Scratch | Static packets |
|---|---:|---:|---:|---:|---:|
| native | 138 / 248 | 17 | 50688 | 0 | 598 |
| matched | 139 / 248 | 20 | 49152 | 0 | 622 |
| wide | 199 / 248 | 17 | 65536 | 0 | 927 |

All wave32/256threads,32-byte/four-pointer ABI;separate F32/F16 publications.
No new quantization,activation precision narrowing or model representation.
Actual runtime caller is only the private `hc-down-packed-gpu.cpp` fixture,
via `lie_qualify_hc_down_packed`; bench/server still call the selected owner.

## Actual tests and retirement

Both fixtures,masked preflights,frozen reviewer and original driver exit0.
240complete array pairs (208private2048-shape,32explicitly native fallback),
432independent FP64 witnesses,336timed arrays,six changed-input replays,six actual
graphs/16nodes/64arguments and both complete loaded images pass. Synthetic
operands are not captured model activations or task-quality qualification.
All53artifact hashes verify;51small artifacts are local,the two full raw archives
remain remote. GPU-masked full CPU replay exactly reproduces the unchanged
frozen review and rehashes all artifacts before/after replay.

Eight preparation CPU/sanitizer/entry/layout tests,four qualifier graph/reader
CTest groups and49method/stage/failure refusals pass. All65536raw half bit patterns
survive the actual C17 mapper;wrong graph arguments/grids,array bits,conditioning,
exit codes and archives are refused. The first local R679 helper accidentally
selected the older buffer-target build,then exited1 at the missing intended
object. Original source/log/exit are retained;corrected packed-target build and
tests pass. No failed local attempt is numerical GPU evidence.

Driver elapsed77.455s. Sampled command CPU/GPU peaks
76.000/61.000C,CPU100Cbound. Two independent external scans find owned
PID/start/groups absent,KFDempty,unchanged boot/modelstat and exact registry/
receipt links. Scans precede CPU replay;no later scan or waived-lock/port action
claimed. Waived leases=[]/ports=[];no owned job,lease,waiter,reservation or future
grant remains. No remote build/install/tuning/model hash/conversion/cleanup.

Provenance:included MIT ggml/GSQHalo body at
`Aristo94/GSQHalo.cpp@5fc881b114c1ea130f5df6a30a98be2f8d397de6`,
`ggml/src/ggml-cuda/mmb.cu:mmb_hcd_kernel`; original license remains in
`kernels/hip/qwen_flash/hc_down_f16.hip`. New packet addressing/qualifier glue
is first-party MIT. No external numerical library/dependency is added.

Plan `546720fcd2980ceae5c8d17de84b88594be3f3fc41e0acbf465ed6949eaf4b21`.
Strong `34a82dc905c21c1bc67a7e3c89f551d0b4a5f8d993a113c0e0e866be1a949fb6`.
Release `d091780d364ab1220233eec1b13eacfaf9b9ce652ff2b56b66099b748bd3e8b2` at`2026-10-31T19:32:19.468434+00:00`.

[Every warmup/measured sample](HC-DOWN-PACKED-R680-SAMPLES.csv).
[Both execution-order strata](HC-DOWN-PACKED-R680-ORDERS.csv).
[Current phase/source attribution](CURRENT-PHASE-COSTS-R678.md).
[Typed validation](../../../../../development/validation/qwen-hc-down-packed-r680-2026-10-31.json).
