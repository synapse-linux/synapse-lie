<!-- SPDX-License-Identifier: MIT -->
# HC half-only publication component — R369

The private candidate omits only the activated-F32 store from the current
HC-down/SiLU/half producer. Original F32 arithmetic, both rounding anchors,
RN half conversion, K reduction order, barriers,64x32/BK256/eight-wave geometry
and F16 inputs stay. It is not an F32-to-F16 precision conversion. The F32
allocation stays present and must remain entirely untouched in this candidate;
normal tracing/observed/F32-consumer paths still require full publication.

| Complete-operator protocol | Parent | Candidate | Candidate latency change |
|---|---:|---:|---:|
| All12measured pairs, ms/call |0.750585688|0.743657079|-0.923094%|
| Parent first, six pairs |0.753267089|0.737606128|-2.079071%|
| Candidate first, six pairs |0.747904287|0.749708030|+0.241173%|

Eight of12pairs favor the candidate; the order strata favor it5/6and3/6.
The small positive average is retained, together with all four slower pairs,
but the sign changes by order. It does not establish a stable model gain or
justify automatic promotion. [All14pairs including both warmups](HC-DOWN-HALF-ONLY-COMPONENT.csv).
Each timed arm replays a three-bank graph16times,48complete calls. Matrix,
input, both output spans, symbols/all80explicit arguments/eight actual kernel
nodes/five edges are checked including the very graphs used for timing.

Complete60typed records verify identical full half outputs,168timed complete
arrays,6,788,800independent F32-to-half rounds and216FP64witnesses from the
encoded F16 operands. Maximum FP64 absolute difference0.00007971532passes
the unchanged magnitude-scaled bound. All472,112,640array bytes, guards,
immutable operands, three changed-input graph replays and three distinct
matrix/input timing banks pass. The candidate's full F32 destination stays
poisoned. Both actual loaded roles bind the same exact qualified full HSA
image; the graph independently binds two distinct function names.

Workload/frozen independent review/launcher all exit0.26/26artifact hashes
verify:25small metadata/image artifacts are collected locally; the858,512,086B
compressed raw archive stays hash-bound remotely. An unchanged independent
CPU replay reads all arrays again, exactly reproduces the review, and rehashes
all artifacts before/after. Owned strong closure/release and two external
PID/start/group/KFD/model/boot/registry scans pass. No ports were assigned or
assessed. Standing leases=[]/owner-waived-five-fds; no waived-lock claim.

The logical omitted store payload is2,621,440B/call or251,658,240Bfor96calls.
It is not physical DRAM, a scratch-allocation reduction, a measured PP/TG
improvement or a prediction that all HC time disappears. There was no model
inference, new model copy/hash/mutation, build/install/tuning/foreign cleanup,
new production default or future grant. Normal R361stays selected; MTPstays
paused. Retain this candidate for an actual shared producer/half-consumer
comparison with observer fallbacks. P05and the2300PP/37ARobjective stay open.

Plan `f8dd7696488a4f6fa847e1b871b8ec6cc3862ddd15a36670e76aff3211eaf477`.
Strong `476ac9ac8339600b4ee4450e0845112391cd1e58358d9eedef0aea3ee6820826`.
Release `f452988479f6805ea1cabef883380ecd85fac7c33e0c43f7583aaab4e4a6cde2`.
[Machine-readable receipt](../../../../../development/validation/qwen-hc-down-half-only-component-2026-10-25.json).
