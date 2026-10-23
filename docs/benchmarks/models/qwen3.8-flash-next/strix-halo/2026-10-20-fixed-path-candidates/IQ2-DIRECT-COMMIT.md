<!-- SPDX-License-Identifier: MIT -->
# IQ2 fixed-bounds direct-group commit

R251 qualifies the retained original-group decode/store against actual selected
R223 four-peer producer in one linked synthetic binary. Gufo-derived source at
f783fedb: this restores/requalifies a historical alternative, not a new algorithm.
Old October5 opposite component/model observations stay separate; no pooling.

Original IQ2_XXS paired gate/up640x2560,512experts, BN128/256threads/wave32.
Synthetic2048row activations and uniform/skew routed slot maps. Each arm has
two conditioning calls then64complete paired projection/SwiGLU calls, same eager
stream and synchronization. Two predeclared warmup pairs then six alternating
AB/BA measured pairs per distribution. Full output/archive checks outside timers.

|Distribution|Selected ms|Direct ms|Latency delta|Favorable|Selected range ms|Direct range ms|
|---|---:|---:|---:|---:|---|---|
|Uniform512|5.670134|5.448245|-3.9133%|6/6|5.648591..5.698443|5.423150..5.504931|
|Skew512|4.979402|4.779745|-4.0097%|6/6|4.964972..4.987042|4.758640..4.809600|

All12measured pairs improve; candidate ranges below matched control ranges.
Observed ranges are not confidence intervals. Complete operator latency is not
original-model PP/TG, task quality or counter-based causal attribution.
[Every sample including declared warmups](IQ2-DIRECT-COMMIT.csv).

## Arithmetic and selected binding

Original thread/group owner decodes four grid/sign slices and writes the same
compact half-high bytes in two uint4stores. Same original10bytefetch, halfscale
rounding, activation masks/tails, K16order, FP32accumulation, barriers, layout and
SwiGLU. This is no F32-to-F16 format change: the selected operator already uses
these exact rounded values. Scale remains with its original owner.

ISA1686to1662instructions,150to142VGPR;8ds_bpermute removed,4ds_store_b64 become
2ds_store_b128. LDS25728/SGPR34,18barriers/32WMMA and zero scratch/spills remain.
All42selected parent device bodies/metadata remain identical in the linked
qualifier, plus one candidate. No measured occupancy/DRAM-ceiling claim.

30complete guarded F32pairs/960original-grid/parity FP64witnesses pass, including
nonpadded bounds/tails,8byte output alignment and full zero-input array. Three
changed-input graph replays contain two distinct256thread functions;110invalid
bindings refuse without output writes. Timed arrays are checked completely
before exact retained-array references.14unique pairs plus16references cover30.
Independent GPU-masked CPU replay checks832828400bytes/arm identically to the
frozen review. Raw gzip retained/hashed on.157, not collected locally:21local
artifacts plus raw archive=22verified hashes. Two normal/two ASan/UBSan/LSan
CPUchecks and whole reviewer protocol with20rejecting controls pass. Initial
CPU proof-delimiter failure retained/corrected before GPU; no GPU retry for it.

## Delivery and closure

Component mechanism accepted for shared-model qualification, not normal model
selection. R223 stays selected; BN64/decode/MTP unchanged. Next bind exact body
to shared C17bench/server ordinary C1PP2048, verify actual launches, then measure
matched PP2048/TG128 through128K with ARguards. P02/all16families/2300PP/37AR
remain open. MTP optimization paused.

Source`20461bb09`; plan`04c5e52745487486f0948d4c3828bec7adb050baa9db36e2816b1417e8c975a0`.
Strong`ac89f696a139ef53ba316b67e3899a9c2745125fbe3ea14e765ec53daee58678`;
release`ac8c62772023e822ca084377a88bd741dd98c040747dfc554c398bb4ada6ee78` at`2026-10-23T00:27:14.844551+00:00`.
CPU/GPU observed peaks85.000/72.000C.

Two external ownPID/start/group scans empty,KFD empty,boot/modelstat/exact
registry receipts match. Ports out of scope. Original-five-FD/GLM-off waivers,
no held/released-lock claim. No owned GPUjob/waiter/reservation/future grant.
No model inference/hash/change,remote build/install/tuning/globalcache/cleanup.
[Portable result](../../../../../development/validation/qwen-iq2-direct-commit-2026-10-23.json).
