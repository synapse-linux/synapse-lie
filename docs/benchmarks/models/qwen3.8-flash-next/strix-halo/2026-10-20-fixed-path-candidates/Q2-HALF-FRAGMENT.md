<!-- SPDX-License-Identifier: MIT -->
# Q2-down half-wave palette fragment — October25

R333 qualifies the private gfx1151 original-Q2_K scaled-half instance:
M2560/K640/physicalK768/BM128/BN48/BK2/256threads/wave32. It changes only
which half-wave reconstructs each rounded K16 palette fragment before
exchanging the rounded words. Native F32 affine/F16 rounding, ordered
WMMA, global fetch schedule, barriers and output types remain.

All33complete guarded native/candidate arrays are bit-identical;
1,903,382,658bytes are checked per arm, plus1056independent
encoded FP64 witnesses, three changed-input graph replays,112refusals
and nonpadded/unaligned/zero cases. Actual distinct function names and
grid20x657x1/block256 match. Both captured HSA images match every audited
code-object byte. All42native device bodies/ABI/resources remain exact.

This numerical result is not a speedup. Complete operator timings retain
two declared warmups plus six alternating pairs per distribution; eight
calls per arm, two equal conditioning calls, eager stream-synchronized
wall time. Output copies/checks, FP64, graphs and HSA capture are outside
the timed interval. Every measured and warm sample remains.

|Distribution|Native ms|Candidate ms|Latency delta|Favorable pairs|
|---|---:|---:|---:|---:|
|uniform|2.930339|2.939030|+0.297%|2/6|
|skew|2.922321|2.926977|+0.159%|3/6|

There is an order interaction; keep it rather than selecting only
favorable pairs. These observations do not support normal admission.

|Distribution|Order|Native ms|Candidate ms|Latency delta|
|---|---|---:|---:|---:|
|uniform|AB|2.918536|2.949066|+1.046%|
|uniform|BA|2.942143|2.928993|-0.447%|
|skew|AB|2.932036|2.912591|-0.663%|
|skew|BA|2.912605|2.941363|+0.987%|

[All16raw timing pairs including warmups](Q2-HALF-FRAGMENT-SAMPLES.csv).

The source-level reduction in reconstruction and addressed LDS bytes
does not establish faster hardware execution. Static v_perm64to32
comes with permlane6to22,2641to2660packets,VGPR96to97/SGPR38to40;
18560LDSbytes and0private storage remain. No dynamic occupancy/bandwidth
claim follows. The original selected product stays unchanged. This
closes the exact private screening experiment, not broader P03 or the
2300PP/37AR objective. No original-model run, AR/MTP or quality claim.

All27saved artifacts hash-verify:26metadata artifacts locally,
with the complete gzip arrays retained/hash-verified on .157. Independent
GPU-masked CPU replay checks every array and reproduces the frozen review.
No second local raw-array copy. Strong closure/release and two external
owned PID/start/group scans, KFD/boot/model/registry checks pass. No server
or port-probe claim. Leases=[] under owner-waived-five-fds; no waived-lock
ownership/release/reacquisition or future grant.

Plan `6f1c5bdb359fceeb553eba626f0fb10ede9ecd8270be197e1444f7068429d9af`.
Strong `a2588923bfdd655a40482dfae465b9b234155ac79362354ecd2b672a46c77a37`.
Release `594136a684bb3d84b2773a8ca9a4779b22603186174186a83776f2669dfa55eb`.

[Implementation and static preparation](Q2-HALF-FRAGMENT-PREPARATION.md).
