<!-- SPDX-License-Identifier: MIT -->
# R396 full256K diagnostic failure: stale route-geometry checker

The actual original-model256K control command exits0. The frozen per-case
review exits1 because its inherited grid-Y bound160 is invalid for padded
expert routing. The keeper stops before candidate256K, all fullwalk warmups
and ABBA throughput samples. Four earlier2K/16Kdiagnostics/reviews finish0.
No new PP/TG or default/quality claim follows. R396 remains failed.

The saved216971-row trace contains128prefill chunks plus one decode anchor,
6144wide target calls, and actual gridY123..162. The source route is:

    groups_for_expert = ceil(actual_count / 64)
    wide_for_expert = floor(groups_for_expert / 2)
                    = floor((actual_count + 63) / 128)

One wide tile can require only65actual rows because padding fills the rest.
The old floor(20480/128)=160 bound omitted that padding. For2048tokens with
10selected experts and512total experts, every wide tile consumes at least65
actual rows, hence total_wide <= floor(20480/65)=315. This maximum is tight:
315experts receive65rows, and the remaining5rows go to the first expert.
The unchanged actual C17 route produces315wide descriptors. All2049possible
per-expert counts0..2048 obey65*wide<=count. Normal andASan/UBSan/LSan CPU
checks pass. The product route and numerical kernels require no change.

A separate CPU-only postmortem reader changes just160to315. On the hash-verified
actual256Ktrace it validates all128chunks,192earlynew+5952latenative calls,
normalized target geometry and zero featuredecode. The frozen checker/artifacts
are unchanged; this does not turn R396 into a passing qualification. A new
run/hash is required, including positive315/negative316geometry fixtures and
the actual saved256Ktrace in the checker regression checks.

Plan `fd95431d1c658dc71be2946821e0512d9832e369c918cd3ad8b55ec6cb348a3b`. Admission
2026-10-26T04:57:45.635424Z, supervisor97247/start39182119. Actual driver1,
case4model0/review1, collection1because workload qualification failed.
All101collected artifact hashes verify. Actual failed strong
`34077e3d271f5350ed54111669990579f90e9baeb97d24f88c1a9741fae63546`, release `4a69a640945858700eb76c843da79f8d54ecb4c9abe68e15402cafb74278fa75`
at2026-10-26T05:02:27.461366Z are preserved. Independent external verification
passes two empty owned PID/group scans, KFD empty, original boot/model/storage
unchanged and exact release tail. No assigned port scope or waived-lock claim.
Leases=[]/owner-waived-five-fds; no job/waiter/reservation/future grant remains.
NormalR393 unchanged; MTPpaused. No remote build/install/tuning/model mutation/
hash/copy/foreign cleanup. Original precision and2300PP/37AR remain open.

[Failure/source/receipt identities](../../../../../development/validation/qwen-iq2-feature-context256k-failure-2026-10-26.json).
