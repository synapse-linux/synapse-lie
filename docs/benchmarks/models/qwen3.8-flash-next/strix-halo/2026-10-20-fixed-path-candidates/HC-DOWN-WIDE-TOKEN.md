<!-- SPDX-License-Identifier: MIT -->
# HC-down wider token tile: R405 GPU result

The candidate is numerically exact to both references but slower in every
measured pair. Keep the current native 64x32/BK256 kernel. Do not integrate
or benchmark this wider-token instance in the original model.

| Reference | Reference ms/call | Candidate ms/call | Latency change | Improving pairs |
|---|---:|---:|---:|---:|
| native | 0.745159 | 1.110249 | +48.995% | 0/12 |
| matched | 0.927191 | 1.123847 | +21.210% | 0/12 |

Native is the actual selected 64x32/BK256 object; matched is64x32/BK128.
Candidate is64x64/BK128, with the same F16 operands, two ordered K16/F32
chains, original F32 rounding before SiLU and original half publication.
These are complete synthetic operator timings, not model PP/TG.

Each comparison uses three distinct operand banks and48 graph calls per
round, with two declared warmups and twelve balanced measured pairs.
Every warm/slow pair and both first-arm strata are retained in the CSVs.
Both order strata regress: native+47.218/+50.830%, matched+18.919/+23.553%.
The candidate is not rejected because a gain is small; there is no gain.

Both frozen readers and the independent CPU replay pass. Per reference:
120 full-array pairs are bitwise exact,216 FP64 witnesses are checked,
168 timed arrays pass,36 invalid controls are refused, and three changed-
input graphs verify their actual functions, arguments and dependencies.
Whole loaded native/matched/candidate images match the pinned numerical
objects. No additional weight quantization or activation narrowing occurs.
This does not qualify original-F32 fidelity, inference quality or MTP.

The source-level operand budget falls by one third, but measured latency
increases. Candidate/native static VGPR143/138, LDS34816/50688 and zero
spills remain descriptive: no occupancy, LDS-bank or physical-bandwidth
cause has been measured. Changed tile width, BK and synchronization/resource
tradeoffs must not be relabelled as a demonstrated bandwidth limit.

Plan `e6640a5718b9160287109a81298e7b50c2d7a2b3a08a7ee03a0948e99b2898b9`; source `b897cf87b251405c55b94852f5e98b49578f2229`.
Strong `97986a1fda078eb245dafeb92cabb8dbd2e3f35854918dcf914246d6019a9f79`; release `1de8137dce30ec667e6f927f4ef58c1ec42e0e94f45098fbf3e603c03bdfe990`.
Released `2026-10-26T12:03:42.708043+00:00`; CPU/GPU peaks85.250/55.000C.
All48 hashes verify:46 artifacts are local; the two complete compressed
array archives remain remote and were rehashed before/after full CPU replay.
The first metadata transfer times out before receiving bytes (SSH255);
its empty archive, traceback and wrapper exit1 are retained. The unchanged
collector resumes successfully; no fixture or GPU request is repeated.

Independent two-scan retirement/KFD/ports/registry/model checks pass.
Leases=[]/owner-waived-five-fds; no waived-lock claim, remote build/install/
tuning/model mutation/hash/foreign cleanup/deployment or future grant.
This closes one P05 experiment; the larger HC family and2300PP/37AR
targets remain open. Continue the separately accepted carry delivery.

[All28 timing rounds](HC-DOWN-WIDE-TOKEN-SAMPLES.csv);
[all order strata](HC-DOWN-WIDE-TOKEN-ORDER.csv);
[source/preparation](HC-DOWN-WIDE-TOKEN-PREPARATION.md);
[qualification receipt](../../../../../development/validation/qwen-hc-down-wide-token-2026-10-26.json).
