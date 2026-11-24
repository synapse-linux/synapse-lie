<!-- SPDX-License-Identifier: MIT -->
# Native-output SSM original-scale residency and K stage — R492

Keep the native SSM in selected normal R482. All four complete comparisons
pass GPU numerics,graphs,loaded images and independent CPU replay,but every
private arm is slower in all six measured pairs and both order strata. There
is no model/default,MTP or precision change and no unchanged retry is proposed.

## Complete numerical and actual-runtime evidence

Each comparison passes11retained cases at seven row counts1024/1025/1055/1056/
2047/2048/2049,22full projection/convolution pairs,44case/sample FP64witness IDs
with28distinct encoded operand pairs,19binding refusals,three changed-input
replays and48timed full outputs. Root checks88full pairs,176witness records,
192timed outputs,all guards/required finite writes/raw poison and exact whole-
array identity across all four processes. Repeated witness IDs are not distinct
encoded inputs. Native/private bit parity is not original-F32/task quality.

All12graphs/64kernel nodes/608raw argument values/52dependencies pass. Both
projections keep full160-byte ABI/12arguments/72zero attention bytes,actual
functions,borrowed pointers,native256x128 geometry and native boundary/history.
Every loaded image matches the audited27-function module;all24native full
bodies/metadata remain exact. The BK4native-output SSM actually executes with
65,536static LDS bytes and no emitted private memory/spills. This is execution
and numerical evidence,not a measured occupancy or physical-DRAM ceiling.

## Matched complete-operator timings

Timing2048rows uses three distinct weight banks/three complete projection+
boundary calls per interval,eight equal per-arm conditioning graph replays
outside each event,eight alternating AB/BA pairs with two declared warmups.
All six measured pairs,all warmups and all full-output checks remain. Copies,
CPU validation,archives and graph construction are outside timing. These are
operator ms,not model PP/TG;positive latency delta means slower.

| Comparison | Order | Control ms/operator | Candidate ms/operator | Latency delta | Faster pairs |
|---|---|---:|---:|---:|---:|
| native-bk2 | all | 4.865410856 | 5.356499883 | +10.0935% | 0/6 |
| native-bk2 | AB | 4.874035089 | 5.337791656 | +9.5148% | 0/3 |
| native-bk2 | BA | 4.856786622 | 5.375208111 | +10.6742% | 0/3 |
| native-bk4 | all | 4.866882267 | 5.623288683 | +15.5419% | 0/6 |
| native-bk4 | AB | 4.876586378 | 5.619678078 | +15.2379% | 0/3 |
| native-bk4 | BA | 4.857178156 | 5.626899289 | +15.8471% | 0/3 |
| bk2-bk4 | all | 5.264880389 | 5.686133706 | +8.0012% | 0/6 |
| bk2-bk4 | AB | 5.266046733 | 5.716737544 | +8.5584% | 0/3 |
| bk2-bk4 | BA | 5.263714044 | 5.655529867 | +7.4437% | 0/3 |
| lds-bk2 | all | 5.111020194 | 5.360218044 | +4.8757% | 0/6 |
| lds-bk2 | AB | 5.116375611 | 5.354751800 | +4.6591% | 0/3 |
| lds-bk2 | BA | 5.105664778 | 5.365684289 | +5.0928% | 0/3 |

`native-bk2`and`native-bk4`have separate native controls and are not pooled.
`bk2-bk4`isolates K depth on the same compact/register-scale layout;`lds-bk2`
isolates scale residency on the same compact BK2tile. Both isolated changes
regress. The favorable larger-K result on the smaller R489tile does not transfer
to this native-output layout. Both compact arms retain native global operand
reuse,but reconstruct each original Q8block in two lane halves. BK4halves
source loop barriers while increasing registers/LDS. These source costs and
static ISA observations do not establish a dynamic causal attribution. No
physical bandwidth,occupancy or model-throughput limit is claimed.

[Every warm/measured pair](SSM-SCALE-REGISTER-R492-SAMPLES.csv).
[All order strata and ranges](SSM-SCALE-REGISTER-R492-TIMES.csv).
[Frozen complete scope](SSM-SCALE-REGISTER-R492-PLAN.md).
[Source/ISA budgets and retained compiler failures](SSM-SCALE-REGISTER-PREPARATION-R490.md).

## Closure and saved-array CPU replay

Run`lie-ssm-scale-register-20261027-r492`,plan`575f19bc3702cfb7db13e5e8c97938f32bce3f10013b1816f83cf47c769d7455`,
source`1c9e706f250fc2f470f5f6f9db799d80fbef730d`. Admitted2026-10-27T23:00:41.264826+00:00,
supervisor130636/start54321005.
All four masked preflights,fixture commands,frozen reviewer,keeper/driver,
collection,external checker and exact independent post-release CPU replay0.
Driver duration141.098s.
All102inventory hashes verify:98metadata/code files locally,four complete raw
gzip archives remotely. Total raw gzip bytes5,851,156,572;
each uncompressed layout4,800,633,024bytes. All raw archive SHA256values equal
`d21d8ebe2186e10c59bf6375e6cf526dcc2fe65e10b9e2343877c734a88427a3`. No local raw-copy claim.

Strong`edad3f124cf14726ec6219a4290cc657734377a5f6a360d42f7bc688df60d1d8`;release`8a2f4ae7a312fba8d25cd4ba539f03dca0d5c3a5a97915ee1bbb22a414681ece`,
at2026-10-27T23:02:59.257784+00:00. Two external own PID/start/group scans and KFD empty;
boot/model stat and registry tail match. Ports were not configured/checked.
CPU/GPU peaks81.625/66.000C. Leases=[]/owner-waived-five-fds;no waived lock
operated. No owned GPU job,transfer,waiter/reservation or future grant remains.
Normal R482rates remain R483;MTP paused and2300PP/37AR remain open.
