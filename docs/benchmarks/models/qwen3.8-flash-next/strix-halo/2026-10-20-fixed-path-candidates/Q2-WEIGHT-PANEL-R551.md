<!-- SPDX-License-Identifier: MIT -->
# Original Q2 weight panels: complete resident and charged cold result — R551

Decision: resident consumer qualifies positive on both synthetic cohorts;keep
that measured benefit. Full cold pack+consumer regresses and is not admitted.
R509/R520 remains normal default;model caller,memory lifecycle and whole-model
PP/TG acceptance remain open. MTP stays paused. No model throughput/quality claim.

| Mode | Cohort | Native ms/operator | Panel ms/operator | Latency change | Faster pairs | Pack-only ms |
|---|---|---:|---:|---:|---:|---:|
| resident | uniform | 2.935219 | 2.636019 | -10.193449% | 6/6 | N/A |
| resident | sparse | 2.938908 | 2.604942 | -11.363584% | 6/6 | N/A |
| cold | uniform | 2.938797 | 6.531484 | +122.250289% | 0/6 | 4.165281 |
| cold | sparse | 2.936655 | 6.649126 | +126.418358% | 0/6 | 4.161635 |

[All32warm/measured pairs](Q2-WEIGHT-PANEL-R551-SAMPLES.csv),
[means,ranges and both order strata](Q2-WEIGHT-PANEL-R551-TIMES.csv).
Each cohort/mode has two predeclared warm pairs and six measured balanced AB/BA
pairs;all warm/slow samples remain. Resident improves in all12measured pairs,
both orders. Cold loses all12. Pack-only uses the same two conditioning/eight
timed repeats and is retained per sample. Do not add independently measured
pack and resident means to infer cold time;the complete cold row is measured.

## Mechanism, preparation and memory price

Only the original encoded Q2 global-byte layout changes. M2560/logicalK640/
physicalK768,BM128/BN48/BK2,256threads,wave32,native LDS/barriers/WMMA/rounding/
existing F16 output and inverse scaling stay. No new quantization,coefficient
narrowing or decoded floating-point mirror. Every original code,scale,d/min
and padding byte is preserved by the tested permutation and actual full pack.
All42selected numerical functions and normal selector remain unchanged.

Mirror330301440bytes(315MiB)/layer,48layer upper15854469120bytes(14.765625GiB),
unqualified as model residency. One complete pack reads+writes at least
660602880logical bytes;its measured cost above is charged. Source address-bin
reduction is an intake hypothesis,not physical traffic,counter/occupancy or
causal proof. No internal profile was included in this scope. The result is
not a fitted context threshold or an admission to prepare unknown future input.

Next bind a useful resident view to bounded shared C17 model/mirror ownership,
record preparation/load latency and peak memory,keep native fallback for an
unavailable/unqualified view,and prove actual launches in the original model.
Qualify matched PP2048/chunk2048/TG128 through256K and ordinary AR guards before
normal promotion. Retain the positive however small its future model effect;
this result is not a claim that every original route distribution is qualified.

## Full numerical and actual runtime gates

Original33full output pairs/1056encoded FP64 witnesses plus16full cold pairs/
512FP64 pass:49output pairs/1568FP64. Sparse/non-padded tails,zero input,all
warm/measured outputs,original three changed-input matrix replays and112invalid
consumer enqueues remain. Cold input and encoded-weight witness lineages match
the resident lineage;the exact original array/guard/FP64 proof body is shared.

Three additional full raw-source/mirror pairs cover original,changed-code and
restored source. All byte fields/padding/guards pass the independent transpose
oracle;source immutable under pack,changed input reflected and restore exact.
Six invalid pack views refuse without storage mutation. Setup pack-only graph
and native->pack->candidate matrix graph bind all actual two pack arguments
at both pack nodes and12arguments at both matrix nodes:4observed nodes/28args/
2ordered matrix edges. All captured functions and both complete loaded images
match the pinned saved objects. No shader recompilation or model payload.

Frozen reviewer and independent post-release CPU replay agree exactly. All32
artifact hashes verify before/after replay,29metadata/images locally. Three
raw archives remain remote and were not downloaded/replaced;compressed sizes
bytes:`{"arrays.bin.gz": 2038240371, "cold-arrays.bin.gz": 1578848788, "packed-weights.bin.gz": 2078609346}`. Their combined
uncompressed bound is8736223356bytes. CPU metadata
refusal tests do not substitute for these actual full GPU outputs.

## Ownership and closure

Run `lie-q2-weight-panel-20261029-r551`,plan `36d737414a69e1cf110afde52f4e2f2b571dd38809de28d93c4edde92b9994d0`. Fixture/frozen review/driver/external/CPUreplay
all exit0. Actual admission`2026-10-29T00:27:53.861178+00:00`;release
`2026-10-29T00:28:52.952387+00:00`. Strong`53f9d13aeec97cb8178e4fd571e162599023b68a3d22f6dd6d62d09bba8112c3`;
release`b7897cff3e7a4fd0aba2c647001971f35a776921adf0457eb258818387e2fc43`. Two frozen post-GPU/pre-replay external scans
find own PID/start/groups and KFD absent;boot/modelstat/registry match. No
additional later scans or port checks claimed. Peaks mC:`{"amdgpu/temp1_input": 56000, "k10temp/temp1_input": 71500}`,
CPU limit100C. Leases=[]/owner-waived-five-fds,no waived-lock operation claimed.
No current ownGPU job/FD/lease/waiter/reservation/future grant. No remote build,
install,tuning,conversion,original model payload hash,service change or foreign
cleanup. Broader P03/2300PP/37AR and model delivery stay open.
