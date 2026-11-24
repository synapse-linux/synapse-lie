<!-- SPDX-License-Identifier: MIT -->

# Exact register carry: three-arm indexer through 256K

Each value is GPU event milliseconds per complete score+mark operator. Lower is faster.
Twelve measured balanced rounds follow two declared warmups at each depth. Every slow sample is retained.
These synthetic operator timings are not original-model PP/TG or a production admission.

| Context | Native ms | Paired ms | Carry ms | Paired/native | Carry/paired | Carry/native |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 0.510461 | 0.340958 | 0.325064 | -33.206% | -4.661% | -36.320% |
| 32768 | 0.829490 | 0.722641 | 0.660839 | -12.881% | -8.552% | -20.332% |
| 131072 | 2.448451 | 2.569063 | 2.297333 | +4.926% | -10.577% | -6.172% |
| 262144 | 4.816492 | 5.244741 | 4.692266 | +8.891% | -10.534% | -2.579% |

Native computes one query per score CTA. Paired reuses F16 keys across two queries.
Carry keeps that same paired computation but converts F16 keys exactly once into F32 registers.
The native mark function, F32 arithmetic order and stable ranking remain identical.
Carry/paired isolates register representation; carry/native includes both mechanisms.

The fixture checks 24 numerical cases, three changed-input/position graph replays,
39 full operand records and 1,008 timed full-array comparisons. Actual loaded storage
matches three distinct pinned code images. Independent CPU replay checks every output
array and stable mask rank, with F32-tree/FP64 witnesses. Numerical PASS does not establish model quality.

Frozen plan: `f307489457326f8cdab24a019047974966d955722721e811f54a6cbb3e072c12`.
Strong closure: `b55ad25555d943aa6cbd55846c284e1f0b8b80224af8a53ff18deedfdc579c79`.
Release: `9d754cbfb3a535b023e833068c1e01bdaaf93e8979a389dcc70cba6179725558`.
The five original FDs were owner-waived; no lock acquisition/release is claimed.
External process/group/KFD/model checks and exact saved-array replay passed.

[All 56 rounds, including warmups and each arm](INDEXER-FLOAT-CARRY256K-ALL-SAMPLES.csv).

Normal R223 remains selected. Any model comparison must bind the reached C17 selector,
the tested code object and the supported context/phase; this component result does not enable it.
