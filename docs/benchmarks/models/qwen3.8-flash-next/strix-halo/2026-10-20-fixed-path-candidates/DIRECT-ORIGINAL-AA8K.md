<!-- SPDX-License-Identifier: MIT -->
# Direct-original 2K–8K regression check

R317 repeats the same original-source path in six fresh model processes:
two predeclared warmups, then four measured repetitions. Both nominal arms
are byte-identical. This is A/A reproducibility, not a new optimization A/B.
C1 AR, PP2048/TG128, chunk2048, unchanged physical input, allocation262273,
YaRN2, cache off, carried-prefix snapshots and no MTP remain fixed.
Only the sweep endpoint changes to8K; final unused snapshot capture is omitted
by the unchanged corpus walker. This is not a fresh256K qualification.

All24 native output vectors/physical prefixes and loaded GPU images pass.
Frozen review, exact independent CPU replay, 112 artifact hashes
and external owned-process/group/KFD/model/registry closure pass.
No numerical/reader/production source changes or new payload copies are used.
The persistent row-cache directory remains empty. GPU-masked CPU checker
fixtures cover33 scope/command/storage/job refusals and seven archive refusals.
Standing owner-waived-five-fds means leases=[]; no waived lock ownership claim.

| Context | R313 copied single PP | R315 original single PP | R317 original aggregate PP (n=4) | R317 PP range | R317 AR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K | 1659.691 | 1444.170 | 1656.420 | 1653.962–1659.185 | 27.745 |
| 4K | 1563.702 | 1345.595 | 1558.782 | 1557.282–1560.992 | 27.731 |
| 6K | 1539.961 | 1403.452 | 1534.367 | 1531.332–1535.697 | 27.759 |
| 8K | 1520.150 | 1373.395 | 1516.513 | 1514.957–1519.301 | 27.737 |

Aggregate throughput is total new tokens divided by total core elapsed time.
The original R315 slow values and both declared warmups are retained;
[all24 timing cells](direct-original-aa8k.csv) are published. The historical
R313/R315 single-pass differences are descriptive, not matched treatment
effects. Four current repetitions do not repeat the previous10–13% early loss.
This rejects a persistent loss of that magnitude in this measured envelope.
It does not isolate the cause of the earlier slow pass: page-cache/storage
warmth and initial conditions were not causally separated. Prefix/KV cache off
does not disable the operating-system file page cache. No global page-cache
flush or filesystem tuning was performed, and no new cold-start guarantee is
claimed. The public preparation wait overlaps GPU compute; it is not an
isolated I/O duration. No task-quality, MTP or long-context gain is inferred.

The immediately preceding R316 model warmup exited0, but its wrapper/reviewer
exited1: it incorrectly marked a declared warmup performance_assessed=true.
That failure is retained. A read-only CPU diagnosis reproduces the exact
metadata assertion and verifies its four native output vectors. R317 fixes
only this metadata constructor and reuses it in the actual wrapper/fixture;
all six processes are rerun, with no failed sample relabelled as a success.

Plan `d5bd48e7812ceac28e57a4d0848d44d71b930e37c1ec5cea672a68484c2e64aa`.
Strong `26a1a795e7d5259176679054f5d1f839c308cea26a24e7560377d30480aeaee2`.
Release `16114e5d9fc0bb3da8411fbb934c59b25ae3f213f3af405ed5dd9e08f5aec114`.
No current owned GPU job, waiter, reservation or future grant remains.
