<!-- SPDX-License-Identifier: MIT -->
# Native SSM alternate B-panel lifetime — R539

Decision: `COMPLETE_NUMERIC_PASS_OPERATOR_REGRESSION_PRIVATE`. Full GPU numerics,actual graph/image binding,
frozen review,identical saved-array CPU replay and external retirement pass.
The private candidate is not selected;R509 and MTP pause remain. This is a
synthetic complete projection+original convolution comparison,not model PP/TG.

## Complete operator timings

Original M16384/K2560/N2048,three identical-payload distinct weight/output banks,
one same-process event interval per arm including all three projection+boundary
operators. Both arms receive eight graph replays of untimed conditioning before
every event. Two warm and six measured AB/BA pairs are all retained. Per-call
means below divide each recorded three-call event by three;no slow sample drops.

| Order | Control ms/call | Candidate ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| all | 5.161032 | 7.476183 | +44.858290% | 0/6 |
| AB | 5.173825 | 7.454744 | +44.085724% | 0/3 |
| BA | 5.148239 | 7.497623 | +45.634694% | 0/3 |

[All warm/measured samples](SSM-B-PINGPONG-R539-SAMPLES.csv) and
[means/ranges by order](SSM-B-PINGPONG-R539-TIMES.csv).

## What changed and what was qualified

Only the next original F16 B panel moves from register lookahead to the other
LDS arena. The original Q8 encoding/reconstruction,A lookahead,per-output K16
order,both CTA loop barriers,convolution/history/tail/output stores stay. Native
VGPR220to211 and LDS48to64KiB are charged tradeoffs,not speed evidence. Candidate
adds four static wait sites and29packets;the measurements do not isolate an
occupancy/DRAM/bank-conflict or load-stall cause. The unsupported direct LLVM
copy probe was never linked;all candidate copies are ordinary HIP operations.

Eleven cases cover seven direct boundaries and three changed-input graphs plus
one complete reference;22full guarded projection/convolution pairs,44encoded
FP64 witnesses,22one-bit corruption controls and48timed full-output checks pass.
The actual diagnostic/timing graphs bind16nodes,136argument values and13edges,
including all three banks per arm. Nineteen invalid enqueues refuse. Both actual
runtime roles contain the full exact1953304-byte image. No numerical shader was
recompiled between source/ISA preparation,qualifier and this run.

## Provenance, scope and closure

Run `lie-ssm-b-pingpong-20261028-r539`,frozen SHA `c855129e398ab91e478c4fd13cf37f2e3b11c78b95cbfcab2b533d6fff1eb0c1`. Actual fixture,independent reviewer,keeper,
external verifier and saved-array CPU replay exit0;29artifact hashes verify,
including the full remote raw archive before/after replay. Raw arrays stay on
.157;metadata/images are collected locally. Original R509 bench/server/captured
hashes stay exact. No new inference,quality,precision-conversion or PP/TG claim.

Strong `1d26ce9b59362b5966c4093dba27631e036890e1c54e5def5f52d276f3e4460a`;release `310da72d2453bf9c53f0715ea9980212af58e95fdafebadd671ae47fcf2bcb63`. Two external scans
find no owned PID/start/group or KFDclient;boot/model-stat/registry receipts
match. External scan precedes independent CPU replay;no extra later scan is
claimed. Keeper thermal peaks in mC: `{"amdgpu/temp1_input": 63000, "k10temp/temp1_input": 77125}` under
CPU100C. No port was assigned/checked. Leases=[] under owner-waived-five-fds;
no waived-lock operation or future grant. No remote build/install/tuning,
heavyweight model hash/payload transfer,foreign cleanup or MTP resumption.

This closes one P01 delivery instance. Do not add a model/default path for the
measured regression or rerun it unchanged. The current normal pipeline remains;
broader Q8/HC/routed/long-context and2300PP/37AR goals stay open.
