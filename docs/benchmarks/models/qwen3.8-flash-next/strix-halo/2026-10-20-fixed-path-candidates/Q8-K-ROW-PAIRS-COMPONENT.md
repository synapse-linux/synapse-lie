<!-- SPDX-License-Identifier: MIT -->
# Shared-input Q8 K-cooperative output-row pairs

The component is numerically qualified but slower at both reached shapes.
It remains private and unselected. This is a complete operator measurement;
no model PP/TG or task-quality improvement is claimed.

| Output rows M, K2560 | Native ms/call | Paired ms/call | Latency delta | Faster measured pairs |
|---:|---:|---:|---:|---:|
| 16384 | 0.191811648 | 0.196214742 | +2.295530% | 0/12 |
| 13312 | 0.156653316 | 0.160723115 | +2.597965% | 0/12 |

[Summary CSV](Q8-K-ROW-PAIRS-COMPONENT.csv) and
[all timing samples, including warmups and slow pairs](Q8-K-ROW-PAIRS-SAMPLES.csv).
Two declared warmups precede12alternating pairs per shape. Each arm replays
32chains of three distinct encoded matrices:96complete calls, same HIP-event
scope, graph route and operand banks, separate output buffers. No profiling.
Native-first/candidate-first strata both regress:2.265/2.326%atM16384,
2.555/2.641%atM13312. The one favorable first M13312 warmup is retained and
was excluded only by the predeclared warmup rule.

## Current evidence and one hypothesis

R375 re-attributes the saved R374 current recovered PP2048/TG1 diagnostics,
with all phases, unions and gaps closing and no unclassified work. Normal
prefill is31.196%routed experts,25.104%HC,12.588%Q8SSM input,9.970%recurrent
state. Ordinary decode is41.389%Q8dense,20.514%HC,13.962%routed and8.330%
vocabulary. The selected two-wave Q8 input entry alone costs8.796816ms,
25.566%of one diagnostic decode's kernel time,36M16384plus12M13312calls.
These are diagnostic costs, not the unprofiled AR throughput clock.

The distinct variant shares encoded activation and scale publication between
two output rows in one64-thread CTA. Each row keeps the selected native ten-
step FMA chain, rounded products and32-lane butterfly. Q8_0 weights and Q8_1
input remain byte-identical; no new quantization, narrowing or mirror. The
current row-pair reducer wave handles both independent results after the
single barrier. Historical single-wave2/4row tests were different algorithms.

Source-level input-code reads per row pair drop5120to2560B, scale consumers
640to320, and logical LDS read/write10240to7680B. Weights remain2720B/output
row, and the unique input is2880B. Those are logical payloads; cache reuse,
physical DRAM traffic and a bandwidth ceiling were not measured. The speed
result does not follow those byte savings.

## Static and numerical gates

The complete private module retains all96native device bodies, ABI and resource
metadata exactly. One entry is added. The selected pair has175packets/36VGPR/
11SGPR/2560LDS; the two-row instance262packets/49VGPR/14SGPR/3840LDS. Both
use one barrier and zero scratch/spills. Register/resource or reducer scheduling
may explain the loss, but no single microarchitectural cause is established.

Two focused CTests pass in normal and ASan/UBSan/LSan modes. Original identical
fixture helpers were extracted once with exact byte equality; both historical
main bodies are unchanged. Four CPU reviewer tests accept the complete103record
toy archive and reject altered answers, guards, NaNs, record order, incomplete
archives, graph functions/arguments/geometry/edges/aliases, bad timing fields and
wrong loaded module bytes. An initial overlapping-address toy fixture correctly
failed the graph checker; its error is retained and the fixture addresses were
corrected without weakening any gate.

Actual R377 GPU execution passes103complete bitwise output pairs,76independent
encoded FP64 witnesses,168timed full arrays, three changed-input replays and
21invalid-binding refusals. Actual five graphs bind14kernel nodes, all42pointer
arguments and nine dependencies. Native/candidate entries are in the same exact
complete audited module, confirmed by post-workload HSA capture. This preserves
the current arithmetic; it does not establish the quality of the preexisting
Q2 checkpoint or activation-quantization choices.

## Closure and next action

Plan `4365cfb51a5e720fbf4d84502e626bf6dcabb88eac08148eb6a5db6544d087dd`, admitted2026-10-25T19:54:57.044220+00:00,
released2026-10-25T19:55:05.836099+00:00. Workload/frozen review/launcher0;
27artifact hashes, exact unchanged frozen CPU replay and two independent external
owned PID/start/group scans pass; KFD empty, model/boot unchanged, registry exact.
Strong `84ea7a7ad7ba6ee65de38e793acb5eb0ff8917c6a7867bb5b0089c729b21c81d`;
release `9b66c5e462ad53791728c16354e6be8debd1cb8fbde75ba10c2f20cf16509607`.

Complete719534664byte GZip retained/hash-verified on.157,
26metadata/images collected locally. No local raw-array copy is claimed.
Leases=[]/owner-waived-five-fds, no lock ownership/release/reacquisition claim.
No model inference, model payload hash/copy/mutation, remote build/install/tuning/
cleanup, assigned ports or future grant. Normal model and MTP selection unchanged.

Do not rerun this unchanged variant or add a model route. A future output-owner
experiment would need to separate parallel reduction from this shared-input
producer and requalify native math; it is not admitted by this result. Dominant
prefill routed/HC/Q8SSM work under existing P01/P05 remains open. Private HC-OFF's
small positive build-context signal is retained separately: native shader bodies
are exact but entry addresses shift5376B; a placement/cache cause is unproven.

[Attribution](../../../../../development/validation/qwen-recovered-stage-costs-2026-10-25.json),
[preparation](../../../../../development/validation/qwen-q8-k-row-pairs-preparation-2026-10-25.json),
[complete result](../../../../../development/validation/qwen-q8-k-row-pairs-component-2026-10-25.json).
