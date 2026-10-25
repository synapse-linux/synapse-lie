<!-- SPDX-License-Identifier: MIT -->
# Current SSM direct B-fragment component result

The private direct-B instance is correct against the current selected arithmetic
but **122.414% slower** as a complete projection-plus-boundary operator. It stays
private and unselected. No model benchmark, new model PP/TG, default change or
quality improvement is claimed.

| Complete operator at N2048/M16384/K2560 | Native | Direct B |
|---|---:|---:|
| Mean ms/call, six measured pairs | 4.790080172 | 10.653823961 |
| Faster candidate measured pairs | — | 0/6 |
| Native-first order stratum | — | +125.344483% latency |
| Candidate-first order stratum | — | +119.545596% latency |

[Every sample, including both declared warmups](SSM-REGISTER-B-COMPONENT.csv).
Two warmups precede six alternating pairs. HIP events cover three operators
per arm in the actual captured graph route, each operator containing projection
and boundary convolution. Three distinct weight allocations contain identical
payloads; each arm owns separate output buffers. Resets, checks, transfers and
code-object capture stay outside both timing intervals. Every slow pair remains.

## Hypothesis and matched control

The current recovered R374 normal trace, re-attributed in R375, reaches this
SSM family 36 times for 154.648674 ms, 12.588% of diagnostic prefill kernel time.
Those profile costs are separate from this synthetic component's event timer
and from normal canonical model throughput.

Native A fetch/decode, ordered K16 WMMA, geometry, convolution/history,
tail outputs and boundary code stay exact. The private entry delivers existing
F16 B input words directly to each consuming wave, avoiding B LDS publication
and reads. No new weight quantization, narrowing, mirror, stream or CPU model
forward. All 23 native device bodies, ABI and resources stay exact; the only
additional numerical entry is the R378 private function. The rebuilt native
control and private entry co-reside in one complete audited module.

The source byte budget deliberately charges B global requests growing from
16,384 cooperative bytes to262,144 lane-logical bytes per K64 CTA, while removing
16,384 B of B LDS writes and 262,144 B of lane-logical LDS reads. LDS falls 49,152 to
36,864 B but VGPR rises220 to 250. Both have zero scratch/spills, equal WMMA and
CTA-barrier counts. This result rejects that concrete transport/scheduling
tradeoff. It does not measure occupancy, physical DRAM traffic, an effective
bandwidth ceiling, cache misses or a single causal hardware stall.

The initial source emitted 1328 B/thread private scratch and 481 compiler-reported
spills and was rejected before GPU use. Its code/source/failure remain retained.
Safe clamped reads plus exact zero-bit selection remove that divergence/spill
problem, but do not make the final instance faster. The older input-late,
row-serial, compact-A, tile/partition and resident experiments remain distinct;
none is silently repeated or assigned these numbers.

## Shared qualification and actual numerical result

R379 extracts the existing C17 graph definitions into one shared header, retaining
all function definitions exactly and leaving a compatibility include. Four
focused CTests pass, including 435 malformed-binding/ABI/alias/edge refusals per
normal/sanitized mode, with ASan/UBSan/LSan enabled. Two wrapper tests reject
wrong loaded images, altered stage bytes, stale graph inputs and changed weights.
The full-array, FP64 and graph oracle functions remain AST-identical; only
variant/schema selection adds the new direct-B mode. Existing modes still pass.

Actual R380 fixture and frozen review exit0. Eleven cases cover full and partial
N1024/1025/1055/1056/2047/2048/2049 plus three changed-input replays and timing
reference.22 complete bitwise raw/convolution pairs,44 independent encoded FP64
witness pairs, required stores, guards, immutable operands and 19 invalid GPU
binding refusals pass.48 timed output pairs are checked against retained complete
case 10 outputs; the two output arrays per pair are both checked. The timed arrays
are deduplicated to that recorded reference rather than claimed as extra raw
archive records.

Actual diagnostic/timing graphs validate 16 nodes, all 136 explicit
argument values and 13 edges. Historical `ssm_compact_*` record keys name the
shared graph-ABI transport only; the operator is `ssm-register-b`, its own case
marker/schema is mandatory, and actual candidate symbols are bound. The exact
full module is verified in the binary and in post-workload HSA memory capture.
These gates establish parity with the selected kernel, not original model
quality or losslessness of its preexisting activation-format choices.

## Closure

Frozen plan `842622f4a42203abe11213ea597b3b02c81e38a29b848cda52af8fc1aa9a1971`.
Admission 2026-10-25T20:30:09.583116+00:00; release 2026-10-25T20:30:42.766450+00:00.
Masked preflight/workload/frozen review/launcher 0; 28 hashes and exact unchanged
CPU replay pass. Two independent external own PID/start/group scans and KFD are
empty; boot/model metadata unchanged, registry exact. Strong
`eb0304889fbb59ec51bcccec8602d507522946bc047b749ad95cffce2219b866`;
release `5f811e58d13b281d6dc6e9b9a05bcb0dfbdd48de1ef1ba3b5c6ea0ecb0ca2290`.

Complete 1,462,789,143-byte GZip retained/hash-verified and
CPU-replayed on.157;27 metadata/images local, no local raw-array copy claimed.
Leases=[]/owner-waived-five-fds, no lock ownership/release/reacquisition claim.
No model inference, model payload hash/copy/mutation, remote build/install/tuning/
cleanup, assigned ports/HTTP, MTP resumption or future grant. No current owned
GPU job/waiter/reservation remains. A new scope requires fresh frozen admission.

No unchanged direct-B retry or model route follows. Keep the native cooperative
B path. Return to current dominant routed/HC/Q8 prefill attribution and actual
operand reuse; smaller static resources alone have not established a win.
2300 PP / 37 ordinary AR remain open; MTP optimization stays paused.

[Source preparation](SSM-REGISTER-B-PREPARATION.md),
[qualifier](../../../../../development/validation/qwen-ssm-register-b-qualifier-2026-10-25.json),
[complete result](../../../../../development/validation/qwen-ssm-register-b-component-2026-10-25.json).
