<!-- SPDX-License-Identifier: MIT -->
# Q2 native16 component result

The stable partition and existing native16 kernel preserve complete outputs,
but the composition is slower in every measured pair. Keep the qualified
native48 path. The new metadata helper stays unselected; no model benchmark
or default change follows from this negative component result. Existing
native16 use in other shapes is not withdrawn.

| Synthetic slot layout | Timing route | Native ms/operator | Partition ms/operator | Latency change | Favorable pairs |
|---|---|---:|---:|---:|---:|
| 0 | Preparation + upload + eager | 3.066056383 | 3.244666212 | +5.825393% | 0/6 |
| 0 | Prepared graph | 3.069031559 | 3.299938419 | +7.523769% | 0/6 |
| 1 | Preparation + upload + eager | 3.110492918 | 3.339795419 | +7.371902% | 0/6 |
| 1 | Prepared graph | 3.114088520 | 3.343471657 | +7.365980% | 0/6 |

Each row uses six measured alternating pairs after two declared warm pairs.
There are 24 measured pairs in total, all slower for the candidate; all eight
order strata also regress. [Every warm and measured sample](Q2-NATIVE-TAIL16-COMPONENT.csv)
is retained. Values are per complete operator, derived from three passes of
48 distinct weight/output banks per arm. These are component milliseconds,
not model tokens/s or a new whole-model benchmark.

## Scope and cost separation

The original module contains both native48 and native16 entries. R384 uses the
parent's encoded Q2 operand format, scaled F16 input, inverse scales and
F16 output contract. It adds no numerical kernel, weight format, quantization,
activation narrowing or weight mirror. Input and output use the same routed
slot map, preserving the actual down caller. The 48 historical PP2048 maps
contain 20,879 retained native48 and 8,077 rebased native16 descriptors; the
appended IQ2 map and its offset stay exact.

The two slot layouts are valid synthetic permutations. Counts and down maps
come from a retained original-model capture, but original weight/activation
payloads and gather locality were not captured. This is not task quality,
current-model routing distribution or end-to-end throughput evidence.

`prepare_upload_eager_wall` includes original map preparation and same-size
map upload in both arms, the candidate's extra partition, all dispatches and
stream completion. Three independent host workspaces retain the three passes'
asynchronous upload sources. `prepared_graph_wall` excludes preparation and
transfer and measures captured replay plus completion. They are distinct
comparisons; neither is substituted for the other. The prepared graph also
regresses, so additional host metadata work cannot explain the whole loss.

Native48 already skips dead16-row WMMA fragments. Static native16 resources
are lower, but this result proves neither a physical bandwidth limit nor a
specific LDS/register/cache/occupancy stall. No single hardware cause is
established. A corrected numerical result or smaller resource count is not a
performance promotion. No unchanged rerun is planned.

## Numerical and runtime qualification

Workload, masked preflight and frozen independent review exit 0. All 106 complete
bitwise output pairs, 3,392 encoded FP64 witnesses, required stores, guards,
immutable borrowed inputs and 11 invalid binding refusals pass. Three replays
consume independently reconstructed changed activations and produce changed
outputs. All 1,536 timed array references are checked against retained complete
canonical outputs; this is lossless deduplication, not missing arrays.

Five actual graphs bind 291 nodes, every one of 3,492 explicit arguments and
286 edges. The 96 slot maps/digests are independently reconstructed. The exact
native module and both actual reached symbols are verified statically and in
loaded HSA memory after work. These establish parity to this selected numerical
path. Existing loader/activation precision changes and model quality remain
separate gates.

All 31 artifact hashes verify. The complete 11,116,053,543-byte
GZip remains on .157, hash-verified before and after unchanged frozen CPU replay.
Thirty metadata/image artifacts are local; no local raw-array copy is claimed.
Logical reference bytes are not measured GPU memory traffic or a bandwidth
claim.

## Strong closure

Run `lie-q2-native-tail16-20261025-r384`, frozen plan `fbf9685519108eee6333a785efd8b33048788f9ef44114bbdf0314576274df4f`.
Admitted 2026-10-25T21:57:08.927854+00:00, supervisor
89175/start36659786.
Released 2026-10-25T22:00:41.936599+00:00. Strong closure
`ed83c4072e9125a8f6b77391e94e781a00b4e284788d7b93583f8a62baf07e0b`; release `29f8fcf049ea998e816c7c7ef7318b96657bfc061fe08666c0b9e753b752d3e3`.
The local foreground driver and keeper exit 0. Two independent external owned
PID/start/group scans are empty; KFD empty, boot/model metadata unchanged,
registry release exact. Ports=[]; no HTTP/port availability claim.
Leases=[]/owner-waived-five-fds; no acquired/released/reacquired-lock claim.
No current owned GPU job, waiter, reservation or future grant remains.

An initial read-only progress command had a syntax error. Initial metadata
collection then hit SSH timeout 255 and produced an empty transfer file; its
hash, actual exit and file remain. Only collection was retried. The GPU
workload ran once, exited0 and was never restarted for either observation
failure. Successful collection, frozen replay and external closure are bound
to that same original plan and release.

Keep the native48 policy for this reached PP2048 envelope. This closes one
metadata specialization instance, not routed Q2 algorithms, P01 or the broader
2300 PP / 37 ordinary AR goals. MTP optimization stays paused.

[Metadata preparation](Q2-NATIVE-TAIL16-PREPARATION.md),
[qualifier](Q2-NATIVE-TAIL16-QUALIFIER.md),
[full result and source identities](../../../../../development/validation/qwen-q2-native-tail16-component-2026-10-25.json).
