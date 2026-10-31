<!-- SPDX-License-Identifier: MIT -->
# R660: actual descriptor-reuse Q2 GPU qualification and timing

Complete numerical/graph/image qualification passes. The skewed distribution
improves in every measured pair and both orders. Uniform40 has a slower mean
and opposing order signs; both outcomes remain published. The private instance
can proceed to a matched original-model screen. It is not a normal-model
promotion or a PP/TG result. Normal R654 remains selected; MTP stays paused.

## Complete operator, including selector overhead

| Distribution | Native ms | Reuse-aware ms | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| uniform40 | 2.930010333 | 2.935315583 | +0.181066% | 2/6 |
| skewed | 2.927963271 | 2.886251437 | -1.424602% | 6/6 |

| Distribution | AB change | BA change |
|---|---:|---:|
| uniform40 | +0.619641% | -0.255190% |
| skewed | -2.193396% | -0.651138% |

The protocol matches R658: two declared warmup pairs and six measured pairs
per distribution, three in each order, two equal conditioning calls and eight
complete eager operator calls per timed arm, including stream synchronization.
All descriptor reads/comparisons and coordinate selection are timed. Copies,
oracles, compression and image inspection are outside timing. Every sample is
retained; distributions are separate workloads, not repetitions to average.

[All 16 raw pairs and warmups](Q2-REUSE4-COMPONENT-R660-SAMPLES.csv).

Only the traversal policy changes. Read low16 expert IDs within each physical
group of at most four descriptors; use the group4 permutation when any expert
is repeated and native coordinates otherwise. M2560/logical K640/physical K768,
Q2_K/BM128/BN48/BK2/block256/wave32, original reconstruction, F32 accumulation,
inverse product and RN-half storage remain. No packing, weight mirror or loss
of precision. The current native control object is reused without rebuilding.

## Actual numerical, graph and image gates

One masked build-info, one complete GPU fixture, frozen independent reviewer
and original driver exit 0. All 33 full output-array pairs are bit-identical;
1,056 independent encoded FP64 witnesses, zero input, full guards/required
stores, sparse/nonpadded tails, misaligned output and 112 invalid calls pass.
The captured graph has exactly two distinct numerical nodes and one correct
dependency. Original 12 borrowed arguments and the typed 13th uint32 count are
checked; 100-byte private frame. Both complete actually loaded images match.

All three graph replays change activations AND the descriptor ordering at
unchanged addresses. The same 657-descriptor multiset is retained. Original
and reversed orders have 109 reuse groups / 56 native groups; sorting by token
tile then expert has 0 reuse groups / 165 native groups. These are checked input
properties, not hardware branch counters or cache-hit observations. Complete
outputs are verified after every replay. Original order is restored before
all timing pairs and final borrowed-input immutability checks.

After release, the independent GPU-masked CPU replay checks every remotely
retained full array and witness again, exactly reproduces the frozen review
and rehashes all 40 artifacts. The one raw-array archive remains remote; its
full hash is checked, not replaced by a witness-only comparison. Both external
scans find owned PID/start/groups absent, KFD empty, unchanged boot/model stat
and exact registry/strong/release links. Those scans precede CPU replay; no
extra post-replay scan or waived lock/port check is claimed.

R659's six CPU/sanitizer tests, 21,453,200 coordinates/mode, four wrong-map
mutants and 17+41+76 reader refusals precede execution. The R660 keeper passes
47 scope/frame/stage/failure controls, preserving 24 ownership helpers;
18 fresh-state controls pass. All 38 predecessor artifacts were freshly
rehashed before freeze. CPU method gates are distinct from real GPU evidence.

## Interpretation and next gate

The skewed benefit justifies a private original-model screen. The slower
uniform mean remains counterevidence; opposing orders do not prove uniform
noninferiority or a causal regression. No context cutoff, synthetic-pattern
label or minimum gain floor is fitted. R658 and R660 are separate matched
windows; their percentages do not establish a direct causal comparison
between the two candidates. No achieved bandwidth, occupancy, cache cause,
model-throughput estimate or decode improvement is inferred here.

Integrate this exact private image with the shared ordinary-prefill owner,
then compare original-model PP2048/chunk2048/TG128 C1 AR corpus walks under
a new frozen scope. Normal admission and full-context behavior remain open.
The larger 2300 PP / 37 ordinary-AR goals are not achieved by this operator result.

Driver 34.231s; independent full CPU replay 13.355s. Sampled CPU/GPU peaks 66.500/55.000 C; CPU bound 100 C.

Plan SHA256 `0773676f25e8ef60d818d291ceb971dea99d54b82fabbcfc229ba7f95b7033e2`. Strong SHA256 `28051478c62a26a560e8386e33697ef6077b61efe17ac9e87ba4f55a1eb90462`; release SHA256 `9a6e0b6348b4e2f78ffb9ac8ba813833e78bb38ab3f23bde1996b78ed8620424` at `2026-10-31T14:45:00.280823+00:00`. Owner-waived leases=[]/ports=[]; no own GPU job/FD/lease/waiter/reservation/future grant remains.

[Frozen scope](Q2-REUSE4-COMPONENT-R660-PLAN.md).
[Source/build/CPU checks](Q2-REUSE4-PREPARATION-R659.md).
[Bound result](../../../../../development/validation/qwen-q2-reuse4-component-r660-2026-10-31.json).
