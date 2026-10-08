<!-- SPDX-License-Identifier: MIT -->
# First actual GPU qualification of the Flash MMQ candidate

The existing --mmq-only fixture passes on local .155 with the current candidate
at implementation checkpoint2c173cd0. It covers31 prepared cases:17 matrix/group
cases,13 head cases and the mandatory live-map guard case. Every tested output
matches the separately launched original GPU body byte for byte. No production
or numerical source changes, original-model access or benchmark occur.

[Exact plan](../config/glm53-mmq-functional-155-r1-plan.json),
[actual output, sources and qualification receipt](../config/glm53-mmq-functional-qualification.json).

| Tested scope | Actual coverage |
|---|---|
| Stored formats | IQ2_XXS/Q2_K/Q4_K/Q8_0 and their original packed layouts |
| Dense and ragged groups | Tokens1/3/7/17/33/257/2048, tile widths16/32/64/80, mixed projection families |
| Device maps | Actual288 banks/top8, shared versus distinct down inputs, repeated/skewed/inactive IDs and prepared ticket retirement |
| Flash projection shapes |4096→2048 Q8/IQ2,4096→8192 Q4,2048→4096 Q2; actual full matrix shapes here use three tokens |
| DSA heads | Actual64-head256→512/512→256 at1/3/7/17/33/2048 tokens, plus a ragged row tail |
| Live-map guard | Overlap/late-descriptor refusals preserve all sentinels; disjoint Q8 vector work leaves the active map intact |

The sampled independent FP64 products have maximum absolute error
1.0281764843966812e-6. They decode the supplied packed activations and preserve
the affine half-product behavior; they are conditional products, not independent
activation quantization or full-model quality acceptance. The recorded
697552074 checks mostly count byte/sentinel assertions, not independent quality
samples. Exact original-GPU output comparisons and that sampled error describe
different checks.

Full actual Flash projection shapes at2048 tokens are not all covered: the
large4096/8192/2048 matrix examples above use three tokens, while the general
2048-token grouped cases use K256/M37 and the head cases use their actual sizes.
This result does not qualify every template/geometry, the complete45-layer
model graph, KDA/DSA persistent state, cancellation/fault latency, model quality,
original-weight memory fit or throughput. Other prepared new-only modes remain
unrun. The original benchmark/reference/input and recorded partial rates remain
unchanged.

## Ownership and actual closure

The owner's existing .155 functional-test authorization applies after source
alignment. The agent's prior blanket hold was broader than the instruction
against occupying a machine for partial reuse; it is not treated as an extra
owner approval requirement. This window uses the now connected matching Qwen
paths. .157 and other hosts receive no access or reservation from this run.

Four current specific peer NON-USE declarations are saved before fresh global
and original EX|NB/in-lease admission. Actual local boot0313add9, filesystem
24ff5532-42ad-4d4e-87ca-fd7ea9f8192a and original lease device52/inode110474256
remain bound. CPU starts at47.5°C and peaks at64.25°C under the unchanged98°C
guard. No power/fan/service/dependency change occurs.

Admission11:12:05.499939 UTC, GPU child0, runner0 and release11:12:11.981384 UTC
are retained. Independent closure11:15:18.158400 UTC exits0: supervisor,
child and owned group are absent, global KFD is empty, artifacts verify and
the original lease is free. All four peers receive exact release/closure.
No live GLM handle, job, lease, waiter, reservation, GPU intent or future grant
remains. A later component needs a fresh exact scope and admission.

The sandbox initially exposes only loopback; a read-only real-host metadata
check confirms .155. That guard failure, an unsupported hostname option,
a missing SSH-config read and a message-construction tool error are preserved
as preparation diagnostics. None starts a GPU or changes numerical acceptance.
Runtime evidence is approximately23KiB; source/build artifacts are not copied
again. The goal remains incomplete.
