<!-- SPDX-License-Identifier: MIT -->
# Reuse the Qwen Q2 experience for GLM5.3

**Current owner priority: first make GLM generate correctly.** The optimization
candidates below are deferred. No LDS comparison, performance window or GPU
reservation follows from this review. Qwen results are not GLM results.

Owner direction: prioritize the already available Qwen/Q2 optimizations;
consult additional implementations only for uncovered operators. The independently
fetched antirez GLM reference already contains the GLM-specific arithmetic.
No new engine download or additional reference implementation is needed to
start numerical integration. These are transfer candidates, not GLM speedups.

## First transfer candidates

| Priority | Existing mechanism | GLM adaptation and acceptance |
|---|---|---|
|1|Reuse prepared activations and scratch across adjacent projections; pair shared Q8 gate/up|GLM uses4096→2048 shared experts, not2560→640. Reuse only the same activation encoding and completed lifetime; Q8_K and Q8_1 are different. Keep private scratch where routed and shared consumers overlap.|
|2|Phase-specific dispatch and isolated compilation|Prefill tails remain prefill even at one token. Decode and speculative verification have distinct qualification. Keep compiler changes isolated from already qualified functions.|
|3|Q2 down input reuse across four output rows|Port the grouping mechanism to2048→4096/top8/288. The current production entry is hardcoded640 logical/768 physical→2560/top10/512 and cannot be reused literally.|
|4|Prefill routing by expert, shared tile metadata and existing intermediate buffer reuse|Use GLM's actual tile occupancy and288 experts. Scaled F16 intermediates from Qwen remain an arithmetic change requiring separate GLM quality checks, even with unchanged GGUF weights.|
|5|IQ2 gate/up codebook in2KiB LDS; coalesced compressed reads|The Q2 component passed906 exact output comparisons, but the subsequent model run demonstrated no throughput gain. Keep a GLM-specific hypothesis for4096 input/2048 output/top8, with original sign/scale/reduction behavior and GLM's routed SwiGLU clamp.|

The retained Qwen down grouping improved complete component latency6.96%; its
unchanged original128K model trial observed a small decode gain. These facts
motivate a candidate, not an inherited GLM throughput claim. The IQ2 LDS
component timings were variable. Its new original130925-token/eight-decode
model run completes on .157 and reports1338.152114 PP/26.087829 TG versus
saved1337.972303/26.101627: +0.013439% PP and−0.052859% TG. The Q2 thread
reports all four replies identical and releases at18:08:03UTC. Raw result,
command exit0 and release hash0d852d5f are read locally without rerunning or
modifying the Q2 worktree. This single observation demonstrates no model
speedup; it is not sustained TG128 or independent task-quality qualification.
LDS remains a lower-priority GLM hypothesis, not a promoted Q2 optimization.
[New evidence reference](../config/glm53-q2-reuse-observation.json).
Source/result references:
[down grouping](Q2-DECODE-DOWN-ROWS.md), [IQ2 LDS](Q2-IQ2-DECODE-LDS.md),
[phase dispatch](Q2-PHASE-DISPATCH.md).

## Concrete arithmetic differences

`experiments/q2-iq2-decode-lds.inc` fuses uncapped
`(g * sigmoid(g)) * u`. The GLM metadata specifies clamp10; the pinned reference
clamps the routed gate from above and up to both bounds before multiplication.
Retaining codebook staging while copying that uncapped epilogue would change
GLM behavior. Model-specific routing also uses normalized top8 weights×2.5.

The retained Qwen executor's optimized IQ2 prefill dispatch explicitly requires
hidden2560, expert width640 and stored down width768. The scalar four-row down
entry additionally hardcodes10 slots and512 experts. GLM's corresponding
dimensions are4096,2048 (no640→768 padding),8 slots and288 experts.
The original expert triplet occupies7077888 compressed bytes per GLM expert;
weight storage and activation precision must be accounted independently.

The shared-Q8 path's input lifetime techniques are transferable. Its particular
F16 epilogue and scaled routed intermediates must not be silently promoted as
quality-neutral. Reuse a prepared input only until its producer overwrites it;
pointer equality alone is not a sufficient cache identity. All scratch/weight
slot reuse must follow completed device work, including cancellation paths.
Reactive scheduling provides lifetime/admission control; it does not itself
establish faster numerical execution.

## GLM-specific operators already have references

The retained independent antirez source atb1b4ea03 contains, in
`rocm/ds4_rocm_glm.cuh`:

- `ds4_gpu_glm53_kda_decode` and `ds4_gpu_glm53_kda_prefill`, plus operator
  fixtures in `tests/test_glm53_kda.c`.
- `ds4_gpu_matmul_q4_K_tensor` for the existing dense KDA Q/K weights.
- `ds4_gpu_glm53_indexer_pool_update_tensor`, pool selection expansion and
  GLM-specific batched scoring.
- Low-rank QK/value projections and indexed latent attention paths, including
  causal batched and split decode implementations.

Direct mHC/Sinkhorn has reference logic in the antirez host graph and official
Gufo DeepSeek numerical helpers. Qwen's low-rank HC fusion and GDN recurrence
cannot replace GLM's direct BF16 mHC and KDA. Port a narrow numerical interface,
keeping LIE's C17 executor, state ownership and scheduling.

Availability of these routines does not prove their performance or complete
dependency closure in LIE. Establish the arithmetic reference per operator,
then apply Qwen's applicable data reuse and launch techniques; request another
reference only when an actual uncovered semantic or kernel dependency appears.

## Avoid repeating unproductive Q2 experiments

Compressed expert slots remain useful if residency requires streaming, but the
Q2 experiment did not improve throughput over full residency. Do not enable
USB expert streaming as a presumed optimization. Likewise, the Q8/SSM BK4 and
wave-balance experiments passed numerical checks but regressed their measured
components; they are not default transfer candidates. The Qwen low-rank HC
scalar fusion is a different operation from GLM mHC.

## Machine split

The owner now permits .155 for functional/correctness tests, with the original
model on the mounted USB drive:
`/run/media/paperboy/models/models/gguf/antirez/glm-5.3-flash-gguf/GLM-5.3-Flash-Q2.gguf`.
This workspace runs on .155; use local execution, not SSH to itself. The native
C17 catalog command exits0 with unchanged before/after model identity. The
9515198-byte catalog SHA-256 matches the saved .157 catalog exactly. No tensor
payload was read or hashed; complete-model payload identity remains unverified.

Keep performance benchmarks on .157 with their bound model/input/build/power
conditions. USB load times and .155 kernel timings are not .157 performance
evidence. GPU work on either host still requires its own fresh coordination.
The existing `run-glm53-cpu-checks.py` remains the frozen .157 r1 recipe;
its boot/lease identity must not be repointed by replacing only the model path.
[Target identities and evidence](../config/glm53-test-targets.json).
