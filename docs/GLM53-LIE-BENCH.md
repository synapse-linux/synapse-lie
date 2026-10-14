<!-- SPDX-License-Identifier: MIT -->
# GLM provider in the existing synapse-lie-bench

**Historical recipe.** Since the October 14 integration, product builds use the
[canonical bench/server core](GLM53-CORE-INTEGRATION.md). The frozen snapshot
below remains provenance for old receipts, not the current product build.

## Retained historical baseline

Use the existing `synapse-lie-bench`. The uncommitted GLM-specific benchmark
prototype is removed; none of its executions is GPU/performance evidence.
The [source receipt](../config/glm53-lie-bench-source.json) verifies all333 files
of the retained first-party LIE benchmark/core snapshot, including the original
`tools/lie-bench.c`, core/state suites, native reports and SVG/PNG plots.
The snapshot is copied read-only into a persistent project directory and its
sources remain unchanged. No Gufo executor or sibling DS4 artifact is linked.

The owned C17 `src/models/glm53/executor.c` implements the common executor ABI
over the original-weight GLM session. It supplies actual tokenization, original
raw token bytes, a checked single-user Low chat template, cumulative chunked
prefill, finite completed logits, greedy decode and cancellation. It validates
the entire new token range and retained prefix before mutation. Each emitted
decode token is fully consumed; original stop tokens emit nothing and preserve
the frontier. A numerical execution failure poisons the model; cancellation
suppresses completed results. Close refuses a model with a live sequence.

Only C1 is admitted. Unsupported batches, non-greedy controls, constrained
generation, tool/multi-message templates, MTP, vision and prefix-state transfer
are refused explicitly. The common C worker and reactive flow may use this
provider; no speed benefit is claimed from that connection. This composition
builds the benchmark, not a new HTTP server or complete OpenAI GLM provider.
The generic CLI's Qwen-era “thinking off” help does not change GLM's actual Low
template. Catalog `ar_ready=0` still describes catalog-only admission.

The core suite records client total/first-token time from submission and
separate executor-call durations. Sequence creation happens before the first
timed prefill call; for GLM it maps the original GGUF, registers the mapping
with HIP, creates weight views and allocates state scratch. The latest 16K
control-first run has 11.920 seconds outside measured prefill/decode versus
about 1.488 seconds in two later arms. The control also has about 10.43
seconds more first-token-minus-prefill time; that interval includes the
first decode call, which was not timed separately. The saved events cannot
attribute the difference to sequence registration. Compare PP/TG from the
executor durations and do not infer a
kernel gain from the larger client-wall difference.
[Timer audit](../config/glm53-16k-timer-long-context-audit.json).

```sh
python tools/prepare-glm53-lie-bench.py EXISTING-QUALIFIED-LIE-SOURCE
python tools/prepare-glm53-qwen-kernels.py EXISTING-QUALIFIED-QWEN-SOURCE
cmake -S cmake/glm53 -B .deps/glm53-existing-bench \
  -DCMAKE_BUILD_TYPE=Release -DLIE_GLM53_HIP=ON -DLIE_GLM53_BENCH=ON \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DBUILD_TESTING=ON
cmake --build .deps/glm53-existing-bench -j2
ctest --test-dir .deps/glm53-existing-bench -R '^glm53_' --output-on-failure
```

Source preparation refuses an existing destination and accepts only the exact
retained first-party files. It is unnecessary when that snapshot already exists.
The selected numerical Qwen materialization is separate, hash-bound and
unchanged. Use `prepare-glm53-qwen-kernels.py --verify` if it already exists.
The copied projection candidate is not dispatched by the default GLM graph;
this new source composition does not inherit numerical or performance
qualification from the saved scalar baseline or Qwen model.
Build and host fixtures do not run a GPU. The five fixtures include real parser,
tokenizer and state contracts, a mock GPU lifetime fixture and an ABI control
fixture with literal mock logits. None executes a model on CPU.

Host C17 ASan/UBSan/LSan uses matching Clang C/HIP toolchains, leak detection on,
and `-DCMAKE_HIP_FLAGS_DEBUG='-g -O3'`. GPU device instructions are not sanitized:
gfx1151 device ASan is unsupported, and its initial rejected compile exit2 is
preserved. The earlier fully unoptimized GPU generation hit1200s, actual-15;
it is a timeout, not a sanitizer pass or demonstrated numerical failure.

An actual run requires [fresh coordination](COORDINATION.md). Earlier GLM
performance qualification ran on .157 and functional checks ran on .155. The
owner has since directed new work to .155 while .157 is occupied; any .155
performance comparison needs same-host matched control and optimized arms.
Existing core-suite syntax:

```sh
synapse-lie-bench --suite core --model ORIGINAL-GLM-Q2.gguf \
  --tokens-file VERIFIED-PHYSICAL-IDS.json --context 4096 --chunk 2048 \
  --users 1 --tg 128 --warmups 0 --repetitions 1 --kv-cache-ram-mb 0 \
  --output NEW-JSONL --graphs NEW-GRAPH-DIRECTORY
```

For GLM Kyojin chunk comparisons, the pinned `core-bench.c` is patched only
in a generated build-tree copy. A candidate built with
`LIE_GLM53_PREFILL_CHUNK4096=ON` defaults to4096 and accepts `--chunk 2048` or
`--chunk 4096`. With the option OFF, default and maximum remain2048, so 4096
fails before model access. The standard `--tokens-file` path is available in
both builds; the pinned `.deps` source remains unchanged. See the
[chunk-control evidence](../evidence/glm53-lie-bench-core-chunk-control-r1/build.json).
The current binaries also pass a local session-allocation contract check: the
selected workspace follows the requested chunk instead of reserving the build
maximum. At context131,200, planned workspace is3,018,904,324 bytes for2048
and6,037,795,844 bytes for4096. This is host-side plan evidence only; the 4096
GPU memory-fit observation must still be collected during the admitted pair.

The ready 128K comparison uses the exact saved131,072 physical IDs and
capacity131,200, chunk2048 versus4096, TG128, C1, warmups0, repetitions1 and
`--kv-cache-ram-mb 0`. Match every other binary/profile setting. The 4096 arm
needs a fresh GPU admission and a separate memory-fit observation; parser
acceptance does not prove runtime allocation fits.

The physical IDs must come from real text rendered/tokenized by the checked GLM
template/tokenizer, with the text and ID hashes recorded. No synthetic token
padding, forced stop suppression or retry changes are added. For the baseline,
require exactly2048 physical prompt tokens and report actual confirmed output;
an early original stop cannot be described as TG128. The older direct-suite
prompt calibration allows a shortfall; it is not used to silently replace the
owner’s exact2048 reference. Do not change or rerun qualified Q2/UD controls.

For a long prompt, `synapse-lie-glm53-tokenize MODEL --special --file
RENDERED-TEXT` reads the exact rendered UTF-8 input from a regular file and
emits the same token IDs and decoded-byte witness as the positional-text mode.
It rejects symlinks, a changing file and inputs above the tokenizer's 8 MiB
limit. This avoids the Linux per-argument size limit while preparing real
128K and 256K physical-token inputs for the existing `--tokens-file` benchmark path.
The original USB GGUF is locally mounted despite `.155` refusing SSH. The
bounded catalog parser reads only its metadata, so the existing GLM tokenizer
calibrated the unchanged project-note corpus to **exactly 131,072 physical
tokens**: 702,174 body-prefix bytes and 702,509 rendered bytes. The final
rendered text round-trips through the tokenizer; a separate rerun reproduced
both the retained 16K control and the new 128K IDs byte for byte. The model's
stat identity was unchanged and no weights or GPU forward were used.
[Frozen input, probes and ID hash](../evidence/glm53-existing-bench-input-131072-r1/input.json),
[independent retokenization](../evidence/glm53-existing-bench-input-131072-r1/validation.json),
[physical IDs for the existing bench](../evidence/glm53-existing-bench-input-131072-r1/physical-ids.json).
This input is ready for a later admitted 128K numerical and PP/TG run with
context capacity at least 131,200 for TG128; neither has run.
[Focused local CLI checks and retained repeat-test failure](../evidence/glm53-tokenizer-file-input-local-r1/receipt.json).

The same original-vocabulary corpus now has **exactly 262,144 physical tokens**
from 1,393,338 body-prefix bytes and 1,393,673 rendered bytes. The complete
rendered text independently retokenizes to the saved IDs, and the earlier 128K
input remains byte-identical under the extended tokenizer limit. The shared
core's 266,240-token ceiling admits 262,272 capacity for TG128, and the saved
ID file fits its 8 MiB input bound. The GLM one-user renderer now accepts a
message up to the shared 8 MiB body bound; focused synthetic renderer and
tokenizer checks pass in Release and ASan/UBSan. HTTP end-to-end model serving,
256K memory fit, numerical accuracy and PP/TG are **not** established by these
CPU-only checks. The 1M input/capacity gap remains.
[Frozen 256K input and probes](../evidence/glm53-existing-bench-input-262144-r1/input.json),
[independent retokenization](../evidence/glm53-existing-bench-input-262144-r1/validation.json),
[focused checks](../evidence/glm53-tokenizer-file-input-local-r3/receipt.json).
The original tokenizer, invoked separately on the three parts used by the
one-user Low renderer, produces 10 prefix,
262,132 user and 2 suffix IDs. Their concatenation equals all 262,144 IDs
in the frozen rendered-file benchmark input, including both boundaries.
This removes a possible chat-template token mismatch for this exact prompt;
it does not exercise an HTTP request or tool-call conversation.
[Segmented tokenizer witness](../evidence/glm53-256k-renderer-segmentation-r1.json).

The unchanged core benchmark parser was also exercised with that complete
262,144-ID JSON file and TG128. Capacity **262,271** fails argument validation
(exit 2, no output); **262,272** accepts the file and writes an identity record
before its deliberately nonexistent model path fails readiness (exit 1). This
tests the real parser and output headroom, not a model launch. Focused C17
index/batch-planner checks at capacity 262,272 pass in Release and ASan/UBSan.
They compute a 65,568-row score stride, 65,536 visible pools at the final
prefill query, a 512.25 MiB full-chunk score buffer and 3,287,339,780 bytes
of complete 2K-chunk workspace in the current untiled build. The source-level
persistent AR state estimate is another 3,293,218,304 bytes; neither figure
includes the original weights, HIP/runtime overhead or memory copies, so
this is not a fit result.
[Executed parser boundary and retained exits](../evidence/glm53-256k-capacity-local-r1/core-input-guard.json),
[planner tests and hashes](../evidence/glm53-256k-capacity-local-r2/receipt.json).
That first parser check used the generic GLM bench build, whose batch,
MMQ, WMMA-index and head64 options are OFF. A second check used the exact
SHA256-matched `lossless-head64` executable from the measured .157 16K
comparison. It also rejects capacity 262,271 (exit 2) and parses the same
262,144-ID file at 262,272 before the deliberately missing model fails
readiness (exit 1). Its frozen build enables batched prefill, Qwen MMQ,
bounded WMMA indexing, IQ2 compact prefetch, paired PV probabilities and
head64. These optimizations remain default OFF in a generic build; the
284.971 tok/s result describes this particular opt-in binary, not the
default server or an unmeasured 256K run.
[Frozen-binary hash, build flags and parser exits](../evidence/glm53-256k-qualified-binary-preflight-r1/receipt.json).

The shared core benchmark defaults to a 600,000 ms timeout and currently
accepts at most 3,600,000 ms. Holding the measured **16K** prefill rate
284.971 tok/s fixed merely as arithmetic would make a 262,144-token prompt
take 919.9 s before decode; it is **not** a long-context rate prediction.
The default ten-minute timeout would require more than 436.9 tok/s average
prefill before any decode or loading overhead. A later admitted 256K run
therefore needs an explicit timeout, while retaining the exact frozen IDs,
262,272 capacity, 2K chunks, TG128, C1 and cache off. First establish
original-model numerical equality and actual memory fit at the long point.
The exact hash-matched 16K winner was subsequently exercised locally with
the already frozen 128K and 256K physical-ID files, capacities 131,200 and
262,272, and the CLI's maximum `--timeout-ms 3600000`. Both invocations
parsed their complete input and wrote the expected core identity before
failing on a deliberately nonexistent model (actual exit 1). This confirms
only the CLI/input/timeout contract; it does not establish that either GPU
run completes within one hour. In particular, 256K switches the DSA selector
to its streaming kernel for the second half of the prompt, covering 75.005%
of all its source-level score cells. The 128K measurement is necessary but
cannot be used as a substitute for 256K. Run the exact binary at 128K first,
then measure 256K with per-stage tracing and an explicit timeout, preserving
actual exits if it exceeds that bound.
[Retained parser exits and hashes](../evidence/glm53-long-context-timeout-preflight-r1/receipt.json),
[selector regime](GLM53-INDEX-128K-WORK-BUDGET.md).

The first original-model 128K point has since completed on `.155` with the
same frozen binary: **183.666371 prefill tokens/s** for 131,072 physical IDs
in 713.641801292 executor seconds, followed by **8.379656 decode tokens/s**
for all 128 greedy tokens in 15.275089680 executor seconds. The complete
client wall was 941.687013392 seconds because admission and model registration
are outside the executor prefill timer. The independent reviewer confirmed
the exact IDs, 64 prefill calls, 128 single-row decode calls, no cache hits and
`finish=length`; command exit and strong closure are 0. This is one `.155`
sample, whereas the 16K 284.971193/11.888553 sample is from `.157`; their
ratio is not a controlled context-only comparison.
[128K raw JSONL and independent review](../evidence/glm53-long-128k-155-20261010-r1/review.json),
[128K strong closure](../evidence/glm53-long-128k-155-20261010-r1/strong-closure.json).

A later opt-in exact-index DPP/256-CTA candidate, using the same original
model, physical IDs and capacity on `.155`, measured **194.931311 PP /
8.549416 TG tokens/s** at 128K versus the saved 183.666371/8.379656
control. All 128 output IDs match. Its 16K quality run has 129 byte-exact
F32 frontiers; no 128K F32 oracle or repeated model rate is available.
The candidate subsequently completed two 256K C1/TG128 samples at
178.717765 and 178.813295 PP tokens/s, bracketing an unchanged-control
recheck at 173.837404. The two relative prefill differences are +2.807% and
+2.862%; candidate decode is lower than the rechecked control in both runs.
The older 159.703423 PP control rose 8.850% on recheck, so it cannot support
an 11.9% causal claim. All 256K input and generated IDs match; the sequence
is three individual samples, without a confidence interval.
[Candidate rate, component checks and limits](GLM53-INDEX-DPP-CAP256-155.md).

The exact 256K point subsequently completed on `.155` with the same binary,
262,144 physical IDs, capacity 262,272, 128 prefill chunks and TG128. It
measured **159.703423 prefill tokens/s** over 1,641.442584524 executor seconds
and **6.394098 decode tokens/s** over 20.018461211 executor seconds. Complete
client wall was 1,740.369388106 seconds. Both original-model jobs exited 0;
their independent reviews verified all IDs/calls, cache off, `finish=length`
and positive timers. Both independent strong closures verified the model stat
unchanged, retired processes, empty KFD and released original lease. The
same-host 128K→256K throughput change is −13.047% for prefill and −23.695%
for decode. Successful TG128 demonstrates that this exact 256K request fits
on `.155`; one sample cannot establish variance or numerical quality against
a long-context oracle. A separate diagnostic 256K kernel trace attributes
time by family and depth; it does not count actual streaming radix iterations.
[256K raw JSONL and independent review](../evidence/glm53-long-256k-155-20261010-r1/review.json),
[256K strong closure](../evidence/glm53-long-256k-155-20261010-r1/strong-closure.json),
[diagnostic profile and graph](GLM53-256K-PROFILE.md).

The `.155` GPU runner accepts a long-window control schema for the **two
frozen input lengths** and a separate candidate schema pinned to the exact
DPP/cap256 executable at 256K. Both pin `synapse-lie-bench --suite core`, the
original USB GGUF path, each exact physical-ID file and capacity, 2K chunks,
C1, TG128, cache off, no warmup, one repetition, a 3,600,000 ms client timeout
and a supervisor limit of at most 3,900 seconds. The executable must be the
SHA-checked `lossless-head64` staged under this repository's `run/` for the
control, or the SHA-checked candidate executable under `.deps` for its schema.
The
physical-ID file and runner must be included in the plan's source hashes. The
historic short-window schema retains its `.deps` executable and 1,200-second
limit; its earlier SHA-frozen plans are historical evidence, not reruns under
the changed runner source.
The long plan still needs a fresh `.155` boot/lease/registry/model-stat
snapshot before admission; none is inferred from the old `.157` window. At
the first preparation, SSH port 22 refused connections and no GPU run, rate
or memory-fit result existed. The selected benchmark
was profiled in a separate diagnostic window after canonical PP/TG, using
the depth-trace reader to split resident and streaming selector costs.

The local workspace is itself on `.155`: `ip` reports 192.168.5.155 and its
boot ID matches the original `.155` epoch. SSH port 22 is unavailable, but
the original KFD device is visible outside the command sandbox. The exact
`lossless-head64` executable already passed a `.155` original-model 16K
functional window with the same SHA256, so no rebuild or copy is needed.
The fresh 128K plan freezes the current boot, original lease, latest released
registry, USB model stat and physical-ID/binary hashes. A separate runner
admission still must recheck those facts before any model execution.
[128K plan](../config/glm53-long-128k-155-20261010-r1-plan.json),
[read-only preflight](../evidence/glm53-long-128k-155-preflight-r1.json).

Review a completed `core` JSONL with `tools/glm53-core-rate-review.py` against
its frozen physical-ID file, prompt length and capacity. It requires exactly
one complete C1 sample, uncached 2K prefill, 128 actual one-token decode
steps, `finish=length`, matching input IDs and positive executor timers. It
rejects an early natural stop rather than labeling a shorter generation
TG128. PP/TG are recomputed from the job's `prefill_ns` and `decode_ns`;
output-ID SHA256 uses the same compact-JSON convention as the saved 16K
comparison. The reviewer does not prove model/binary identity or command exit
on its own: join it to the runner's admission, source hashes, model stat,
command result and collection receipt. A replay of the retained 16K JSONL
reproduces 284.971193 PP / 11.888553 TG and the saved output-ID hash. The
same reviewer independently reproduces the control and imports rates and
hashes from their raw JSONLs as well.
[Three-arm replay](../evidence/glm53-core-rate-review-local-r1/comparison.json).

For long-context comparisons, **physical prompt length and context capacity
are different quantities**. Both the shared `core` suite and the GLM
`glm-quality` suite require `prompt_tokens <= context_capacity - tg`. With
TG128, the following capacities are only the minimum valid input geometry;
the compared arms must still use the same frozen capacity and physical IDs:

| Physical prompt | Minimum capacity for TG128 | Shared `core` | GLM direct `glm-quality` |
| ---: | ---: | --- | --- |
| 128K (131,072) | 131,200 | accepted by input guard | accepted by input guard |
| 256K (262,144) | 262,272 | accepted by input guard | accepted by input guard |
| 1M (1,048,576) | 1,048,704 | exceeds 266,240 cap | exceeds 1,048,576 cap |

The inherited common C17 core caps capacity at 266,240; the GLM provider and
direct quality witness cap it at 1,048,576. Consequently a full 1M physical
prompt plus TG128 cannot run under either current contract. At 1M capacity,
the direct quality witness could in principle accept at most 1,048,448 prompt
tokens with TG128, but the common core cannot run that point and no real
physical-token input or model run is qualified for it. `glm-quality` records
F32 frontiers, not PP/TG. The existing 128K/256K/1M memory tables describe
*capacity* and do not by themselves establish a complete prompt-plus-output
benchmark at those lengths. A masked CPU-only check with the saved real 16K
input rejects capacity 16,384 (exit 2) and accepts 16,512 (exit 0), confirming
the guard without opening a model. [Exact source hashes and validation](../evidence/glm53-long-context-bench-capacity-local-r1.json).

The 1M gap spans three interfaces, not just the CLI check. The direct GLM
executor accepts a 1,048,576-token capacity, while the copied, pinned C17
core/worker and HTTP server all reject capacities above 266,240. The core
benchmark reads at most 8 MiB from its prompt or token file; the HTTP server
also limits request bodies to 8 MiB. The current GLM one-user chat renderer
uses that same 8 MiB message ceiling. These are independent
limits: raising the core capacity would not make an arbitrary 1M-token chat
request admissible, and `glm-quality` bypasses the shared core but reports no
canonical PP/TG. A real 1M performance point therefore needs a qualified
first-party core capacity extension, a frozen real-token input that fits the
chosen transport, and the ordinary memory/numerical gates. An HTTP chat
point additionally needs an input/rendering contract for that length. The
copied benchmark/core snapshot remains unchanged by this audit.

The first native .157 baseline uses the current benchmark's project-note lead,
district/team survey paragraphs and substantial-prose request. GLM's checked
Low renderer and original tokenizer produce exactly 2048 physical tokens from
a paragraph prefix of 10815 bytes. Full decode-to-text and independently segmented
template tokenization agree. The preparation reads only the bounded original
USB catalog, performs no model forward and preserves all six file stat fields.
[Input receipt](../config/glm53-existing-bench-input-2048.json) records every
calibration probe, real text/ID hashes and physical-ID little-endian SHA622f01dc.
The older unrun counting prompt is not this baseline. Preparing model-specific
real IDs does not change the common benchmark or make GLM and Qwen rates comparable.

[Frozen .157 r3 plan](../config/glm53-existing-bench-native2048-r3-157-plan.json)
binds source checkpointbfa3b732, unchanged333-file benchmark/core snapshot,
Release build and five host fixtures, original model, one 2048-token prefill,
C1/greedy/128-token output limit, zero warmups, one repetition and disabled
prefix cache. It retains original stop behavior and existing native graphs.
The native process and first .157 baseline pass below. The .155 GPU
LeakSanitizer failure remains a separate, unsuppressed qualification failure.
The first .157 source package omitted `src/models/glm53.c`: CMake generate
exits 1 before compilation or GPU/model execution. Runner 1 and SSH transport 0
are recorded separately. Ten artifacts verify before release21:41:43/SHA3bdc117f;
strong21:43:14 confirms 24 identities/groups retired, empty KFD, five original
leases free and unchanged model stats. R2 changes only packaging, includes the
missing file and checks 26 explicit CMake references; runtime source and input
are unchanged. The first failure remains preserved, not counted as a model test.
R2 configures successfully but build exits 2 because `src/state_internal.h`
was absent. No GPU/model forward occurs. Runner and SSH exit 1; release21:48:32
/SHA19467176 and independent strong21:51:16 verify 27 identities/groups retired,
empty KFD, original leases free and unchanged model stats. R3 includes all
89 normalized first-party dependencies from 53 compiler-generated dependency
files of the passing local build. Both earlier source-preparation failures
remain separate from inference qualification; the GLM graph and prompt do not change.

## First native original-weight GLM baseline on .157

R3 completes the existing shared reactive C core benchmark with native process,
runner and SSH exit 0. Release build, all five host fixtures and actual-model
tokenization also exit 0. The original physical input hash is exact, all 2048
tokens are prefilled once and all 128 output tokens are confirmed by completed
single-row decode calls. Finish is `length`, with original stop handling intact.
Raw output starts with a planning note, then a structured analysis of the 48
districts and 17 recurring teams actually represented in the supplied text.
This coherent sample is functional evidence, not full model quality qualification.

| Measured scope | Tokens | Seconds | Tokens/s |
|---|---:|---:|---:|
| Executor prefill | 2048 | 563.318767772 | 3.635596961 |
| Executor decode | 128 | 54.476670666 | 2.349629638 |
| Complete core client wall | 128 output | 643.942899861 | 0.198775388 |

First confirmed token is observed after 589.465550533 seconds; this includes
session admission and prompt work. `core_ready` is metadata readiness, not
the completion of original weight registration. CPU peak is 82.625°C. There
is no batch, cache hit, checkpoint capture, state transfer or speculative token.
The generic compiled-core checkpoint codec flags do not imply an active GLM
cache: this run has `state_format:none`, cache budget 0 and captures/retained
bytes 0. One repetition and zero warmups provide an initial sample, not a full
curve, model comparison, reactive speedup or established optimization gain.

The benchmark's unchanged native [PNG](figures/glm53-native-core-2048.png) and
[SVG](figures/glm53-native-core-2048.svg) show executor prefill, aggregate output
per complete client wall and first-token latency. Their middle panel is **not**
the pure decode rate; the table above derives that rate from the saved job's
`output_tokens/decode_ns`. Native CSV/JSON and all raw jobs remain in
`evidence/glm53-existing-bench-native2048-r3/graphs`.

All 36 runtime artifacts (111838 bytes) are collected and hashed remotely
before release22:09:52.037345UTC/SHAf124b6a8. Independent strong closure at
22:13:13.090735 verifies 34 recorded identities/groups retired, empty global
KFD, all five unchanged original leases free and model stat tuples unchanged.
The local copy then verifies every recorded hash; it is not falsely described
as having been collected locally before release. Source and evidence are
persistent and no .157 data is cleaned up. No GLM job, lease or future GPU
reservation remains. [Qualification receipt](../config/glm53-existing-bench-native2048-qualification.json).

Original generation, common-core execution and this first native baseline now
work. The separately preserved .155 ROCr-origin 408-byte LeakSanitizer report,
HTTP integration, multi-message/tool templates, non-greedy sampling, native
batches, MTP, state transfer and long-context curves remain outside this
working slice. That baseline prefill runs token by token and computes/downloads
full logits at every position. The later head-only result below removes the
unused heads, while token-by-token trunk execution still remains.

The existing bench records completed prefill/decode calls separately from
client wall/first-token latency. Session admission currently includes original
weight mapping/registration and scratch allocation; its persistent-state byte
estimate excludes HIP/allocator overhead. GLM has a sequential causal prefill
implementation at this stage, not Qwen's optimized batched prefill. A GLM rate
is a baseline for this model, not a gain relative to a different Qwen model.

Raw host evidence: `evidence/glm53-existing-bench-host-r1`. The separately
retained prototype host files do not qualify any model rate. Real GPU acceptance
and .157 performance are recorded separately when executed.

## Qwen projection candidate, unchanged native2048/TG128 contract

Checkpoint7db7422a completes the same physical input on .157, using retained
Qwen IQ2/Q2/Q4/Q8 projections, paired prepared inputs and explicit phase
dispatch. The original2048 input IDs and SHA622f01dc, chunk2048/context4096,
C1/greedy/Low/cacheoff, zero warmups/one repetition and full128 confirmed
outputs are unchanged. The previously qualified control is not rebuilt or
rerun. Both snapshots record performance120W and the same fan curves.

| Executor scope | Saved F32 control tokens/s | Qwen candidate tokens/s | Observed change |
|---|---:|---:|---:|
| Complete2048-token prefill |3.635596961|8.471241574|+133.008%|
| Complete128-token decode |2.349629638|3.766202211|+60.289%|

Candidate PP takes241.759130835s, TG33.986491653s, complete client wall
461.654992633s and first token427.201066944s. Load/registration and other
non-PP/TG wall account for185.909370145s, versus26.147461423s in the saved
control; these are not silently included in either executor token rate.
This single observation measures the complete composed candidate, not each
kernel's independent contribution. Its128-token continuation differs from
the F32 control; one matching short arithmetic answer and operator checks do
not qualify broad quality or no degradation. The candidate remains opt-in.

Configure/build/5host tests/tokenization/benchmark/runner/SSH all exit0;
CPU peak67.5°C. Remote collection hashes36 artifacts before release at
00:14:05UTC/SHA1c09adb2. Independent strong closure00:18:20.887148UTC
verifies57 identities/groups retired, two full process scans, empty KFD,
all five original leases free, seven reference model stat tuples and the
GLM six-field identity unchanged. Local collection verifies every hash.
Remote source/binaries remain persistent; no cleanup or future grant follows.
[Tracked receipt](../config/glm53-qwen-native2048-qualification.json),
raw `evidence/glm53-qwen-native2048-r2/bench.jsonl` and native graphs in its
`graphs` subdirectory retain the complete result.

The new last-token-only vocabulary-head slice is not in this frozen benchmark.
It keeps causal execution sequential; genuine batched GPU prefill and fewer
per-operator waits remain separate measured hypotheses.

## Last-known-token head, unchanged native2048/TG128 contract

Checkpoint25478550 completes the same existing benchmark on .157. The head
executes only for the last known prompt token; all45 causal trunk/state updates
still execute for every token. The saved Qwen-path control is not rebuilt or
rerun. Input IDs/hash622f01dc, chunk2048/context4096/C1/greedy/Low/cacheoff,
zero warmups/one repetition and all128 completed output IDs are identical.

| Scope | Saved Qwen-path control | Head-only candidate | Observation |
|---|---:|---:|---|
| Executor prefill, tokens/s | 8.471241574 | 8.885479445 | +4.890% |
| Executor decode, tokens/s | 3.766202211 | 3.775221353 | +0.239%; no established decode gain |
| Executor prefill, seconds | 241.759130835 | 230.488406686 | Same2048 tokens |
| Executor decode, seconds | 33.986491653 | 33.905296679 | Same128 tokens |
| Complete client wall, seconds | 461.654992633 | 293.033361613 | Includes load/registration and other work |
| First token, seconds | 427.201066944 | 258.838482612 | Includes admission and prefill |
| Wall outside PP/TG, seconds | 185.909370145 | 28.639658248 | Not attributed to head elimination |

Both runs record the same performance120W/fan82 configuration before/after.
One observation is diagnostic evidence for this partial implementation, not
completion of the requested optimized Qwen-path integration. Full logits/states
are not compared. The Q8_1 graph's continuation difference from the older F32
control remains unresolved by matching this later control; broad quality is open.
The separate submission-scope candidate is not in this binary.

All six phases/runner/SSH exit0; host5/5 and CPU peak67°C. Remote collection
verifies36 artifacts before release00:52:18.588237UTC/SHA9fef948a. Independent
strong00:59:01.215378UTC verifies72 retired IDs/groups, two complete process
scans, empty KFD, five original leases free, seven reference models unchanged
and all six GLM stat fields unchanged. Local collection then verifies all hashes.
No GLM GPU job or reservation remains. Staging-only r1 was never admitted;
r2 preserves the source/input and uses the actual intervening Q2/UD release.
[Qualification receipt](../config/glm53-prefill-head-native2048-qualification.json).

The unchanged native [PNG](figures/glm53-prefill-head-native-core-2048.png) and
[SVG](figures/glm53-prefill-head-native-core-2048.svg) show prefill, output per
complete client wall and first-token latency. The middle panel is not pure TG;
decode above comes from completed output divided by `decode_ns`. Raw jobs and
CSV/JSON remain in `evidence/glm53-prefill-head-native2048-r2/graphs`.

The owner now holds further GPU trials while implementation is brought into
alignment with the requested reuse. Next work is a host source/contract audit
and actual batched/routed-path adaptation, not another long sequential sample.
[Implementation gaps and execution condition](GLM53-Q2-REUSE.md).

## First common-core model run and signal-stack ownership

The .155 r1 common-core launch completes the original30-token parity prompt,
49 confirmed output tokens and genuine stop. The decoded answer correctly
explains `2k + (2m+1) = 2(k+m)+1`. It records one prefill call and50 AR decode
calls, no batches/cache. CPU peak89.625°C. The process nevertheless exits1
during thread destruction: ASan `UnsetAlternateSignalStack` cannot unmap a
79040-byte non-page-aligned allocation. No numerical or heap-bounds report is
present; that does not turn this process failure into a successful qualification.
The unchanged original files, actual exit and independent closure are retained
in [functional receipt](../config/glm53-existing-bench-functional-qualification.json).

Upstream LLVM [signal-stack initialization](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Support/Unix/Signals.inc)
can replace a smaller current stack with a heap allocation; current
[sanitizer teardown](https://github.com/llvm/llvm-project/blob/main/compiler-rt/lib/sanitizer_common/sanitizer_posix_libcdep.cpp)
tracks ownership before unmapping. The installed runtime traceback uses an
older no-argument teardown. These source observations suggest conflicting
stack ownership during HIP/JIT initialization; the exact replacing library in
this execution has not been instrumented. Downloaded source hashes and the
decoded original-model answer are separate post-closure diagnostics in
`evidence/glm53-signal-stack-diagnosis-r1`; no vendor source or driver is patched.

The new provider saves the caller's per-thread signal-stack configuration before
session admission and restores it after the last session call, including failed
admission. It never frees another library's allocation or disables sanitizers.
A native host fixture replaces the stack on a worker thread during both failed
and successful mock admission, verifies exact restoration and exits cleanly
under ASan/UBSan/LSan. All five host tests pass. The original numerical graph,
benchmark source and input are unchanged. The corrected candidate needs its
own fresh original-model run; host fixtures are not that acceptance.

The corrected r2 original-weight run now finishes the common core benchmark
with `complete/exit_code:0`, the same49 confirmed tokens/stop and exact saved
output IDs. The earlier alternate-stack error is absent. CPU peak89.75°C.
At process exit, LeakSanitizer reports408 bytes in6 allocations with originating
frames in ROCr HSA signals, interrupt event pool and queue creation. Preserve
actual process1/runner1 rather than claim a sanitized GPU pass. No suppression,
driver change or device reset is introduced. The five native host fixtures,
including210 ABI/stack checks, remain independently passed.

R2 release21:21:31.479405UTC/SHAea4163c5 and strong21:23:08.586660 verify all
owned identities/groups retired, empty global KFD, original lease free and
unchanged model stats. Original generation and common-core execution now work;
complete process sanitizer acceptance and the native .157 performance baseline
remain separate unfinished qualifications. Nothing from this .155 run is
reported as a .157 throughput result.
