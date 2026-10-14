# Complete TensorFold v0.6.1 reference before conversion

The owner requires the complete original TensorFold recipe to be imported and
checked on dedicated .158 before conversion resumes. This is separate from the
qualified v0.3.6.3 reference and the owned C17/CUDA port. No production numerical
code, ABI or HTTP implementation changes in this increment.

## Complete source identity

| Input | Identity |
| --- | --- |
| Official recipe | `MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, commit `4c0dea8ebe93a1d445d6a716b5a38995ff6e9362` |
| TensorFold v0.6.1 | `ashhart/TensorFold`, commit `17c73e189f5e6a5304cda7ea37f086f9c49b4788` |
| Annotated version tag | `413707409fc9be154735e70116e2fb0fa364eace` |
| Default recipe patch | `0002-flash-next-v061.patch`, SHA-256 `797af1d9df4dbee6e85f59fa2e5989cf9b1b645cdc6b739d17c0ccc064d058d8` |
| Checkpoint | Vontra MLX4/group32, revision `dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`, unchanged read-only model |

[The importer](../tools/import-tensorfold-v061.py) copies **every tracked file**
from both independently fetched official repositories. Original Git blobs,
SHA-256, executable modes and byte identity are checked. All27 recipe files and
814 engine files are included: numerics, scheduler, native SSD reader, model
execution, tests, documentation and notices. The sole default official patch
applies with `--fuzz=0`; its bytes and application log are retained. It changes14
existing files and adds `vision/videos.py`, yielding815 final engine files.
No first-party kernel, sampler, scheduler or forward rewrite is introduced.

Complete manifests: [engine](../third_party/tensorfold-v061-path/manifest.json)
and [recipe](../third_party/tensorfold-v061-recipe/manifest.json). Optional
language patches are imported but not applied in the default baseline.

The v0.6.1 engine is Apache-2.0: its LICENSE, NOTICE, LICENSES and
THIRD_PARTY_NOTICES remain, including older MIT code and bundled components.
The recipe is MIT. Its historical statement about TensorFold's MIT license
does not replace the current engine's Apache notices. First-party code and the
older v0.3.6.3 reference retain their existing licenses.

## Original-path qualification

The original CLI/HTTP server runs directly from the complete imported source.
Profile: five slots,262144 context,int8 KV,SSD PLE,MTP6/confidence0.60,prompt
lookup,thinking,vision,2048-row chunks and zero reserved vision workspace.
Port8000 is inside the private test container. This qualifies original
TensorFold, not LIE's C17 reactive HTTP or owned executor.

The installed image is reused without dependency installation or reference
changes. Sources and model are read-only; private compiler caches and evidence
remain persistent. The exclusive lease and existing fan/firmware monitor cover
builds, requests and retirement. The installed reference stays stopped.
Upstream prepare/start/stop/download/tuning/publication scripts are not run.

The recipe's unchanged benchmark helpers retain each request's physical token
counts, prefix hits, full output IDs, sampling, latency and throughput. Plan:
warmup; five prose/code trials at C1/C2/C4 with2048 requested output tokens;
three fresh random prefill trials at each exact8192/16384/32768/65536 physical
chat-token count; full greedy serial/drafted/solo/C5 ID parity with thinking
on/off; original tool/image checks and the original needle protocol at64K.
Loading, warmup,
aggregate throughput and per-request decode remain distinct observations.

The published headline tables do not contain a complete historical request
manifest for every row. Settings alone do not prove exact workload identity.
Compare measured physical counts and reported denominators, with that limit.
Import, exact default patch application and the original GPU qualification pass.
The resumed original cycle completes 139 requests and all three original
quality scripts, with controller/container/qualifier exit 0. The additional occupied-context cycle also exits 0 with 23 requests.
These are original TensorFold HTTP results, not the C entry or owned C17 port.
The full v0.6.1 source is now connected to the C entry. The
[matched C/direct-Python comparison](TENSORFOLD-C-ENTRY.md) completes100 requests
per entry, with all full IDs equal to these HTTP witnesses. The completed
reverse-order8K repetition preserves prefill within0.022%, accepting tested
baseline continuity. [Shared C17 window integration](ROUND.md) now gates the
complete original numerical admission/round calls. Its separate
[matched GPU campaign](TENSORFOLD-REACTIVE.md) preserves122 full output witnesses
and14 demand-control prefixes through64K. Autonomous numerical conversion and
the production shared-core job provider remain subsequent gates.

### Workload provenance

The two decode prompts are the recipe's unchanged smoke prompts:
`Explain why the sky is blue in a few paragraphs.` and
`Write a Python quicksort with docstring and tests.` The random prefill text
also comes from its unchanged `tools/bench.py:prose()`. Our client driver trims
at word boundaries and pads by at most 16 ` x` tokens to reach exact physical
chat-token counts using the original tokenizer/template. The summarization
instruction remains the recipe's original one.

The additional occupied-context workload replaces that short instruction with
an explicitly first-party request for a long weather-forecast tutorial. It is
separate from the recipe benchmark, does not establish historical workload
identity, and changes no engine, template, sampler or EOS rule. Another control
uses the original code prompt with request-level thinking disabled. The
heterogeneous C5 control uses the unchanged recipe `_default_suite(1,512,None)`.

### Original benchmark results

Five measured groups per concurrency; identical prompt and seed within a group.
The 2048 output cap is a ceiling: EOS is honored. Prose generates 296 tokens
(67 reasoning); code generates 2048 reasoning tokens with no visible answer.
Aggregate throughput includes HTTP/prefill time, whereas per-stream decode
uses the engine's `decode_s`. This homogeneous load is not the heterogeneous
C5 suite or proof of general workload scaling.

| Original workload | Clients | Actual tokens / request | Decode / stream tok/s | Aggregate HTTP tok/s |
| --- | ---: | ---: | ---: | ---: |
| Prose | 1 | 296 | 53.83 | 53.22 |
| Prose | 2 | 296 | 48.98 | 96.59 |
| Prose | 4 | 296 | 41.91 | 164.63 |
| Code reasoning | 1 | 2048 | 65.31 | 65.18 |
| Code reasoning | 2 | 2048 | 59.40 | 118.50 |
| Code reasoning | 4 | 2048 | 51.12 | 203.75 |

Fresh prefill, three requests per point, no engine prefix hits. Sixteen decode
tokens are only a first-token/prefill control, not a sustained decode result.

| Physical prompt | Prefill seconds | Prefill tok/s | First token seconds |
| ---: | ---: | ---: | ---: |
| 8192 | 4.1640 | 1967.34 | 4.2301 |
| 16384 | 7.4845 | 2189.06 | 7.5720 |
| 32768 | 13.6865 | 2394.18 | 13.7913 |
| 65536 | 26.8229 | 2443.29 | 26.9839 |

The recipe's specific [v0.6.1 notes](../third_party/tensorfold-v061-recipe/docs/v061.md)
report one-run C1 sampled chat 52.0 and code greedy 63.7 tok/s. Our corresponding
original controls are close in speed, without an exact historical seed/output
manifest. The general README's 63.6/96.9 headline values are not reproduced by
these default-thinking controls; do not replace this distinction with a claim
of exact published performance parity. At 32K/64K the fresh prefill rates are
near its roughly 2400 tok/s headline; smaller contexts remain slower.

Full IDs agree in all 56 greedy requests: four original natural prompts,
thinking on/off, serial/drafted and solo/five concurrent streams. The original
tool JSON-array and image colour/shape checks pass. The original needle script
retrieves the correct passphrase at 62934 physical tokens, prefill 25.6286 s.
This does not reproduce the published 195K needle, five 236K windows, twelve
images, video or cross-version v0.6.0/v0.6.1 comparison.

[Every request in CSV](benchmarks/2026-10-03/tensorfold-v061/requests.csv),
[all distributions, counters and exits](benchmarks/2026-10-03/tensorfold-v061/summary.json),
[prefill plot](benchmarks/2026-10-03/tensorfold-v061/prefill.svg), and
[concurrency plot](benchmarks/2026-10-03/tensorfold-v061/baseline-decode.svg).
The report retains failed-cycle records separately and excludes them from
successful-cycle plots. Private OS page cache remains uncontrolled.


The initial256-output cycle completes83 requests through approximate64K, then
the unchanged monitor stops it during the first longer prompt: GPU79 C,
fans12/12, firmware margin5 C (the guard requires more than5 C). ACPI90.3 C
remains below94.8 C. Controller125/container137 and all completed records are
preserved. This is a thermal interruption, not a completed128K result or a
numerical failure. The owner subsequently requires2048 output tokens and tests
through64K. The resumed cycle keeps all engine/recipe/runner bytes unchanged,
reuses only its own private compilation cache, and adds external idle intervals
between trials, excluded from request/group timing. Actual output lengths,
EOS, reasoning and draft counters must accompany throughput.

Resumed source capsule801f56ba21ff5eba has849 files; its archive SHA-256 is
`fbf51d6fcaf5c5ef29a6a3c940c2b88e17a929086ff776e4f71be7ad131c96dc`.
Evidence is `evidence/tensorfold-v061-baseline-r2/` on .158. R2/r3 intermediate
harness capsules were not run; the original numerical tree is identical.

Source capsule `78e78c898d4bf7c9` has849 files; archive SHA-256
`d05fed42cab803dae9cc78db10ab313adb71cf91bb2f26b51fa0916bd61159c9`.
Remote evidence:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark/evidence/tensorfold-v061-baseline-r1/`.
Failures and actual command exits are retained.

The resumed baseline records GPU/ACPI peaks 73/83.6 C, minimum firmware headroom
12 C and no thermal violations. It reaches fan level 12 without treating that
level alone as a stop condition. The first failed cycle's peaks are 80/90.9 C;
its last violating sample has GPU79 C/headroom5 C. All failures remain intact.

The baseline collection verifies 25 raw evidence files, 231 recorded owned
identities absent and both complete capsules unchanged. Archive SHA-256:
`9a8fc48c3aa22544e7b9ec89870dffad39564ea825dcac6fc4cacace1f0e5019`.
The pinned container stays stopped with Config/HostConfig/Image/Id/mounts intact.
The next original-path job reacquires the same nonblocking lease; no reference
restart or overlapping GPU run occurs.

The exact first-party client/supervisor sources used are retained in
[tools/tensorfold-v061](../tools/tensorfold-v061/). These .158-only qualification
capsules run under the established lease/monitor, not as a production service.
[The report tool](../tools/tensorfold-reference-report.py) exports CSV/JSON and
SVG/PNG from completed records; it refuses an incomplete cycle as a successful
baseline. It performs offline data analysis, not inference.

## Completed occupied-context controls

Three fresh requests at each exact physical chat count, 2048 actual output
IDs each, no prefix hits, default thinking. The extra long-tutorial instruction
is first-party. Ten of twelve outputs are entirely reasoning; one 16K output
has 997 reasoning tokens and one 64K output has 1597. Only those two begin a
visible answer. This is sustained model-token decode, not completed-answer
latency or an original recipe prose benchmark.

| Physical prompt | Prefill s | Prefill tok/s | Decode tok/s | First token s | Actual output |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 4.2502 | 1927.44 | 46.15 | 4.3182 | 2048 |
| 16384 | 7.0580 | 2321.34 | 47.67 | 7.1449 | 2048 |
| 32768 | 13.3900 | 2447.20 | 47.05 | 13.4971 | 2048 |
| 65536 | 27.0165 | 2425.78 | 44.07 | 27.1555 | 2048 |

All values are medians of three, with every individual value and observed
min/max in the CSV/JSON. The prompt count excludes generated output; a 65536
prompt grows by another 2048 tokens inside the configured 262144 window.
[Occupied-context plot](benchmarks/2026-10-03/tensorfold-v061/occupied-context.svg).

The original quicksort prompt with request-level thinking off produces 916
visible tokens, zero reasoning, all five full ID sequences identical, median
86.48 tok/s (80.79–86.67). EOS is honored. The unchanged heterogeneous original
C5 suite, seed1 and cap512, produces 512/512/480/460/512 tokens and 88.07
aggregate HTTP tok/s in one group; per-stream median19.06. It is markedly
slower than homogeneous peer groups. Neither workload composition nor
upstream batching can be reduced to a thread-count claim. The v0.6.1 note's
one-run C5 aggregate94.4 remains a historical, not exactly paired, comparison.

Final postflight at1791044701177306187 ns verifies39 raw files,238 recorded
owned identities absent plus the collector absent, all three source capsules
unchanged, the same lease free before acquisition, no GPU clients and the
reference stopped/configuration preserved. Both successful cycles have
controller/container/qualifier0. Extended GPU/ACPI peaks73/84.5 C, minimum
headroom11 C, no thermal violations. [Verification receipt](benchmarks/2026-10-03/tensorfold-v061/verification.json).
Final raw archive SHA-256:
`9a6f3951a2e04106ae5d652ec05055c4824a02de061b555db99809a53f211ad8`.
All source, caches and evidence are persistent outside `/tmp`.

The existing image's dependencies are PyTorch2.13.0a0+9186a08b2c.nv26.7.59513937,
Triton3.7.1+gitf797708c.nv26.7, Transformers5.17.0, Tokenizers0.23.1,
PyAV18.1.0, Pillow12.3.0 and NumPy2.1.0. The base is NVIDIA26.07 and the
Transformers pin matches the recipe. Optional `xgrammar` is absent; grammar
constraints/structured-output functionality are not qualified here. The
recipe's default install also omits its optional grammar extra. Two metadata
inspection errors (NameError, then missing package) exit1 and remain recorded;
the corrected presence-aware inspection exits0. No dependency is installed.
