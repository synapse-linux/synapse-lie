# Complete TensorFold path baseline

The unchanged complete v0.6.1 multi-decoder selects grouped BF16 expert pairs
in its base-model decode windows too. The native graph now preserves that
independent MoE policy; surrounding HC/GDN/attention stages keep decode mode.
[Equal-input diagnosis and C17 contract scope](DGX-MOE-POLICY.md).

## Current version selection and fixed recipe parameters

The C entry now defaults to the complete v0.6.1 source described in
[TENSORFOLD-V061.md](TENSORFOLD-V061.md), with the checked
[profile](../adapters/tensorfold/profile-v061.json). `--engine-version v0.3.6.3
--vision off --drafts off --temperature 0` explicitly selects the historical
AR composition below; historical evidence and its original commands are retained.
Current defaults enable MTP6/0.60, prompt lookup, vision, int8 KV, SSD PLE,
five262144-token windows, prefill2048, T1/top-k20/top-p0.95/seed1234. This is
the complete upstream path delegated through C17, not the autonomous C17 port.

`--source-root` separates the immutable upstream engine from the first-party
binding, preserving its qualified numerical source paths and private compiler
cache. `--token-sequence` supplies one absolute physical-token file per trial.
`--workload-plan` instead runs mixed resident trials after one weight load,
with eight tab-separated fields: label, absolute physical-token file, output
limit, client count, temperature, seed, warmup0/1, external idle milliseconds.
Both entries accept the same format. Maximum200 trials, labels at most63 ASCII
letters/digits/underscore/dot/hyphen, idle at most60000 ms; all physical context
and output geometry is checked before opening the engine. New CLI output is
exclusive-create and no engine retry follows failure.

`prefill_rows` now records the actual chunk2048. `prefill_workspace_rows` records
the larger allocated scratch (2083 for the converged five-slot configuration).
The262144 window is capacity per stream, not the physical prompt length;
prefill-table points are physical input lengths, reply limit is separate.
The [matched v0.6.1 GPU campaign](TENSORFOLD-C-ENTRY.md) completes100 requests
per entry, all full IDs exact. The completed reverse-order8K fresh-prefill
repetition differs by0.022%, accepting baseline continuity at the tested points.
The [shared confirmed-window C gate](ROUND.md) starts core integration; its
numerical/production client binding and GPU qualification remain subsequent.

The owner's current direction is to import and test the complete engine before
reordering or converting its implementation. `LIE_TENSORFOLD_PATH=ON` explicitly
selects that experimental composition. It embeds the whole independently fetched
upstream path in one process through a small C17 boundary. This is upstream
delegation and a performance reference, not a completed autonomous C17 executor.
The previously qualified C17/CUDA implementation remains a separate build.

The original speculative path is now measured as well: **55.58/55.66 decode
token/s** on short prose and **102.73/102.87** on predictable counting at 128K,
direct Python/C17 entry. The latter is a separate workload and one observation
each, not prose parity. See [complete speculative values and counters](TENSORFOLD-DECODE.md).
Both entries accept `--drafts on|off`; the historical default was off for this
document's AR campaigns. The fast composition selects depth6/confidence0.6 and original prompt
lookup with `TENSORFOLD_MTP_COPY=1`; its MTP implementation remains upstream.

## Source identity

`third_party/tensorfold-path/` includes every upstream `src/` file, its original
MIT license and `pyproject.toml` at TensorFold v0.3.6.3 commit
`191188075bca56a7c71074a79375eb4c1cb22e1c`. The eight ordered official recipe
patches come from `c506d4c1498a32be7f8f9bd5555a2105caea9c10`, matching the
recorded reference image's patch set. No numerical kernel, model-forward body,
sampler or scheduler is rewritten for this composition.

The importer records original file hashes, exact patch bytes and application
logs, and final hashes in the [manifest](../third_party/tensorfold-path/manifest.json).
There are 362 original files and 373 final files, including eight patch files
and three source files added by those patches. It imports from independent
official checkouts; it does not copy another workspace or installed engine.
The first import's wrong patch root and skipped hunks are retained under local
`evidence/tensorfold-path-import-failed-r1/`; the corrected import exits zero.

## Execution and ownership

The C boundary is [tensorfold_path.h](../include/lie/tensorfold_path.h).
It imports `FlashNextEngine`, loads the unchanged original checkpoint and calls
the original `generate` method. Its scheduler, native multi-request CUDA batch,
PLE SSD reads/read-ahead, packing, Torch/CUDA/Triton kernels and sampling remain
upstream-owned. TensorFold modules must resolve under the imported source tree,
and every manifest file is hashed before loading weights. Python and upstream
types remain inside the adapter. The API has no HTTP dependency.

The experimental API returns completed-trial JSON loans on the creator thread;
a failed Python operation latches failure and is never retried. It permits one
engine per process and refuses reopening or embedding in an already initialized
interpreter. `close` releases C metadata and JSON loans; the upstream daemon and
its pinned engine live until process exit. Interpreter finalization and reusable
engine retirement are not qualified. This API does not implement production
HTTP cancellation, output-credit pressure, the existing generation/state ABI,
or a replacement for LIE's reactive inference scheduling.

The complete source import contains MTP and vision. The baseline requests use
greedy AR with drafts disabled and no image input. Custom MTP and vision work
remains assigned to the other fork; source presence is not feature qualification.
The final shared C17 executor and reactive contracts remain required.

## Build and benchmark

Use a separate build with the existing Python embedding development files:

```sh
cmake -S . -B build/tensorfold-path \
  -DLIE_TENSORFOLD_PATH=ON -DLIE_CORE_ONLY=ON \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/tensorfold-path --parallel 2
ctest --test-dir build/tensorfold-path --output-on-failure \
  -R '^(tensorfold-path-(owner|cli)|spark-fan-thermal)-cpu$'
```

The composition refuses simultaneous `LIE_CUDA_KERNELS` or `LIE_GUFO_RUNTIME`;
selection is explicit, with no fallback after inference failure. It builds a
`synapse-lie-bench` entry over the complete path. The direct Python control is
`tools/tensorfold-path-bench.py`; both accept the same physical prompt and trial
settings. Set `TENSORFOLD_PREFILL_ROWS=2048` for the recorded recipe configuration.
Benchmark output separates loading, warmups, fresh-prefix trial timing, time to
first token and inter-output throughput, retaining exact output IDs and native
upstream statistics.

Native `.158` Debug, Release and ASan/UBSan builds each pass three focused
CTest cases. These exercise the C lifetime/owner/loan boundary with a visibly
fake CPU module, 18 CLI refusal cases, four draft-mode transfers and seven fan/firmware fixture tests;
they do not exercise GPU inference.
The embedded-interpreter fixture disables LeakSanitizer because CPython and
the engine have process-lifetime ownership. ASan/UBSan remain enabled; CLI
refusals run with leak detection enabled. No leak-free reusable runtime is claimed.

The first GPU launch exits 1 before model loading because a snapshot-only bind
mount omitted Hugging Face's external blob symlink targets; its controller exits
125 and restores the pinned reference. The corrected window mounts the containing
model repository read-only and completes both model arms and the controller with
exit zero. Neither failure is erased.

## Complete original-model baseline

On dedicated `.158` GB10, both arms load the original checkpoint once, then run
one warmup and five measured fresh-prefix requests. The prompt is the same
repetitive8192 physical token IDs used by the preceding owned C17/CUDA campaign;
output is32 greedy tokens, seed1234/top-k20/top-p0.95. Engine capacity is262144,
five slots, depth6/confidence0.6, int8 KV and prefill rows2048. Requests have drafts
off; native upstream counters confirm zero cached/drafted tokens. Vision
construction is off in both arms, whereas the existing reference server enables
its vision tower. This comparison is between two entries to the complete imported
engine, not a claim of identical reference-server memory/configuration.

| Entry | Single load s | Prefill median s | Prefill median token/s | Observed prefill min–max | Decode median token/s | Observed decode min–max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Python | 254.822457 | 3.180182 | 2575.953230 | 2573.961389–2581.500317 | 34.418706 | 34.268844–34.511467 |
| In-process C17 entry | 133.245483 | 3.188171 | 2569.498699 | 2565.250005–2575.430095 | 34.328083 | 34.123814–34.672625 |

Observed median differences are−0.25% prefill and−0.26% decode, with overlapping
ranges. The complete path retains baseline throughput at this workload; these
serial measurements do not establish a significant difference or a general
performance guarantee. The original GPU kernels are unchanged in both arms.
The C17 entry still delegates to Python/Torch/Triton; this is not the completed
native C17 model port. The preceding owned C17/CUDA campaign measured1991.58/
28.16 token/s; it is historical evidence of the remaining gap, not a matched
third arm of this campaign.

The first arm's startup includes cold CUDA extension builds and111.8s of prompt
kernel warming; the second reuses the same private artifacts and warms in1.8s.
The loading difference does not demonstrate faster C startup. Prefill timing
ends at the first callback; decode uses31 inter-output intervals. Internal
binding timestamps exclude C prompt-list transfer and outer JSON/file handling.
Loading and warmups are excluded from throughput medians.

All12 sequences match every one of the32 qualified reference IDs. Original
module paths/hashes and capacity plans are retained in
[complete identity and measurements](benchmarks/2026-10-03/tensorfold-path/measurements.json).
The [CSV](benchmarks/2026-10-03/tensorfold-path/measurements.csv) contains all warmup
and measured rows, including wall and upstream rounded timings.

![All measured samples and observed ranges](benchmarks/2026-10-03/tensorfold-path/benchmark.svg)


| Entry | Trial | Warmup | Prefill s | Prefill token/s | Inter-output s | Decode token/s | Request wall s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| python-direct | 0 | yes | 3.199045 | 2560.763998 | 1.216119 | 25.490917 | 4.415189 |
| python-direct | 1 | no | 3.173348 | 2581.500317 | 0.904612 | 34.268844 | 4.077993 |
| python-direct | 2 | no | 3.173905 | 2581.047503 | 0.900673 | 34.418706 | 4.074594 |
| python-direct | 3 | no | 3.182643 | 2573.961389 | 0.898252 | 34.511467 | 4.080910 |
| python-direct | 4 | no | 3.180182 | 2575.953230 | 0.903462 | 34.312450 | 4.083659 |
| python-direct | 5 | no | 3.180787 | 2575.463543 | 0.900563 | 34.422915 | 4.081367 |
| c17-embedded | 0 | yes | 3.187180 | 2570.297137 | 0.931243 | 33.288857 | 4.118464 |
| c17-embedded | 1 | no | 3.182875 | 2573.773950 | 0.903051 | 34.328083 | 4.085949 |
| c17-embedded | 2 | no | 3.180828 | 2575.430095 | 0.908456 | 34.123814 | 4.089302 |
| c17-embedded | 3 | no | 3.188171 | 2569.498699 | 0.908058 | 34.138793 | 4.096256 |
| c17-embedded | 4 | no | 3.193451 | 2565.250005 | 0.894077 | 34.672625 | 4.087543 |
| c17-embedded | 5 | no | 3.191501 | 2566.817260 | 0.899270 | 34.472390 | 4.090801 |

The imported scheduler retains one GPU owner thread. Its native SSD reader
configures up to64 participating threads (63 persistent helpers plus the calling
thread); the Python fallback pool has16 workers and the recipe also preserves
read-ahead. These configured roles are not a measured total OS thread count and
are not evidence of a reactive speedup. C1 uses no request ThreadPoolExecutor;
concurrency and native batch gains remain to measure separately.

## Qualification and restoration

Source capsule`39d6a2b094e6993b` contains1110 files, unchanged after qualification.
The archive SHA256 is`fdaa212f6a97a95498d28a54a56c95bfa161650609a8aba633ed5c50d04072b1`;
Release benchmark SHA256 is
`06124aa3e80c074c8932dee0b1e821dc6054672d44b0f3e05dab3b43faab01b0`.
The existing image is
`sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a`.
Private cache/build/evidence paths are persistent, and the model repository is
read-only. No dependencies are installed or host settings changed.

The pinned reference is restored healthy/idle, PID350162/start71932520, with
complete Config/HostConfig/Image/Id and canonical full mounts unchanged.
At1791023220024625859ns, final postflight verifies140 recorded identities
absent, the immutable capsule, the same lease free and58 collected files by SHA256. Model-arm GPU/platform
peaks are70/81.3C; minimum MemAvailable is7866855424 bytes. The
[verification receipt](benchmarks/2026-10-03/tensorfold-path/verification.json)
retains the initial failure, exact exits, ownership and restoration. Executed
controllers and native build logs are beside the report. No `.157`, deployment,
publication, host tuning, installation or inter-thread ACK occurs.

This closes the **8K/C1 complete-path baseline**, not the full port target.
Repeated long-context/concurrent measurements, tokenizer/shared HTTP clients, production
cancellation/credit/retirement and owned C17 reactive inference remain open.
The next conversion must preserve the original complete dispatch, GPU kernels,
batching and PLE overlap against this reference rather than replacing numerical
pieces before their whole-path baseline is fixed.

Rebuild the report without executing inference:

```sh
python3 docs/benchmarks/2026-10-03/tensorfold-path/analyze.py
python3 docs/benchmarks/2026-10-03/tensorfold-path/plot.py
```

The analyzer requires the retained local evidence collection. Plotting uses the
already available Matplotlib; no dependency installation is part of this recipe.

## 128K complete-path baseline

Both entries now complete **131072 physical prompt tokens**, 32 greedy output
tokens and C1 on dedicated `.158`, using the same full imported engine and the
8K campaign's capacity 262144, five slots, int8 KV, depth6 and prefill rows2048.
Each entry has one load and one measured request, with no request warmup. Upstream
startup still warms its kernels. This is a single observation per entry, not
a repeated-performance result or a general long-context quality evaluation.

| Entry | Load s | Prefill / first token s | Prefill token/s | Inter-output s | Decode token/s | Request wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Python | 245.551432 | 58.336843 | 2246.813405 | 1.004723 | 30.854286 | 59.341689 |
| In-process C17 entry | 131.616547 | 58.519353 | 2239.806041 | 1.001146 | 30.964514 | 59.520642 |

The observed C-entry differences are −0.312% prefill and +0.357% decode. The
two complete 32-token sequences agree with each other and with the earlier
owned C17/CUDA 128K sequence. Native counters report zero reused-prefix and
drafted tokens. Decode measures 31 inter-output intervals; loading, C prompt
transfer and outer JSON/file work are excluded from these throughput values.
Startup differs because extensions rebuild under the new source path in the
first arm and are cached for the second; this is not a faster-C-startup result.

The 8K medians above and the 128K observations here come from separate windows
and have different repetition/warming protocols. They show the scale of the
baseline, but cannot establish a causal context-length or thermal effect.
The C entry still embeds Python/Torch/Triton. Native C17 performance parity,
reactive benefits, batching, HTTP, MTP and vision are not established by this pair.

![128K single observations](benchmarks/2026-10-03/tensorfold-path-128k/benchmark.svg)

The owner directs observing the installed fan controller's power state instead
of rejecting every ACPI sample above 85 C. The explicitly selected
[fan/firmware profile](SPARK-THERMAL.md) continues inference at 12/12 and targets
0.5-second polling there, retaining firmware margins and separate GPU/NVMe
telemetry. It changes no fan curve, power setting or clock.

| Entry | GPU peak C | ACPI peak C | Minimum GPU headroom C | Full-speed samples / total | Minimum MemAvailable bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct Python | 74 | 85.1 | 10 | 81 / 295 | 8126881792 |
| In-process C17 entry | 75 | 87.8 | 9 | 91 / 198 | 14964232192 |

These observations cover loading, request execution and retirement. None
violates the selected profile. They are not timing intervals inside inference.

![Complete-process thermal and fan telemetry](benchmarks/2026-10-03/tensorfold-path-128k/thermal.svg)

The preceding 128K attempt remains excluded under its original 85 C policy:
supervisor/window exit125 at ACPI85.4 C, but actual model exit0 with 32 completed
outputs. Both codes are retained, correcting the earlier incomplete-output
status. The new model arms and window all exit0; the historical failed attempt
is never overwritten or counted in the new comparison.

Source capsule `a8b94a2ec7105a01` contains 1135 files. Its archive SHA256 is
`b28ec363bf8730a175783afe184e2920bf4cc61acefaac1f08a19a43f989c34c`; model/benchmark
sources are byte-identical to the qualified 8K capsule. The same qualified
Release executable is used. Postflight at1791026189853029263 ns verifies139
recorded identities absent, both capsules unchanged, the lease free and63
collected files by hash. The reference was restored healthy/idle, PID402417/
start72218789, with full configuration and canonical mounts unchanged.

**Subsequent owner direction:** leave TensorFold stopped between experiments;
start it only when required for a test. This supersedes automatic restoration
for future windows without changing the preceding restoration receipts. The
idle-stop receipt is retained beside the report.

The [CSV](benchmarks/2026-10-03/tensorfold-path-128k/measurements.csv),
[complete IDs, module hashes and statistics](benchmarks/2026-10-03/tensorfold-path-128k/measurements.json),
[verification](benchmarks/2026-10-03/tensorfold-path-128k/verification.json) and
[telemetry CSV](benchmarks/2026-10-03/tensorfold-path-128k/telemetry.csv) retain the
full values. Native CPU logs, executed controllers, model logs and rejected
old-policy evidence are beside those artifacts.

Rebuild the report offline, then plot with the existing Matplotlib installation:

```sh
python3 docs/benchmarks/2026-10-03/tensorfold-path-128k/analyze.py
MPLCONFIGDIR=evidence/matplotlib-cache python3 docs/benchmarks/2026-10-03/tensorfold-path-128k/plot.py
```

This fixes the complete-path reference at 8K and 128K before further conversion.
The autonomous C17 engine must preserve the complete optimized dispatch,
native batch and SSD overlap against it; the full port/performance goal is open.
