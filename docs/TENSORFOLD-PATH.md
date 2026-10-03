# Complete TensorFold path baseline

The owner's current direction is to import and test the complete engine before
reordering or converting its implementation. `LIE_TENSORFOLD_PATH=ON` explicitly
selects that experimental composition. It embeds the whole independently fetched
upstream path in one process through a small C17 boundary. This is upstream
delegation and a performance reference, not a completed autonomous C17 executor.
The previously qualified C17/CUDA implementation remains a separate build.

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
  -R '^tensorfold-path-(owner|cli)-cpu$'
```

The composition refuses simultaneous `LIE_CUDA_KERNELS` or `LIE_GUFO_RUNTIME`;
selection is explicit, with no fallback after inference failure. It builds a
`synapse-lie-bench` entry over the complete path. The direct Python control is
`tools/tensorfold-path-bench.py`; both accept the same physical prompt and trial
settings. Set `TENSORFOLD_PREFILL_ROWS=2048` for the recorded recipe configuration.
Benchmark output separates loading, warmups, fresh-prefix trial timing, time to
first token and inter-output throughput, retaining exact output IDs and native
upstream statistics.

Native `.158` Debug, Release and ASan/UBSan builds each pass the two focused
CTest cases. These exercise the C lifetime/owner/loan boundary with a visibly
fake CPU module and 14 CLI refusal cases; they do not exercise GPU inference.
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
Long-context/concurrent measurements, tokenizer/shared HTTP clients, production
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
