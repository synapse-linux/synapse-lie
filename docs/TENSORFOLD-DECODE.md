# Complete TensorFold speculative decode baseline

The complete imported engine now runs with the original speculative path
selected explicitly. On `.158` GB10, five measured short-prose trials give
**55.58 token/s direct Python and 55.66 through the C17 entry**. A separate
single predictable counting request at **131072 physical prompt tokens** gives
**102.73 / 102.87 decode** and **2155.19 / 2152.72 prefill token/s**. The two
entries retain the same output IDs and counters. This is an upstream-delegated
reference, not the completed autonomous C17 or custom MTP port.

## Settings and measured context

Both entries use the original MLX affine4/group32 checkpoint, int8 KV, capacity
262144, five slots, one active request, depth 6/confidence 0.6, prefill rows 2048,
original SSD reader/read-ahead and `TENSORFOLD_MTP_COPY=1`. The numerical,
model-forward, sampling and scheduler source bodies are unchanged. MultiDecoder
uses eager execution; its `graphs` header is false. Vision construction is off,
and no image or video is submitted. Custom native MTP/vision belongs to the
other fork.

The short prompt is the official recipe's `tools/bench.py` prose prompt:
“Explain why the sky is blue in a few paragraphs.” The original CUDA
`ChatTemplate` and `tokenizers.Tokenizer` render **64 physical IDs**, thinking
on. Sampling is temperature 1/top-k20/top-p0.95/explicit seed 1234. Each entry
loads once, runs one excluded warmup and five measured requests, each with a
256-output cap. All six requests per entry complete 256 outputs. The original
prefix counter is zero in every trial.

The long workload is the same **131072-token counting input** as the preceding
[AR baseline](TENSORFOLD-PATH.md#128k-complete-path-baseline), greedy, with a
256-output cap. Each entry loads once and runs one request without a request
warmup; upstream still warms kernels during startup. It is not long-context
prose or a general retrieval/quality qualification. Its full 256 IDs agree
between entries, and its first 32 IDs agree with the qualified AR sequence.

| Workload | Entry | Load s | Prefill / first token s | Prefill token/s | Decode s | Decode token/s | Request wall s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose 64, median of five | Direct Python | 245.828381 | 0.178978 | 357.585495 | 4.588136 | 55.578131 | 4.766125 |
| Prose 64, median of five | C17 entry | 133.637503 | 0.182052 | 351.548197 | 4.581579 | 55.657664 | 4.768959 |
| Counting 128K, one observation | Direct Python | 133.788430 | 60.816936 | 2155.189137 | 2.482228 | 102.730298 | 63.299383 |
| Counting 128K, one observation | C17 entry | 133.637930 | 60.886692 | 2152.719996 | 2.478883 | 102.868931 | 63.365751 |

The prose decode ranges are 55.430583–55.750033 and 55.490846–56.051726 token/s;
they overlap. Observed C-entry differences are +0.143% prose decode and +0.135%
counting decode, not a significant gain or a general guarantee. Startup in the
first entry includes source-path-dependent CUDA extension recompilation and
cold warming. Loading is not a matched performance comparison. Short-prompt
prefill includes fixed first-token/drafting overhead and is not the large-prompt
prefill plateau.

![Speculative decode observations](benchmarks/2026-10-03/tensorfold-speculative/decode.svg)

## What the draft counters explain

| Workload | Outputs | Decode rounds | Drafted | Accepted | Acceptance | Outputs after first / round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose 64, every trial | 256 | 106 | 263 | 149 | 56.654% | 2.405660 |
| Counting 128K, both entries | 256 | 38 | 227 | 217 | 95.595% | 6.710526 |

MTP and prompt lookup both run in this composition. The existing counters do
not isolate their contributions. Predictable continuation accepts more proposed
tokens per verification round, which explains why its decode can exceed prose
throughput even with a longer occupied context. The different workloads are not
a causal context-length comparison.

The preceding 31 token/s at 128K measured AR with drafts off and only 32 outputs.
It did not measure the recipe's fast speculative configuration. This campaign
uses 256 outputs, a different order/thermal window and no matched 256-output AR
control, so it does not establish a causal percentage improvement from MTP.

Timing ends prefill at the first callback and divides 255 later outputs by the
interval to the last callback. A speculative callback can emit several tokens;
its tokens share a timestamp, so the sequence is nondecreasing rather than
strictly increasing. Raw counters and output timestamps are retained. C
prompt-list transfer and outer JSON/file work remain outside internal timings.

## Published targets and the new Spark reference

The [TensorFold recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/c506d4c1498a32be7f8f9bd5555a2105caea9c10/README.md#performance)
publishes 62.4 token/s on prose with MTP. Its C1 headline uses four configured
streams; the current default and this campaign allocate five. The headline does
not specify enough prompt/seed/output details for this 64-token seeded workload
to be called a reproduction. We preserve its target without substituting a
predictable counting result for prose parity.

The owner's additional [Single-DGX-Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark#prefill-and-decode-measured-with-sparkdash)
is a separate vLLM/NVFP4 checkpoint path with FP8 KV, MTP 3 and full decode graph
coverage. It publishes 48.7 token/s on short prose and65.2 aggregate on a
single structured stream. Its workload, quantization, draft depth and measurement
protocol differ. No vLLM code, dependency or checkpoint is imported or installed
for this comparison; its figures are author evidence, not measurements here.

## Qualification, ownership and idle state

`--drafts on|off` now selects the existing API's request flag in both
`synapse-lie-bench` and the direct Python control; default off preserves the AR
baseline behavior. `--depth 0` with `--drafts on` is refused before opening an engine.
The original speculative engine is reused; no MTP numerical implementation is
added to this fork.

Native `.158` Debug, Release and ASan/UBSan each pass three focused CTests,
including 18 CLI/parser refusals, four explicit AR/MTP argument transfers through
CPU fixtures, C boundary lifetime/loan/owner checks and seven fake fan/firmware
tests. Refusals retain leak detection; interpreter ownership and successful CLI
fixtures disable LeakSanitizer, as documented for process-lifetime CPython.
These fixture tests do not execute weights or validate GPU numerics. The separate
four GPU arms produce14 complete original-model sequences.

Initial generic-tokenizer preparation fails before any model arm: child and
container exit1, controller125. Its changed return shape is handled by selecting
the original CUDA renderer/tokenizer rather than changing model source. The
initial logs and exact codes are retained. The corrected preparation, four model
arms and controller all exit0.

Source capsule `83a3df4992267f92` contains 1182 files, archive SHA256
`24be5f0764fd473dcf1ea1cdbcd207a535a9e403b0ae7e352ea3ca605ee6137b`.
Native Release executable SHA256 is
`451bcef7daec491d2d71818195ae72a416beeb4288102706219bce550b9069d0`.
The full upstream manifest remains unchanged. Final postflight at
1791028417661891882 ns verifies 140 recorded identities absent, both checked
capsules unchanged, the same lease free and61 collected files by hash. Model
GPU/ACPI peaks are 77/87.7 C, minimum driver headroom 8 C and minimum
MemAvailable 8114741248 bytes. All 777 model-arm observations have no policy
violations;182 report maximum fan power. The fan/firmware profile changes no
hardware settings or inference pacing.

The pinned TensorFold HTTP reference stays **stopped throughout this window**,
with full configuration/image/identity/canonical mounts preserved. Postflight
observes no GPU compute clients. No automatic restart, installation, host tuning,
publication or .157 action occurs.

The experimental C entry still embeds the upstream Python/Torch/Triton owner
and scheduler. Its JSON loans are completed trials, not the production reactive
generation/state API. Native C17 MTP, confirmed-token credits/cancellation,
reusable retirement, shared HTTP/chat/eval and performance of the owned C17/CUDA
executor remain acceptance work. These measurements establish neither a C17
reactive speedup nor completion of the full port.

## Retained values and reproduction

The [complete CSV](benchmarks/2026-10-03/tensorfold-speculative/measurements.csv),
[all IDs, timestamps and module hashes](benchmarks/2026-10-03/tensorfold-speculative/measurements.json)
and [verification receipt](benchmarks/2026-10-03/tensorfold-speculative/verification.json)
are accompanied by native logs and executed controllers. Rebuild the report
without inference:

```sh
python3 docs/benchmarks/2026-10-03/tensorfold-speculative/analyze.py
MPLCONFIGDIR=evidence/matplotlib-cache python3 docs/benchmarks/2026-10-03/tensorfold-speculative/plot.py
```

Every retained warmup/measured row follows; load happens once per entry.

| Workload | Entry | Trial | Warmup | Prefill s | Prefill token/s | Decode s | Decode token/s | Wall s |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| prose | python-direct | 0 | yes | 0.472112 | 135.561017 | 4.721886 | 54.003848 | 5.194005 |
| prose | python-direct | 1 | no | 0.182924 | 349.872340 | 4.573988 | 55.750033 | 4.756923 |
| prose | python-direct | 2 | no | 0.178978 | 357.585495 | 4.600348 | 55.430583 | 4.779336 |
| prose | python-direct | 3 | no | 0.177858 | 359.837668 | 4.591114 | 55.542072 | 4.768981 |
| prose | python-direct | 4 | no | 0.179369 | 356.806022 | 4.586353 | 55.599736 | 4.765741 |
| prose | python-direct | 5 | no | 0.177969 | 359.613894 | 4.588136 | 55.578131 | 4.766125 |
| prose | c17-embedded | 0 | yes | 0.202064 | 316.731209 | 4.689498 | 54.376824 | 4.891591 |
| prose | c17-embedded | 1 | no | 0.187371 | 341.568976 | 4.581579 | 55.657664 | 4.768959 |
| prose | c17-embedded | 2 | no | 0.180193 | 355.174984 | 4.549369 | 56.051726 | 4.729576 |
| prose | c17-embedded | 3 | no | 0.182304 | 351.061441 | 4.551493 | 56.025577 | 4.733824 |
| prose | c17-embedded | 4 | no | 0.181794 | 352.046671 | 4.590921 | 55.544414 | 4.772739 |
| prose | c17-embedded | 5 | no | 0.182052 | 351.548197 | 4.595353 | 55.490846 | 4.777416 |
| 128k | python-direct | 0 | no | 60.816936 | 2155.189137 | 2.482228 | 102.730298 | 63.299383 |
| 128k | c17-embedded | 0 | no | 60.886692 | 2152.719996 | 2.478883 | 102.868931 | 63.365751 |
