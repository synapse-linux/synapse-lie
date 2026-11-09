# Original-F32 stack numerical diagnostic — R899

2026-11-09, Strix Halo `.157` / `gfx1151`. This is an isolated GPU projection
diagnostic using the shared C17 resource, transfer, matrix and graph owners.
It does not run the model or change any production/default precision setting.

## Result

All **48 cases / 144 epochs / 11,619,720 outputs** pass independent saved-array
FP64 review. The **7,746,480 basis outputs** match original F32 coefficients
exactly. All buffer guards pass. Nine deliberate corruptions of actual saved
arrays are refused. Each process exercises eager, capture and changed-input
replay with the same borrowed device addresses; the client verifies two body
calls, one executable and closed capture after the three epochs.

The maximum absolute difference is `9.474822306287933e-06`. Acceptance uses the
per-output FP32 forward-error bound from the unchanged oracle, not this maximum
as a global tolerance. The independent reviewer reconstructs inputs and uses
FP64 `fsum`; it also checks the C client's full retained FP64 reference arrays.
Asymmetric full-F32 activation mantissas discriminate hidden F16 narrowing.

## Reached shapes and routes

The original layer-0 router/shared-gate stack is `513 x 2560`; alpha/beta is
`96 x 2560`. Each cell below passes for both stacks and three input epochs.
These two representative stacks do not qualify all model layers or MTP consumers.

| Rows | Decode route | Prefill route | Batch route | Cases, both stacks |
|---:|---|---|---|---:|
| 1 | F32 SmallGemm | F32 hipBLAS | F32 SmallGemm | 6 |
| 2 | F32 SmallGemm | F32 hipBLAS | F32 SmallGemm | 6 |
| 4 | F32 SmallGemm | F32 hipBLAS | F32 SmallGemm | 6 |
| 8 | F32 SmallGemm | F32 hipBLAS | F32 SmallGemm | 6 |
| 9 | F32 hipBLAS | F32 hipBLAS | F32 SmallGemm | 6 |
| 16 | F32 hipBLAS | F32 hipBLAS | F32 SmallGemm | 6 |
| 32 | F32 hipBLAS | F32 hipBLAS | F32 SmallGemm | 6 |
| 2048 | F32 hipBLAS | F32 hipBLAS | F32 SmallGemm | 6 |

Batch rows above eight follow the retained `Executor::DenseBatch` non-Q8 rule.
The two diagnostic traces observe the actual F32 SmallGemm route at nine rows
(11 dispatches including fills) and the `ISA1151` rocBLAS SGEMM route at 2048
rows (seven dispatches including fills). No profiled timing is a throughput result.

## Failure, correction and artifact custody

R898 failed at matrix-owner creation before any projection epoch because the
qualification client supplied NULL mandatory runtime options. The real model
executor already supplies ABI/struct-size options. The correction initializes
only those options in the C17 qualification client; it changes no kernel/math.
The original failure, source, exit1, extracted inputs and successful external
retirement remain preserved. Normal C17 runtime tests pass. ASan/UBSan passes
after rerunning only the same executable outside the sandbox ptrace limitation;
LeakSanitizer remains enabled and the initial environmental failure is retained.

R899 compiles one C17 translation and links one client with GPU visibility
masked, then verifies all six retained embedded numerical images unchanged.
No numerical HIP source is compiled. It reuses the exact 6,236,160 original F32
bytes authenticated by the R898 strong inventory; no new GGUF payload is read.
Workload/review/collection/external checks exit0. All 434 collected hashes
verify. Remote CPU peak is 85.25 C under the 100 C bound. Owned workload groups
are absent in two external scans, KFD is empty, model metadata and the exact
registry release match. The collector verifies keeper termination before transfer.
FD/port locks are owner-waived; none are claimed.

- Plan: `dfd7d41ce8c40c8c35e60708537ac2b8e7c1161d108925607a8c50074a69c812`.
- Corrected numerical client: `6d0b4e29f3926ebb23d81e55dc86c0bd4962ba4eb6fd2f7e4d2a1e45783b59f3`.
- Strong closure: `336b4a25b2b7c87978c15d3958edd3363f7ca0081fd70033c19dea79e89b139d`.
- Release: `a93490d5e488742fba2f49dda1926beb0103fc3ae8df8362527f9a12dee8f667`.

## Saved trace identity supplement

A separate read-only audit binds the SmallGemm profiler file URI to the exact
343,904-byte embedded image in the corrected client. This is useful module
identity evidence, but it is not a dump of HSA loaded-memory bytes. rocBLAS's
module is memory-only in the trace and no code-object snapshot was saved.

The rocBLAS profiler JSON contains malformed UTF-8. The original bytes and the
initial strict-reader failure remain preserved. An explicitly partial metadata
projection uses byte-preserving surrogate decoding; it does not repair the
JSON or turn it into a clean gate. The successful numerical review uses the
separate CSV dispatch traces and complete saved F32/FP64 arrays. The loaded-
byte/runtime gate remains open. No original output or profiler is patched.
Evidence: `trace-identity-supplement.json` and the guarded saved-trace reader.

## Remaining gates

- Actual loaded code-object bytes and complete dynamic-library custody.
- Original-F32 private model-loader types, actual AR/MTP callers and device memory.
- Original-task quality comparison and fixed-input PP2048/TG128 corpus-walk
  AR/MTP performance before any precision/default promotion.

The generic collector keeps `actual_GPU_qualification=false` because the full
qualification above remains incomplete. The bounded delivery separately records
`standalone_GPU_outputs_verified=true`. Embedded-image equality and a reached
kernel name do not become a claim of complete loaded-image or model qualification.

Evidence: `E/r899-original-f32-numerical-retry/delivery.json`; full arrays, traces
and compiled outputs remain in the local private collected scope. The existing
R896 checklist is updated in place in [the thinking Mini report](MINI-THINKING-MTP-R895.md#independent-f32-build-reviewer-method-controls-only).
