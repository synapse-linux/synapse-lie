# Original-F32 model AR/MTP diagnostic — R900

2026-11-09, Strix Halo `.157`. Two original Qwen Q2 shared-core diagnostics
use the saved R897 private original-F32 captured client. No new build or kernel
is introduced. Residual-WMMA attention and the rest of the selected execution
profile remain unchanged. This is not a quality or performance comparison.

## Frozen protocol

C1, 8192 exact physical input IDs, chunk2048, four output tokens, no prefix/live
cache, Yarn2, capacity262273, no warmups, one repetition. Original
`corpus-walk-core` / `core-corpus-walk-v2` through the shared reactive core.
AR then embedded Qwen MTP; no `--model-mtp` requirement is added. The pre-existing
8K/TG4 event/physical-input/cache/MTP guard is reused byte-identically. Two
masked build-info preflights pass. rocprof timing is excluded from PP/TG claims.

## Actual consumers and output

| Observation | AR | MTP |
|---|---:|---:|
| Original-F32 router-shape SmallGemm calls | 192 | 295 |
| Original-F32 alpha/beta-shape SmallGemm calls | 144 | 72 |
| F16 SmallGemm calls at these two geometries | 0 | 0 |
| MTP drafted / accepted tokens | 0 / 0 | 4 / 2 |
| Output tokens | 4 | 4 |

AR counts match48router/36alpha-beta consumers over four ordinary forwards.
Actual F32 SmallGemm specializations and F32 hipBLAS kernels are reached in both
modes. MTP changes batch/verification work; its dispatch counts are not comparable
per-token performance denominators. The four output IDs match between AR and MTP;
this bounded diagnostic does not prove long-generation acceptance or task quality.
Raw physical/generated IDs remain private; the report publishes only count/hash.

Post-main HSA capture preserves the complete343904-byte SmallGemm module in
both cases. Both capture-role copies match the same expected image exactly;
there is **one distinct image**, not two independent controls. The expected image
is bound to R897's actual linked artifact and R899's numerical qualification.
BLAS memory-module and full dynamic-library byte custody remain open.

## Memory and retirement

Owned GPU-client DRM fdinfo, deduplicated by process/client identity, reports:

| Sampled field | AR | MTP |
|---|---:|---:|
| GTT memory/resident peak, GiB | 53.734512 | 54.572372 |
| Process VmHWM, MiB | 697.925781 | 717.957031 |
| Memory samples | 35 | 36 |

These are sampled per-client kernel-accounting observations. They are not a
complete allocator high-water mark, physical memory-bandwidth measurement,
paired memory delta against the narrowed parent or full256K/cohort proof.
DRM GTT and process RSS are different views and must not be added together.
No foreign process memory is read. Original file metadata and the direct
unencoded100GiB expert extent remain unchanged; no persistent row copy is added.

Workload/review/driver/collection/external verification all exit0. All63
collected artifact hashes verify. Remote CPU peak88.125C<100C;local collection
82.125C<98C. Collector verifies keeper termination before transfer;two external
owned PID/group/KFD scans,boot/model/registry checks pass. FDs/ports are owner-
waived; no acquired locks or future grant are claimed.

- Plan: `327683e83c1ca03b0e873b534f367a58541bac2f2355eeffec2f4a3ccc73f657`.
- Model client: `8c91deb38f4c02c586ed75f59edfe07fd2db2f266f3c36d8dfbf62b98b556001`.
- Strong closure: `72367b7c28d04e649d9fe4a485fe7fb0fa449b7e3743c6a54ccbf304365ee307`.
- Release: `16913263bdf62d58351d9581a1d742755502ece0dfbe9991a5e380898b2158b7`.

## Remaining acceptance

- Complete BLAS/dynamic-runtime loaded-byte custody;SmallGemm is now verified.
- Full original-stack payload readback is not performed;do not describe the
  typed-consumer trace as an all-weight GPU byte comparison.
- Original-task quality before any precision/default promotion. The later
  [unprofiled fixed PP2048/TG128 AR/MTP comparison](ORIGINAL-F32-COST-R902.md)
  is complete;its bounded2K costs do not qualify long contexts or task quality.

The generic collector's broad `actual_GPU_qualification=false` remains truthful
for the complete acceptance gate. The delivery separately records actual
original-model AR/MTP consumers and SmallGemm loaded bytes as verified.
Evidence: `E/r900-original-f32-model-diagnostic/delivery.json`;full raw traces,
events and HSA arrays stay in the local collected scope.
