<!-- SPDX-License-Identifier: MIT -->
# R630: original Q2 code transport, CPU/static preparation

[Actual follow-up R631](Q2-CODE-ADDRESS-COMPONENT-R631.md) now supplies full GPU
numerical/module/graph qualification and measured operator timings. The text
below retains the earlier CPU/static checkpoint; it is not a normal-model result.

**Two private numerical instances are built; no GPU qualification or timing has run.**
Normal R627 remains selected; the latest real normal-model result is R628.
The input is R629's reached Q2-down cost, 149.387660 ms per 2048-token chunk.
This preparation adds no normal model selector or user-facing option.

## The first hypothesis was contradicted

The native compiler already emits 128-bit global loads for the original code
packets. The 64 static `global_load_b32` instructions do not establish scalar
code transport. The buffer instance replaces four static global b128 sites
with four buffer b128 sites; it retains the other four global b128 sites and
all 64 global b32 sites. It does not widen the native code reads or remove
weight bytes. No speedup is predicted from that disproved width hypothesis.

The remaining testable axis is the memory/address transport class. A global32
instance uses the exact same bounded 32-bit relative offsets as the buffer128
instance, preserving the original 64-bit expert base. This control separates
address specialization from the buffer primitive. Both retain original codes,
headers/scales, F32 affine/palette evaluation, F16 rounding, K16 WMMA order,
activation staging, barriers, scatter and inverse scaling.

## Actual compiled resources

| Instance | Used VGPR | Metadata SGPR | Static LDS bytes | Scratch | Instruction packets | Global b32 | Global b128 | Buffer b128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| selected | 96 | 38 | 18560 | 0 | 2641 | 64 | 8 | 0 |
| global32 | 96 | 40 | 18560 | 0 | 2638 | 64 | 8 | 0 |
| buffer128 | 96 | 42 | 18560 | 0 | 2646 | 64 | 4 | 4 |

Both candidates retain 12 user arguments/96 bytes, 256 threads/eight wave32,
BM128/BN48/BK2, eight static barrier sites and twelve static WMMA instructions.
All complete native functions and full metadata (42) match the selected normal
archive. Full ELF extents include both return blocks; no first-return truncation.
These are static fields, not executed instruction counts, occupancy or timing.

## Byte budget and source shape

Original Q2_K down is M2560/logical K640/physical K768. Physical row storage
is 252 bytes and one expert resource spans 645,120 bytes. The K640 sweep
requests 640 code bytes plus 120 metadata bytes per row, touching 212 distinct
original bytes; repeated requests can hit cache. Both candidates request the
same bytes. R628's selected profile has 192 Q2 dispatches across four actual
2048-token chunks and 2,322,900 workgroups. The resulting source-request count
is 56,492,928,000 weight bytes per chunk, **not measured DRAM traffic**. No
bandwidth ceiling, hardware transaction count or bandwidth-bound verdict follows.

## Tests actually executed

- Six CTests pass: an independently encoded Q2 row/block/bitplane fixture
  checks all 102,400 code packets/every byte; exact actual
  private entry bindings for both modes, and their ASan/UBSan counterparts.
- Each entry checks all 12 borrowed arguments, geometry and stream, accepts
  valid four-byte alignment, refuses 20 invalid calls before launch, and
  propagates an enqueue failure without a second native enqueue.
- Four actual compiler refusals pass: missing private capability, invalid mode,
  wrong GPU target, and combined transport/numerical axes. Actual nonzero exits
  and their required diagnostics are retained.
- Both standalone HIP numerical objects and complete operator clients build.
  Their two GPU-masked `--build-info` commands exit 0. No model is loaded.
- Complete selected/native instruction and metadata equality, unique private
  function selection, actual binary embedded-image identity and composed-fixture
  identity pass. The fixture reuses the
  existing complete encoded-Q2 array/FP64/changed-graph/timing implementation;
  these compile-time checks are not actual GPU proof.

CPU peaks remain below the local 98 C guard. No `.157` access, stage, job,
lease, waiter or reservation is created. The original model file is not read,
hashed or repacked. Selected bench/server/captured binaries rehash unchanged.
The first publication reader exits 1 because it expects an older CTest text
summary. The correction consumes actual JUnit XML; the later independent
encoded-data oracle also passes the six tests. All three test executions,
the initial source, log and exit stay retained;
this is a report-reader failure, not a hidden GPU or numerical failure.

## Remaining acceptance work

1. Adapt the frozen reader to both exact symbols/images/labels; verify its
   argument, full-array, FP64, module, graph and timing refusal controls.
2. Freeze one bounded complete-operator window against the latest R628
   strong/release and fresh live device/registry/model-stat/resource gates.
3. Compare both address modes with the native operator using every encoded
   array, changed graph and balanced timing pair; retain all failures/samples.
4. Replay all saved arrays independently on CPU and verify owned strong
   closure, release and external scans. No old result is reused as a launch.
5. Only a numerically qualified useful instance proceeds to the shared normal
   caller and matched PP2048/chunk2048/TG128 corpus walk. No normal promotion
   or decode/MTP/Terminal Bench gain is claimed now.

[CPU/static receipt and exact binaries](../../../../../development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json).
[Source costs and earlier actual negative tests](SELECTED-PREFILL-KERNEL-COSTS-R629.md).
[Latest actual GPU test](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md).
