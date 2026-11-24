<!-- SPDX-License-Identifier: MIT -->
# R760: HC-down K16 loop-control preparation

## Actual follow-up completed: R763/R764

The preparation below is now followed by actual HIP compilation,10executed
CTests and complete GPUqualification. Numerical checks pass;operator latency
regresses1.285531% in both orders,so the variant stays OFF. Original failures
and exact saved CPUrecoveries remain visible. No model-throughput gain claimed.
[Complete result and all timing pairs](HC-DOWN-UNROLL4-COMPONENT-R764.md).


Private source and actual C17/C++20 CPU tests pass. HIP compilation, machine-code
audit, GPU outputs/graphs and operator timings are not yet executed. There is
no model selector, default change or performance claim. R758 remains the sole
active GPU window; normal R718 remains selected and MTP optimization is paused.

[R761](HC-DOWN-UNROLL4-QUALIFIER-R761.md) completes the subsequent fixture/reader
source and CPU tests, including aligned payload views and a mandatory pinned
metadata CMake test. Its new records supersede the preparation target's old
test-interface hashes; R760's executed entry and source tests remain historical
evidence. HIP compilation and actual GPU qualification are still pending.

## One hypothesis over a currently reached operation

[R759's current diagnostic](CURRENT-PREFILL-COSTS-R759.md) attributes
87.973952 ms/chunk and 96 calls to original-F16 HC-down, 5.9370% of prefill
kernel time. The private variant targets this operation inside the 20.5494%
HC family, not all HC work. Other larger families remain open.

Change only the compiler hint on the canonical K16 loop from unroll 2 to 4.
If honored, it may reduce repeated loop/address-control work. It may also
increase code size, instruction-cache pressure or registers. The compiled
code and actual timings must decide. It is not another smaller-K-stage,
wider-token, packed-weight, barrier-retirement or CU-mode experiment.

The source retains BM64/BN32/BK256, 256 threads/wave32, grid 5x64, one LDS
buffer, M320/K10240/N2048, original F16 weights/activations, scale0.25, SiLU,
both F32/F16 publications and their explicit F32 materialization boundaries.
All 640 ascending K16 updates, 320 in each original F32 chain, remain ordered.
Logical source operand requests stay 629,145,600 bytes/operator; the unique
operand lower bound including outputs is 52,428,800 bytes. These are source
budgets, not measured DRAM traffic or a hardware ceiling.

`hc-down-unroll4-compose.py` changes one exact pragma and reverses completely
to `kernels/hip/qwen_flash/hc_down_f16_body.inc`. The generated body is included
by `HcDownUnroll4Kernel` in `hc-down-unroll4-probe.hip`; it does not duplicate
the numerical algorithm. `lie_qualify_hc_down_unroll4` is the private runtime
caller. It reuses the exact four-pointer enqueue body and existing C17
`lie_qwen_hc_down_fixed_surface_plan_make` eligibility/span owner. Unsupported
rows, shapes, spans, aliases or variants are refused before enqueue. The
private caller contract supplies the original F16 tensor types.
Ordinary model/AR/MTP/tail selection is unchanged.

## Actual tests and explicit open gates

- [x] C17 owner objects and actual C++20 enqueue test compile and execute.
- [x] The same actual entry passes ASan/UBSan/LSan with leak detection.
- [x] Each mode observes four valid enqueues, 164 pre-enqueue refusals,
  default/private borrowed streams and sticky launch errors without retry.
- [x] Complete body reversibility, five source-anchor corruptions and the
  independent 640-update/chain-label enumeration pass.
- [ ] Compile the private HIP object after R758 closes; bind complete native
  function/metadata to the selected image and inspect the actual new ISA.
- [ ] Build the full-array/FP64/guard/changed-input graph qualifier over that
  exact object; retain numeric and timing scopes separately.
- [ ] Execute correctness, then balanced complete-operator timings with
  model-aligned origins and equal conditioning. Retain every sample.
- [ ] If useful, connect the qualified image through the shared C17 owner and
  qualify ordinary PP2048/chunk2048/TG128 corpus-walk through 256K before
  selecting a normal artifact. No fitted context cutoff or gain floor.

The local build uses the system C/C++ compilers, not CMake/HIP; the new CMake
target is prepared but has not run. No CPU model inference or numerical GPU
equivalence follows from these host tests. GPU visibility is masked, CPU bound
98 C, measured build/test peak63.75 C and sanitizer-run peak49.125 C. There is
no new .157 stage/job, frozen GPU plan or reservation for R760.

Provenance: the included canonical body retains the MIT ggml/GSQHalo notice,
`Aristo94/GSQHalo.cpp@5fc881b114c1ea130f5df6a30a98be2f8d397de6`,
`ggml/src/ggml-cuda/mmb.cu:mmb_hcd_kernel`. New composition/qualification glue
is first-party MIT. No dependency, quantization or precision change.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r760-hc-down-unroll4-preparation`.
