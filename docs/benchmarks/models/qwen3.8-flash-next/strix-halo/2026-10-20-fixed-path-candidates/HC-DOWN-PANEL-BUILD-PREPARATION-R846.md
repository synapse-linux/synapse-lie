<!-- SPDX-License-Identifier: MIT -->
# Paired-panel HC machine audit and build preparation: R846

The R845 numerical candidate is unchanged. The actual-build driver, strict
machine-function audit and source/reference capsule are now prepared and
CPU-checked. At preparation R843 was the only admitted remote scope. No HIP compilation,
GPU candidate, new model result or default promotion is claimed here.

Current follow-up: R843 is verified strongly closed/released. R847's later
build plan never staged/admitted and is stale after the owner-requested Mini
R848. The HC source capsule remains unchanged; a new build scope follows only
after that Mini's actual strong closure/release/external verification.

## Actual native resource facts

The retained R840 image, actually reached by the R842 model, has image SHA256
`96caa1373a8bf27506c2e46080aea7ab71570c8e1d5c290ae5a60d2491aff0e9`.
Its complete HC function is 3,652 bytes / 598 static instruction packets with
SHA256 `2c4f0be9f6476db57b290f216f741a658c6dde68f255e66801c12631557267f1`.
The metadata reports 138 VGPRs, and the full disassembly's highest explicit
VGPR is v137. The descriptor's VGPR field is 30, encoding a reservation of 248
VGPRs. Used-register count and encoded reservation are distinct observations.
They do not establish physical occupancy or explain why that reservation was
chosen. There is no descriptor tuning or modification in this experiment.

The first CPU audit test incorrectly expected a reservation of 144 from the
used count. It exits 1; its exact two source files and original log are retained.
The corrected test reads the actual descriptor. Its final execution exits 0
and rejects 55 wrong targets, metadata/ABI/resource fields, numerical controls,
reserved bits, incomplete functions and changed instruction bytes. Candidate
note/descriptor mutations in these tests are explicit CPU fixtures, not a
compiled paired-panel kernel.

The descriptor checker follows the GFX11 wave32 fields documented by the
[LLVM AMDGPU descriptor ABI](https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor).
It distinguishes VGPR allocation and instruction-prefetch length from numerical
mode controls. SGPR allocation bits remain reserved/zero. Only relocation,
VGPR allocation and instruction-prefetch fields may vary between variants;
other control bytes must match. This is static validation, not occupancy or
performance measurement.

## Concrete build contract

One HIP translation unit compiles the retained native and private paired
functions. Six declared CPU CTests cover both normal/sanitized entries and
graphs, source composition and actual-native audit controls. The expected
compile census is one HIP unit plus sixteen C17/C++20 host units. The driver
records actual command results and timeouts; failure stops the sequence.

The future actual audit requires:

- Exact native complete function, metadata and descriptor against the captured
  actual-model reference; only its relocated entry address is normalized.
- Exactly the two expected kernel symbols and the original four-pointer ABI.
- gfx1151/wave32, 256 threads, 50,688 static LDS bytes, zero scratch/spills and
  no dynamic stack. Actual register counts and reservation are reported.
- Complete byte-checked disassembly, including every return and excluding
  alignment padding; original F16-to-F32 WMMA and both output stores present.
- Independent replay agreement on all machine bytes/counts, ABI, resources and
  descriptor controls. Only the two raw disassembly-text hashes are excluded
  from equality because separate output paths differ; both originals remain.

The source/compile/CTest/replay contract tests pass 99 negative controls. Their
compile-command lists and CTest XML are CPU fixtures, not an executed CMake
build or six real target CTests. Actual CMake/ROCm compilation is still pending.

The source capsule contains 548 owned source files and 552 archive members,
801,971 compressed bytes. The additional inputs are the small exact reference
code image, build contract, root driver and inventory. Every member/hash and the
full archive replay verify. There is no model payload, unrelated workspace,
dependency installation or remote transfer. Archive SHA256:
`033cad04e862a38d8ef8626f940c428d1c88b747e301d92570f91aa8c5448904`.
Top-level source hashes bind this implementation; a later build must also
verify actual compiled inputs and installed SDK identities under live gates.

## Status and next gates

- [x] Preserve R845 kernel/entry/graph source and native control arithmetic.
- [x] Implement full-function, metadata, descriptor and independent-replay audit.
- [x] Execute 55 audit and 99 build-contract negative controls locally.
- [x] Preserve the original failed 144-register expectation and actual exit 1.
- [x] Export and hash-verify the source/reference-only capsule.
- [x] Collect/review/strong-close/release R843; original receipts and external
      verification rechecked in the R853 follow-up.
- [ ] After current Mini R848 closes, freeze a fresh build plan against its
      actual release; repeat live gates. Never reuse R847's stale predecessor.
- [ ] Compile actual HIP and execute the six declared target CTests.
- [ ] Independently audit the compiled native and candidate image/resources.
- [ ] Link and qualify the complete GPU operator, then consider shared model
      integration and a separate canonical throughput comparison if it wins.

Successful local thermal runs peak at 49.375 C for the final audit, 65.5 C for
build-contract controls and 50.25 C for export, all below 98 C. GPU visibility is
masked. R757 remains selected, MTP optimization is paused, and no future GPU
window or restart is granted by this preparation.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r846-hc-down-panel-pair-build-preparation/`.
