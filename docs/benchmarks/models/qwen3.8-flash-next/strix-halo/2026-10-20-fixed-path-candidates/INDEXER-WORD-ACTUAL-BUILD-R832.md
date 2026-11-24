<!-- SPDX-License-Identifier: MIT -->
# Actual private indexer word build and corrected static audit: R830–R832

R830 actually compiles two private HIP objects with Clang22 and passes all seven
focused CTests,including real C17 normal/sanitizer and source-bound host entries.
The final static stage exits1 because GNU objcopy cannot identify a standalone
EM_AMDGPU control image. The remote independent review is not run after this
failure. Original build/driver/collector exit1 and all109hashes remain recorded;
two independent external scans confirm complete retirement. Nothing is rerun
on the GPU host to repair this tool failure.

The extractor now recognizes a complete little-endian64-bit AMDGPU ELF header
before host-section extraction. It retains the same bounded section/span checks;
host-object fatbin extraction is unchanged. Actual retained native/candidate
images verify both routes;truncation controls fail. R831 reaches the subsequent
descriptor check and exits1 because its candidate policy rejects a changed
instruction-prefetch allocation. That second original failure is also retained.

## Corrected independent offline gate

AMDHSA gfx11 RSRC3 bits9:4 describe instruction-prefetch size in128-byte units.
They are not floating-point controls. The candidate policy permits only this
allocation plus the existing register allocation and independently validated
entry relocation. The unmodified sentinel still requires exact descriptor
controls. All other candidate descriptor bits,full explicit/implicit argument
metadata,LDS,wave32/WGP mode,denormal/rounding/IEEE controls,scratch and spills
remain checked. See the [LLVM kernel-descriptor specification](https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor)
and [field definition](https://llvm.org/doxygen/AMDHSAKernelDescriptor_8h_source.html).
No compiler or source arithmetic is changed by this reader correction.

R832 reuses the exact compiled objects and replays all11actual compile records
and the real seven-case JUnit result,using one read-only logical-path mapping.
It rechecks all109frozen artifacts before/after the independent actual image,
complete function,ABI/resource and descriptor audit. Three updated method tests
refuse all80metadata mutations and448/432protected sentinel/candidate descriptor
bit changes. No missing/skipped test is counted as passed. Offline audit0,
peak78.375C under98C. Original R830/R831 failures are
not replaced by the corrected CPU result.

| Role | Function bytes | Static packets | VGPR | SGPR | LDS bytes | Scratch | Instruction prefetch units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 6328 | 1270 | 45 | 32 | 17456 | 0 | 48 |
| sentinel | 6328 | 1270 | 45 | 32 | 17456 | 0 | 48 |
| candidate | 6584 | 1325 | 45 | 32 | 17456 | 0 | 50 |

The sentinel's full6328machine-code bytes equal the native. The candidate is
6584bytes,with1325rather than1270static packets;global atomic-OR sites fall2to0
and all13static block barriers remain. These are static counts,not dynamic
execution,occupancy,bandwidth or speed. The native control is never recompiled;
the sentinel is never linked into a GPU fixture or model.

## Remaining checklist

Source-bound common-scorer/two-mark wiring,actual CPU graph checker and the
complete-array qualifier recipe are now prepared and host-qualified in
[R833](INDEXER-WORD-LAUNCH-AND-GRAPH-R833.md). Actual ROCm linking,GPU arrays,
loaded images and timing remain open below;CPU checks do not close them.

- [x] Actual masked HIP objects and seven focused CTests.
- [x] Exact native extraction sentinel and complete resource/ABI/numerical-mode audit.
- [x] Original failures,all109hashes and independent external retirement retained.
- [x] Link the exact qualified four-query F32 scorer with native versus new mark only,[R837](INDEXER-WORD-CLIENT-LINK-R837.md).
- [x] Actual shared-scorer and distinct-mark GPU graph nodes,[R838](INDEXER-WORD-OPERATOR-R838.md).
- [x] Full score/mask/rank/tie/causal/tail arrays,changed-input graphs and loaded images,R838.
- [x] Balanced full score-plus-mark timings at short and long context regimes,R838.
- [ ] Positive eligible phase/context model gate and normal delivery if supported.

R838now supplies the actual GPU numerical/graph/image qualification and
four-depth operator timings. No original-model PP/AR improvement is measured
for this candidate yet. R757 remains selected,MTP optimization paused. At this
checkpoint the actual .157 release was failed R830,not CPU-only R831/R832:strong
`b3ebc9d4178d9e091aa346ed7351274b212bca09702c0fa866e49619ab1cec9c`,release`7d47fc49ee26036d807fd30f727e4eb7f46ec1b9e8c684d6c929e3cf0d70fd79`at`2026-11-06T22:09:33.475988+00:00`.
Its workload verdict stays failed while external retirement is passed.
[R837](INDEXER-WORD-CLIENT-LINK-R837.md) now records the later successful
client link and actual latest release. New windows must pin that latest receipt;
no owned job or future grant remains.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r830-indexer-word-build/`,
`r831-indexer-word-offline-audit/`and`r832-indexer-word-static-audit-complete/`.
Raw objects,complete images,metadata and ISA remain in local evidence. Git keeps
source recipes,actual command/thermal records,hashes and compact audit results.
