<!-- SPDX-License-Identifier: MIT -->
# R637: current attention ISA and K-staging ownership tests

[R638](ATTENTION-WAVE-STAGING-PREPARATION-R638.md) now implements and compiles
the private HIP follow-up. The pending implementation statements below describe
the R637 checkpoint; actual GPU numerical/performance gates remain open.

**CPU/static verification complete. GPU implementation and numerical/performance
tests are pending.** R637 introduces an unused integer staging-map helper and
its focused C17 tests. It does not change the selected kernel or model caller.
The latest actual original-model GPU comparison remains
[R636, full 2K–256K](Q2-CODE-GLOBAL32-MODEL256K-R636.md).

## Tests actually executed

| Test | Actual result | What it establishes |
|---|---|---|
| C17 layout fixture | PASS, 2,215,952 checks | Complete packet coverage, identical K coordinates and zero-fill/tail staging |
| Same fixture with ASan/UBSan/LSan | PASS, 2,215,952 checks | No detected lifetime, bounds, undefined-behavior or leak failure in this integer fixture |
| Independent Python enumeration | PASS | All 4,096 PV-read half cells and all 512 compiled K packets checked; five invalid mappings refused |
| Complete native ISA audit | PASS | Reached late-V symbol bound to the selected complete image; all return blocks covered |
| Archive/client binding | PASS | The complete native image is embedded in `attention.hip.o` and all four retained clients, including the R636 executable |
| New GPU numerical comparison | **NOT RUN** | No candidate GPU implementation exists yet |
| New complete-operator or model benchmark | **NOT RUN** | No R637 milliseconds or tok/s result |

The actual [CTest JUnit record](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r637-attention-native-isa-audit/ctest.xml)
contains both executed test names, exit results and full fixture outputs.
The [independent ownership proof](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r637-attention-native-isa-audit/layout-proof.json)
and [build/command receipt](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r637-attention-native-isa-audit/layout-build.json)
retain source and binary hashes. These are integer/bit-copy tests, not a CPU
attention forward or GPU numerical qualification.

The first Python reader exited 1 because it expected a different human-readable
CTest summary. Both CTests had exited 0. Its exact source, log and actual exit
are retained. The corrected reader validates CTest's structured JUnit output;
the unchanged normal and sanitizer binaries both passed the JUnit-producing
run. No failed numerical result was converted to a pass.

## Selected native instance and proposed axis

The retained R636 trace reaches
`WmmaCausalAttentionKernel<4u,16u,true,true,2048u>` for late sparse prefill.
The native instance uses wave32, 256 threads, 16 keys, d256 and four query rows
per group. Its complete image SHA256 is
`ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528`.
It is byte-identical to R431's native image. Static embedding does not establish
a newly captured runtime module.

| Static property | Native value |
|---|---:|
| VGPR used / descriptor reserved | 223 / 224 |
| SGPR | 41 |
| Static LDS | 29,744 bytes |
| Scratch | 0 bytes |
| User arguments / kernarg | 10 / 328 bytes |
| Complete-function instruction packets | 5,015 |
| Static WMMA / block-barrier sites | 14 / 7 |

These counts do not measure dynamic instruction frequency, occupancy, physical
DRAM bandwidth or a speed ceiling. The existing native F32-to-F16 operand
conversions are baseline behavior; this block adds no precision conversion.

The proposed single axis preserves four-query K/V reuse, masks, tile order,
tails and floating-point arithmetic. Reassign each K LDS packet to the wave
that read the aliased V storage in the preceding iteration. Only then evaluate
replacing the loop-entry block barrier with wave synchronization. Keep the
post-K block barrier and every other necessary shared-buffer barrier.

| Integer staging property | Native assignment | Proposed assignment |
|---|---:|---:|
| K packets per tile | 512 | 512 |
| Packets per thread | 2 | 2 |
| Packets conflicting with another wave's prior PV read | 316 | 0 |
| Logical K + V bytes per 16-key tile | 8,192 + 8,192 | 8,192 + 8,192 |
| Extra table / LDS required by the map | — | 0 / 0 |

Simply removing the native barrier is unsafe under this ownership test. The
new mapping may still worsen lane coalescing, instructions or registers; no
performance benefit is assumed. The helper is not included by the live engine.

R428's two-query work estimate and R431's measured one-query regressions remain
counterevidence against sacrificing K/V reuse. R432's separate QK-only pruning
proposal remains unimplemented; it is not combined with this staging axis.

## Remaining qualification gates

- [x] Bind actual selected source, complete native image, archive and clients.
- [x] Run focused normal and sanitizer C17 tests and independent negative controls.
- [ ] Implement the private HIP variant in the shared numerical body.
- [ ] Compile and inspect wave ordering, retained barriers, registers and spills.
- [ ] Compare complete GPU outputs to the matched parent, including sparse masks,
  partial tiles, empty work, numerical witnesses and changed-input graph replay.
- [ ] Measure the complete GPU operator with both orders and all slow samples.
- [ ] If eligible, run the matched original-model PP2048/TG128 corpus walk.

No default, AR or MTP change; normal R627 remains selected. R636 remains the
latest verified GPU release. No new GPU admission or future window is claimed.

[Machine-readable R637 receipt](../../../../../development/validation/qwen-attention-native-isa-layout-r637-2026-10-31.json).
