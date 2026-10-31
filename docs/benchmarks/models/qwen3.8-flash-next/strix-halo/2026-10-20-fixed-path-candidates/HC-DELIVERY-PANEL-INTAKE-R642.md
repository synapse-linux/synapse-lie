<!-- SPDX-License-Identifier: MIT -->
# R642: HC delivery intake and lossless F16 panel coordinates

This is a CPU/compiler preparation checkpoint. No GPU workload, model access,
new numerical kernel, model caller or performance result is included. Normal
R627 remains selected; R641 remains the latest completed model comparison.

## Measured target and distinct hypothesis

The completed R641 native profile reaches `HcMixDeferredNormKernel` 46 times
and `HcQ8NormViewMix` 48 times per PP2048 chunk. Together their complete kernels
cost 86.037423 ms/chunk, 5.780883% of prefill kernel time averaged across all
128 contexts. This is not all HC time, nor solely the weight-loading cost.
Both use original F16 up weights at M10240/K320 and four interleaved gate
streams. The producer and epilogue costs remain charged to the complete operator.

The proposed axis changes only immutable weight delivery: store each logical
256-row/K32 panel contiguously, retaining the native four-stream row order.
Original and packed payloads are both 6,553,600 bytes per matrix. Every 16-bit
payload is copied exactly; no F32/F16 conversion or requantization is introduced.
One hypothetical mirror for each of 96 matrices adds 629,145,600 bytes; that is
an upper-bound budget, not an implemented allocation or proved fit. Actual
eligible tensors, lifetime, preparation cost and memory limits remain gates.

Source-address arithmetic, in ASCII:

    physical_row = (logical_row % 4) * 2560 + logical_row / 4
    native_element = physical_row * 320 + k
    panel = (logical_row / 256) * 10 + k / 32
    packed_element = panel * 8192 + (logical_row % 256) * 32 + k % 32

For an aligned base, summing the modeled 128-byte address bins touched by each
wave/K32 stage gives 102400 native versus 51200 packed bins. Across the whole
matrix both touch 51200 distinct bins. Native neighboring K32 stages can reuse
the same lines; this model proves neither fewer DRAM transactions nor a speedup.
All eight permitted 16-byte base offsets are retained, including 4KiB address
bin counts. These are analysis units, not measured cache-line/TLB properties.

## Actual checks

| Check | Actual outcome | Limit |
|---|---|---|
| C17 coordinate/transport fixture | PASS at all 3,276,800 coordinates | Integer and raw-bit copies, not GEMM/inference |
| Same fixture with ASan/UBSan/LSan | PASS | CPU bounds/lifetime only |
| Same coordinate header compiled as HIP/C++20 for gfx1151 | PASS, extracted ELF and no unresolved device symbols | Compilation only; no GPU execution |
| Independent panel-order oracle, exact inverse, source immutability and guards | PASS | All 65,536 raw half patterns, including special bit patterns; no floating arithmetic |
| Invalid coordinates/output pointers and one-bit corruption | Seven refusals and corruption detection pass | Fixed M10240/K320 scope only |
| gfx1151 native compile control | exit0 | No kernel execution |
| gfx1151 direct-to-LDS builtin | Expected exit1: missing `vmem-to-lds-load-insts` | Mechanism unavailable on this target/compiler |
| Separate gfx942 compile/disassembly control | exit0; actual `global_load_lds_dword` in extracted ELF | Compilation only; no gfx942 GPU run |
| Current address-cost model | PASS, source/profile hashes bound | Not a hardware bandwidth or occupancy measurement |

The direct-to-LDS alternative is excluded before kernel implementation.
[AMD's architecture table](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/cross-arch/direct-to-lds-builtins.html)
also excludes these builtins on RDNA3.5. The positive target control prevents a
malformed probe from masquerading as an architecture finding. The first two
probe signatures failed before that distinction was established. The third
compiled correctly, but its reader failed to unbundle the object; an exact
object-only replay fixes that reader without repeating compilation. All three
checker exit1 records, source versions and diagnostics remain preserved.

## Open implementation and qualification gates

- [x] Price the reached two-kernel scope and original operand sizes.
- [x] Check target legality with negative and positive compilation controls.
- [x] Implement shared C17/HIP-compatible integer panel coordinates.
- [x] Execute normal and sanitizer raw-bit, inverse, guard and refusal tests.
- [ ] Implement the private GPU packer and fetch variant in the shared bodies.
- [ ] Preserve native GPU bodies/metadata; audit complete target ISA and resources.
- [ ] Qualify full outputs, FP64 witnesses, changed inputs/graphs, tails and loaded images.
- [ ] Measure preparation plus complete consumers with both orders and all samples.
- [ ] If eligible, connect the shared C17 model owner and perform matched model tests.

The new header is unused by the production kernels. Earlier Q8-planar SSM,
HC half-stage and output-tile negatives remain scoped counterevidence, not
new pending runs. This design changes original-F16 HC weight layout at the
native geometry; it does not repeat their K stage or output-tile changes.
No default, AR/MTP route, GPU admission or future window is granted.

[Bound source/test/command receipt](../../../../../development/validation/qwen-hc-delivery-panel-intake-r642-2026-10-31.json).
[Latest actual model result](ATTENTION-WAVE-MODEL256K-R641.md).
