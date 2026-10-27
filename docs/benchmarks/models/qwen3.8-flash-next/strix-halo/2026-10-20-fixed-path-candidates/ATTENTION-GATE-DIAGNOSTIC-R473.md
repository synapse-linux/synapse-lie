<!-- SPDX-License-Identifier: MIT -->
# Attention literal-gate failure: complete saved pair — R473

R473 is a failed synthetic qualification, not a model-throughput result.
The selected normal R467 build and paused MTP remain unchanged. No timing
sample or original-model inference ran in this window.

## Observed execution and retirement

The frozen seven-case qualifier uses the R472 host diagnostic and unchanged
R459 numerical object. It admitted at2026-10-27T19:14:28.509553UTC, supervisor
127360/start52963714. Both first1024-row native/private graph nodes pass their
exact symbols,12arguments/160bytes,72-byte nested descriptor,grid8x52x1 and
block256. The first full array pair is now saved before the unchanged literal
assertion refuses. The other13planned pairs did not execute.

Driver/fixture exit1, driver elapsed3.202568s. All22collected artifact hashes
verify. Complete loaded images equal the frozen1813912-byte expected image:
`0e36d3af7adf1975947e5f8580d5d66bade71aa376233080821a3f676ce55cd5`.
Both native/private symbols are in this same image. All saved native/private
Q/gate/K/V arrays are bit-identical, including the full guards and untouched
KV prefix/tail. This establishes the first pair only, not full qualification.

Strong `f50df65f5f1c9fc2bfc19aca00bde568a706082ce978eaff5ebe1315097eaed5`;
release `9ded72e94490f31bc704f30524527ff1fd689cf53013c8cf804eb9b0a867fe57`
at19:14:29.960434UTC. Both retain passed=false. Independent retirement passes
two empty owned PID/start/group/KFD scans, exact boot/model metadata and release
registry tail. Leases=[]/owner-waived-five-fds; no waived lock was operated.

## Whole-pair numerical diagnosis

The reference is independent C17 decoding of generated original-format Q8_0
and F16 payloads, not another execution of either GPU arm. Literal-reference
SHA is`c4de97febd6f565c4c44009ba01cfcd34f523a7d61fb230620d2cd908d736337`.

| Saved comparison | Values | Different bits | Maximum absolute difference |
|---|---:|---:|---:|
| Native versus private, all arrays | Every saved word | 0 | 0 |
| Gate versus literal raw dot | 6291456 | 754330 | 1.4901161193847656e-8 |
| V versus literal dot rounded to F16 | 524288 | 5462 | 3.0517578125e-5 |

The first gate witness is projection head1/token0/column1:
integer24566/524288 gives0.046855926513671875, whereas both GPU arms give
0.046855922788381577, one F32 ULP lower. This first witness is not a bound
on all ULP errors. Cancellation gives large relative/ULP distances near zero:
all342exact-zero gate references have a6.984919309616089e-10 residual.
The complete signed ULP histogram is retained, rather than hidden behind the
first witness or a relative-only tolerance.

All5462V discrepancies occur at exact F16 rounding midpoints; none occurs
away from a midpoint. Each changes the rounded output by one adjacent F16
value. This describes where rounding differs, not why the preceding raw
arithmetic differs. Query/key FP64 maximum errors are0.00014736673128201705
and0.000985772715883293; these remain mathematical diagnostics, not accepted
quality bounds. Repeated token classes produce identical gate bits.

The previous exact-sum argument proves a property of ideal F32 operations on
the selected integer grid. It does not establish that the actual WMMA path
implements those operations at every internal stage. AMD documents F16 inputs,
F32 accumulators, internal DOT operations and nearest-even WMMA rounding;
that documentation alone does not identify this observed discrepancy's cause.
[AMD RDNA3 ISA, section7.9](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content).

## Next discriminator, not a relaxed acceptance gate

R474 prepares a separate three-kernel synthetic probe: the exact production
Q8 reconstruction exported in full; a single16x16WMMA chain with all160K16
accumulators saved; and an explicit scalar GPU F32-FMA control over identical
operands. It targets the first witness's rows256..271 and three input classes.
Its independent reader decodes actual payloads and checks all scalar controls;
finite WMMA differences are reported as diagnostics, not numerical acceptance.
Nine malformed/wrong-control CPU payloads refuse; an injected finite WMMA error
stays visible. Local GPU-masked build/preflight and complete image extraction
pass. CPU fixtures do not establish actual GPU arithmetic or model performance.

R475 prepares the single180sprobe/600sbounded window against this failed-but-
retired R473 predecessor.75scope/transport/exit refusals and17fresh-state
refusals pass, with20ownership functions/main unchanged and six real staged
files. An initial hardcoded print of eight files is preserved; the actual
JSON/transport checked six, and the corrected print/method are rerun.
Admission, actual arrays, independent replay and retirement are still required.
No native scalar replacement, numerical tolerance relaxation, product default,
model mutation or speed claim follows from this preparation.

Local evidence:`evidence/q2-ar-prefill-recovery-20261019/r473-attention-gate-diagnostic/`
contains the complete failed pair,images/receipts,`failed-pair-analysis.json`
and`rounding-analysis.json`. R474/R475 preparation lives beside that directory.
