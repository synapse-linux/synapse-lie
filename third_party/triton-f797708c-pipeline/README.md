<!-- SPDX-License-Identifier: MIT -->
# Pinned compiler source reference

These twenty files are copied verbatim from official
[Triton commit f797708c0626e5f9840ca5b0a98790e2c7cb09ad](https://github.com/triton-lang/triton/commit/f797708c0626e5f9840ca5b0a98790e2c7cb09ad),
the upstream v3.7.1 release. `provenance.json` records each original URL, byte
length and SHA-256, including the retained MIT LICENSE. No compiler, binary,
Python package or SDK is installed, linked, built or executed from this copy.

The qualified original stack records `3.7.1+gitf797708c.nv26.7`. Matching the
upstream commit identifies a source reference; it does not establish that the
NVIDIA wheel has no additional transforms or that its generated router matches
the independently compiled CUDA port. Those acceptance gates remain deferred.

`AccelerateMatmul.cpp` supplies SM121 MMAv2 selection and warp-grid heuristics.
`LinearLayoutConversions.cpp` supplies the MMAv2 N-first warp order.
`AssignLatencies.cpp`, `ScheduleLoops.cpp` and `LowerLoops.cpp` supply direct
load latency, reverse-stage clusters, cyclic shared allocation and per-operand
async copies. `SoftwarePipeliner.cpp` identifies expansion and post-expansion
wait optimization. Native translation and outstanding generated-layout gates
are recorded in [the router contract](../../docs/CUDA-ROUTER-PIPELINE.md).

`TritonGPUAttrDefs.td` supplies direct BF16 kWidth and shared-swizzle builders.
`PipeliningUtility.cpp` and transform `Utility.cpp` select the compatible dot
shared encoding. NVIDIA `ConvertLayoutOpToLLVM.cpp` exposes matrix-load layout
lowering; `DotOpToLLVM/MMAv2.cpp` supplies operand register packing and ordered
MMA calls. These five files extend the original seven-file source reference;
their exact retained identities are appended to `provenance.json`. The generic
LLVM utility read during investigation was not retained because it was unused.

Eight later math references trace tl.sin/tl.cos and the compiler boundary:
`python/triton/language/math.py`, `python/src/ir.cc`, `python/src/llvm.cc`,
the common elementwise CPP/base header, NVIDIA elementwise CPP, NVIDIA
TritonGPUToLLVM CPP and NVIDIA `backend/compiler.py`. They preserve source
attributes and identify the libdevice/reflect and later LLVM boundaries.
Their exact identities are appended to the same provenance list. The declared
LLVM pin is independently referenced under `../llvm-1f126a6d-nvptx/`; no LLVM
or compiler implementation is part of the engine build. See the
[shared rotary source scope](../../docs/CUDA-ROPE-SOURCE.md).
