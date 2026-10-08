<!-- SPDX-License-Identifier: MIT -->
# Pinned compiler source reference

These seven files are copied verbatim from official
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
