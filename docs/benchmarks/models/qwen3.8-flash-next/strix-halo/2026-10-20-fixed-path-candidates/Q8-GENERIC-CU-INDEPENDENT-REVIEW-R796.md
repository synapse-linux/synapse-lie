<!-- SPDX-License-Identifier: MIT -->
# R796: independent generic-Q8 archive, graph and timing review

R806 current update: actual GPU arrays,21graphs/27changed-input replays,loaded
native/CU images and168timings now pass;29hashes,independent remote review and
complete saved local CPU replay agree. Results are mixed;four positive
shape/route cells are retained,global CU/model promotion is not made.
[Full measured table and selective follow-ups](Q8-GENERIC-CU-OPERATOR-PREPARATION-R795.md).
Earlier pending statements below preserve their historical preparation scope.


Current update: [R805 actual build and independent review](Q8-GENERIC-CU-BUILD-METHOD-R801.md)
now pass:two private HIP objects,16CTests,exact native/WGP/CU instruction/resource
invariants,linked native/CU images and243verified artifacts. Actual GPU arrays,
graphs,loaded-image custody and matched operator timings remain open. Earlier
preparation observations below retain their original scope.


R795's intended operator evidence now has an independent bounded reader.
This closes a source/CPU preparation item. It does not qualify the candidate
GPU kernel or change the selected R757 model path.

The C17 reader fixes all594record identities, shapes, kinds, strides, patterns,
banks, reference IDs and array sizes before allocation or payload reads. It
compares every native/candidate output and guard, regenerates all admitted
synthetic operands including guards, unused sums and padding, and checks all
204408logical numerical rows with the encoded FP64 witness. All504timed
complete-output pairs must equal the corresponding saved bank reference.
Allocation bounds come from the frozen shape table, never an archive header.

The gzip layer uses strict single-member `inflate()` processing. The installed
zlib API documents that `gzread()` ignores trailing garbage and automatically
reads concatenated members; neither behavior is accepted here. Missing CRC or
trailer, corruption, a second member and extra compressed/uncompressed bytes
are rejected. Incomplete/zero-case archives cannot pass.

The Python layer checks all400transcript records:90numerical records,
54bank bindings,54actual-node descriptions,33edges,168timing rounds and the
terminal completion record. Each node has the exact eight arguments, symbol,
grid/block and zero dynamic LDS. Full retained allocation arenas must be
disjoint across banks, arms and shapes; the two arms must reuse their intended
read-only operands. Timing checks preserve all14rounds per cell, mark only the
first two as warmup, require alternating AB/BA,24conditioning calls and96timed
calls per arm. Both order strata and slower cells remain visible. Invalid,
nonfinite, overflowing or underflowed timing summaries fail.

## Actual CPU checks

- Four strict C17 normal/sanitized compilations pass. The final retained
  harness runs38top-level commands; ASan/UBSan/LSan remain enabled.
- Each C mode accepts the complete CPU-generated archive:594array pairs,
  90numerical/reference pairs,204408FP64rows and504timed pairs.
- Each C mode rejects7128header mutations and18888full-output mutations;
  eight isolated gzip framing cases have their expected results.
- Nine corrupted archives fail in both modes, including equal-but-wrong
  FP64 outputs, one-bit differences, guards, immutable operands/unused sums,
  padded input, a changed timed bank output and a missing complete array.
- The transcript checker rejects42mutants, including address aliasing,
  argument/geometry/edge faults, duplicate JSON fields, missing completion,
  timing/order/type faults and extreme arithmetic. All12synthetic slower cells
  remain in the positive review.
- Maximum retained final test temperature80.375C<98C; GPU visibility masked.
  Standalone focused CTests are registered, but local CMake/CTest executables
  are absent. The actual direct commands above passed; no CTest execution is
  claimed and no tool installation was performed.

Synthetic fixture outputs are scalar FP64 results rounded to F32. They test the
reader, not a native/candidate device implementation. Both review layers retain
`GPU_origin_verified=false`; actual build/loaded-image identities, complete
device outputs, command exit codes, inventories and retirement must be checked
by the eventual frozen GPU window. Passing these CPU fixtures cannot admit a
kernel, model path or speed claim.

## Remaining build and device work

The private renamed identifier has25characters. The component build now
requires that exact mangling length, and actual host `c++filt` decodes the
expected native/candidate eight-argument signatures. This does not establish
that a HIP compiler emitted or loaded either candidate symbol.

R757's configured native-vector command and Ninja entry have been recovered
with exact file hashes. They include the original definitions and
`-O2 -g -DNDEBUG -std=c++20 --offload-arch=gfx1151 -O3 -ffast-math
-fno-finite-math-only -Wno-unused-command-line-argument -DWITH_GZFILEOP`.
R757 intentionally reuses its native numerical object, so those configured
commands alone do not prove the retained object's original executed compiler
command. That provenance chain remains open. Do not label the current private
build recipe a verified one-axis comparison until it is resolved.

- [x] Independent full-array/header/gzip reviewer and rejecting controls.
- [x] Independent graph/argument/timing reviewer and rejecting controls.
- [x] Original native executed compiler/flag custody and requested recipe:
  [R797 recovery](Q8-NATIVE-COMPILE-CUSTODY-R797.md).
- [ ] Actual generated candidate command and pre-compilation Ninja dependency.
- [ ] Actual HIP compile/link and emitted/loaded image, ABI and ISA checks.
- [ ] Actual GPU numerical arrays, graph replays and operator timings.
- [ ] If beneficial, shared-core selection and matched normal-model measurement.

Original Mini R792 is still the only `.157` GPU workload. No new window,
reservation, model inference or default change is introduced by R796.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r796-q8-generic-cu-independent-review/`.
