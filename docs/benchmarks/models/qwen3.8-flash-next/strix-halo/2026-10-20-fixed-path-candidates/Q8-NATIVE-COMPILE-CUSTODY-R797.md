<!-- SPDX-License-Identifier: MIT -->
# R797: original Q8 compiler command recovered; private recipe matched

The original `vector.hip.o` still exists under `build/q2-hc-recovery-r372b/`.
Its1507528bytes are identical to the member imported into selected R757:
`a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa`.
The selected archive SHA256 is
`05af46b251f86e4590f77205c4a3b2a376bd6493493755e248ef96d9595a39aa`.
No native numerical object is rebuilt in R797.

Read-only DWARF inspection identifies the original source/build directory,
and `.comment` identifies AMD clang22.0.0git revision
`f58b06dce1f9c15707c5f808fd002e18c2accf7e`. The original build's rule and
vector edge expand to command hash `84ab2eeedae0c2a7`, exactly matching its
preserved Ninja-v7 execution log. The exact string, argv, rules, source paths,
log row and metadata hashes are retained. Unlike R757's later configuration,
this connects the selected object to its original compiler command.

The retained object's filesystem mtime differs from the build-log mtime;
both values and `original_mtime_equal_to_log=false` are retained. Identity is
established by complete object equality plus debug/build metadata and command
hash consistency, not by asserting those timestamps match. The64-bit Ninja
hash is a build-log consistency check, not a cryptographic authenticity proof.

## Exact inherited options

The private CU recipe now imports all16original definitions and the12ordered
native option tokens:

```text
-include chrono -O2 -g -DNDEBUG -std=c++20 --offload-arch=gfx1151 -O3
-ffast-math -fno-finite-math-only -Wno-unused-command-line-argument -DWITH_GZFILEOP
```

Its device-mode axis is `-mcumode`; `-Wall -Wextra -Werror` are explicit
diagnostic-only additions. Source/include/output paths necessarily change
for the private directly composed original body. Existing composition hashes,
native imported object, full-array oracle and eventual emitted/loaded-image
checks remain required. No numerical operation or source body is changed.

A new bounded compile-database gate checks the configured candidate command
before Ninja compiles that candidate object. It requires the original custody
record by SHA256, all original definitions, the correct forced header,
floating-point flag order, effective optimization, gfx1151/C++20/CU mode,
exact source/include/output scope and the expected diagnostic flags. Missing
or additional code-generation options fail. The gate is an `OBJECT_DEPENDS`
dependency; actual CMake generation/Ninja dependency execution is not yet tested
on the HIP host. Compiler-identification probes during CMake configuration are
separate from this candidate-object dependency.

## Actually executed checks

- Normal and ASan/UBSan/LSan local C17 hash helpers reconstruct the original
  Ninja hash and reject four changed commands each. No compiler command from
  the log is executed; it is passed to a bounded string-hash helper.
- The source metadata parser rejects15malformed Ninja/rule/log fixtures.
  The private requested definition/option lists equal the recovered originals.
- The candidate command gate rejects28generated bad-command fixtures. Its
  standalone CLI returns0for the generated valid fixture and1for an unsafe
  floating-point command. These generated inputs are not actual CMake output.
- The first gate test exits1because its mutation does not actually swap the
  two options. The failed test source/log/exit remain; the corrected mutator
  computes both indices first and the complete test passes. A separate early
  read-only report-inspection `AttributeError` is also retained.
- Focused CTests are registered; direct commands above execute locally.
  Local CMake/CTest remain unavailable. No CTest execution is claimed.
- Final successful checks peak78.25C<98C. GPU visibility stays masked.

For Ninja's exact hash semantics, the primary
[v1.13.2 build-log implementation](https://github.com/ninja-build/ninja/blob/v1.13.2/src/build_log.cc)
uses rapidhash. Its unchanged11517byte BSD-2-Clause
[header](https://github.com/ninja-build/ninja/blob/v1.13.2/src/third_party/rapidhash/rapidhash.h)
is independently fetched, license retained, SHA256
`263b42cbe8d4093ee0b1b8b6beaf3c24652babbbabddadb71103af2c814b40df`.
It is an isolated CPU audit input, not an installed dependency or LIE product
library. The first-party thin hash wrapper and custody/gate tools are MIT.

## Remaining device acceptance

- [x] Original selected object/source/compiler/build-log custody recovered.
- [x] Requested candidate options matched to that original command.
- [x] Pre-compilation guard source and rejecting CPU fixtures.
- [ ] Actual CMake-generated command and Ninja dependency execution.
- [ ] Actual HIP candidate compile, emitted image/ABI/ISA and component link.
- [ ] Actual complete device arrays, graph changes, loaded images and timings.
- [ ] If beneficial, shared-core selection and fixed-protocol model measurement.

Mini R792 remains the only `.157` workload. At09:49:08UTC its original first
task has290agent turns and one run of178consecutive identical normalized
message/tool turns. It has no terminal task receipt yet. No causal attribution
to MTP, cache, template or kernel is inferred. Do not restart or change this
original Mini while preparing the separate Q8 hypothesis.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r797-q8-native-command-custody/`.
