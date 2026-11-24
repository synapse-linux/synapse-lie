<!-- SPDX-License-Identifier: MIT -->
# Generic Q8 bounded build inputs and driver: R800

R800 completes the local build capsule for the R795–R799 generic-Q8 CU
experiment. It does not execute HIP compilation, link the real HIP runtime,
qualify device arrays or report a performance gain. The selected native object
and original Q8_0/Q8_1/F32 arithmetic stay unchanged. R792 Mini is still the
only admitted `.157` workload.

The final package is
`evidence/q2-ar-prefill-recovery-20261019/r800-q8-generic-cu-build-preparation/package-r2/workspace.tar.gz`:

- SHA256 `db334769a75a8a2e2d75f0b32e1174cf7d056ed37c5eee3d230cd79f353aeed2`.
- 662535 compressed bytes; 78 files / 3338213 expanded bytes.
- Source headers, three standalone CMake recipes, existing numerical/review
  fixtures and notices, original native compiler custody, unchanged native
  object and whole image. No model payload, trajectory, dependency installation
  or SDK copy is included.
- Source-input hashes and archive inventory are verified after unpacking with
  the existing R790 safe unpacker. The final driver-only revision changes just
  two Python sources and their two manifest/contract files; numerical and host
  inputs remain byte-identical to the locally compiled capsule.

## Prepared build sequence

`tools/qualification/q8-generic-cu-build.py` requires GPU visibility masks and
the hashed source/native contract. It is an internal driver for the existing
owned build-window coordinator, not a launcher or an admission mechanism.

1. Validate every input, original native object/image pins and installed SDK
   tool pins. Record actual tool identities.
2. Configure the private CU/WGP project, check actual compile-database rows
   and query each Ninja object for its direct compiler-contract dependency.
   An order-only dependency or a validation is insufficient. The text reader
   follows the distinct input/validation sections in
   [Ninja v1.13.2 ToolQuery](https://github.com/ninja-build/ninja/blob/v1.13.2/src/ninja.cc#L378-L437).
3. Compile the two private numerical objects and run the 12 named host CTests.
   Require the actual byte-level WGP extraction/CU audit before linking.
4. Import the unchanged native object and audited CU object into the component.
   Compile its two C17 and two host C++20 files, inspect actual link commands
   and require exactly the native/CU embedded images. The sentinel is excluded.
5. Run masked `--build-info` with valid inherited capture inputs; require the
   expected metadata and no capture files. Build the independent archive reader
   and require its four named host CTests, including sanitizer processes.
6. Recheck all inputs and emit the build receipt. Preserve each actual command
   exit, spawn failure and timeout; stop on the first failure. Runtime arrays,
   graph/loaded-image custody and timing remain separate unexecuted work.

The component client and capture wrapper contain host API calls and no device
kernel declaration. Their recipe now uses C++20 with explicit HIP/HSA runtime
libraries instead of an extra HIP translation. Only the two private numerical
sources need device compilation; no selected control is rebuilt. Actual CMake
generation, dependency queries, link and the proposed 16 CTests remain unrun.

## Actual local verification

- Five CPU driver test methods pass, including real owned subprocess exit7,
  spawn failure and timeout preservation, safe paths, query dependency kinds
  and strict JUnit fixture coverage. JUnit fixtures are not actual CTest runs.
- The final unpacked capsule passes its input check; nine changed-contract/
  source variants are refused. Every current packaged production source hash
  still matches.
- Four real host C++20 objects compile against the retained 43-header SDK
  snapshot: client/wrapper in normal and ASan/UBSan instrumentation modes.
  All are x86-64 objects without a HIP fatbin; they are not linked or executed.
  No new sanitizer-runtime or GPU qualification is inferred from compilation.
- Two actual C17 planner objects compile. Their symbol definitions resolve all
  ten `lie_` imports of the retained native object. HIP-runtime linking is still
  pending. All temporary object files are removed.
- The unchanged host-object proof is reused for the final Python-only package
  revision rather than recompiling it. Source/SDK hashes bind that reuse.

The initial ELF check mistakenly scanned a diagnostic ELF-magic string in a
host object as an embedded code object. Its actual exit1, original script and
logs are retained. The corrected check inspects real ELF headers/sections; it
does not relax the device-image parser. The final query reader also refuses
guard files found only in Ninja's validation section. Local peak across the
preparation is 77.5 C, below the 98 C local bound.

## Remaining work

- [x] Prepare owned coordinator/reviewer and post-Mini transition: [R801](Q8-GENERIC-CU-BUILD-METHOD-R801.md).
- [x] Complete source/header/native input capsule and actual readback.
- [x] Prepare fail-on-error command driver and object-bound link sequence.
- [x] Verify host C++/C17 compilation, SDK custody and driver negative controls.
- [ ] Original Mini collection/review/strong closure/release/external verification.
- [ ] Fresh bounded build admission; actual private HIP and 16 named CTests.
- [ ] Actual WGP extraction neutrality and native/CU link/image audit.
- [ ] Fresh operator admission; complete R795/R796 arrays, graphs and loaded images.
- [ ] Matched eager/graph AB/BA timing, followed by model qualification if warranted.

No new admission plan is frozen against the still-active Mini, and no future
window is granted. At11:38:09UTC its original keeper/server/runner8 are live:
7/19terminal tasks,4passes; cobol-modernization has reward0 without exception,
and regex-log is active. Original task code and settings remain unchanged.

Evidence: `checks-r2/actual-preparation-check.json` and
`package-r2/final-package-check.json` in the R800 directory, plus original failed
check and thermal logs. Full archives, copied inputs and build artifacts remain
local; Git retains compact recipes, hashes and actual text results.
