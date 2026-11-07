<!-- SPDX-License-Identifier: MIT -->
# SSM weight-policy build and fixture-link procedure: R880

The private R878 candidate and R879 verifier now have one build procedure,
`tools/qualification/ssm-weight-stream-build.py`. Seven CPU method tests pass.
**The actual CMake/HIP build, client link, GPU qualification and timing have not
run.** No source package, GPU admission or future reservation is created here.
The original Mini and queued normal Q8 delivery keep their established order.

## One bounded build path

Run the procedure only inside a separately admitted, GPU-masked owned build
keeper. It neither stages files nor acquires ownership. All three GPU-visibility
variables must already equal `-1`. The future sequence is:

1. Verify frozen source bytes and imported native object/image/archives. Reject
   path escapes, symlinks, malformed identities, missing code inputs and GGUF
   data in a code-artifact slot before invoking a compiler.
2. Build the R879 private project: two numerical HIP compilations, one SLC
   candidate and one unlinked aux0 extraction control. Keep the imported native
   numerical archive unchanged. Verify the actual eight-unit compile manifest,
   including each C17/C++20 host source once in normal and once in sanitizer
   mode, assertions enabled and explicit gfx1151/WGP numerical flags.
3. Require the four actual private CTest cases to run and succeed, plus the
   original numerical-oracle control process. Missing, duplicate, failed or
   skipped JUnit cases refuse the procedure.
4. Run the complete R879 WGP/sentinel/descriptor/cache-policy intake. This
   compares actual full functions and images before linking any GPU fixture.
5. Link the complete fixture from the exact candidate object and imported
   native/matrix archives. Pass the hash-pinned intake and all four actual
   function symbols to the R879 component project. Its two C++ units use the
   HIP frontend with strict host-oracle arithmetic flags; neither defines a
   numerical GPU kernel. They are counted separately from the two numerical
   HIP compilations. No fixture command is executed during this build.
6. Inventory all embedded images. Require the exact native/candidate targets
   once each and forbid the unlinked extraction-control image. Other imported
   images are enumerated, not claimed individually qualified. Actually loaded
   images and numerical GPU outputs remain a later mandatory scope.

Every command's actual exit is journaled. Stop at its first nonzero status;
a timeout has unknown actual child exit and wrapper status124, never an
invented successful exit. The owning keeper still must retire its complete
process group before release. Inputs are reverified before a final build
receipt can be written. The procedure does not execute a model or promote a
normal default. Existing source hashing and strict CTest record checks are
reused from the exact closed R812 helper; records are not renamed to make an
old build appear to be a new one.

## Executed method checks

The seven actual CPU tests exercise compile source/target/mode/flag rejection,
input custody, incomplete/failed/skipped JUnit records, missing/duplicate target
images, accidental control linkage, GPU-visibility refusal and stop-on-first-
failure behavior. Compile commands, JUnit rows and image bytes in those tests
are deliberately synthetic and are **not** an actual HIP build or HSA image.
Three tiny real CPU children establish exit0, exit7 and an owned timeout;
no compiler is simulated as a successful real build.

Two coverage corrections are retained with their earlier sources and successful
CPU statuses. The path/digest cases now restore a valid contract first, preventing
an unrelated earlier malformed contract from causing their failure. The compile
census now rejects a second normal compilation substituted for a sanitizer
compilation, even if filename totals remain correct. No qualified GPU evidence
or numerical oracle is altered. Final method/wrapper exit0; CPU peak50.25C
under the98C local guard. CMake/CTest/HIP and model/GPU commands remain unexecuted.

Evidence:
`evidence/q2-ar-prefill-recovery-20261019/r880-ssm-weight-stream-build-method/`.
The method record binds current source hashes and the preserved original helper.

## Remaining work

- [x] R878 private numerical source and helper-only compiler checks.
- [x] R879 complete qualifier, unlinked control and full-intake source binding.
- [x] R880 build/link procedure and CPU method checks.
- [ ] Prepare exact source/artifact custody; freeze a real masked build against
      the actual released predecessor after the current Mini and queued Q8 work.
- [ ] Execute the full HIP build, actual CTests, complete static intake and
      client link; collect/review and externally retire that owned scope.
- [ ] Separately qualify actual loaded images, complete GPU arrays/FP64/guards
      and changed-input graphs; then measure every complete-operator timing pair.
- [ ] Only a measured accepted gain can lead to normal prefill integration and
      canonical PP2048/TG128/context/MTP regression checks.

At22:49:30UTC Mini R871 has12/19complete,9PASS/3FAIL, task13 live. `mailman`
passes in1977.642561s native whole-task time; `sqlite-with-gcov` passes in
403.470394s; `sparql-university` has reward0 without an exception in394.235092s.
Reasoning tokens are0 in these completed tasks. This is a partial behavioral
result, not a final score, a canonical throughput comparison or an isolated
MTP/kernel gain. R871's original keeper/server remain live; R874's34source/two
package pins still match, and no normal-build plan exists.
