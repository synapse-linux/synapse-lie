<!-- SPDX-License-Identifier: MIT -->
# Reference BLAS observation contract

This private C17 diagnostic wraps the existing reference client's decode call.
It arms the existing ABI-qualified BLAS observer around the first full 2048-token
batch, forwards each accepted decode exactly once and records the actual API
arguments in a separate receipt. It does not install a graph callback, copy GPU
operands, change numerical parameters or implement a model forward.

The context wrapper requires both graph-callback fields to be null. The native
qualification must still verify identical control logits, complete finite rows,
actual loaded library hashes and actual BLAS precision. A successful HOST fixture
or an environment option is not numerical qualification. Backend agreement is
not an accuracy oracle. These tools are not linked into the production engine.

Run focused CPU contracts, with assertions enabled:

```sh
cmake -S tools/qualification/reference_blas_forward -B build/reference-blas-forward
cmake --build build/reference-blas-forward
ctest --test-dir build/reference-blas-forward --output-on-failure
```

Repeat in a separate build with `-DLIE_SANITIZERS=ON`. ASan/UBSan retain default
LeakSanitizer. Tests stub observation and forwarding; they never invoke BLAS,
GPU execution or model loading. If CMake/CTest is unavailable, direct compiler
execution of the same test is separate evidence and must not be called CTest.

Failures are sticky. Missing/duplicate first batches, reentry, counter overflow,
null callbacks and observer failure reject the diagnostic. The real nonzero
decode result is returned unchanged; a successful decode followed by failed
observation is retained separately and does not become a successful diagnostic.

## Fixed prompt-tail row transport

`reference-blas-tail-logits.c` is a separate private client for the retained
31,184-token input, with no generated prefix. It preserves the complete original
graph and BLAS arguments. It copies the last input and output columns of the
existing F32 HC-down calls on the handle's own stream. It performs no neural
arithmetic on the host and does not link into a production target.

The final 464-row batch contains 95 such calls: two per layer for layers 0–46,
then the final attention HC. The pinned reference gathers the requested output
row before the last FFN HC and vocabulary HC; their singleton paths are excluded.
This is a source-bound expectation, not a generic architecture assumption.

The C17 transport fixture checks partial/full/singleton row offsets, forwarding
and error preservation, reentry, overflow, unsupported layouts, bounded counts,
copy/write failures and failed-drain buffer retention. Active or invalidated HIP
stream capture is refused before copying. Missing calls or extra matching calls
fail the diagnostic. These CPU tests establish transport behavior only.

Admission must separately pin the client, original input, runtime and reference
libraries. The saved full final logit row must remain bit-identical to the
unobserved reference before the captured internal rows can be used. Graph
callback observations which failed that invariant remain invalid. Passing this
gate would qualify an observation method, not model accuracy or task quality.

R1221 collected all 190 rows but failed the historical final-logit invariant.
R1222 then ran the exact original saved F32 reference twice without this new
operand observer; those rows also differ from each other. The probe is therefore
unqualified, while its causal contribution to the mismatch is unresolved.
Preserve both failed reviews. Establish reference repeatability before using
these operands for paired numerical attribution; HOST transport passes do not
waive that prerequisite.
