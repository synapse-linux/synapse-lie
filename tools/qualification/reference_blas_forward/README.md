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
