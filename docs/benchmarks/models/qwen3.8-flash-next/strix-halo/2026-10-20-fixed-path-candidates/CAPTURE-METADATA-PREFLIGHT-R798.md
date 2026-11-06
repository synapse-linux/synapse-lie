<!-- SPDX-License-Identifier: MIT -->
# R798: metadata-only qualification must not capture loaded images

The shared qualification `capture-loaded-main.cpp` previously called the
image collector after a successful `--build-info` if a capture directory was
inherited. With valid expected-image files, that attempted HSA loader queries
and created image evidence for a metadata-only command. An unset directory
avoided the path; this is not evidence that earlier real preflights activated
it or that a GPU was used.

The real wrapper and existing typed mock-loader test reproduce the defect:
the original wrapper reaches the new no-query assertion and exits SIGABRT/-6.
Original source, command, output and exit are retained. All fake ELF files are
owned temporary host fixtures, not actual GPU images or numerical evidence.

The wrapper now recognizes the exact `--build-info` invocation, calls the
original client main once and returns its actual result before any capture
lookup. Client exits0and9are preserved, with no loader queries or output image
files, even with inherited valid capture inputs and failed-workload capture
enabled. Numerical/workload commands retain their original image checks and
failure propagation. No client, kernel, numerical contract or model default
is changed.

## Actual verification

The existing host fixture is reused, not replaced by a second collector. It
still checks native-only/two/three-image scopes, missing roles, aliases,
invalid storage, file guards and wrapper lifetime/result handling. The new
cases cover metadata separately. Four actual C++20 host compilations and
four executions pass:

| Capture policy | Normal | ASan/UBSan/LSan |
| --- | --- | --- |
| Default, failed client exits untouched | PASS | PASS |
| Capture failed qualification, original failure preserved | PASS | PASS |

Every build uses hash-verified existing SDK headers and typed mock HSA
functions. ELF inspection confirms no linked HIP/HSA runtime and no HIP
fatbin in the four host executables. No preload, real loader, GPU API,
original weights, model inference or numerical kernel is exercised. Final
retained CPU peak84.25C<98C. The failed reproduction's temporary directory is
removed only from its own printed receipt; successful fixtures clean their
own directories.

Four standalone focused CTests are registered for the same source/policies.
Local CMake/CTest remain absent, so actual direct execution is claimed; CTest
execution and a real HIP-linked component are not. Real GPU qualification
still needs actual emitted/loaded code, complete arrays/graphs and timings.

This changes a private qualification wrapper. Original Mini R792 keeps its
already-running server, harness, prompts and settings. At10:26:32UTC the same
keeper/server and runner02are live. Task1has its original reward0/timeout,
and task2fix-ocaml-gc is still active. This fix does not resolve or attribute
the Mini task repetition.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r798-capture-metadata-preflight/`.
