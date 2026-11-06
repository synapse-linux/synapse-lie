<!-- SPDX-License-Identifier: MIT -->
# R788: MTP transient matrix-view identity correction, CPU validated

Original Mini R787 stopped after one failed task receipt. The LIE worker
reported `Qwen reached matrix launcher disagrees with admitted catalog`,
then returned503 and exited1. This is a backend failure, not a completed
Core-19 quality score. All299artifacts and independent retirement verify.
No unchanged retry or Mini/Harbor/task/prompt/verifier patch is applied.

The retained executor's MTP cache-only branch copies `l.attn_qkv`, advances
the weight pointer to K/V and changes the row count, while inheriting the
complete QKV tensor's immutable catalog indices. The C17 observer correctly
rejects that identity/shape mismatch. The CPU reproduction uses the actual
observer and transitional observation scope: full13312-row QKV descriptor,
1024-row slice, same K2560. The stale copy fails and refuses its snapshot.
This demonstrates a real source defect; the generic production error alone
does not identify every failed launch, so runtime cause confirmation remains
pending until the corrected artifact is exercised on the model.

`lie_gufo::unbound_matrix_view` copies the borrowed numerical descriptor and
invalidates only inherited catalog/mirror identities. It uses the existing
explicit out-of-catalog sentinel already used by transient draft prefix/table
views. All three consumers now share it. The parent data, dimensions, index
binding and mirror remain intact. The slice still goes through the original
C17 dense-shape policy and original numerical launcher. Parent wrong-shape
and wrong-route failures are still fatal; the observer is not disabled or
weakened. Transient views are explicitly outside the immutable full-matrix
catalog, so its counters do not claim to count these sliced operations.

Numerical pointers, encoded values, row offsets/counts, arithmetic, kernels,
precision, MTP proposal policy, KV state and sampler are unchanged. The exact
retained canonical executor is transformed at three view-construction sites;
the source proof records both hashes. Complete public recipe composition,
host build/frontend links, unchanged GPU-image audit, actual model behavior
and a new original Mini scope are still open. CPU tests do not close them.

The existing scope test now reproduces the stale descriptor and verifies
corrected copy identity, unchanged parent mirror, strict parent accounting,
and rejection of a malformed bound parent. Actual C17/C++20 normal and
ASan/UBSan/LSan programs pass, alongside the existing nested/thread-local/
exception-unwind scope checks. Local CMake/CTest and HIP are unavailable;
no execution of those tools is claimed. Their focused CTests belong to the
next bounded build scope. No new .157 job is admitted by this document.

R787 also records22consecutive identical agent message+tool turns at
steps22..43, despite zero within-response token-loop episodes. That is a
separate semantic repetition diagnostic and is not claimed fixed by the
matrix-view correction. Original task wall time655.043695s, core phase
PP526.807923/TG48.937871tok/s,5652drafted/5070accepted MTP tokens,zero
reasoning remain raw task observations, not a matched speed comparison.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r788-mtp-matrix-view-recovery/`
and `evidence/halo-q2-mini-nothink-mtp-20261106-r787/`.

Follow-up: R790 now passes the actual public composition, four normal and
sanitized CTests, three frontend links and all 39 unchanged GPU images.
R792 passes real MTP/no-thinking/prefix-cache admission and starts original
Mini task 1. The build and application gates above are no longer pending;
the final task score and reproduction of the former internal failure path
remain open. [Actual build and active Mini receipts](MINI-NOTHINK-MTP-R792.md).
