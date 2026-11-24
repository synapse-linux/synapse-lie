<!-- SPDX-License-Identifier: MIT -->
# Private reference top-k row observer

This C17 qualification observer forwards the pinned backend's top-k operation
once, then copies its last score row and selected-ID row. It does not change
the scores, indices, graph callback or numerical kernel. It adds device drains
and file writes, so it provides no throughput evidence or timing invariance.

The supported ABI is the recorded Linux LP64 `ggml_cuda_op_top_k(context&, dst*)`
entry. Its exact shared-library relocation, GGML headers and
`GGML_HIP_GRAPHS=OFF` build setting must be verified before use. The test backend
is loaded globally only in the opt-in observer fixture, so `RTLD_NEXT` can reach
the original entry. Normal top-k repeatability qualification keeps its local
registry loading policy.

Observation is limited to `indexer_score_tokens-3`, `-7`, ..., `-47`, at most
192 calls, 32,768 score columns, 2,048 query rows and 2,051 selected IDs. The
output is a private directory named by `LIE_QUAL_TOPK_ROWS_DIR`; files are
created exclusively with mode 0600. A final receipt and independent saved-byte
review are required. A failed observer does not repair or replace original
results; its enclosing qualification must fail. Pending GPU copies are drained
before host storage can be reclaimed.

Build the HOST contract with `GGML_SOURCE` pointing to the pinned reference's
`ggml` directory. `LIE_SANITIZERS=ON` enables ASan/UBSan and default LSan. The
contract covers malformed geometry, bounds, host-buffer refusal, device-copy
failures, draining, original-call forwarding and private-file transport.
The Python review checks IDs against an independently sorted score cutoff.
These HOST fixtures are not model or GPU qualification.

Before capturing a model prefix, run the opt-in synthetic observer fixture and
compare every observed row byte-for-byte with the original client's saved
input/output. The model observation is a separate scope. Arbitrary choices
between equal cutoff scores are permitted by the top-k contract; changing
membership does not by itself establish a quality defect or its cause.
