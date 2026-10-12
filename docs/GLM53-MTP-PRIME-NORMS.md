<!-- SPDX-License-Identifier: MIT -->
# GLM predictor batch priming normalization

`LIE_GLM53_MTP_PRIME_NORMS` is an opt-in experiment, OFF by default. It
requires MTP admission and changes only the predictor's batched priming path.
The target-model prefill and ordinary autoregressive decode paths are
unchanged.

The single-token predictor step normalizes the token embedding with
`NEXTN_ENORM` and the input hidden state with `NEXTN_HNORM` before
concatenating them for `NEXTN_EH_PROJ`. Before this change, batched priming
computed the normalized embedding but concatenated the raw embedding and raw
hidden state. The selected path now concatenates the normalized embedding and
an in-place normalized hidden state. The existing batched RMS operation allows
in-place input/output, uses the same 4096-element width and `1e-5` epsilon,
and the hidden-state buffer is not read again after the projection.

This asymmetry could affect predictor DSA state when a prompt is primed or an
accepted prefix is replayed. Whether the correction improves draft acceptance,
generation rate or output remains unmeasured. It is independent of the
first-tail history experiment, which regressed decode by 11.468% at 16K and
remains OFF.

The selected HIP benchmark executable compiles locally with devices masked.
Session-lifetime, executor-contract and batch-graph CTests pass 3/3 in Debug
and 3/3 with ASan/UBSan (`ASAN_OPTIONS=detect_leaks=0`). These CPU/fake-GPU
checks cannot validate original-weight numerical behavior or performance.
The Release ON/OFF `synapse-lie-bench` binaries have identical CMake options
apart from this switch; their hashes and local command exits are retained in
the [build receipt](../config/glm53-mtp-prime-norms-build-20261012.json).
The next qualification is a matched original-Q2 MTP ON/OFF comparison on
`.157`, using identical physical token IDs and no concurrent GPU owner.

The first original-model 16K attempt admitted correctly, but the first
candidate request exited 1 before emitting a sample: `Invalid GLM batched
concatenation buffers`. The optional FLAT/HC2 buffer alias can make `GB_HC0`
refer to the concatenation output after the host residual-buffer swaps. The
normalization path now stores the embedding in independent `GB_NORM`; this
workspace is already live for the following predictor attention normalization.
The baseline branch retains its original buffer use. The failed window is
resource-closed and supplies no PP/TG result. The corrected Release candidate
has been rebuilt locally; a new coordinated GPU comparison is required.
[Corrected build receipt](../config/glm53-mtp-prime-norms-r2-build-20261012.json).

The corrected 16K original-Q2 MTP C1 comparison completed four requests in
candidate/control/control/candidate order, with identical physical prompt
IDs, chunk2048, TG128, draft3 and cache OFF. Independent review passed. The
candidate averaged 5.819 decode t/s versus 6.103 control (−4.652%) and
415.701 prefill t/s versus 417.719 control (−0.483%). It accepted 54 of 221
drafts and needed 74 decode calls per request; control accepted 57 of 209
and needed 71 calls. All four requests emitted 128 tokens. Output IDs were
stable within each arm but differed between arms from the first token; this
is a diagnostic, not a quality veto. The rate regression keeps the option
OFF. The window's collection, strong closure, release and two external scans
passed. [Complete results](../config/glm53-mtp-prime-norms-core16k-157-20261012-r2-results.json).
