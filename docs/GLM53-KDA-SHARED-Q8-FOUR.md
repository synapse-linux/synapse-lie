<!-- SPDX-License-Identifier: MIT -->
# KDA four-projection shared-Q8 source screen

The original GLM KDA prefill graph sends the same 4096-wide activation to
four Q8_0 projections: V, F_A, G_A and beta. A default-OFF local candidate
validated their original tensor bindings, kept four separate GEMM launches
and output buffers, and prepared the input Q8_0 blocks once per KDA layer.
F_B and G_B still consumed their respective low-rank outputs afterward.
The numerical kernels, weight bytes, decode path and recurrent state were
unchanged. Its source is retained as an unapplied
[patch](../experiments/glm53-kda-shared-q8-four.patch).

This screen was stopped before model testing after rechecking the earlier
[F_A/G_A pair trial](GLM53-KDA-FA-GA-PAIR.md). That trial removed 272 input
quantizer launches per original 16K run and saved about 0.049 seconds in
the quantizer, while two complete prefills measured 210.064 and 241.282
tokens/s against saved parent observations of 245.550 and 243.900. The
unchanged Q8 GEMM family and other stages varied, so the quantizer saving
did not produce a complete-prefill gain.

The four-way version would remove three preparations per KDA layer, or
816 launches over the same 16K graph. Linear extrapolation from the measured
pair gives about 0.147 seconds of quantizer saving, **0.23% of the saved
62.902-second GPU prefill kernel sum**. This is an estimate, not a measured
four-way runtime or an absolute ceiling on effects elsewhere. The earlier
GEMM variation means even the sign of a whole-model change is unknown.
Adding this candidate to the frozen final integration gate would consume a
new model arm for a small expected effect. It is therefore left as a patch;
the active source and frozen r2 gate binaries remain unchanged.

With GPU visibility masked, the candidate graph/lifetime targets built and
their focused Release CTests passed 2/2 after updating a mock inventory that
assumed the old projection order. Host ASan/UBSan build passed. The first
sanitized CTest attempt failed when LeakSanitizer could not run under the
local ptrace sandbox; the same two tests passed when run with the required
LSan access. These are host checks, not a GPU numerical or performance
result. The initial failures, final exit codes and patch hash are retained
in the [local receipt](../evidence/glm53-kda-shared-q8-four-local-r1/receipt.json).

The next grouped GPU gate still covers the larger original-format IQ2,
sparse-PV and Q2 imports. The saved 16K trace assigns 10.525, 8.056 and
7.543 seconds respectively to their kernel families; their actual savings
remain unmeasured until the coordinated final window.
