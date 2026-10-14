<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 short-row MTP projection

Kyojin's short-query decode shares one decoded weight tile across several
verification rows. LIE adapts that scheduling to original GGUF Q8_0 dense
matrices: `Q8ShortRowsKernel<2/3>` reads each Q8_0 block once for two or
three rows, consumes the existing Q8_1 activation tile, uses gfx1151 signed
integer dot instructions, and writes the existing F32 output layout. No EXL3
reader, weight conversion or alternate model file is involved.

`LIE_GLM53_Q8_SHORT_ROWS` dispatches only for dense I8 projections with
two or three rows and at least 128 output columns. Plain AR presents one row
and stays on its previous path; prefill chunks stay on their previous path.
The already-selected F16 dense shapes, rank-3 Q8 head banks and routed
IQ2/Q2 experts do not use this kernel. The general CMake default is OFF; the
explicit `KyojinCandidate.cmake` profile now selects the measured MTP path.
That profile also selects the independently measured AR paired-head DSA path.
The composed profile configures and builds with GPU devices masked; its
saved [binary and flag receipt](../config/glm53-composed-dsa-q8-build-20261012.json)
is compilation evidence, not an integrated throughput result.

An ON/OFF/OFF/ON original-model comparison on `.157` used the same antirez
Q2 GGUF as target and embedded layer-45 predictor, 16384 identical physical
tokens, C1, chunk2048, TG128, cache off and draft3. The saved executables
had one differing boolean option. MTP decode measured **6.414983 versus
6.214799 tok/s (+3.221092%)**; prefill measured 418.861432 versus
418.924350 tok/s (−0.015019%). All four requests and the independent review
exited 0. Each request emitted 128 tokens and accepted 57 drafts. The
candidate proposed 212 drafts per request versus 209 for the control, so
the measured end-to-end gain cannot be attributed entirely to identical
kernel work. Within each arm the 128 output IDs repeated exactly; across
arms four IDs differed at positions 122, 123, 126 and 127. Task quality
remains unassessed; this divergence is a diagnostic, not a speed veto.

All 46 collected artifact hashes matched. Strong closure, five original-FD
release, and two external scans passed with KFD empty, ports free and model
metadata unchanged. This is two samples per arm at one context length.
The remaining Kyojin transfer includes role-specific original-Q2_K/IQ2_XXS
short-row readers and a full integrated AR/MTP context curve; the isolated
Q8 gain is not proof that gains from separate options add arithmetically.
[Frozen plan and samples](../config/glm53-q8-short-rows-mtp-core16k-157-20261012-r1-results.json).
