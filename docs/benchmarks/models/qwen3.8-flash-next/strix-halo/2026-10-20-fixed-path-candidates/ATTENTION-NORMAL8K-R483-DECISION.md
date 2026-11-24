<!-- SPDX-License-Identifier: MIT -->
# Normal shared attention delivery decision — R483

Select `build/attention-fixed-surface-normal-r482` as the normal shared bench/
server build. Preserve R467/R420/R406 unchanged as previous references. The
C17 ordinary2048-row predicate chooses the qualified attention entry on gfx1151;
other rows/phases/targets stay native. The diagnostic key is compiled out.
No additional quantization, activation narrowing, model mutation, deployment,
MTP resumption or permanent user-facing optimization switch is introduced.

This retains the R479 complete-operator benefit and R481 same-binary model PP
+0.135917% with both aggregate pairs favorable. The actual
normal-delivery check is much smaller and mixed: equal-token PP changes
+0.010259% with paired signs +0.035664% /
-0.015134%. At2K it moves-0.066606%,at6K-0.029149%;both
pairs in those cells are negative.4K/8Kmeans improve but have opposing pairs.
All contrary samples remain. This is not independent proof of a gain in every
context or per-cell non-inferiority;do not round the losses to zero, invent a
minimum-percentage veto or fit context boundaries to this sparse result.

The AR guard changes+0.073790% with both pairs positive. All
ordinary-AR names/counts/geometry and full128-ID outputs remain unchanged;this
prefill-only integration is not a demonstrated decode optimization or cause of
that positive guard movement. Original-F32 fidelity,task quality and new HTTP/
concurrency qualification stay separate and open.

The automatic entry executes12times per2048chunk and all4traced target totals
improve. Target time changes188.762099to184.772178ms;
the complete signed ledger includes unchanged-other-kernel timing and gaps,
with residual0. Its numbers remain diagnostic and are not subtracted from
unprofiled model timers. Source/ISA/ABI parity and repeated target reduction,
R481's paired model result,and this positive aggregate normal check support
retaining the small prefill improvement. They do not establish all-cell speed.

All8cases/26frontiers/24full128-ID vectors,148hashes,exact frozen-review CPU
replay and two external retirement scans pass. R482's360compiled selection
cases/sanitizers and actual CMake modes pass;the initial checker exit8 is
preserved and its ambiguous mode literal corrected without changing the bench.
All24GPU functions/full metadata,12host numerical bodies and the C17 archive
are exact to the qualified family;35other images stay unchanged. Actual normal
loaded images and host/device dispatch are verified.

The new normal build is freshly measured through8K only. Historical R420/R421
128K/256Krates and R463HC/R466sustained-AR data keep their original scope;no new
normal256Kcurve or physical DRAM ceiling is claimed.2300PP/37AR remain open.
After closing this delivery,return to the larger measured Q8/HC costs rather
than repeating the unchanged attention comparison or optimizing kernel names.

[Every current rate,sample and signed ledger](ATTENTION-NORMAL8K-R483.md).
[Prior same-binary model result](ATTENTION-FIXED-SURFACE-MODEL8K-R481.md).
