<!-- SPDX-License-Identifier: MIT -->
# R655 closeout scope

The GPU window, all eight commands, masked preflights, frozen independent
review and original driver completed successfully. The frozen plan and review
sources were not edited after admission. The normal binaries and numerical
code were not rebuilt or replaced during this window.

The first successful offline publisher inherited `selected_normal_changed=false`
and `selection_decision_pending=true` from its input analysis, while its explicit
final decision already selected R654. Those two stale summary fields were
clarified after review; the original successful scripts, result and verification
are preserved as `*.initial-publication` with hashes in
`initial-publication-preserved.json`. The corrected summary and the independent
integer-duration verifier both exited 0; `selection-report-checks.json` records
the actual CPU-only continuation. No performance data or decision rule changed.

Qualification annotations in `third_party/gufo/qwen-f16-projection-port.json`
were updated after release and exact CPU replay. The frozen plan retains its
original source hash. `post-qualification-source-annotations.json` records both
hashes and verifies that every other frozen source still matches. This is a
post-test documentation update, not a claim that the metadata file is still
byte-identical to its pre-test state.

R655 measures automatic normal delivery through 8K. R653 is the separate prior
same-body 256K comparison; it is not a fresh R655 normal-build long curve.
Unchanged AR dispatch does not establish numerical noninferiority of its timing.
The negative 2K PP mean, the negative 4K AR pairs and all opposite order signs
are retained. The predeclared selection rule admits R654 without a minimum gain
floor or a fitted context cutoff. This changes the selected local artifact only;
it is not deployment, merge, publication, MTP qualification or a future grant.

Raw trace CSVs, loaded code objects, executables and the compressed collection
remain local/remote qualified artifacts. The committed textual plan, complete
review, inventory, sample tables and receipts bind them by SHA256. Frozen text
with trailing whitespace is retained losslessly in `lie.frozen-text.v1` wrappers
where needed; original files are not normalized or rewritten.
