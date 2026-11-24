<!-- SPDX-License-Identifier: MIT -->
# Complete SSM weight-policy verifier: R879 CPU preparation

The [R878 private candidate](SSM-WEIGHT-STREAM-PREPARATION-R878.md) now has a
complete-operator qualification source path, an unlinked native-policy control
and a full WGP module/descriptor intake. The actual CPU checker runs pass.
**Neither HIP object nor the GPU fixture has been compiled or executed. No
operator timing, speedup or normal selection is established.**

## Preserve the original numerical and timing checks

`ssm-weight-stream-qualification-compose.py` reuses the existing complete SSM
fixture/readers. It changes only private entry, symbol, schema and variant
coordinates. All changes reverse to the retained source. Nine functions retain
the exact original Python AST: `header_check`, `required_store_check`,
`chunk_check`, `pair_check`, `witness_check`, `timing_check`,
`conditioning_check`, `compact_spans` and `compact_edges`.

The generated private C entry is declared by `ssm-weight-stream-probe.h` and
checked against its complete C17 function-pointer type. The future linked
fixture calls `lie_qualify_ssm_weight_stream`, not a substitute success stub.
Its two projection/boundary functions are separate from the imported native
functions. The framework retains complete raw/convolution output comparisons,
FP64 witnesses, guards, poisoned unwritten regions, immutable original Q8
weights, changed-input graph continuations and full timed-output checks.

The private shape is still only N2048/M16384/K2560. Five full private cases and
six native-only neighboring-row controls remain explicitly distinct. A native
tail control does not qualify the private kernel at that tail. The captured
comparison keeps four nodes and its 38 explicit argument values; the timing
graph checks 114 values. Two declared warmup pairs and six balanced measured
pairs, three complete operators per arm, remain the original protocol.

## Control extraction and actual machine-code intake

`ssm-weight-stream-sentinel-compose.py` restores aux0 in an otherwise identical
private body. The sentinel is compiled separately and **never linked into the
GPU fixture**. `ssm_weight_stream_build/` imports the R878 candidate recipe
unchanged and copies its actual compiler options/definitions to the sentinel,
using a separate generated include directory. Both require gfx1151 WGP.

The full intake reuses `ssm-epilogue-vector-audit.py`'s complete ELF extent,
metadata, descriptor and extraction checks. Only expected private symbols and
the cache-policy check are added. Its full-metadata validator and descriptor
validator remain AST-identical. Both arms must remain WGP/wave32, with their
complete arguments, numerical controls, LDS and zero scratch/spills intact.
Every sentinel function byte must match the actual imported native function;
its descriptor may differ only by validated entry relocation. The candidate
boundary must also remain byte-identical. The candidate's projection can have
a different register allocation; every other numerical/ABI descriptor bit is
checked, rather than assuming that a cache-only source edit guarantees it.

After full instruction-to-ELF coverage succeeds, the policy checker requires
the native and candidate's complete buffer-load counts/widths to match. Every
candidate scale/code buffer load must have SLC only; every native load must
remain unflagged. Unknown widths, a missing hint, GLC/DLC, extra hints elsewhere
or a changed boundary refuse the intake. This is static verification, not an
observed cache-traffic or performance result.

The expected mnemonic spellings are also checked against R812's retained
actual native audit: four `buffer_load_u16` and eight `buffer_load_b128`
packets, all unflagged. Its complete native function SHA is
`5191cbe2afcc10f95829ec25097ccce70c860e225bd383abab7033f5ffee8176`,
matching the later R844 selected-family audit. This resolves the tool-spelling
question using actual target evidence; it does not qualify the new candidate.

The separate `ssm_weight_stream_component/` recipe requires the exact object,
native/matrix archives, four function symbols and a hash-pinned full-intake
receipt before linking. It binds the receipt's candidate object/function names
and aux0/2 policy; a static intake must not claim GPU numerical qualification
or performance. Native numerical archives are imported, not rebuilt. As before,
the only main wrapper captures actually loaded images; no numerical leaf is
replaced. These CMake recipes have not been executed in this local environment.

## Executed checks and preserved failures

Six actual CPU commands pass, including three independent checker processes
with **22 tests**: four retained separate-image/full-graph/timing controls,
six WGP/sentinel/policy/ABI/descriptor controls and twelve original numerical
oracle controls. The latter exercise matching poison/nonfinite outputs and
wrong FP64 values/scales. Descriptor tests exercise all512bits, rejecting438
nonallocation/nonentry changes. Synthetic metadata/ISA/image data used by these
tests remains visibly CPU-only; it is not evidence of candidate execution.

The generated sentinel and complete qualifier sources are produced successfully.
The private C17 ABI compilation exits0. The unchanged R878 source pins still
match its original qualification record. The final method/wrapper both exit0;
all controlled work stays below98C. Its observed CPU peak is55C.

Two initial checker/driver/wrapper exits1 remain preserved. The new wrapper had
omitted two fields required by the retained test's source-proof contract:
`reverse_projection_exact` and `numerical_values_or_event_scope_changed`.
Both fields are restored; the original assertions and numerical oracles are
unchanged. Intermediate successful sources and the final verified sources are
kept separate. There is no CTest, HIP build, GPU/model request or timing claim.

Verified qualification SHA256:
`a2e7b025243e73f0ea8d7ea36593e1346abd06bcc503dd743144e8403ff431fb`.
Evidence:
`evidence/q2-ar-prefill-recovery-20261019/r879-ssm-weight-stream-qualification/`.

## Remaining gates and ordering

- [x] Private source and CPU load-helper codegen checks: R878.
- [x] Complete qualification/graph/timing source binding and C17 ABI: R879.
- [x] Unlinked aux0 sentinel and full WGP/descriptor/cache-policy intake source.
- [x] Real CPU refusal/numerical-oracle tests, with earlier failures retained.
- [ ] Build the full HIP objects; verify the imported native and actual
      sentinel/candidate modules and their actual complete function bytes.
- [ ] Build the complete linked fixture and verify actual loaded images.
- [ ] Run full GPU arrays/FP64/guards/changed-input graphs before event timing.
- [ ] Measure the complete projection plus boundary in both orders; retain
      every slow sample and compare full timed outputs before selecting.
- [ ] A positive result would still need shared normal prefill integration and
      canonical PP2048/TG128/context/MTP regression checks.

At22:21:55UTC R871's original keeper, server and task10 are verified live,
with9/19complete,7PASS/2FAIL. Both local completion observers remain live;
all34R874source/two package pins match and no normal-build plan exists.
These new files do not enter that immutable package. The existing normal Q8
delivery remains next after verified Mini retirement/collection. Any later
SSM build or GPU scope requires its own actual predecessor and fresh live gates.
No overlapping job, reservation, automatic promotion or future grant is created.

[R880](SSM-WEIGHT-STREAM-BUILD-METHOD-R880.md) subsequently supplies the complete
masked build/link procedure and CPU method checks. Its full HIP build, static
intake, client link and GPU/timing gates are still unexecuted.
