<!-- SPDX-License-Identifier: MIT -->
# Automatic indexer carry through 256K — R407 frozen plan

Status: frozen scope, not admission or performance evidence. This checks
qualification of the shared automatic selector prepared in R406. R393 remains
selected until this actual delivery and matched comparison are reviewed.

Run `lie-q2-indexer-carry-normal256k-20261026-r407`; SHA256 `49dfc7ba717e4efe8c6dbbbc71467b495941ac29e4531df862727fe8930ca9a8`.
Source `a190b87a5423c70ab5df1045426307da24cae9c3`.

| Arm | Captured executable | SHA256 |
|---|---|---|
| Control | `build/q2-indexer-carry-qualified-r402/synapse-lie-bench-captured` | `e59a3b9c2378be24c7f6161c84f0c3e04c8f4af8f217485ad58a9ad6b7a4e948` |
| Normal candidate | `build/q2-indexer-carry-normal-r406/synapse-lie-bench-captured` | `a350d79d28ceef52f7f5f67ac17c0be5a5466511b15382ce65c203e1461c9542` |

The retained R402 control uses `LIE_DIAG_INDEXER_FLOAT_CARRY=0`; the normal
R406 candidate must have no indexer override. Its ordinary PP2048 8K..256K
selector is automatic and shared by bench/server. All35 numerical GPU images
are identical. The original row reader, qualified early/native-late IQ2, F32
query arithmetic, exact F16 key widening, rank/mark/masks and AR stay unchanged.

| Sequence | Processes | Purpose |
|---|---:|---|
| Paired 8K,16K,256K profiles | 6 | TG1; actual modules, per-chunk carry/fallback, score plus mark cost |
| Complete256K warmup per arm | 2 | Declared process warmups, retained |
| Complete256K control/candidate/candidate/control | 4 | Unprofiled PP2048/TG128 |

All128 physical frontiers use C1 AR/noMTP, chunk2048, capacity262273/YaRN2,
RAM0/liveOFF/SSD0 and the established automatic temporary checkpoints.
Capture/restore remain outside suffix PP/TG and inside retained total/counters.
All768 full128-output vectors and every physical prefix must match the
hash-bound R403 control and the fresh control. Historical timings are not reused.
The six separate traces cannot supply throughput samples. Total774frontiers:
512measured,256warmup,6diagnostic. No original-F32/task-quality claim.

Normal traces must show native96/carry48 at8K, native96/carry240 at16K and
native96/carry6000 at256K. Control uses native144/336/6096. Mark calls stay
144/336/6096. Every chunk checks actual geometry, unchanged normalized work
and AR; signed per-kernel/overlap/gap deltas must close the complete span.
All warmups, slow samples, context cells and pair signs will be published.
No minimum gain threshold, fitted context cutoff or automatic promotion.

CPU method: 175 rejecting scope/record controls, 31 trace controls,
exact14-file archive roundtrip and two masked identity checks. All21 owner
helpers and the complete main/stage/retirement path stay exact. Publication
reproduces128 saved cells and768 samples and rejects inconsistent summaries.
This CPU evidence does not establish actual candidate GPU dispatch.

The initial freeze attempt exited1 before SSH because it expected top-level
closure hashes in the R405 receipt. The receipt stores them in `verification`.
The original script/error are retained; the corrected freeze verifies both
local artifacts and the fresh remote tail. No stage or GPU work occurred.

Predecessor strong `97986a1fda078eb245dafeb92cabb8dbd2e3f35854918dcf914246d6019a9f79`;
release `1de8137dce30ec667e6f927f4ef58c1ec42e0e94f45098fbf3e603c03bdfe990`.
Fresh boot/registry/KFD/model-stat/storage/RAM/thermal gates repeat before
stage. Whole13000s; fullwalk1500s, longtrace900s, shorttrace300s; CPU100C.
Stop on first failed command, preserve actual exits, retire only owned groups,
strong-close/release and independently verify twice. Leases=[] with the owner
waiver; no waived lock acquisition or release is claimed. No model hash/copy/
mutation, remote build/install/tuning, foreign cleanup, service change, MTP
resumption or future grant. Broader P07 and2300PP/37AR remain open.

Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r407-indexer-carry-normal256k`.
