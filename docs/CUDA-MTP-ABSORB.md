<!-- SPDX-License-Identifier: MIT -->
# Original MTP staging and prompt absorption in the shared C17 core

An additive `lie_cuda_qwen_collective_begin_absorbing` entry selects original
prompt MTP absorb inside the actual collective step/accept flow. Selected
prompt pieces supply shifted next-token IDs in original order: an unfinished
piece includes its next prompt token; an ending piece absorbs all but its last
row. One-row endings need no absorb. Existing begin entries and benchmark
requests still select AR. Chained drafting and executor MTP capability remain
open, as do original warmup/cut and prefix/resume integration.

## Sequence and reactive ownership

After main forward/readout, the owner clones every selected prompt's last
residual row, including non-drafting peers. It stages MTP IDs, LAST and residual
windows, records the existing staging event and runs full MTP with logits off.
MTP device position fills then precede prompt commits. In a mixed round,
prompt commits precede decode sampling/acceptance, as original `_absorb`.
Decode commits follow existing checked candidate acceptance.

Private `lie_qcol_mtp_stage` queries original `b.staged` before rewriting HOST
staging. NotReady returns with no overwrite or submission; step retries without
repeating finish or clones. This translates original `staged.synchronize` into
bounded progress over that same copy frontier. A successful query does not
retire later numerical consumers. No worker, compute queue, completion event
or full-forward wait is added. The existing completion watchdog remains needed
while the queried frontier is incomplete.

Staging copies IDs then LAST and skips residual copies for exact pointer-equal
MTP input slices, as original. Nonidentical overlaps or reused HOST staging
aliases refuse before mutation. Capturable compute remains allocation/wait/
event free; clones follow original order through the existing shared pool.

Begin owns next-token and original prompt metadata. Original prompt tokens
survive prefill-ID overwrite, so PLE history commit matches `st.ple_last`.
MTP reuses scratch while preserving PROJ/PLE_NROW and main logits. Its sticky
guard folds into the mixed final guard again. Device positions/cache writes
remain candidates until checked completion/commit; accepted HOST MTP positions
publish at retired commit only. Partial failure poisons without publishing
positions. Close drains before freeing pending loans. `prompt_last` loans saved
main residuals at READY/committed IDLE; consumers retire before next begin,
reset, memory-pressure reclamation or close. Reset clears both positions and
retires saved rows. Kept-point snapshots/draft rollback remain open.

## Admission and evidence

Public option/status layouts remain unchanged. Plans admit maximum saved rows
(`slots * hidden * streams * 2` device bytes), two immutable prefill token
arrays and expanded private metadata. Cache growth retains separate MTP extent.

Three focused CTests pass Debug and ASan/UBSan/LeakSanitizer outside ptrace:
AR owner, private MTP compute and staged prompt absorption. Integration covers
four BF16/KV8 standalone/mixed two-piece cases, delayed staging without full
drain/duplicate forward, exact-alias copy skip, immutable metadata/PLE histories,
saved residuals, publication/reset and eight clone/query/upload/record/MoE/
position failure retirements. The public benchmark client object recompiles.

An AST control executes unchanged pinned `mtp_stage` and `MultiDecoder._absorb`
over inert list/integer ownership endpoints, with numerical MTP/commit stubbed.
Four actual C traces match original shifted IDs/LAST, source offsets, cloned
rows, MTP fills and prompt-commit order. This is HOST metadata evidence, not
CPU model forward. Two initial fixture assertions failed (mixed head count;
fault injection counted unrelated finish copies). Their sources/binaries and
actual CTest exits8 remain preserved; corrected final controls pass.
[Source, binaries, exits and limits](benchmarks/2026-10-06/mtp-absorb/verification.json).

Synthetic warmup/partial cut, kept snapshots/resume-tail absorption, chained
drafts/sampling/acceptance, nondefault draft vocabularies and pending-stream
pressure remain open. This source has no new remote CUDA SDK build, original-
weight run, State/logit GPU comparison or PP/TG measurement. Historical CUDA
results retain their actual source identities.
