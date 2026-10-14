<!-- SPDX-License-Identifier: MIT -->
# Original grammar constraint control — source WIP

This earlier checkpoint's constraint owners are connected to the shared
collective/controller and actual benchmark in subsequent unqualified source.
[Current binding and remaining gates](GRAMMAR-CONTROLLER.md). Neither checkpoint
has new build/test/SDK/GPU/model/performance acceptance.

This checkpoint converts the retained TensorFold v0.6.1
`engine/grammar.py` compiler/Constraint/window/advance control to a shared C17
library. It independently imports the complete official XGrammar v0.2.8
source, the original mandatory DLPack gitlink, licenses and byte inventories.
The numerical CUDA mask and collective/controller/bench admission are **not
connected by this checkpoint**. It does not establish working native structured
output, full algorithm parity, device arithmetic, native memory fit or performance.
No compile, CTest, sanitizer, installed SDK, model or GPU run occurs here.

The subsequent [CUDA mask source](CUDA-GRAMMAR-MASK.md) supplies the separate
original Torch numerical operators and C17 transfer/frontier owner described
as remaining below. That advances source coverage only: controller/client/spec/
compiler reuse and all grouped/installed/GPU acceptance still remain. Historical
statements below describe this constraint checkpoint alone.

## Original dependency

TensorFold's optional grammar dependency declares `xgrammar>=0.2.8,<0.3`.
Candidate source is [official v0.2.8](https://github.com/mlc-ai/xgrammar/tree/97787376faee5ed8466cfad57c99855e4ce2f6aa),
commit `97787376faee5ed8466cfad57c99855e4ce2f6aa`, acquired independently by
official GitHub tag/commit and codeload, archive SHA256
`87bc16759aadc535e3585551cfc086d0db704a1c12d0a97a3261650a62731719`.
All271 original files are unchanged, including original Apache2 LICENSE and
embedded picojson BSD2 notices. Required [DLPack source](https://github.com/dmlc/dlpack/tree/bbd2f4d32427e548797929af08cfe2a9cbb3cf12)
comes from the parent's exact gitlink `bbd2f4d32427e548797929af08cfe2a9cbb3cf12`:
37 original unchanged files, Apache2 LICENSE, archive SHA256
`f5dcb30f8a3d1a41d48b5d5b3fe1631dfce11de76f9e7e5bd22c6dc75a758885`.
Optional upstream trace/gtest/TVM dependencies are neither imported nor installed.
Existing TensorFold/PyTorch source capsules remain unchanged.

The reference environment's installed optional XGrammar/transformers/tokenizers
versions are still **unknown**. This candidate version is not proof of reference
version identity. Establish those identities before runtime qualification; if
the reference uses another permitted version, independently retain its exact
matching official source rather than comparing different implementations.

`LIE_XGRAMMAR=ON` selects the original external C++ compiler/matcher through a
private exception-safe C ABI. Public engine control, DFS, resource projections
and lifetimes stay C17. No original C++ types cross the public header. A separate
first-party CMake composition selects the SAME original non-TVM `.cc` source set
and original release O3/LTO/diagnostic flags, trace/internal checks disabled.
This avoids the frozen original config's unconditional normal-variable Python
ON setting, which a cache OFF would not override. No vendor file is patched.
The default build explicitly refuses grammar compilation without that optional
library; it never substitutes a toy matcher. No runtime Python/model forward
is introduced.

## Preserved control

| Original operation | Current C17/adapter source |
|---|---|
| Model tokenizer metadata | Original HF `PreTrainedTokenizerFast(tokenizer_file=...)` → `TokenizerInfo.from_huggingface` → original serialized object, prepared by an **unexecuted** build-only tool; native adapter uses original `DeserializeJSON` |
| Compiler | Same max_threads8, cache256MiB and serialized compiler lock; external original methods, no different grammar evaluator |
| JSON object/schema | Object schema, max_whitespace32 and original defaults; regex/EBNF go to the same original compile methods |
| Choice | Counted JSON array → original `root ::= ` quoted alternatives with `ensure_ascii=False` semantics, including escaped U+0000; bounded malformed/oversized/invalid UTF8 refusals |
| Pending/window | Already-accepted root; parent-first child lists in original sibling order; original finished/inactive fast exits |
| Speculative walk | Fill active row; inactive descendants activate after think_end; accept active child, omit terminal child, rollback exactly once after each accepted draft; no TraverseDraftTree shortcut |
| Publication | Kept rows in ascending original order, parents remapped, filled rows sorted ascending; use full original bits when all filled, else compact selected bits |
| Stream preparation | Shared helper calls real Stream.window then writes the retained draft list before a forward can consume it; preserves pending token |
| Advance | Inactive tokens ignored until think_end, already terminated ignores remaining tokens, chosen rejection poisons only this reply, with original prior partial matcher mutations retained |
| Failure | A matcher/window exception poisons only the constraint; Stream helper marks only that Stream failed. Its caller still must remove held GDN rows and finish the physical slot before forwarding other requests |

The iterative C17 stack preserves the original recursive DFS order while using
one admitted bounded scratch allocation. It creates no inference thread,
completion, event, queue, wait, HOST neural computation or device operation.
The original compiler may use its eight compilation threads, and the original
matcher can allocate internally just as in Python. This is not a claim that
reactive scheduling accelerates grammar matching or GPU inference.

## Ownership and accounting

Reply constraints have one owner thread; compilation is serialized by the
model compiler mutex. Retained constraints prevent compiler close. Explicit
constraint holds prevent reply close, including failed replies. A matcher
error preserves a closable poisoned constraint; there is no invented rollback
of partial advance or failed DFS. Structural refusals do not publish a window
or mutate the matcher. Window/bit loans expire at the next window/advance/close.
Compiler close is an exclusive client operation, with no concurrent API calls.

Finite ceilings cover first-party C compiler and DFS storage. Choice preparation
uses a bounded temporary counted buffer under the same compiler ceiling.
Snapshots expose first-party bytes and separate original cache/compiled grammar
estimates. XGrammar does not expose exact live tokenizer/matcher allocation
bytes; `external_runtime_exact_bytes_known` and
`external_matcher_exact_bytes_known` stay0. These counters cannot establish an
exact aggregate engine budget, allocation-free original matching or memory fit.
Collective admission must account the library resources when that wiring is
completed; it must not silently label external estimated bytes as exact.

## Remaining full path and grouped gates

Complete the original **separate** Torch `arange(U8)`, byte view/unsqueeze,
broadcast shift, bitwise-and, reshape/slice, bool cast/padding, inversion,
BF16 masked fill and partial advanced gather/scatter branch. A fused XGrammar
CUDA apply kernel would differ from the TensorFold algorithm and is not an
acceptable parity substitute. Connect pre-forward preparation, same-queue mask
before main/prompt sampling, capture of the masked logits, advance after capture/
commit and per-request failure to the shared controller and actual bench client.
Finish request-spec normalization/refusal, per-checkpoint compiler reuse,
single-engine/configuration branches and applicable world1 scope.

Then perform grouped compilation, meaningful control/lifetime/parser/metrics
checks and ASan/UBSan, original source/version/tokenizer identity, installed
CUDA compiler/SDK, original-weight intermediate State/logits/tokens, pressure/
fault/long/mixed/sampling paths and matched repeated original/native performance.
The prepared real-XGrammar synthetic CPU fixture is **uncompiled/unrun** and
would prove only its own CPU grammar/control scope, not original tokenizer,
native structured model serving, GPU faults or performance. The artifact tool
is unexecuted and cannot count as installed reference evidence. Terminal Bench
remains last. User-requested sequencing remains functional source blocks first;
do not repeatedly test unchanged blocks.

[Source-only verification receipt](benchmarks/2026-10-07/grammar-constraint-source/verification.json)
records command exits and archive identity without upgrading any runtime gate.
