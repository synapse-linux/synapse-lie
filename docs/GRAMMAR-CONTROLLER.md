<!-- SPDX-License-Identifier: MIT -->
# Original grammar controller and benchmark binding — source WIP

The concrete C17 collective/request controller now uses the preceding original
Constraint and Torch CUDA mask owners, in the retained TensorFold
`qwen4_exp/cuda/multi.py round/_joined` order. The physical-token CUDA benchmark
is an actual client of these shared APIs. This checkpoint and its prerequisites
are **uncompiled, unrun and unqualified**. No CPU fixture, SDK or GPU campaign
ran during this source block. Whole-engine algorithm, State/logit/token,
structured-serving, fault, memory-fit and performance acceptance remain open.

## Shared ownership and admission

`lie_cuda_qwen_requests_grammar_configure` privately retains the counted exact
original serialized HF/XGrammar TokenizerInfo under the collective's existing
finite C metadata ceiling. Configuration is immutable and checked against the
checkpoint vocabulary. Construction of the original compiler remains lazy:
the first structured reply pays it; unstructured requests construct no compiler
or mask. The same per-model compiler, original max_threads8 and cache256MiB
remain across reset and resident trials. Those are compilation threads; this
path adds no inference worker, event or queue.

`grammar_create` verifies the artifact's original ordered stop IDs against the
checkpoint and creates a fresh core-owned reply constraint. An alternative
`grammar_bind` borrows/retains a caller-owned constraint and its actual Stream.
One mutable constraint and Stream belong to one physical slot. Replacement
requires explicit unbind at exclusive admission; a live reply cannot silently
lose its grammar. Device/pinned/C metadata reservations join the SAME finite
collective budgets. Partial creation retains its closable poisoned owners,
reservations and loans; actual successful allocation handles remain separate.

Borrowed constraints/Streams must remain exclusively controlled by their core
binding until reset or checked close. External prepare/advance makes a stored
window stale, explicitly rejected by the new generation/descriptor validator.
No callback assertion replaces a checked parent GPU retirement.

## Preserved operation and failure order

| Original frontier | Concrete source binding |
|---|---|
| Before forward | `window_prepare`: pending+draft DFS, trim actual Stream proposals, use exactly that window; collective refuses stale/unprepared bound windows |
| Pre-forward GrammarError | Mark this Stream/policy entry done, drop its held GDN replay operands/rows, continue the surviving cohort; no forward/commit/emission for this reply |
| Decode masking | Original segment order, one constraint/device mask owner per reply; original BITS and optional ROWS transfer frontiers on the existing completion |
| Sampling | Only after every mask tail is enqueued, submit actual original whole-cohort sampler on the same queue; retire masks after its checked newer completion generation |
| Capture and commit | Capture masked target logits before GDN keep and State commit, preserving original source row/position mapping |
| Decode advance | After committed inputs and window counting, advance chosen accepted tokens; caught grammar errors end only that reply; eligible survivors draft before any new emission |
| First prompt token | Synthetic original root `[0]/[-1]` window, original mask, actual serial sample, masked capture, grammar advance, start/take, then initial MTP; next prompt follows that retirement |

The retained original `_joined` does **not** catch GrammarError around its mask
or advance. This distinct serial prompt error boundary is preserved, rather
than being mislabeled as the decode's caught reply-local behavior. CUDA/runtime
uncertainty also poisons the enclosing numerical owner and retains its loans.

Decode adds appended `LIE_QCOL_GRAMMAR`; prompt controller adds appended
`LIE_QREQUEST_PROMPT_MASK`, keeping existing enum values/layouts. Clients poll
the SAME completion descriptor. Final masking has no separate event: original
sampler retirement proves its ordered mask tail complete. Empty constrained-row
windows enqueue nothing. Unbound ordinary sampling retains the original path.
Legacy mask/advance hooks cannot coexist with concrete bound grammar; bypass
commit/bulk-prompt entry points explicitly refuse affected bound rows.

Reset/forget close per-reply masks, release bindings and destroy core-owned
constraints even when prefix State is retained. The model compiler remains.
Checked failed close first retires/drains parent producers' own tickets, then
mask owners' own tickets, and only then destroys the borrowed completion.
Failed drain/retirement retains ownership for checked retry.

## Benchmark input and accounting

The source adds `--grammar-kind json|json_schema|regex|choice|grammar`,
`--grammar-tokenizer-info FILE`, `--grammar-spec FILE` and
`--grammar-think-end N` (`-1`: active immediately). These select collective
device sampling only. Non-JSON kinds require a counted original specification
file; `json` supplies the original object grammar. They consume the build-only
original TokenizerInfo artifact; they do not reconstruct/tokenize a vocabulary,
run Python, install packages or read/hash model weights as a grammar step.
Normalized original schema/choice specification text is the current typed
client contract; complete wire-field parsing/refusal remains a separate block.
An unselected original XGrammar backend refuses before loading CUDA weights.

Input files are finite nonempty regular files, no embedded NUL, TokenizerInfo
<=64MiB and spec<=16MiB, also bounded by the declared input budget. Temporary
client input text remains separate from core-owned persistent metadata.
Constraints are admitted before prefill; `window_prepare` handles pre-forward
failures while the client finishes/accounts that request and continues others.

JSONL records grammar selection, observed owner/binding/pending counts, private
reservation bytes, mask reservation peaks, original compiler cache estimates,
calls/skips/submitted kernels/copies, checked HOST frontiers and completed masks.
Cumulative counters survive mask destruction; reset does not erase evidence of
this work. They do not count successful tokens or prove numerical correctness.
Private reservation peaks are not allocator physical segment peaks. Owned and
borrowed grammar metadata, compiler and TokenizerInfo bytes remain separated in
the shared resource API. Exact external tokenizer/cache/matcher live bytes are
still unknown and cannot establish total model memory fit.

## Remaining blocks and grouped acceptance

Complete original request field selection/refusal and remaining configuration/
single-engine branches. Then execute one grouped build with focused control/
lifetime/parser/metrics CTest and ASan/UBSan, followed by installed original
XGrammar/TokenizerInfo/Torch/SDK verification and original-weight CUDA acceptance.
New stale-window and checkpoint-stop controls are prepared, not run. Existing
HOST collective fixtures explicitly leave numerical grammar unselected and
refuse nonnull mask work; they cannot qualify this concrete mask lifecycle.

Actual owner/controller partial/full/empty/padded/think/finish/mixed/memory/fault
lifetimes and every original numerical operator still need grouped coverage.
Full original-weight State/logits/tokens, long and stochastic cases precede
matched repeated warm original/native performance. Terminal Bench is last.
C17 source and reactive handoff do not imply an acceleration or completed1:1.

[Source-only receipt](benchmarks/2026-10-07/grammar-controller-source/verification.json).
