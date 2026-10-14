<!-- SPDX-License-Identifier: MIT -->
# Original initial-draft candidate producer

`lie_cuda_draft_initial_packet_create` adds the world1
`Engine.sample_draft` producer to the shared C17 numerical layer. It uses
the existing memory queue and original numerical components. Its same ABI1
options copy physical-slot sampling, borrow the immutable ID map, and admit
bounded device/pinned/HOST storage and the SDK scan plan before submission.
This is an additive producer; the complete prompt `_joined`/`draft` controller
and client adoption remain open. [Source-bound receipt](benchmarks/2026-10-07/initial-packet/verification.json).

## Original order and distinct branches

The unchanged source is TensorFold v0.6.1 at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`,
`families/qwen4_exp/cuda/decode.py:Engine.sample_draft`. This is the initial
chain's positive-confidence picker. It differs from `MultiDecoder._picks`.

One contiguous BF16 head row converts to F32; the original full-row logsumexp
executes FIRST. The additive reduction entries preserve the existing amax,
abs/infinity-mask, subtraction, exp, sum, log and addition stages; the
max/first-index operator is separately selectable. Existing `_picks` keeps
its combined ten-stage order and its existing producer/consumer behavior.

For absent/nonpositive-temperature sampling, first-max/column follows LSE.
There is no top-k submission. Column conversion and typed concatenation yield
`[top, lse, col.float]`, three F32 values. For positive temperature,
`k=min(vocabulary, top_k+8)` when top_k is nonzero, otherwise the FULL
vocabulary. Unsorted top-k follows LSE; index conversion and concatenation
yield `[values, lse, indices.float]`, `2*k+1` F32 values. Only one selected
physical slot participates; a different slot's configuration does not widen
the submitted serial packet. Construction may reserve the largest reachable
width for all admitted slots.

The new typed CUDA concat source is separate from existing numerical source.
Exactly one D2H transfers the original packet plus a separately declared U32
LIE fault suffix. Guarded kernels suppress numeric access on fault, while the
suffix remains observable. A caller-established same-queue completion must
retire before the HOST consumer or close. This component creates no completion,
stream or worker and adds no hot allocation, SDK query or wait.

The additive initial HOST sampler preserves the original physical-ID mapping,
full stable I64/F32 lexsort, keyed choose_rows/score/masks and temperature-1
confidence. Positive packets contain no unused max/index columns. Greedy
uses the first maximum column, then maps its ID. Failed numeric validation
or HOST draw retains a poisoned owner; result publication remains atomic.

## Qualification scope

Ten unaffected/current component controls plus the new initial-packet control
pass Debug across the recorded full and focused runs. Eleven focused suites
pass ASan/UBSan/LeakSanitizer. Two initial fixture failures remain preserved:
the first compared all inert CUDA call counts instead of the heap counter;
the second omitted its explicit enclosing retirement before close. Their
actual exits, failing source/binaries and corrected commands remain in
`evidence/initial-draft-dev-r1/`.

An unchanged `Engine.sample_draft` AST over explicit inert completed reduction/
top-k endpoints matches eight branches, physical tokens and confidence bits.
These include absent sampling, greedy, top-k clipping, top_k0 over both37 and
79,591 columns, min-p and identity/reversed physical maps. The original packet
and LSE-before-selection/cat/readback order also match. The map's original lazy
HOST-copy boundary is recorded separately; native construction already borrows
the immutable HOST map. No GPU math or installed-vendor equivalence is inferred
from these synthetic packets. Separate actual C reduction dispatch checks
qualify LSE-only followed by max/first-index, with unchanged combined ordering.
A transformed HOST C++ syntax check passes; it is not CUDA SDK compilation.
All65 previous numerical files remain byte-identical; the new concat is additive.

## Remaining full-path work

The producer is available in the shared layer but is not yet selected by
prompt request/client orchestration. `_joined` must sample/capture/advance and
emit each prompt's first token before its initial `draft`, then proceed to
the next ending. Initial `draft` must preserve trim/absorb, original residual
selection, position/depth/first-low/later-low handling and independent MTP
frontiers. Its slot Engine invokes SERIAL attention without `attn_step`;
the later `_draft_all` invokes multi attention. That numerical branch must
also remain distinct, even for one stream.

Confidence0 uses `Engine.sample(..., draft=True)`, not this picker: mapped
greedy reads mapped BF16 argmax, mapped positive sampling has values-before-
mapped-ID transfers, and unmapped sampling follows original sample_rows.
Those branches, serial/single-engine selection, reconfiguration, actual grammar/
logprob/copy providers, rounded statistics, constructor warm/cut, remembered
prefix restore, waiting State suspension/pressure and coherent installed SDK/
GPU State/logit/token/fault acceptance remain. Matched repeated performance
comes after full functional integration, and Terminal Bench last. No new GPU,
model inference, measured speedup or whole algorithm/performance parity is claimed.
