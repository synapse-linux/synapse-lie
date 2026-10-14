<!-- SPDX-License-Identifier: MIT -->
# Original configurable draft projection — source WIP

The selected world=1 MLX affine4 path now has C17 source for the original
default, integer-prefix, file-ID and full-head draft selections, together with
MTP depth0..15. This is functional source, uncompiled and unrun. It does not
extend earlier default-head or original-weight GPU qualification.

## Original selection and source provenance

The reference is the independently retained TensorFold v0.6.1 commit
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, with its complete frozen official
recipe patch. The engine is Apache-2.0 with retained older MIT notices; the
recipe is MIT. Its original LICENSE/NOTICE/LICENSES remain authoritative:

- `qwen4_exp/cuda/weight_types.py:draft_token_ids` returns None for a falsey
  option, arange for an integer, and sorted unique loadtxt int64 IDs for a file.
- `qwen4_exp/cuda/weights.py` clips selected IDs with `ids < vocab`, then gathers
  the corresponding original head rows. The selected world=1 branch has no
  tensor-parallel split.
- `qwen4_exp/cuda/mtp.py` uses the actual main head when draft_head is None.
- `qwen4_exp/cuda/decode.py` selects mapped sample only when draft_ids exists.
  Initial confidence0 with no map calls sample_rows; positive confidence keeps
  the distinct original LSE/max or unsorted-top-k packet sequence.
- `qwen4_exp/cuda/engine.py` declares default depth6, maximum depth15, and does
  not load MTP weights when depth is zero.

Original source bytes, licences and CUDA numerical bodies are unchanged by
this increment. The new generic ID-table admission is first-party MIT C17
metadata handling, with no Python interpreter or CPU neural forward.

## Shared contracts and ownership

`lie_qwen_draft_selection` is additive ABI1; existing public structure layouts
and default binding entry points remain. A NULL selection to
`lie_qwen_model_weights_bind_selected` retains the frozen default selection.

| Selection | Effective projection | ID map |
| --- | --- | --- |
| DEFAULT | Exact original prefix plus retained tail, clipped to vocabulary | Selected IDs |
| PREFIX N, N>0 | Original rows0..min(N,vocabulary)-1 | Selected IDs |
| IDS | Unique ascending admitted nonnegative int64 IDs below vocabulary | Selected IDs |
| ALL or PREFIX0 | Existing main head borrowed directly | Absent |

Selected input IDs are copied at catalogue admission. Caller input expires
after successful binding; the immutable HOST map loan expires at catalogue
close. `lie_qwen_draft_weights_id` reads one checked ordinal. Raw words,
scales and biases are gathered without requantization or weight tying. The
DEVICE map is uploaded as original little-endian I64 IDs from that same
immutable catalogue. This source connection is not a readback parity witness.

Mapped catalogue metadata includes its owner, the actual allocated ID capacity
and the selected affine4 row descriptors. Its finite metadata ceiling is
checked before each allocation. ALL creates no reduced catalogue, gathered
payload, packed head or DEVICE map. The final MTP group accounts only its
MTP weights in that case; global main-head accounting stays with group0.

The CUDA effective-head getter requires creator/device identity, weight pins
and ready global/MTP groups. ALL refreshes its borrowed main-head alias once
both groups are ready, including either load order or reload; no partial group
is published. The map getter returns NULL plus the full physical vocabulary
for ALL. Existing pin, unload, poisoned failure and checked-close rules apply.

The collective copies and accounts a HOST map only for mapped selections.
Actual allocated map bytes are charged immediately, including partial startup
failures. The grouped and initial positive-confidence packet consumers use
direct vocabulary columns when the map is absent. Initial confidence0 uses
the existing main sample_streams owner with original single-row semantics;
its private generation ticket retires before draft consumption. Mapped
confidence0 retains the original separate mapped sampler. No extra queue,
completion event, inference worker or DEVICE identity map is introduced.
Sampling reconfiguration, prompt admission and warmup retain these two branches.

## Client admission and observability

The actual CUDA benchmark source adds mutually exclusive vocabulary options:

```text
--mtp-depth 0..15
--draft-vocab default|all|N
--draft-vocab-file FILE
```

Default depth6/default vocabulary is unchanged. Depth0 disables MTP catalogue
loading without modifying model files. Original pending-GDN physical reserve
uses selected depth+1. Plan JSONL adds `mtp_depth`, selection kind/prefix and
mapped status beside effective draft rows and actual catalogue metadata.
These fields describe resource admission, not accepted tokens or throughput.

`lie_token_ids_text` admits counted ASCII signed-decimal int64 tables, with
whitespace, # comments and equal-width nonempty rows. It validates the entire
input before writing output; insufficient capacity and malformed input leave
output unchanged. NULL output reports required count with BUFFER_SMALL for
nonempty tables. `lie_token_ids_unique` clips then heap-sorts and deduplicates
the copied IDs without allocation; on admitted nonnegative input this yields
the original sorted unique selection after clipping.

The file client admits a nonempty regular file without following symlinks,
up to16MiB, and at most1,048,576 input IDs. The model binding admits physical
vocabularies up to1,048,576 IDs. Negative physical IDs, non-ASCII text and
non-integer literals are explicitly unsupported; deprecated NumPy float-to-int
loadtxt conversion is not reproduced. A selection empty after clipping is
refused rather than changed to ALL. These finite input boundaries are explicit
and prevent a claim of unrestricted NumPy file-parser equivalence.

## Prepared controls and remaining acceptance

Prepared CPU metadata controls cover signed limits, counted NUL/overlap/ragged
tables, clipping/sorted uniqueness, default/custom/prefix/ALL head plans,
original selected raw byte planes, little-endian I64 IDs and failure budgets.
They have not been compiled or run. HOST fixtures do not establish actual
DEVICE alias/map identity, original-weight arithmetic, MTP tokens or performance.

Complete the original dedicated SingleEngine/twin and remaining constructor/
startup branches before one grouped build and focused CTest/ASan/UBSan campaign.
Then qualify installed original SDK/tokenizer/LSE artifacts and actual model
State/logits/tokens/grammar/failures under fresh coordinated ownership/lease.
Matched repeated original/native performance follows algorithm acceptance;
Terminal Bench remains last. Other quantization formats, tensor parallelism,
and the separate vision fork are outside this selected source increment.

[Source-only checkpoint receipt](benchmarks/2026-10-07/draft-selection-source/verification.json).
