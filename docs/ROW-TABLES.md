<!-- SPDX-License-Identifier: MIT -->
# Shared contiguous row and cache tables

`lie_row_tables` is a shared C17 metadata library linked by `lie_core`. It has
no model, HTTP, CUDA, worker, allocation, numerical forward, wait or publication
dependency. An adapter supplies immutable contiguous stream segments, current
opaque pointer loans and optional auxiliary I64 fields. Cache movement changes
the supplied loans; packing reads their current addresses at each step.

ABI1 packs I32 `POSR[rows], SID[rows], FIRST[streams], COUNTS[streams]`, followed
by a separate I64 pointer table `[layer,field,stream]`. Auxiliary fields use
their own I64 `[field,stream]` table. `max_rows`, `max_end` and element offsets
are reported explicitly. Positive segment lengths, signed position/address
bounds, alignment and non-wrapping extents are checked before any output write.
All used output prefixes and info must be mutually disjoint and disjoint from
HOST inputs and every explicitly borrowed pointed extent. Refusals preserve
outputs/info and successful packing preserves unused suffixes. Empty pointer
loans represent unused fields; the numerical adapter validates required fields,
dtype, geometry, device, cache capacity and device table sealing separately.

The generic address is an opaque integer: this core never dereferences a
backend cache. Error storage is independent caller memory. The caller must
serialize descriptors and retain every HOST/device/cache loan until actual
consumer completion, including partial failure or cancellation drain. Packing
does not grant publication authority or completion credits. Existing reactive
state, generation, scheduling and resource ownership contracts are unchanged.

The table order derives from frozen TensorFold `attn_multi.Step` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788` (Apache-2.0); upstream LICENSE and
NOTICE remain in `third_party/tensorfold-v061-path`. Generic loan/extent rules
and the public API are independently authored MIT. The C packing source carries
`MIT AND Apache-2.0`; this does not relicense upstream source.

## HOST qualification

`check-attention-tables.py` executes the unchanged original `Step` class AST,
after verifying its pin and full source SHA against the import manifest. Only
the upload boundary is stubbed with NumPy HOST slices; no Torch, Triton, CUDA
or numerical model forward runs. Each GCC/Clang control passes **280 cases,
776 complete table fields and 1,135,208 bytes**, with aggregate table SHA256
`150075ff3372cbc6537de3fc4df02a947c8af10687e51f3878e6f1eebb1cf80c`.
Cases cover C1 and mixed stream rows/positions, layer/cache order, moved cache
addresses, unused scale pointers, signed position bounds, ordinary/MTP metadata
and optional mixed image-position metadata. This does not implement or qualify
MTP/vision computation, which remains in the separate fork.

The focused CTest passes GCC Debug, Clang Release and GCC ASan/UBSan/LSan with
assertions active. It checks exact layout/current loans, preserved suffixes,
short/null/misaligned/wrapping spans, signed bounds, all HOST/pointed/output
alias classes and unchanged refusal. CUDA devices are hidden in HOST fixtures.
[Source-bound receipts and exact command exits](benchmarks/2026-10-05/model-cycle/attention-row-tables-qualified.json).

```sh
python3 -B tools/tensorfold-v061/check-attention-tables.py \
  --output evidence/attention-row-tables-original-new
python3 -B tools/run-row-tables-host.py \
  --output evidence/attention-row-tables-host-new
python3 -B tools/run-row-tables-host.py --san \
  --output evidence/attention-row-tables-san-new
```

Output directories must be new; commands, failures and actual exit codes remain.
LSan needs an execution environment without the known ptrace sandbox conflict.
These are HOST metadata tests only. The four multi attention kernel dispatches,
per-stream sparse QSA selection, GPU loan sealing/completion and selected-model
integration remain open. The original merge uses grid `(rows,kv_heads)` with
four warps, while the current native single-state merge uses `(rows,query_heads)`
with two warps: the numerical multi port must restore this geometry as well as
pointer routing. Whole-path algorithm and performance acceptance remain false.
