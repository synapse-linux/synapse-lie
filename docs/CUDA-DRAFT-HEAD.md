<!-- SPDX-License-Identifier: MIT -->
# Original default MTP draft head

The C17 MLX catalogue and loading owner now preserve the pinned TensorFold
v0.6.1 `qwen4_exp/cuda` default draft head. The original `draft_vocab.txt`
contains 79,591 sorted unique IDs: the contiguous prefix 0..73,619 and 5,971
additional IDs through 248,076. The generated C table embeds precisely that
set, with upstream pin, MIT attribution and source SHA256. Installed execution
does not need Python or the source text file to recover these IDs.

Binding clips IDs to the full vocabulary using the original `ids < vocab`
rule. It borrows the independent full `lm_head` metadata and owns the row
selection, without reading payload or performing CPU model arithmetic. Loading
gathers the selected original U32 words/BF16 scales/BF16 biases in ID order,
packs the existing original fragment layout with vocabulary padding, and
uploads the reduced head and little-endian I64 ID map before the MTPW objects.
The full global output head remains independently resident. No new quantization,
weight tying or contiguous-prefix approximation occurs.

## Ownership and accounting

The existing final MTP loading group now contains draft head, ID map and MTPW.
Existing global/decoder/PLE group IDs and public structure layouts are unchanged.
The standalone MTPW view still accounts its own objects only; the aggregate
model group additionally accounts the draft head/map and their alignment.

Staging includes the greater of raw plus packed bytes, aligned raw plus bounded
gather scratch, or the ID map. `metadata_bytes` includes every allocation owned
by the new draft catalogue. Bench `accounted_bytes` includes that metadata,
and its plan exposes `draft_head_rows` and `draft_metadata_bytes`. Neither field
counts draft execution or accepted output tokens. Successful loader
`source_bytes` includes selected checkpoint payload in addition to the full
head; the generated ID map is not checkpoint payload. Reloads count again.

Host loans expire at catalogue close; close the draft binding before IO/index.
Mutable ID/gather destinations cannot alias the catalogue/selection, and gather
output/scratch remain disjoint. The device getter requires creator thread/device,
a weight pin and whole final-group readiness. Partial copy/drain/read failures
poison the store without publishing loans; checked close retains all pending
staging/device allocations until the queue has drained. Existing queue/pool,
pin, budget and retirement rules continue to apply.

## Evidence and remaining work

Focused Debug and ASan/UBSan/LeakSanitizer controls compare every default ID
with the pinned source data, test 12 clipping boundaries, compare all three
selected byte planes on a sparse 73,630-row synthetic checkpoint, check I64
mapping/padding/alias refusal and allocation/read failures, and exercise the
actual C17 loader against deferred-copy runtime stubs. Main group plans remain
unchanged; private/shared stores, reload and partial draft upload/drain faults
pass. The actual collective bench-client object compiles with warnings as errors.
[Source, binaries, commands and exit codes](benchmarks/2026-10-06/draft-head/verification.json).

These are HOST metadata/byte/lifetime controls. No CUDA build, real model load,
GPU arithmetic, MTP execution or new PP/TG measurement is qualified by them.
The selected branch is original default draft vocabulary at world=1; original
full-head/None, integer/file vocabulary overrides and tensor-parallel splitting
are not enabled by this increment. Complete MTP attention/MoE/mixer/projection,
draft sampling/acceptance and original synthetic warmup/cut still need collective
integration and equal-input GPU State/logit qualification. Prefix and pressure
paths and matched repeated performance remain open.
