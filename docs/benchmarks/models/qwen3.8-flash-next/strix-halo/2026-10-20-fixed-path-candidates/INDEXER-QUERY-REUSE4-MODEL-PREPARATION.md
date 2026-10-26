<!-- SPDX-License-Identifier: MIT -->
# Shared four-query indexer model preparation — R420

The normal candidate's existing shared float-carry entry now selects the
R419-qualified four-query function. One HIP arithmetic body serves both
widths. The C17 owner centralizes the unchanged borrowed-span validation
and supplies matching score grids: ceil(rows/2) or ceil(rows/4). The original
mark grid, request selector, phase/context bounds and fallbacks are retained.
This candidate is prepared for model comparison; R406 stays selected.

The rebuilt two-query device function and ABI/resource metadata match the
selected R406 control exactly. The four-query device function and metadata
match the R419 GPU-qualified body exactly. The host entry's actual relocation
chain reaches the four-query launch stub and its new C17 plan function.
All other 34 GPU images are byte-identical to the selected model. Bench,
server and capture qualifier contain the same complete GPU image.

Only the float-carry HIP archive member and the selected provider's C17
indexer-plan member change. All other archive members and link inputs remain
exact. An initial checker expected a direct kernel name in text disassembly;
Clang uses an indirect launch handle. Its failure is retained; the corrected
check follows entry -> handle slot -> device stub relocations. The first link
also exposed an old C17 member in the provider archive preceding the updated
application archive. That failure is retained. Final linkage updates the
actual selected provider member; link maps verify the shared owner. No second
validation implementation or per-client algorithm is introduced.

All ten focused CPU tests pass, including normal and ASan/UBSan/LeakSanitizer
executions, shared source composition and unchanged selector refusals. The
binding checks cover 81,840 row/ratio/capacity combinations per mode, all
tail residues, and rejection without output mutation for 27 invalid spans.
CPU checks are not model inference or GPU performance measurements.

Actual model launches, complete output comparisons and matched corpus-walk
PP2048/chunk2048/TG128 C1 AR through256K remain pending. The existing R406
bench/server reference and native HC selection are retained. No new
quantization, F32 narrowing, HTTP deployment, MTP resumption or future grant.

[Qualified component and all timings](INDEXER-QUERY-REUSE4.md).
[Build, linkage and source receipt](../../../../../development/validation/qwen-indexer-query-reuse4-model-preparation-2026-10-26.json).
