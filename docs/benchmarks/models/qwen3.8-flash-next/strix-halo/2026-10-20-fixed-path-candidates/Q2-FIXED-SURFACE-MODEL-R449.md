<!-- SPDX-License-Identifier: MIT -->
# Fixed Q2 surface — R449 actual shared model build

The actual shared model library and bench/server/captured executables are built.
No model GPU launch or performance qualification has occurred. Normal selected
R420/R421 and paused MTP remain unchanged. The internal comparison stays OFF
unless its exact diagnostic environment requests the R447-qualified private entry.

## Exact retained inputs and one private numerical module

Reverse exactly the three shared entry edits from the generated candidate source:
the result and header equal the selected R406/R420 executor source byte for byte.
Use the actual retained compiler options, source prefix, ABI and C17 owner. No
source-tree clone, remote build or model payload read/hash/copy is performed.
The model archive changes only executor.cpp.o and adds q2_fixed_surface.hip.o;
the actually selected provider-C17 core archive changes only qwen_routed.c.o.
Every other member, benchmark/core/server object, library and link input remains
hash-identical. Link maps prove the new C17 and HIP entry are the linked owners.

All35original complete GPU images are unchanged. Exactly one private module is
added. Its actual compiled numerical function and full resource/argument metadata
match R447; the full module image is independently pinned because compiler/debug
context changes its bytes. All three executables share the same GPU fatbin.
Masked build-info/server-help checks exit0. R448ten normal/sanitizer and two
current-composition checks remain bound to unchanged source. Local CPU peak85.625C
is below98C; GPU visibility is masked. No default, algorithm, precision, layout,
model, MTP, service or foreign-process change.

## Remaining model acceptance

Compare against the selected R420 original reference with canonical physical
PP2048/chunk2048/TG128 C1 AR/noMTP corpus walks, same original fixed IDs,
capacity262273/YaRN2, RAM0/liveOFF/SSD0 and unchanged temporary prefix restore.
Require actual module/launch proof, preserved other dispatches, full output
vectors, warmups and balanced ABBA samples through256K; keep all slow/negative
cells and use no minimum gain cutoff. Traced timing is diagnostic, not PP/TG.
Fresh live gates and a bounded frozen scope precede any .157 stage. Hashes,
independent review, owned retirement, strong/release and external verification
remain mandatory. Broader2300PP/37AR, original-F32/task quality and serving stay open.

[R447 measured operator](Q2-FIXED-SURFACE-R447.md).
[Shared source and CPU/ISA](Q2-FIXED-SURFACE-SHARED-R448.md).
[Build receipt](../../../../../development/validation/qwen-q2-fixed-surface-model-build-2026-10-27.json).
