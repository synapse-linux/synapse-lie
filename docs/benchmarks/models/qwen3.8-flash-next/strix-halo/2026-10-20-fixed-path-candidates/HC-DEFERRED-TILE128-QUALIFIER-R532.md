<!-- SPDX-License-Identifier: MIT -->
# Deferred HC tile128 verifier — R532

The private GPU verifier is built from the exact audited R531 numerical object.
Five local CTests and a static linked-image/default-path audit pass. No GPU
execution, numerical qualification, operator timing or new model PP/TG has
occurred. R509 remains selected; MTP remains paused.

## Shared numerical checks and distinct execution contract

R531 changes only the feature tile of the actual deferred HC up/mix from
BM256 to BM128. Both arms keep the original eleven arguments, F32 arithmetic,
K16 low/high chain order and existing output types. The numerically correct
but slower R530 seven-argument surface remains a separate negative result.

The existing fixture now has a private tile qualification build mode. Input
generation, guarded allocations, complete-array archive writer, FP64 witnesses,
distinct active poisons, changed-input graph replays and balanced complete
operator timing are shared. The original `Case` body is byte-exact. Both the
retained 34-case numerical loop and timing-policy function are AST-exact.
The underlying FP64 oracle and strict input reader remain byte-exact.

The new archive has the distinct `LIEHDT01` header. The tile reader requires
native grid16x40 and candidate16x80, with block512 and eleven exact argument
values in both arms. The old seven-argument surface and its archive cannot be
accepted as the tile experiment. The planned eight graph nodes/five edges
therefore expose88 arguments, rather than the surface experiment's72.

## Local evidence

The build links the unchanged R531 `tile.o` and selected ancillary numerical
objects; it does not recompile numerical kernels. Static extraction confirms
the whole expected combined module and both complete reached function bodies.
Two role names refer to one module containing both kernels. This is static
link identity, not proof that either kernel has run or that HSA loaded it.

Five CTests pass: C17 graph/mapping checks in normal and ASan/UBSan/LSan modes,
the original reader, retained oracle controls and the tile reader. Each C17
mode verifies10485760 integer output-index mappings, four deliberately wrong
chain labels and88 rejected full-ABI/geometry bindings. The six tile-reader
test methods reject changed arguments, addresses, cross-arm aliasing, missing
nodes, wrong grid, old surface ABI/archive and absent numerical artifacts.
An actual missing-artifact CLI call exits1 and records `passed=false`.
Fabricated CPU graph rows are parser tests, never GPU evidence.

Both the original helper and old surface fixture have identical nonblank
preprocessed default expansions before/after this change. The GPU-masked
build-info path reports the tile operator without executing the fixture.
Local CPU peak68.625C, bound98C, nice10, at most two jobs; temporaries stay in
the owned build directory. No remote command or model access occurs.

## Remaining performance gates

The ready fixture still needs a separately admitted GPU scope with all34 full
records/102 complete-array pairs/544 FP64 witnesses, three changed-input graph
replays, eighteen rejected enqueues and whole loaded-module verification.
Eight balanced AB/BA rounds retain two declared warm pairs and six measured
pairs. Each arm conditions24 and times96 complete operators per round, then
saves all three output banks again. Archive writes and checks stay outside
HIP event timing. Planned uncompressed archive size is2541964040bytes.

A useful component result still needs the shared ordinary-prefill caller and
canonical PP2048/chunk2048/TG128 corpus-walk through256K with an AR guard.
Smaller static registers/LDS are not an occupancy or speed result. The separate
R530 additional post-replay SSH helper rejection remains unresolved; this local
work neither retries that action nor claims its missing scan succeeded.

[Machine record](../../../../../development/validation/qwen-hc-deferred-tile128-qualifier-2026-10-28.json).
[Kernel preparation](HC-DEFERRED-TILE128-PREPARATION-R531.md).
