<!-- SPDX-License-Identifier: MIT -->
# Shared fixed-width HC delivery preparation — R415

The existing typed HIP entry now selects the R414-qualified fixed-width HC
body. Bench and server use the same model archive and identical GPU images.
Only `hc.hip.o` changes. The model executor, C17 selection policy, all other
archive members and inherited link inputs remain identical to R406.
No new user option, precision reduction or model-file access is introduced.

The existing guard retains ordinary prefill, rows2048/hidden2560/streams4,
used10/parts3/gate-stride513 and physical2K..256K on gfx1151. Decode, MTP,
batch, vision prefix, steering, nonadjacent/PLE and unsupported geometry keep
their native routes. Borrowed-span validation precedes enqueue; successful
enqueue retains the existing sticky failure and one-use publication contract.

The compiled host entry references the new kernel. Its complete function bytes
and ABI/resource metadata equal the R414-qualified function. All23 preexisting
HC functions remain byte/metadata identical, and all34 other GPU images remain
identical. Bench, server and post-main-capture qualifier contain the same35
images. These are static binding checks; actual model launch is still pending.

All13 focused CPU checks pass, including eight normal/sanitized C executions,
ASan/UBSan/LeakSanitizer, numerical-review parser checks and two canonical
source-composition contracts. The composed executor/header match R406 exactly.
Masked build identity passes for all three binaries. No GPU inference or
throughput benchmark ran during this preparation.

The initial audit exited1 after incorrectly expecting the private fixture's11
native functions in the production image, which has23. All23 functions had
already compared equal before that count assertion. The original failure and
script are retained. The corrected audit derives the complete parent inventory,
requires the qualified subset and permits exactly the one new candidate.
It rechecks the same built artifacts; no numerical code was changed for this
checker correction and no failed result was overwritten.

R414 measured complete-operator latency1.822466to1.736835ms (-4.699%),6/6
favorable pairs with exact full arrays. That is not a model PP/TG gain.
R406 remains the selected normal reference. A fresh bounded model comparison
must verify actual automatic launch and loaded images, complete outputs and
matched PP2048/chunk2048/TG128 corpus-walk rates before delivery is accepted.
MTP remains paused; original precision/task quality and2300PP/37AR stay open.

[Full preparation receipt](../../../../../development/validation/qwen-hc-moe-rounded-sums-model-preparation-2026-10-26.json).
