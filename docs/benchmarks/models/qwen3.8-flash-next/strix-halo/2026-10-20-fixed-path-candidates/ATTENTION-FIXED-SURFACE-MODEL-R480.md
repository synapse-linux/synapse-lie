<!-- SPDX-License-Identifier: MIT -->
# Shared attention caller model preparation — R480

The R479 exact-2048-row component is now connected to the actual shared
`Executor::Attention` enqueue through the C17 selector used by bench and server.
The existing ordinary-session gate excludes MTP, speculative work, steering,
tracing and vision; all other rows/phases/targets preserve native selection.
One exact source recipe changes the enqueue, without new session signatures.
Reversing it restores every byte of the selected R467 executor. Input preparation
and sticky enqueue failure remain in their original order.

Five focused CTests pass, including C17 normal/ASan/UBSan/LSan policy fixtures
(2611 cases per mode), 240 compiled actual-recipe enqueue cases, seven source
scope refusals and the real production CMake selection block. The latter covers
four normal/private/fallback modes and six conflicting/unsupported refusals.
The normal executable compiles out the private environment key. CPU stubs and
source composition are explicitly not GPU inference.

The masked incremental build compiles one shared C17 policy, one shared
executor and one owned numerical TU, then links bench/server/captured to the
same two archives. The native projection TU is included once, not linked twice.
All six original C17 function bodies, eleven original public numerical host
bodies, 24 complete device functions and full metadata match their retained
parents. The private kernel exactly matches the R479-qualified instructions
and resources. Other 35 images are unchanged. Actual linked executor relocations
and disassembly reach the C17 selector, private entry and native fallback.

Build: `build/attention-fixed-surface-model-r480`. The comparison is default OFF
and private; normal `build/hc-fixed-surface-normal-r467` is not replaced.
No format/precision reduction, extra weight mirror, scratch, model modification,
deployment or MTP resumption. Build/test CPU peaks are 79.875/86.625 C.

Actual GPU dispatch and model PP/TG remain pending. The next comparison must
use this same binary OFF/ON, canonical C1 AR/noMTP PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, retained cache0/capacity/YaRN2 settings, warmups and ABBA.
Separate diagnostic traces must identify the actual loaded image and 12 selected
attention calls per 2048-token chunk, retain other geometry and close the signed
timing ledger. Do not claim the operator's 2.31% latency gain as model PP gain.

[Borrowed ABI and selection contract](../../../../../QWEN-ATTENTION-FIXED-CONTRACT.md).
Local receipts: `evidence/q2-ar-prefill-recovery-20261019/r480-attention-shared-model-preparation/`.
