<!-- SPDX-License-Identifier: MIT -->
# Qualify full Flash operator geometry

The remaining geometry checks use existing KDA and numerical fixtures, with
new-only options. Production model sources, the 21 selected Qwen numerical
files and 333 existing benchmark sources are unchanged. The two GPU fixtures
recompile their C17 objects and relink; six other retained artifacts stay exact.
No new build directory or benchmark tool is introduced.

The new native glm53_full_shapes entry passes 132 checks in Release and native
ASan/UBSan/LSan. It validates 14 test groups against 20 eligible projection roles
from the recorded Flash catalog specification, including the Q2 down chain,
actual 2048-token buffer limits and the production automatic tile choice.
Null/unknown names and specialized/global projections are excluded explicitly.
These are CPU metadata checks, without weights, GPU or numerical model forward.

GPU comparisons remain prepared, unrun and unadmitted at this checkpoint:

| Existing fixture option | New scope |
|---|---|
| test_glm53_kda_gpu --prefill-full-only | 64 heads × 2048 tokens; full/split/warm recurrent and convolution state, original token-wise GPU bytes and independent double recurrence |
| test_glm53_numeric_gpu --hc-full-only | 2048-token mHC composition and the three actual BF16 indexer matrix geometries |
| test_glm53_numeric_gpu --mmq-full-only ROLE | One actual dense/shared/KDA/DSA/routed geometry at 2048 tokens, selected by exact tensor suffix; original output bytes and existing sampled conditional FP64 dots |

The 14 MMQ groups cover Q4 Q/K, Q8 KDA value/low-rank/beta/output, Q8 DSA
query/latent/output and dense/shared FFN gate/up/down, plus original 288-bank/
top8 IQ2 gate/up with distinct-input Q2 down. Original MMQ, DSA head, direct
K128/router and decode cohorts are retained without rerun. Specialized heads
and direct K128/router already have actual 2048 coverage. The vocabulary head
still evaluates only the last known token; no artificial 2048-token head workload
or benchmark token/chunk/timing variation is added.

Each proposed child needs fresh four-peer non-use, real .155 boot/filesystem/
global ownership, source/binary/resource checks and the same original EX|NB
lease. Planned limits are 120s per child, CPU 98°C, available memory at least 16GiB,
serial execution and independent collection/hash/closure/release before the
next. Stop on first actual failure; never replay after an observation timeout.
This preparation reserves no GPU and accesses no original model or other host.

Full geometry passes would still leave persistent complete-model GPU state,
mixed-phase/cancellation/fault retirement, independent original-model quality,
fit and canonical .157 performance unproven. The existing physical 2048 benchmark
and all previous qualified evidence remain unchanged. The goal is incomplete.
