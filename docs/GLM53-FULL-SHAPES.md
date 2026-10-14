<!-- SPDX-License-Identifier: MIT -->
# Full Flash operator geometry

All 16 new-only GPU stages now pass on the owner-reserved .155. The serial
controller completes in 13.688869 seconds; every child, runner and independent
stage closure exits 0. CPU peak is 73.125°C. KDA compares the full 64 × 2048
output and resumed state against the original token-wise GPU body. mHC/BF16
and all 14 MMQ groups match the original GPU arrays. The routed group also
checks the distinct-input Q2 down chain. No original model or benchmark runs.

KDA independent double output/state maxima are 1.301561e-6/9.422940e-8;
convolution error is zero. The maximum sampled MMQ error is 1.286578e-6,
conditional on the same packed activations. These references retain their
original tolerances and do not establish complete-model quality neutrality.

Final original release is 13:35:16.361120 UTC. Independent enclosing closure
at 13:36:03.405051 verifies 32 identities and 17 groups absent, global KFD empty,
original lease 52/110474256 free, collections intact and 105 source hashes.
All four peers receive final notification. No GPU handle or lease remains;
the owner still reserves .155 to this GLM thread.
[Executed envelope](../config/glm53-full-shapes-functional-155-r2-envelope.json),
[actual outputs, exits and hashes](../config/glm53-full-shapes-functional-qualification.json).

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

The executed GPU scope is:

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

The owner's explicit instruction reserves .155 to this thread and removes
peer-confirmation requests there. Peer messages are notifications only. Fresh
real boot/filesystem/global ownership, source/binary/resource checks and the
same original EX|NB lease precede every child. Limits remain 120s per child,
CPU 98°C and at least 16GiB available, with independent collection/hash/closure/
release before the next. Stop on first actual failure; never replay after an
observation timeout. The earlier r1 envelope was never started and remains
preserved as superseded preparation. No other host or original model is used.

These geometry passes still leave persistent complete-model GPU state,
mixed-phase/cancellation/fault retirement, independent original-model quality,
fit and canonical .157 performance unproven. The existing physical 2048 benchmark
and all previous qualified evidence remain unchanged. The goal is incomplete.
