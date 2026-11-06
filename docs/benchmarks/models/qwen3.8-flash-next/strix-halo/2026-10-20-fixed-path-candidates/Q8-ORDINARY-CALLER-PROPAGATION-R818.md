<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 ordinary-AR caller propagation: R818

**Later actual link finding:** R819 passes12CTest but loses the old Moe symbol
used by the retained batch object. The source-only checks here did not prove
that compatibility. R820 preserves the old signatures as default-false
delegating overloads;R821's actual complete clients,13CTest and all61original
strong exports pass. [R819–R821 evidence and remaining model gate](Q8-COMPATIBLE-MODEL-BUILD-R821.md).

R817's actual model run demonstrates that a compiled, admitted variant can
remain unused: all three intended roles execute native, and the CU module is
absent from the loaded-image check. No new model speed result exists.

The private reversible model composer now forwards the already existing
ordinary-AR semantic argument through the real indexer K/Q Dense calls and
through ForwardBody -> Moe -> MoePrepare -> MoeShared -> shared-down Dense.
The trunk supplies the existing ordinary-decode/no-MTP/no-speculation/no-prefill
predicate. Three private helper declarations gain a default-false argument;
other speculative/catch-up callers are untouched. No numerical kernel,
precision, arithmetic, allocation, graph lifetime, selected normal recipe or
public C17 ABI changes. Both future matched arms use the same new caller code;
the CU macro remains the only selection difference.

The build recipe requires the reversible matching executor header and its
separate digest/proof; a corrected CPP with a stale header is refused. The
composition CLI emits both files. Nine actual local unit tests pass, including
exact inverses, every missing/duplicate/partial anchor and the real CLI. One
intermediate local unit-test scope NameError and its exit1 are preserved;
the corrected nine-test command exits0.

`check-q8-generic-cu-semantic-seams.py` extracts all six actual call expressions
from the retained full selected source and its composed result. It compiles
those expressions against argument recorders, without any numerical leaf or
CPU/GPU model forward. In both ordinary and ASan/UBSan/LSan1 modes:

| Actual source-derived control | Cases | Wrong flags | Expected program exit |
| --- | ---: | ---: | ---: |
| R817 omitted/default arguments |96|6|7, reproduced failure |
| Corrected forwarded arguments |96|0|0 |
| Omit MTP exclusion |96|1|1, refused |
| Omit speculation exclusion |96|1|1, refused |
| Omit prefill exclusion |96|1|1, refused |

Ten programs actually compile and execute. These are caller-expression tests
with mocked numerical leaves, **not** full-model compiler, GPU-selection,
numerical-inference or performance evidence. The new tests are also wired into
the next masked build's CTest inventory, raising its expected count from10to12;
those12remote CTests have not run yet. The previously completed R81610CTest
result is historical and does not validate this changed source.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r818-q8-ordinary-caller-propagation/`.
All GPU visibility is masked; local CPU peaks stay below98C. R817 is already
strongly closed and independently externally retired. Next: prepare/freeze a
fresh predecessor-bound masked matched model build, import the unchanged R805
numerical object, qualify all images/callers, then issue a fresh original-model
diagnostic and warmup/ABBA plan. No unchanged R817 retry or normal promotion.
