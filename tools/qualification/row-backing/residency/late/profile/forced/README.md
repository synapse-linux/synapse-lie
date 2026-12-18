<!-- SPDX-License-Identifier: MIT -->
# Q4 prefill with a common AR continuation

G01.B / ECO-P0-02 and ECO-P0-05. The [earlier crossover](../README.md)
changed the free continuations. A different sequence can change the
expert and input-page workload. We kept the prefill candidate and
measured the two phases separately. A loss in one phase calls for
isolating its cause before changing that path. Preserve the gain in
the other phase as a separate candidate. Always check the effect on
the complete request, including the state passed between phases.

## What ran

One private C17 relink of the parent diagnostic based on `41dc051f6`
used the same executor object and HIP image. It adds
[force.c](force.c) with `-Wl,--wrap=lie_sequence_decode`. No client
or service links this intervention by default. Each process runs one
fresh original Q4 C1 AR request with five chunks of 2,048, capacity
262,273, YaRN2, live and RAM retention off, no restore and no warmup.
The only profile change is `G01_Q4_PROFILE_20K=0/1` in the private
executor. See the [predicate](../chunk.h). All four common blocks
use the automatic profile. On block five the extended profile records
36 GDN, 47 deferred residual and 48 wide down host dispatches versus
zero of each in the control. These counts describe the host path.

[targets.py](targets.py) binds the next 128 IDs of the same frozen
20K physical stream. None of those positions enter the 10K prompt.
Each timed call forces one ID and invokes the real sequence decode.
The reviewer checks the position, one emission, all 128 returned IDs,
the original core timers and the dispatch record. The two scoring
processes read the 248,320 logits **before** queuing each chosen ID.
Their elapsed times are excluded. Both first-step logits hashes match
the earlier unforced runs. The two profiles differ from one another.

| Process order | Full PP tok/s | Fixed TG tok/s | Observed reader wait ms | Last ticket collection to first decode ms |
|---|---:|---:|---:|---:|
| Base A | 1014.42 | 26.727 | 545.92 | 3733.13 |
| Extended A | 1371.24 | 27.332 | 90.79 | 1549.34 |
| Extended B | 1343.25 | 27.555 | 232.96 | 1550.70 |
| Base B | 1053.17 | 27.646 | 110.28 | 3749.21 |

Full prompt throughput increased **35.17% and 27.54%**. The second
trial waited longer for input than its control. The last interval
contracted by over two seconds in both orders. It includes all work
between those events. No wait was deducted from the PP denominator.
These are fresh 10K rates, distinct from incremental PP2048 and
short-context measurements.

Fixed TG changed **+2.26% and −0.33%**. Keep the decode selector as
it is. Equal IDs control the token stream but do not guarantee the
same hidden values, expert choices or page residency. Forcing also
changes sampling. This is a cost diagnostic with two pairs.

Mean negative log likelihood in nats per target was 8.03145548
versus 8.03507413. Loss fell at 66 positions and rose at 62. Both
argmax counts were 5/128. The physical ID stream contains disjoint
word fragments in the joint vocabulary. One short forced segment
cannot establish task quality or equivalence. Retain the
[separate expert result](../experts/README.md), greedy divergence,
graded tasks and end markers. Check more natural-stop tasks and
free generation before extending the production default.

## Reproduce the offline checks

Use the unified worktree with Python 3.11+, NumPy, llvm-readelf,
objdump and the adjacent roadmap checkout. This uses only collected
files. The private directory holds the frozen `plan.json`, `build.py`,
compiler/linker arguments, `proof.json`, targeted disassembly, exact
inputs, phase logs, raw IDs and scores under `remote/`, the second
archive and post-release checks. The parent stage is
`g01-q4-profile-routing-20261217-r1`. No launch or cleanup is part
of the replay.

```bash
set -euo pipefail
r=tools/qualification/row-backing/residency/late/profile
f=$r/forced
q=tools/qualification/qwen-mtp-confidence
d=evidence/g01-q4-forced-10k-20261217-r1
v=../eco-p00-roadmap/docs/development/validation
export PYTHONPATH="$PWD/$f:$PWD/$r:$PWD/$r/experts:$PWD/$q:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest discover -s "$f"
python3 -B "$f/targets.py" evidence/g01-q4-profile-routing-20261217-r1/remote | cmp - "$d/targets.h"
python3 -B "$f/paired_report.py" evidence "$v" | cmp - "$v/g01-halo-q4-10k-fixed-2026-12-17.json"
cc -O2 -std=c17 -Wall -Wextra -Werror -pedantic -Iinclude -Isrc -I"$d" \
    "$f/test_force.c" src/artifact_sha256.c -lm -o "$d/verify-force"
"$d/verify-force"
```

[forced_review.py](forced_review.py) reruns the independent review.
[paired_report.py](paired_report.py) verifies both copies and the
unchanged HIP image, checks the release, rebuilds both contrasts from
integer durations and keeps the separate score checks off the timing
path. The result file contains hashes and aggregates only.

## Integrated prefill selector

For the next qualification use a fresh process with
`LIE_DIAG_QWEN_Q4_PREFILL_20K=1` and a matched process with the
option absent. The engine reads the option once per executor.
Only the literal value `1` requests an extension. Disabling
`LIE_DIAG_QWEN_Q4_AUTO_PREFILL` still disables the automatic profile.
Leave individual component overrides unset. The state identity
includes the new option. Keep the two state stores isolated.

The additional eligible chunks start at aligned positions 8192
through 18432 and contain 2048 tokens at capacity 262273. The
existing C1, gfx1151, full-trunk, ordinary text, observer and Q4
format checks apply to AR and shared MTP prompt work. The option
does not change speculative verification, decode selection, the
4096 capacity rule or the independent mixed-gate range. The
integrated host objects have been compiled with matched headers.
The [selector control](test_selector.c) compares the private and
integrated predicates against independent expectations for both
modes, all starts through 262144, eight capacities and 13 widths.
This only verifies eligibility. Keep free AR and MTP GPU checks
on the rebuilt provider open.

```bash
cc -O2 -std=c17 -Wall -Wextra -Werror -pedantic -Iinclude \
    -ffunction-sections -fdata-sections "$f/test_selector.c" \
    src/models/qwen_moe_vector.c -Wl,--gc-sections -o "$d/selector"
"$d/selector"
ctest --test-dir build/g01-q2-gdn-normal --output-on-failure --no-tests=error \
    -R '^(qwen-expert-original-host-route|qwen-expert-selected-source-contract|state-ssd-bound-file-identity)$'
```
