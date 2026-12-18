<!-- SPDX-License-Identifier: MIT -->
# Q4 prefill selection after 8K

This experiment forces five profile settings. See the [automatic
selection check](profile/README.md) for the separate 8K eligibility
limit without those overrides.

This G01.B diagnostic asks whether two AR-only host predicates explain
the extra prefill time on a shared MTP prompt. It uses the fixed mapping
from the [ten-frontier experiment](../context/README.md#ten-frontier-diagnostic).
The two controls are independent.

* `profile.c` calls the C17 selector from the archive actually linked into
  the test. The bits from low to high denote deferred residual, wide down,
  mixed tiles, wide pair and fused GDN. At capacity 262273, four 2048-token
  increments are qualified automatically. The next six resolve to mask
  zero automatically and 31 with the five explicit overrides from this plan.
  This check measures eligibility only.
* `generate.py` accepts the SHA-pinned host source of the instrumented
  control and produces a private source copy. `selection.h` restricts the
  change to aligned, full, shared text prompts at C1 and that capacity.
  The GDN panel and deferred half residual switches independently relax
  two MTP exclusions for starts 8192 through 18432. All other consumer,
  precision and layout checks stay in force. No switch is added to the
  production server. The host counters record successful dispatches and
  publish once after the hidden-state copy. They cannot time a GPU kernel.

## Reproduce the checks

From the unified qualification worktree, use the local evidence store
and the adjacent roadmap checkout. The C17 checks require no GPU.
The second probe needs the retained provider archive. Verify that
`context.map` and `profile.map` select the same archive member.

```bash
set -euo pipefail
z=tools/qualification/row-backing/residency
late=$z/late
d=evidence/g01-q4-late-prefill-20261217-r1
prov=build/g01-q2-sparse-dpp-auto-prov-r1
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$late"
python3 -B -m unittest discover -s "$z"
cc -std=c17 -Wall -Wextra -Werror -pedantic "$late/selection.c" -o "$d/selection-test"
"$d/selection-test"
cc -std=c17 -O2 -Wall -Wextra -Werror -pedantic -Iinclude "$late/profile.c" \
    "$prov/libgufo_core.a" -Wl,-Map="$d/profile.map" -o "$d/profile"
python3 -B - "$d" "$prov" <<'PY' | cmp - "$d/profile.log"
import os,subprocess,sys,json,hashlib
from pathlib import Path
d,prov=map(Path,sys.argv[1:])
sha=lambda p: hashlib.sha256(p).hexdigest()
archive=prov/'libgufo_core.a'
p=json.loads((d/'plan.json').read_text())
print(sha(subprocess.check_output(['ar','p',archive,'qwen_moe_vector.c.o'])))
for file in ('profile.map','context.map'):
 assert 'libgufo_core.a(qwen_moe_vector.c.o)' in (d/file).read_text()
w=set()
for cmd in p['work'][1:]:
 w.add(subprocess.check_output([d/'profile'],env={**cmd['env'],'ROCR_VISIBLE_DEVICES':'-1','HIP_VISIBLE_DEVICES':'-1','CUDA_VISIBLE_DEVICES':'-1'}))
assert len(w)==1
print(w.pop().decode(),end='')
PY
python3 -B "$z/late_gates.py" evidence "$v" \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" | \
    cmp - "$v/g01-halo-q4-late-prefill-2026-12-17.json"
```

## Interpretation

The sealed plan, exact environments, compiler and link commands,
`proof.json`, control object comparison and reviewed outputs live under
`$d`. The control rebuild must reproduce the archived executor object.
The new host binary must retain the device image byte for byte.
`review.py` derives the reviewer from the pinned lifetime check.
[Offline replay](../late_gates.py) verifies the release chain, build
and input identities, command order, independent review, exact archived
IDs and draft counts, mapping growth, snapshot lengths, page signatures
and branch observations. It uses no remote resources.

The eight MTP walks run in base, panel, residual, both and reverse
order. Always show the two repeats separately. The first four increments
are negative controls for changes in dispatch. Over the last six,
each half must reduce both median remaining PP time and summed full
PP time without increasing summed TG time. Remaining PP subtracts the
page survey and exposed worker waits. It still includes other stalls
and host work. Only the full timers contribute to PP and TG rates.
Page residency can vary despite identical physical input. The experiment
cannot establish automatic dispatch, end-to-end task quality, or gains
on all context lengths.
