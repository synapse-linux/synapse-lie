<!-- SPDX-License-Identifier: MIT -->
# Q4 automatic selection beyond the fourth prompt block

G01.B / ECO-P0-02 and ECO-P0-05. The normal C17 selector in
`src/models/qwen_moe_vector.c` admits one full chunk at capacity 4096.
At 262273 it admits full aligned chunks ending at 2K, 4K, 6K and 8K.
The [earlier experiment](../README.md) set five explicit options
throughout. Those settings bypass the automatic cutoff.

The server and the core benchmark pass the worker's configured
`max_active` through `src/core_model_admission.c` to `adapters/gufo.cpp`,
which assigns `options->decode_concurrency`. The gfx1151 provider recipe
`adapters/gufo-state/qwen-q4-prefill-recovery-edits.json` requires
width one and no vision for the automatic profile. A server with eight
configured slots and one current client fails this C1 condition.
No HTTP or concurrent serving result follows from this walk.

## Experimental change

[chunk.h](chunk.h) delegates to the original selector and additionally
admits only aligned starts 8192 through 18432 with 2048 tokens and
capacity 262273 in the trial. The surrounding host checks still require
ordinary full-trunk Q4 text prefill. [instrument.py](instrument.py)
generates a private host source against the retained ten-block control.
No production flag is introduced. This experiment keeps the existing
GDN and deferred residual MTP exclusions after 8K. A new stage would
require fresh coordination and storage admission.

The single executable uses four AR and four MTP walks. Each half
reverses the order within each mode. The only selector difference
within a pair is `G01_Q4_PROFILE_20K`. All five legacy profile fields
are absent. Each successful full prompt reports its starting position,
MTP state, shared-prompt bit, automatic eligibility, resolved mask,
GDN and residual calls, wide down calls and compact last-row calls.
A wide down call counts one layer after successful host dispatch of
its tiles. It does not count individual GPU kernels.

The reviewer records differing continuations explicitly. The score
requires archive-exact trial outputs and counts. Direct attribution
also requires identical outputs and counts across arms, an initial
residency difference at most 4 GiB and an absolute difference in
summed missing pages at most 10% of all late page observations.
These limits are a screen for large I/O differences. A matching band
cannot prove an identical page set. The late total PP and per-block
median remainder must both improve and total TG must not regress
in either order. The first four blocks are controls. Throughput uses
the original timers. A free continuation with different routes only
supports an end-to-end comparison.

## Reproduce from local evidence

Use the unified worktree with the adjacent roadmap checkout. The
private directory `$d` holds the immutable plan, raw command vectors,
host relink commands, build receipt, independent review, storage,
release and external checks. The C17 boundary fixture links the real
selector but does no model work. The replay verifies the parent,
the preserved HIP image and reviewer, recomputes timing and page
observations, and checks the published table and receipt.

```bash
set -euo pipefail
z=tools/qualification/row-backing/residency
r=$z/late/profile
d=evidence/g01-q4-profile-routing-20261217-r1
v=../eco-p00-roadmap/docs/development/validation
prov=build/g01-q2-sparse-dpp-auto-prov-r1
python3 -B -m unittest discover -s "$z"
python3 -B -m unittest discover -s "$z/late"
python3 -B -m unittest discover -s "$r"
cc -O2 -Wall -Wextra -Werror -pedantic -std=c17 -Iinclude "$r/chunk.c" \
    "$prov/libgufo_core.a" -o "$d/verify-bound"
"$d/verify-bound" | cmp - "$d/bound.log"
python3 -B "$z/automatic_profile.py" evidence "$v" \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" | \
    cmp - "$v/g01-halo-q4-automatic-profile-2026-12-17.json"
```
