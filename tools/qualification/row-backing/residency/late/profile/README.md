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

## Fifth-block decisions at 10K

The original walk first changed a greedy output at index two after
the fifth prompt block. The two profiles had already emitted IDs
`[11, 198]`. The table shows the next two leading scores on the same
10,240 physical prompt tokens. The margin is score(11) minus score(1789).

| Last block | ID 11 | ID 1789 | Margin | Selected ID |
|---|---:|---:|---:|---:|
| Current cutoff | 11.023517 | 10.910601 | +0.112916 | 11 |
| Extended profile | 10.914001 | 10.951871 | −0.037869 | 1789 |

Use the sealed profile executable with the original 20K token file.
Keep the original AR settings and change `--ctx-start` and `--ctx-max`
to 10240, `--gen-tokens` to 3 and add `--ar-frontier-details`. Use a
new output file per request. This is a fresh single point, five chunks
and no restore. It reproduces the first three IDs from the incremental
AR and MTP streams in both orders. Only the fresh AR requests collected
scores. The full 248,320-element F32 row hashes differ even at the
first two positions where the winners agree.

The [reviewer](frontiers.py) defines all 14 requests, changing only
the following controls after the common four chunks.

| Comparison | Intervention | Observed fifth-block host counts |
|---|---|---|
| Automatic profile | `G01_Q4_PROFILE_20K=0/1` | Panel / deferred HC / wide down 0/0/0 and 36/47/48 |
| Panel only on base | `LIE_DIAG_QWEN_GDN_SSM_PANEL16=1` | 36/0/0 |
| Extended without late panel | `LIE_DIAG_QWEN_LATE_GDN_PANEL16=0` | 0/47/48 |
| Extended without deferred HC | `LIE_DIAG_QWEN_Q4_LATE_RESIDUAL=0` with and without late panel | 36/0/48 and 0/0/48 |
| Extended with late expert-major order disabled | `LIE_DIAG_QWEN_Q4_MIXED_LATE=0` with both fusions on or both off | 36/47/48 and 0/0/48 |

None of these individual controls changed any full row hash within
its profile. The last switch controls the gate/up eligibility test.
There is no independent device trace for its ordering. The counters
only establish host dispatch. The 48 wide down calls still distinguish
the two groups.

For these Q4_K / MXFP4 weights, [the host selector](../../../../../../src/models/qwen_moe_vector.c)
keeps the generic Q5_1/Q8_0 WMMA condition false. Without the specialized
profile, `Executor::MoeExperts` follows the Q4 pair MMQ, F32 SwiGLU
and MXFP4/Q8_1 vector path. The wide path narrows inputs to F16,
pairs gate/up, then feeds F16 activations to tiled MXFP4 down.
This changes arithmetic without changing the model file. These controls
cannot establish which answer is better. The later
[expert comparison](experts/README.md) separates the arithmetic
contributions on the same first-layer row. Keep the 8K cutoff
until quality and timing qualify.

Run the local replay from the same worktree. The SHA checks bind the
source, immutable inputs, observer rows, paired runs, releases and
external scans. It opens no GPU and changes no model state.

```bash
set -euo pipefail
r=tools/qualification/row-backing/residency/late/profile
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$r"
python3 -B "$r/compare_frontiers.py" evidence | cmp - "$v/g01-halo-q4-10k-scores-2026-12-17.json"
```

## Two five-block task controls

The first attempt used `--suite core --chat-file`. The diagnostic
[wrapper](../../context/horizon/scope.c) requires physical tokens and
an explicit checkpoint. The first job exited 1 before acquisition.
Keep that failure separate from the model scores. The retry changed
the input protocol and kept the two questions.

For each [fixture](tasks.py), render 429 numbered filler entries with
thinking disabled and no tools. The offline [grader](score_tasks.py)
checks the template, vocabulary and merges in the retained Q2 metadata
against the joint Q2/Q4 tokenizer receipt. It re-encodes each 10,240-token
input and checks every physical ID. Only Q4 weights ran inference.
Use one fresh AR point in `corpus-walk-core`, five chunks of 2,048,
YaRN2 and capacity 262,273. No state was restored. Reverse profile
order on the second task.

| Task | Required answer in both profiles | First end marker (zero-based) | Matching IDs |
|---|---|---:|---:|
| Exact recall | `VIOLET-42` | 6 | 8/8 |
| Structured math | `{"remaining":362}` with an integer | 12 | 15/15 |

With `--ignore-eos` the jobs finish at the token limit. Require an
actual `<|im_end|>` and grade the text before it. Include all subsequent
IDs in the equality check. These two examples leave native chat,
automatic stopping and quality on the divergent corpus unresolved.
No throughput figures come from this diagnostic.

Run with the variables above, Jinja2 and the retained evidence.

```bash
python3 -B "$r/score_tasks.py" evidence "$v" | cmp - "$v/g01-halo-q4-10k-tasks-2026-12-17.json"
```
