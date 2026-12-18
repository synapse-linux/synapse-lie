<!-- SPDX-License-Identifier: MIT -->
# Q4 prefill components under identical decode histories

G01.B, ECO-P0-02/05. The [12K comparison](../README.md) established
that a prefill change survives a restore. Here the decoder consumes
the same physical tokens on each arm. The diagnostic reads the raw
248,320 target logits **before** it queues each token, records a SHA256
of the F32 vector, and checks that decode emits exactly that ID and
advances one position. No rate from this observer qualifies as PP or TG.

Follow the [projection crossover](projection/README.md) for the separate
gate/up and down controls behind the 14K decision.

## Component controls

Halo C1 AR, original Antirez Q4, build `170342c0c` with a diagnostic
host relink, capacity 262,273, YaRN2, 2,048-token increments from 2K to
18K, serving cache disabled. Eight restores per walk, zero replay.
[Exact options and checks](matched_review.py) include the dispatch
witness and the two frozen continuation hashes. The order was base,
full, wide, panel, HC, order control, full, base, then the three corpus
walks in base, wide, full order. The repeated arms agreed exactly.

| Profile after 8K | GDN panel | Deferred HC | Wide down | Seventh choice at 14K | Logit 11 minus 248068 |
|---|---:|---:|---:|---:|---:|
| Base | 0 | 0 | 0 | 11 | +2.16186 |
| Wide | 0 | 0 | 96 | 248068 | −0.32175 |
| Wide with panel | 36 | 0 | 96 | 248068 | −0.32175 |
| Wide with HC | 0 | 47 | 96 | 248068 | −0.32175 |
| Wide with both (full) | 36 | 47 | 96 | 248068 | −0.32175 |
| Wide with late mixed order disabled | 0 | 0 | 96 | 248068 | −0.32175 |

The counts are host submissions per later chunk. Every arm submitted
36/47/96 through 8K. At 14K the preceding six generated IDs are
11, 198, 11, 198, 11, 198. Changing the expert path alone reproduces
the shift. Every extended arm has the same full-vector digest at all
35 late reference positions. The order override is a host control.
This does not isolate a particular device kernel, the contribution of
gate/up versus down, or the layer where the decision changes.

The short controls follow the original free AR prefix until the first
different draw. An initial run exited 1 when it attempted to force EOS
248046 at offset 4 at 10K. All 33 available vector digests matched
the original free base. Keep that failure. The [new stream](matched_ids.py)
replaces the forbidden tails at 10K and 16K with corpus IDs. Compare
to free generation through the stop decision itself, then stop that
comparison. The fixed 14K history and the separate corpus are intact.

## Held-out physical tokens

Use the next 128 IDs in the archived physical stream at each frontier.
At 2K–8K all 512 score vectors agree across the three profiles.
Wide and full also agree on every later vector. Mean negative log
likelihood (NLL) uses natural logs and lower is better. Top-1 counts
the positions where the highest raw score belongs to the corpus ID.

| Depth | Base NLL | Full NLL | Base / full top-1 out of 128 | Different top ID |
|---|---:|---:|---:|---:|
| 10K | 8.031455 | 8.035074 | 5 / 5 | 3 |
| 12K | 7.686214 | 7.670248 | 7 / 5 | 6 |
| 14K | 7.885343 | 7.884152 | 12 / 12 | 1 |
| 16K | 8.115008 | 8.118967 | 17 / 17 | 1 |
| 18K | 7.725853 | 7.740398 | 9 / 8 | 4 |
| All five | 7.888775 | 7.889768 | 50 / 47 out of 640 | 15 |

Loss fell at 332 positions and rose at 308. The pooled change is
+0.000993 nats/token on this one discontinuous stream. It cannot
establish general task quality. Preserve the [measured prefill
gains](../../README.md#separate-mtp-prefill-paths-at-10k) independently
of TG. Keep the 8K automatic cutoff for now. Qualify the panel on the
original expert path separately and compare expert arithmetic on
matched natural tasks before promoting wider execution.

## Replay

Use the unified qualification worktree with the archived evidence,
the roadmap worktree alongside it and the same environment as the
[previous replay](../README.md). Run from the repository root.

```sh
r=tools/qualification/row-backing/residency/late/profile
i=$r/integrated
v=../eco-p00-roadmap/docs/development/validation
export PYTHONPATH="$i/choices/components:$i/choices:$i/shared:$i:$r:$r/experts:tools/qualification/qwen-mtp-confidence${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest discover -s "$i/choices/components"
python3 -B -m unittest test_halo_storage
stage=evidence/g01-q4-components-14k-20261217-r2
python3 -B "$i/choices/components/matched_result.py" evidence "$v" > "$stage/recheck.json"
cmp "$stage/recheck.json" "$v/g01-halo-q4-components-2026-12-17.json"
```

[matched_result.py](matched_result.py) checks both closures, the
interrupted submission, retained archives, the compiled HIP image,
host inputs, prior free AR scores and all 3,960 pre-force vectors.
The CPU fixture [test_matched.c](test_matched.c) uses the generated
header from `matched_ids.py evidence <directory>/matched_ids.h`.
Compile with C17, `-Iinclude -I<directory> -lcrypto -lm`. It exercises
range and position checks, cancellation and nonfinite scores. It
provides no inference evidence.
