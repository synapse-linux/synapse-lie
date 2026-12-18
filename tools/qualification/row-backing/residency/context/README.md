<!-- SPDX-License-Identifier: MIT -->
# Q4 C1 context backing experiment

This private host overlay targets the retained 41dc051f6 build.
Only this diagnostic reads `LIE_DIAG_Q4_CONTEXT_PAGES=1` at session
construction. Both arms link the same image. The normal server and
benchmark have no new switch.

## Bounds

* Session creation charges every logical byte to the existing C17
  resource owner. Only six typed K, V and raw-index allocation sites
  in the target and predictor use the alternate creation path.
  Keep all pooled keys resident. The sparse selection binding accepts
  the full maximum block extent. Recurrent, rollback, draft, hidden,
  PLE and control storage retain their normal allocations.
* Require the recorded layout and 4 KiB HIP mapping granularity. For
  262,273 positions the two half arrays each hold 1,024 bytes per
  position and the float index is a 524,288-row ring with 512 bytes
  per row. Reserve the aligned full address range. Expose and clear
  16,384 rows on the owner's queue. The original initialization
  fence remains. The skip in lazy MTP prefill therefore sees zeros.
* `attention_wmma.hpp` bounds its context by start plus token count.
  The scalar split and triple-head paths use query position plus one.
  `indexer.hpp` stores at the current position and pools only complete
  blocks. Two additional 2,048-row chunks separate the last supported
  short frontier from the mapping boundary. Scope conclusions to the
  actual selected kernels. Check new consumers before expanding it.
* Cover the entire incoming frontier before graph or eager execution.
  This includes batch APIs, MTP and native and DS4 snapshot transfers.
  The DS4 transition validates the payload before the copy. Exact verify
  reaches Forward. In the segmented trial, cover the frontier plus
  4,096 rows, rounded up to 16,384-row segments. Beyond 12,288 rows,
  drain, map and clear only the missing segments, then drain before
  continuing. Clip the last extent to its reservation. Keep each
  address valid through graph replay. Never move an old extent or
  shrink it on rollback. Failure poisons further owner work. Retirement
  retains unfinished unmap, handle and address releases for retry.
* An 8K walk exercises four session lifetimes and three restore
  boundaries. It does not cross the growth threshold. The CPU fixture
  checks growth, an earlier frontier after growth, owner affinity,
  borrowing, premature retirement, budget, range checks and injected
  failures. It touches sentinel bytes on simulated CPU mappings.
  The ten-increment comparison exercises the first growth in decode at
  12K, prefill at 14K and snapshot restore at 16K, 18K and 20K. Only
  the last restore copies a prefix beyond the initial mapping. Each
  increment owns a new session. Distinguish this behavior from growth
  in a single long-lived session.

## Ten-frontier diagnostic

The original reader could record 516 tickets and the decode observer
could record 512 calls. The four-increment control still uses those
limits. The extended diagnostic sizes both from the same count. Each
frontier requires one prefill plus up to 128 decode calls. The first
failed attempt, the CPU limit reproduction and the replacement receipt
remain separate. No extra storage is allocated in the production path.

From the unified checkout, verify the generated inputs and replay all
recorded clocks, charges, output IDs, restore boundaries and releases.
The historical reference archive and both local receipts must be present.

```bash
set -euo pipefail
p=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$p/context" -p 'test_*.py'
python3 -B "$p/segments.py" evidence "$v" --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-context-segments-2026-12-17.json"
```

The `survey-ten-prompts` CTest checks 1,290 reader tickets. The same
generator writes the observer inputs with `--bundle-frontiers 10`.
Use the local `evidence/g01-q4-context-segments-20261217-r{1,2}/`
build and link receipts to reconstruct each arm. Keep observer
overhead separate from production throughput. Replay uses no GPU.

## Session lifetime and initial mapping

`../lifecycle.py` reconciles all 112 prior 8K and 20K client intervals.
It separates request time, queue, PP, TG, snapshot capture and restore.
The remainder includes preparation, teardown and observation. The first
visible token bounds the portion before generation. The original probes
did not time both ends of a session directly. Use the bounds to locate
a cost and the following experiment to test the attribution.

The private C1 comparison keeps the full 262,273-token capacity and
resource charge. For explicit physical input, `src/core_prompt.c` has
validated the prompt and output limit by the time `src/core_admission.c`
requests a resident sequence. The provider otherwise sees only the model
capacity at creation. Link wrappers in [scope.c](horizon/scope.c) time
that acquisition and the close of each non-null sequence. A synchronous
thread-local scope passes one number to the experimental allocator. It
rejects re-entry, clears the hint even on failure and keeps the stride
on the resource owner. No thread-local selection survives the call.
An asynchronous or reusable session would need explicit creation
parameters with a defined lifetime before this approach could ship.

Both arms map in segments with a 4,096-row guard. The fixed stride is
16,384 rows. The sized arm uses 32,768 rows if the prompt plus output
limit and eight verification positions would exceed 12,288. This
changes the mapping from the 12K request onward. It does not read
future input. Each request in this diagnostic ends with the same mapped
capacity in both arms. At 12K the fixed arm grows in decode, at 14K
in PP and at 16K, 18K and 20K during restore.

The local build receipt is
`evidence/g01-q4-context-lifecycle-20261217-r1/proof.json`.
The sibling `link.py` uses the recorded C17 flags, five objects from the
preceding ten-frontier run and GNU link wrappers for
`lie_core_resident_acquire` and `lie_sequence_close`. Use a fresh output
directory for rebuilds. Keep every sealed input intact. The verifier
regenerates the C overlay, checks both object sets and hashes the entire
device image including its unshared tail. No production target links
this probe.

For each mode, compare fixed/sized and then sized/fixed. At the final
three frontiers the sized arm must reduce summed restore time, keep
summed acquisition plus restore plus close from increasing, and keep
summed client time from increasing. Apply all three checks to each pair.
Report all ten points separately from this decision. The gate only tests
the allocation hypothesis. The C1 trace cannot qualify live reuse,
concurrent sessions or quality. The CPU fixtures inject mapping failures
at both strides and overlap two acquisition scopes on separate threads.

## Prompt pages and waits

From the unified checkout, reproduce the eight-walk page ledger and
verify the table against the retained receipt.

```bash
set -o pipefail
v=../eco-p00-roadmap/docs/development/validation
z=tools/qualification/row-backing/residency
python3 -B -m unittest discover -s "$z"
python3 -B "$z/residence_cost.py" evidence "$v" \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" | \
  cmp - "$v/g01-halo-q4-residence-cost-2026-12-17.json"
```

Use the physical token stream with the original history at each 2,048
boundary. Discard generated continuations when reconstructing prompt
rows. Count their observed reads separately when bounding pages that
earlier work could have targeted. Compare the sorted page signature
against the actual survey before joining clocks. The survey stores only
an aggregate count of missing pages. Whole-process counters include
other threads. Neither signal identifies a resident page individually.

The 10K–20K difference survives subtraction of the survey and exposed
reader wait. Check the late Q4 panel and residual guards in
`adapters/gufo-state/qwen-q2-gdn-panel16-edits.json` and
`adapters/gufo-state/qwen-q4-compact-final-edits.json` against the
composed executor. Require successful dispatch evidence, matching
outputs and full PP/TG clocks with unchanged allocation before
attributing a gain. Keep the 2K–8K controls and AR unchanged.

Run the following offline from the unified checkout.

```bash
set -eo pipefail
z=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$z" -p 'test_*.py'
python3 -B -m unittest discover -s "$z/context/horizon" -p 'test_*.py'
for check in lifecycle horizon
do
  python3 -B "$z/$check.py" evidence "$v" \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-q4-context-$check-2026-12-17.json"
done
```

## Local checks

Run the [isolated CTests](../README.md#fixed-address-context-growth)
in both configurations. The generator reads the local C17 root and
writes only to the fixture build directory. The private overlay adds
per-node state to that copy, leaving ordinary resources under their
existing operations and accounting. For the retained provider the
host build also consumes the following generated inputs.

```bash
set -euo pipefail
p=tools/qualification/row-backing/residency
u=.deps/gufo-state-access-g01-q2-sparse-dpp-auto-prov-r1
python3 -B "$p/context/generate.py" build/g01-context-host --provider "$u"
python3 -B -m unittest discover -s "$p" -p 'test_*.py'
```

The generated provider retains its upstream notices and the project's
pin and patches. Do not edit the generated provider in place. The
compiler arguments, archive order and link map are in the local
`evidence/g01-q4-context-owner-20261217-r1/` directory.
Recheck physical IDs, snapshot boundaries and every session
independently. The first review assumes one owner per process.
The offline correction checks one retired owner per increment.

For an optional local rebuild of **the four-frontier experiment only**,
run the following block with sources at
`1e0dc63e85edaf354b3cc442c9be9836160b0925`. The current overlay changes
growth and instrumentation. The offline replay reads the historical
overlay directly from Git. Keep the same pinned inputs, host flags
and archives. The retained build scripts are local receipts. Run from
the unified checkout after setting `p` and `u` above. Use fresh scratch
to preserve the measured binary. This produces a diagnostic executable
and checks the device image without running a model.

```bash
d=evidence/g01-q4-context-owner-20261217-r1
sdk=build/g01-hip-sdk-local
out=$(mktemp -d build/g01-context-replay.XXXXXX)
cp "$d/build.py" "$d/link.py" "$out/"
python3 -B "$p/context/generate.py" "$out/src" --provider "$u"
cc -std=c17 -O2 -Wall -Wextra -Werror -Iinclude -I"$out/src" \
  -D__HIP_PLATFORM_AMD__ -isystem "$sdk/include" -c "$p/context/context.c" -o "$out/context.o"
cmp "$out/context.o" "$d/context.o"
args=("$p/context" "$out" evidence/g01-q4-mtp-walk-waits-build-20261217-r1
      build/g01-q2-sparse-dpp-auto-prov-r1 build/g01-q2-sparse-dpp-auto-app-r1
      "$sdk" "$u/src/models/qwen38_flash_next")
python3 -B "$out/build.py" "${args[@]}"
python3 -B "$out/link.py" "${args[@]}"
```

Only the offline receipt replay is needed to verify the published table.

```bash
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$p/context_owner.py" evidence --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-context-owner-2026-12-17.json"
```
