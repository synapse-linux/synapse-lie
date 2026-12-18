<!-- SPDX-License-Identifier: MIT -->
# Q4 reader waits across four and ten increments

## Q4 profile and mode comparison

Run `python3 -B tools/qualification/row-backing/residency/profile_join.py evidence ../eco-p00-roadmap/docs/development/validation`
from the qualification tree. The replay rechecks both sealed walks and
compares each 128-token sequence across AR and MTP within one profile.
Both orders agree. The extended and explicit profiles match in all 40
comparisons, including the per-mode counters. Default and explicit
outputs differ in 24 of 40 comparisons, all after the 8K frontier.
At 10K, output ID 11 becomes 1789 at zero-based index 2. Capture the
frontier logits and compare both continuations under the same prefix
before drawing a quality conclusion.

## Reader and context experiments

The [Q4 C1 context experiment](context/README.md) compares eager backing
with a smaller initial mapping using the same reader. See its separate
review and the two failed timing criteria before interpreting the 8K result.
The [20K replay](context/README.md#ten-frontier-diagnostic) also checks
the first growth during decode, prefill and snapshot restore.

The [late prefill comparison](late/README.md) holds the initial mapping
fixed and changes two explicit MTP dispatch conditions independently.
It preserves the original timers and shows which repeat missed each gate.

This private G01.B observer extends [the walk probe](../walk/generate.py).
Only the qualification CMake project under `../walk` builds the synthetic
reader. The normal server and benchmark have no added survey or logging.

From the unified tree, run the CPU checks in separate build directories.
Use a sanitizer-capable host outside a tracer for leak checking.

```sh
set -eu
for option in OFF ON
do
  dir=build/g01-q4-walk-survey-$option
  cmake -S tools/qualification/row-backing/walk -B "$dir" -DLIE_SANITIZERS="$option"
  cmake --build "$dir" --parallel 2
  ctest --test-dir "$dir" --output-on-failure
done
python3 -B tools/qualification/row-backing/residency/test_replay.py
```

On the December 16 build the local relink recipe and command logs are in
`evidence/g01-q4-residency-walk-build-20261216-r1/`. It reproduced the production
link first, regenerated the reader with `generate.py`, inserted the private
owner clocks from `../walk` and checked the linked HIP image. The observer
has its own binary SHA. Only the diagnostic process samples file pages,
worker block counts, host service categories and device events. It reads
the original GGUF. It has no alternate file or simulated cache eviction.

The [preceding uninstrumented comparison](../../qwen-mtp-confidence/README.md#q4-automatic-selection-through-8k)
and its dependencies must be available. The sealed survey archive is
`evidence/g01-q4-residency-walk-20261216-r1/`. With the retained
archives and the canonical roadmap worktree, check the exact commands,
source hashes, predecessor, retirement, original model
metadata, input tokens, all 3,072 generated IDs, speculation and clocks.

```bash
set -euo pipefail
p=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$p/replay.py" evidence --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-residency-walk-2026-12-16.json"
```

Each of the four PP2048 tickets per process has a separate sweep of sorted
unique pages at submission. A sequential `mincore` survey can race with
reclaim. The worker counter is thread-local input in 512-byte blocks.
It can include filesystem work beyond the requested payload. The FNV
fingerprint checks the sequence of pages across runs. Exact output and
input validation use the retained IDs independently.

A consumer wait counts from finding a ticket unfinished until its ready
timestamp. Decode cold coverage clips and unions missing-page read
intervals inside each such wait. Host and device spans can overlap. A
majority requires at least 50 ms exposed in the slower arm and an excess
wait in that direction strictly above half the elapsed difference.
Other costs may offset the change. The PP remainder subtracts the
survey and direct wait for diagnosis only. Keep the uninstrumented
timing decision and its negative pairs separate.

## MTP waits with the current GPU image

The December 17 private observer uses the `41dc051f6` production GPU
image. Keep `evidence/g01-q4-mtp-walk-waits-build-20261217-r1/`, its
sibling run `g01-q4-mtp-walk-waits-20261217-r1` and the preceding
repeat and walk receipts. From the unified checkout run

```bash
set -eo pipefail
r=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$r/mtp_waits.py" evidence --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" | \
  cmp - "$v/g01-halo-q4-mtp-walk-waits-2026-12-17.json"
python3 -B -m unittest discover -s "$r" -p 'test_*.py'
```

In `depths`, `pp` and `tg` retain all within-selector pairs. A change
of decode credits makes a TG pair unmatched. Compare `same_reads` as a
second restriction on individual call offsets. Physical read masks and
consumer waits can differ under the same settings. Only sample brackets
wholly inside the measured interval contribute to its GPU observations.
Each half spans exactly 64 emitted tokens. The poll count can be zero.
GPU graph duration overlaps stream waits. Keep the two clocks separate.

## Matched decode calls

Use the December 16 observer data and its control evidence from the
unified checkout. The command rechecks the sealed run and compares
current-a and current-b within each mode at 2K, 4K, 6K and 8K.

```bash
set -eo pipefail
r=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$r/decode_pairs.py" evidence | cmp - "$v/g01-halo-q4-decode-pairs-2026-12-17.json"
python3 -B -m unittest discover -s "$r" -p 'test_*.py'
```

Match position, emitted and reserved tokens, drafts and acceptances.
Retain positions where physical offsets differ. Split only at a call
boundary after 64 emitted tokens. In each call, intersect reads missing
one or more pages at issue with the consumer wait and count the union
once. The 1 ms subset uses the duration of the entire read before
clipping. These overlaps do not establish device I/O latency. Keep
results scoped to the observer build and distinguish service time
from the full generation timer.

## Physical index size and the time spent waiting

The eight December 16 diagnostic walks use the same control and compact
layouts as the [storage test](../../qwen-mtp-confidence/README.md#q4-raw-index-storage-at-release-capacity).
Build receipts are in `evidence/g01-q4-index-storage-observe-build-20261216-r1/`
and the previous observer directory above. The release-capacity comparison
keeps the original backing, fixed input, snapshot policy and both automatic
prefill selectors. The second fixture checks layout order and distinguishes
repeat noise from the signed compact-minus-control comparison.

With the retained archives and roadmap worktree, run

```bash
set -euo pipefail
p=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
bash evidence/g01-q4-index-storage-walk8k-20261216-r1/replay.sh
python3 -B "$p/index_waits.py" evidence --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-index-waits-2026-12-16.json"
```

## Fixed-address context growth

G01.B checks whether the runtime can grow the backing for one raw
index while preserving the address already used by a HIP graph.
The diagnostic does not link to the server or load a checkpoint.
It reserves 256 MiB of virtual addresses, maps one granule, captures
a 16-byte fill and launches it. After adding a second granule it
checks the first page's tail and the new zeros before replaying the
same executable. A final copy moves 64 distinct bytes across the
boundary in both directions. An unsupported device reports zero
launches. Failed operations, mismatches and failed retirement reject
the probe.

Run the CPU fixture with the matching HIP headers. The fixture
supplies its own HIP functions and links no device runtime. Run
LeakSanitizer outside a tracer.

```bash
set -euo pipefail
p=tools/qualification/row-backing/residency
sdk=$PWD/build/g01-hip-sdk-local
for instrument in OFF ON
do
  out=build/g01-context-pages-$instrument
  cmake -S "$p" -B "$out" -DHIP_INCLUDE_DIR="$sdk/include" \
    -DCMAKE_BUILD_TYPE=Debug -DPAGES_SANITIZE="$instrument"
  cmake --build "$out" -j2
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    ctest --test-dir "$out" --output-on-failure
done
python3 -B -m unittest discover -s "$p" -p 'test_*.py'
```

Build the probe locally with the matching SDK. Only the identity
command is part of the local smoke test. The separate `--probe`
command requires fresh coordinated admission on the target.

```bash
cc -std=c17 -O2 -Wall -Wextra -Werror -D__HIP_PLATFORM_AMD__ \
  -isystem "$sdk/include" "$p/context_pages.c" -L"$sdk/lib" \
  -Wl,-rpath-link,"$sdk/lib" -lamdhip64 -o "$out/bench"
LD_LIBRARY_PATH="$sdk/lib" HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 \
  CUDA_VISIBLE_DEVICES=-1 "$out/bench" --build-info
```

With the retained evidence and roadmap worktree, replay the sealed
provider observation and check the allocation formula against both
historical pairs without contacting the host.

```bash
set -euo pipefail
v=../eco-p00-roadmap/docs/development/validation
python3 -B tools/qualification/row-backing/residency/pages_replay.py evidence |
  cmp - "$v/g01-halo-context-pages-2026-12-17.json"
```

The proof covers only a graph fill and adjacent 4 KiB mappings on
the recorded host. Wider reads, full cache transfers, graph-captured
attention, cancellation and ownership in the model remain unverified.

## Independent Q4 C8 page sets

The complementary C8 probe uses eight independent 2,048-token
requests. Restore the initial n-gram history for each request.
The [offline reconstruction](c8_read_cost.py) checks the first
row set against the retained original fixture. It counts every page
touched by each predicted 320-byte row, including crossing rows,
before any resident row hits or deduplication between users.
The eight signatures are predictions for a future pre-submit
survey. These records contain no direct page residency samples.

```bash
set -eo pipefail
z=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$z"
python3 -B "$z/c8_read_cost.py" evidence "$v" |
  cmp - "$v/g01-halo-q4-c8-pages-2026-12-17.json"
```

### C8 worker reads

The private [generator](c8_instrument.py) checks the source hash
before adding the [C8 observer](c8_survey.inc) and the existing
sorted page survey to the buffered reader. Link its C17 object after
the [prompt probe](../../qwen-mtp-confidence/seed_peers/c8-prompt.c)
in the private benchmark. Preserve the native HIP image. Eight 32,768-row
gathers are required. The observer maps the original table with
PROT_NONE, samples mincore before dispatch and records worker hits
and thread input blocks. Samples span time. A page may change state
after observation. Decode uses the ordinary reader.

The [review](../../qwen-mtp-confidence/c8_q4_survey.py) verifies the
eight independent row and page signatures and bitmap lengths.
The [offline join](c8_measure.py) removes cached jobs before counting
missing pages, including rows crossing a 4 KiB boundary. A metadata-only
FIEMAP query with flags zero records logical runs relative to the PLE
view as [pages per extent, flags, repetitions]. The query stores no
physical addresses. Count an intersecting extent once per prompt.
This span cannot stand in for physical disk reads. Compare worker
input in 512-byte units with the actual process counter separately.

Run from the unified checkout with the sealed archives mounted under
`evidence/`. The diagnostic relink preserves the GPU code. Use native
cohorts for timing decisions. The shared helpers require NumPy
and `llvm-readelf`.

```bash
set -eo pipefail
z=tools/qualification/row-backing/residency
v=../eco-p00-roadmap/docs/development/validation
q=tools/qualification/qwen-mtp-confidence
r=$z/late/profile
export PYTHONPATH="$q:$r:$r/experts:$r/integrated/shared${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest discover -s "$z" -p 'test_c8_*.py'
python3 -B "$z/c8_measure.py" evidence |
  cmp - "$v/g01-halo-q4-c8-residency-2026-12-17.json"
```
