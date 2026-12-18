<!-- SPDX-License-Identifier: MIT -->
# Q4 prefill reader experiment

This directory contains a private host-side comparison for Halo C1. The
normal bench and server exclude the generated reader. Build the CPU fixture
in a fresh tree with `cmake -S tools/qualification/row-backing/prefill -B "$out"`,
then `cmake --build "$out" -j2` and `ctest --test-dir "$out" --output-on-failure`.
Repeat with `-DLIE_SANITIZERS=ON` in a separate tree. The fixture uses small
synthetic BF16 files. It checks row contents, complete and split pages,
interrupted and partial reads, failed probes, absence of the plain file,
demand traffic and a smaller prefetch.

The trial generator rejects any unreviewed change to the original C reader.
The two arms use one relinked binary, with the original buffer policy and HIP
image. A has no alternate. B requires the existing sealed range via the private
`G01_PP_REUSE_DIRECTORY` setting and opens it with creation disabled. The Q4
source starts at byte 74,879,795,200 and contains 320,001,536 rows of 320 bytes
each. A previous full comparison and immutable source and backing identities
are prerequisites for interpreting the trial. A new copy would have separate
storage and preparation costs.

Only the original 32,768-row prefetch geometry enters the experiment.
A worker checks residency immediately before its first read of a row.
If every page is present the reader uses the original file. Otherwise it
selects the same row at its offset in the plain table. No operation
forces eviction or preloads future input. Demand reads retain the original
descriptor. Cached rows can avoid both storage paths. The printed counters
are per-reader original and alternate selections, then bypass read calls
including retries. They cannot attribute misses to a particular frontier
or exclude indirect effects on later decode. A residency sample can become
stale during a read.

## Offline verification

From the technical checkout run the following against the retained evidence.

```sh
tool=tools/qualification/row-backing/prefill
run=evidence/g01-unified-pp-misses-20261213-r1
build=evidence/g01-unified-pp-misses-build-20261213-r1
reference=evidence/g01-unified-ar-tail-first2k-20261213-r1
python3 -B "$tool/test_replay.py"
python3 -B "$tool/replay.py" "$run" "$build" "$reference" --table
```

Omit `--table` to obtain the per-run data and receipt hashes. Use
`--check-table FILE` to reject missing, duplicate or numerically stale rows.
The first order is AR ABBA then MTP BAAB. To verify the second order,
use the following command.

```sh
second=evidence/g01-unified-pp-misses-reverse-20261213-r1
python3 -B "$tool/replay.py" "$second" "$build" "$reference" --previous "$run" --table
```

Add `--pooled` to this last command for the median and range of all four
individual rates per arm and depth. The predeclared decisions remain
separate for each order. VM counters cover all host activity during a
process, including model load. They cannot isolate the reader's I/O.

The second window runs MTP ABBA then AR BAAB. It flips the position of
each control relative to its own trial. Reversing the full list alone
would retain the original two patterns. Each reported pair uses the same
suffix in both arms. Columns list pair a before b, even if b ran first.
The screen requires nonnegative PP changes and at most 2% TG loss in **both**
pairs at every depth. Report output identity, draft counts, path reach and
timing separately. A pass here warrants independent confirmation. It does
not qualify another shape, a different model or a permanent storage policy.
