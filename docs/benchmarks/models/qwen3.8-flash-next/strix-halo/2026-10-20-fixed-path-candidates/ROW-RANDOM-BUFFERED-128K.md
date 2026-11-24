<!-- SPDX-License-Identifier: MIT -->
# R212: buffered NORMAL/RANDOM through 128K

Status: **all 512 original-model jobs, frozen review and independent CPU replay
pass; 85 collected hashes and external closure verify.**
The 256 measured jobs are four complete ABBA walks. The two warmups and two
TG1 observer walks are retained separately. No production default changes.

Buffered RANDOM is not selected as a global default. All output IDs and unchanged numerical-module checks pass, but PP has 27 positive and 37 negative depth cells, with 26 entirely favorable observed ranges and four entirely unfavorable ranges; AR has 8 positive and 56 negative cells, with no adjacent-pair-confirmed positive cell. Preserve the large favorable PP cells (including 32K +51.994% and 64K +37.594%) and the 128K -32.493% regression. They do not justify fitting a context threshold to this single corpus/history: every depth uses different input, file-page residency carries between processes, and the two observer walks have different service histories from the throughput arms. RANDOM was executed successfully on the intended private buffered descriptor, yet it does not eliminate exposed slow reads. The remaining R02 question is missing-page filesystem service and legitimate request overlap, independently of the dominant numerical Q8/HC paths. No benchmark, model values, production algorithm or numerical precision is changed.

![Every measured depth and separate readiness observations](ROW-RANDOM-BUFFERED-128K.svg)

[All 64 depths, raw samples, adjacent comparisons and observed ranges](ROW-RANDOM-BUFFERED-128K.csv).
[All 128 separate readiness observations](ROW-RANDOM-BUFFERED-READINESS-128K.csv).
[Portable build, checks, results and closure](../../../../../development/validation/qwen-row-random-buffered-2026-10-22.json).

## Matched performance, not a comparison of different kernels

| Physical context | NORMAL PP | RANDOM PP | Change | NORMAL AR | RANDOM AR | Change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1014.100 | 1008.964 | -0.506% | 27.6902 | 25.8030 | -6.816% |
| 8K | 1372.377 | 953.791 | -30.501% | 27.7535 | 27.5580 | -0.704% |
| 16K | 1322.889 | 1017.047 | -23.119% | 27.6982 | 27.6830 | -0.055% |
| 32K | 855.685 | 1300.590 | +51.994% | 27.5520 | 27.5347 | -0.062% |
| 64K | 896.979 | 1234.189 | +37.594% | 27.1036 | 27.2250 | +0.448% |
| 128K | 1289.438 | 870.466 | -32.493% | 26.5962 | 26.5826 | -0.051% |

Rates are tokens divided by summed phase time of the two samples in each arm.
Each point prefills exactly 2048 new tokens and generates 128 ordinary AR tokens.
Physical context grows by 2048 to 131072 with unchanged exact-prefix restoration.
Two measured samples per arm do not define a confidence interval. Different
depths request different chunks; their signs are descriptive, not 64 independent
repetitions of one workload. Warmup does not guarantee all filesystem pages stay
resident, and ABBA does not remove every nonlinear history effect.

The canonical throughput command, with recorded paths substituted, is:

```sh
LIE_BENCH_FORCE_SNAPSHOT=1 "$BENCH" --model "$MODEL" --output "$OUTPUT" \
  --rope-scaling yarn2 --prefill-chunk 2048 --users 1 --warmups 0 \
  --ignore-eos --kv-live-session-cache off --suite corpus-walk-core \
  --tokens-file "$IDS" --ctx-alloc 262273 --ctx-start 2048 \
  --ctx-max 131072 --step-incr 2048 --gen-tokens 128 \
  --repetitions 1 --kv-cache-ram-mb 0 --restore auto
```

Two complete warmup processes precede measured ABBA. The separate observer
commands use TG1 and their own instrumented clients. Full environment and exact
argv for every process remain in the hash-verified `*-command.json` records.

| Phase | Positive / negative depths | Both adjacent pairs positive | Both negative | Overlapping observed ranges |
|---|---:|---:|---:|---:|
| PP | 27 / 37 | 26 | 10 | 34 |
| AR | 8 / 56 | 0 | 35 | 51 |

Largest observed slowdowns are retained, including small deltas inside variation:

| Phase | Context | RANDOM change |
|---|---|---:|
| PP | 102K | -35.321% |
| PP | 110K | -34.902% |
| PP | 104K | -34.872% |
| PP | 108K | -34.629% |
| AR | 2K | -6.816% |
| AR | 12K | -0.930% |
| AR | 4K | -0.826% |
| AR | 8K | -0.704% |

## Exactly one policy difference

Control and candidate compile the same C17 reader with
`LIE_ROW_RANDOM_ACCESS=0/1`. The selected reader is buffered, uses 32 workers and
privately reopens the original model descriptor. Candidate calls
`posix_fadvise(..., POSIX_FADV_RANDOM)` there; control leaves the fresh descriptor's
default advice. No payload, table size, row-cache capacity, ordering, GPU
arithmetic or benchmark path is changed. Cache-first and HC-mix-parallel
diagnostics remain OFF. No page eviction, model rewrite or host tuning occurs.

An identical startup-only wrapper in both clients verifies the actual file
device/inode, buffered mode, 32 workers and zero/one executed advice calls with
success. It has no per-read probes. The separate observed clients add the
existing dependency timing; their rates are not performance evidence. Bench and
server link the same owned reader, but HTTP/concurrency behavior was not run.

The complete numerical HIP module is byte-identical in all six bench/server/
observer compositions. Native output IDs match at every point, including all
128 generated tokens in measured/warmup walks. This is deterministic numerical
evidence for the frozen inputs, not a Terminal Bench quality result.

## What the readiness observations can establish

R211 associated almost every millisecond read with a missing filesystem page.
R212 tests access advice on the current buffered path, rather than reusing the
historical DIRECT/synthetic negative as a permanent veto. The exact dependency
partition is checked again: service equals overlapped plus exposed work, and
the consumer wait equals exposed time plus the post-readiness return tail.

| Context | NORMAL exposed wait ms | RANDOM exposed wait ms | NORMAL submit ms | RANDOM submit ms |
|---|---:|---:|---:|---:|
| 2K | 1.064 | 0.000 | 2.705 | 2.774 |
| 8K | 1265.332 | 0.000 | 1.893 | 1.907 |
| 16K | 0.000 | 1308.389 | 1.812 | 2.705 |
| 32K | 0.000 | 288.368 | 2.032 | 2.106 |
| 64K | 0.000 | 0.000 | 2.210 | 2.200 |
| 128K | 0.000 | 0.000 | 2.357 | 2.827 |

These are one TG1 observer walk per policy, after the throughput walks. Their
history differs from the ABBA samples. A change here is a mechanism observation,
not a subtraction that explains a measured throughput delta on another pass.
The reader counters cover intervening small AR requests up to each large gather;
they are not isolated prefill cache-hit rates. All costs and scopes stay in CSV.
Physical SSD bytes, compressed extent work, decompression, page-lock contention
and readahead amplification are not separately measured by this experiment.

The independently checked R209 prompt-address census also bounds the next cache
hypothesis: only 292,776 of 2,048,239 distinct gather-row requests have appeared
in an earlier prompt chunk (14.294%). At 128K the corresponding opportunity is
5,988 of 32,032 rows (18.694%); retaining every unique prompt row seen so far
would require 561,748,160 payload bytes before metadata/replacement overhead.
These are logical reuse counts, not proposed allocation, actual hit rates or
speed estimates. Intervening AR rows and parallel replacement are excluded.
Thus larger encoded retention cannot itself eliminate first-in-prompt reads;
it must be assessed alongside filesystem residency and a real memory budget.

The independently rechecked address geometry is also sparse within each gather.
At 128K, 32,032 distinct rows request 10,250,240 encoded bytes but touch 33,993
4 KiB pages and 31,458 geometric 128 KiB bins. Their address-space spans are
139,235,328 and 4,123,262,976 bytes respectively. These are **not measured device
reads or decompressed bytes**: the second number is conditional exposure if
each such bin were fetched in full. Actual extents, residency and shared work
are unresolved. Only 626 bins contain multiple requested rows, with at most
three per bin, so simply grouping by a large bin does not create dense reuse.
The 2K and 128K gathers have almost the same distinct-row count and payload;
later context does not mean a proportionally larger PLE gather. All 64 exact
address summaries and this arithmetic are retained in the portable record.

The read-only host check reports `7.2.2-1-cachyos`. In upstream v7.2,
[`generic_fadvise`](https://raw.githubusercontent.com/torvalds/linux/v7.2/mm/fadvise.c)
sets a file-mode flag for RANDOM, rather than preloading or evicting pages.
[`page_cache_sync_ra`](https://raw.githubusercontent.com/torvalds/linux/v7.2/mm/readahead.c)
then uses the requested range instead of adaptive generic lookahead, while
still calling filesystem read-ahead. The compressed, non-subpage path in
[`btrfs_do_readpage`](https://raw.githubusercontent.com/torvalds/linux/v7.2/fs/btrfs/extent_io.c)
can expand that range toward the extent end without an FMODE_RANDOM predicate.
**Inference:** successful advice is not proof of zero filesystem-level expansion.
This source reading does not bind the distributor patchset or prove which branch
each live read took; it explains why those runtime costs remain unresolved.

RAM0/liveOFF/SSD0 describes transformer KV retention. It does not turn off Linux
file-page caching or the encoded PLE row cache. The original BF16/160 table and
its bytes are preserved; no F32-to-F16 approximation is introduced.

## Why next-chunk lookahead cannot hide every wait in this curve

The existing shared core already hints the next chunk when it belongs to the
current known prompt and resource/checkpoint boundaries allow it. The C17
preparation owner derives its row history from the admitted parent, retains one
bounded lookahead and validates the later physical frontier before consumption.
Those mechanisms are present in `src/core_preparation.c` and
`src/models/qwen_preparation.c`; adding another callback is not the missing
algorithm.

The core begins its prefill work clock at preparation submission. A pending
binding allows preceding numerical work to overlap the same request; the reader
wait remains inside the phase cost. The prepared-row handoff validates the exact
frontier/history and does not silently fall back after explicit selection.
Moving the start timer after readiness would hide the cost instead of removing
it. The source identities and unresolved earlier-submission question are kept
in the portable record.

In this exact corpus-walk contract, each job restores its prior prefix and
prefills one new 2048-token chunk. Its next benchmark point is a later request,
not input already owned by this job. The one-chunk lookahead therefore has no
second pending prompt chunk to prepare here. Supplying future corpus rows before
the request would change the measurement. The current reader overlaps only
work that legitimately precedes its consumer; R211 measures about 19-22 ms lead
at the listed deeper points, much less than the slow read service.

This distinguishes incremental C1 latency from a multi-chunk cold prompt or
multi-session overlap. Those other regimes need their own complete request and
resource measurements. The canonical PP2048 reference remains unchanged.

## Checks, failures and closure

Eight standalone normal/sanitizer checks and six focused CTests pass. The actual
reader suite covers exact outputs, private-descriptor isolation, unsupported
advice, cancellation, errors and retirement. The startup-witness fixtures
exercise both policies on a private synthetic BF16 file. Twenty-one scope and
eighteen runner negative controls reject; four masked executable preflights and
the complete staged-archive identity check pass. CPU fixtures remain separate
from the 512 original-model jobs.

Two early local build failures are preserved: the observer enum/signedness
warning and an assertion expecting an explicit RANDOM=0 flag where the parent
provider inherits its zero default from source. Both stopped before remote
stage. The corrected build keeps all other parent link inputs unchanged.

- Plan: `e29b21c0e69fbdac031587fe465c0d764515b67ee103a0753bbf08b8088a223d`.
- Unchanged HIP module: `8e84fd136fc7fa17599bf61380e80def275ec18bcbfc22a8557435411ed5d92f`.
- Strong closure: `e31a4dd53f22353d4b4cab418b872cdd2608fec1b9cb2f5213787dcdfd4b737b`.
- Release: `11513877767bae4f35ad7fa4d16b24bc760302e34cead7ffff081c71a7b6f8d3`.
- Peak temperatures in C: `{"amdgpu/temp1_input": 89.0, "k10temp/temp1_input": 89.75}`.
- Independent CPU replay matches the frozen review exactly. External retirement
  verifies two empty owned process/group/KFD scans, model metadata and release
  tail. The standing original-five-FD waiver is explicit: no held/released-FD
  claim, no remaining owned GPU work and no future grant.

The complete commands, binary/source identities, all slow samples, warmups,
raw observer events, actual failure codes and receipts are retained under
`evidence/q2-ar-prefill-recovery-20261019/r212-row-random-buffered/`.

## Roadmap boundary

This closes the buffered-advice experiment within R02, not the whole readiness
family. Sixteen proposal families remain open. Q8/dense and HC numerical work,
deep-context attention/indexer, GPU/NPU proposals and resource scheduling remain
distinct. Current-composition 256K, C1-C8 and task-quality acceptance are separate
work; MTP optimization remains paused. No bandwidth ceiling or throughput target
is inferred from this diagnostic.
