<!-- SPDX-License-Identifier: MIT -->
# Original per-file HOST row gathering

The original-cycle PLE inference candidate now uses a shared C17 mapped-byte
gather instead of its preceding sorted/coalesced pread path. This restores the
selected HostTable row-copy algorithm. HOST qualification covers bytes, actual
job partitions and ownership. A fresh ARM64 SDK now passes40 controls, followed
by new native/original C1/128K GPU runs with2090 complete fields/2.83GB and the
original numerical dispatch identical. The actual mapped gather is selected;
whole memory/batch/transfer review remains required before performance timing.
[Current model integration receipt](CUDA-QWEN-PATH.md).

## Shared core and model binding

`lie_weight_mapping` maps the existing owned shard FD read-only, with
`MAP_PRIVATE`, no eager read/lock/prefetch and best-effort RANDOM advice.
Pre/post identity checks retain the existing ordinary-mutation policy. The
creator owns checked unmapping; immutable tensor views may be borrowed by I/O
workers, and every reader/view must retire before close. Failed munmap retains
the handle and file loan. Partial creation likewise retains any mapping that
cannot be retired. This is a generic weight-file primitive, not a PLE/HTTP type.

`lie_row_gather` accepts borrowed byte sources, three row widths, source-file
groups and selected matrix/row pairs. It performs no model forward, file syscall,
thread creation, per-call allocation, cache or numerical conversion. The
generic shared pool supplies worker policy separately. It preserves the frozen
`HostTable.gather` rules:

| Rule | C candidate |
| --- | --- |
| Group order | First-use file IDs in increasing order |
| Within a group | Original destination-index order, including repeated source rows |
| Small gather / W1 | One inline job per used file, on its I/O dispatch worker |
| Threaded threshold | At least1024 selected rows and more than one configured gather worker |
| Pieces per file | max(1,min(W,group_count/512)) |
| Uneven pieces | Balanced split; first remainder pieces contain one extra row |
| Job | Gather then scatter words, scales and biases, in that order |
| Submission | All jobs in one dispatcher call, including batches larger than64 |

Caller scratch holds group indices, actual pieces and temporary copied rows.
`lie_row_gather_inspect` exposes these completed submission indices read-only;
the oracle compares actual jobs, rather than a reconstructed native algorithm.
Writable spans and all selected bounds are validated before copying. On any
failure, output is invalid and successful statistics are not published.

`lie_qwen_ple_host` owns PLE file mappings and binds global IDs through the
existing verified hash geometry/shard ends to the generic row copier. It
retains metadata once, sharing the same mappings between current/future lanes.
Components of an original-path shard must share a file. Split-file affine
bindings remain supported by the separately named legacy pread API.
`lie_qwen_ple_pipeline` now selects this adapter for original-cycle inference,
plans its scratch/mapping metadata and complete-batch pool capacity, and retires
all read-ahead, direct consumers, future queues and gather workers before maps.
The existing execution ABI3, accepted-history frontier and GPU loan retirement
are unchanged.

## Accounting and limits

Owned heap includes mapping descriptors, fixed result/temporary scratch,
future keys and complete-batch metadata. Queue bytes and explicit512 KiB
worker stacks remain separate. `ple_mapped_gather.mapped_virtual_bytes` reports
whole-file address-space mappings, including separate maps held by different
tables. It is neither resident RAM nor disk bytes and is not added to the heap
budget. Page-cache residency and actual full-model memory fit need measurement.

Mapped source/staged byte counts include every duplicate row copy.
`lie_affine4_gather_stats.unique_rows=0` means unknown for this path;
`read_calls` counts mapped component-copy jobs, not pread syscalls. The legacy
API retains its unique-row/coalesced-read statistics. The bench explicitly
labels the mapped source-byte scope. Reused futures and unused/detached work
retain the existing consumed-versus-reader accounting distinction.

The original also creates typed component mappings used by optional
lock/prefetch helpers. This candidate aliases component spans into each byte
file mapping used by gathering. Its fixed temporary allocation, raw pools,
additional direct worker and per-session pinned staging are still distinct
physical choices. Exact PLE transfer placement, full memory allocation, broader
batching, dynamic cache growth and whole-engine parity remain open; equal HOST
bytes and jobs do not qualify those choices or a speedup.

## Source-bound qualification — 2026-10-06

Eleven focused CTests pass in GCC Debug, Clang Release and GCC
ASan/UBSan/LeakSanitizer:33 executions, with leak detection enabled outside the
known unsupported ptrace sandbox. Read-only mmap flags/no eager pread, rank-3
component offsets, bounds, foreign-owner refusal, ordinary mutation, partial
creation and failed unmap retirement pass. PLE tests cover two shards sharing
one file, verified hashes, duplicate-preserving bytes and rejection before
payload access after truncation. Two real caller queues share1/4/16-worker
limits with64/257 complete-batch items, failure ordering and actual retirement.

Eight cases execute the unchanged frozen `HostTable.gather` AST body from
TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788 plus recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. All original source hashes are checked
before/after. Inputs are synthetic bytes, not model weights. Tests cover
1/1023/1024/1537/2049/32768/40961 selected rows,1/4/16 workers, shared files,
duplicates, uneven balanced parts and a78-job single submission. Full triplet
bytes and exact per-job destination indices match. The threaded oracle records
the original pool submission and executes its actual copies on Python workers.
No Torch/CUDA/model import occurs.

Per configuration, these eight comparisons accompany three unchanged
ReadAhead/key cases, two actual next-piece forecasts and five complete
raw-to-pinned byte comparisons:54 original comparisons in total.
Preparation CTest8 (incorrect expected mapping-call count), build2 (fixture
indentation warnings) and offline receipt assembly1 (wrong oracle filename)
remain retained with their actual exits. Corrected controls pass.

```sh
python3 -B tools/run-ple-pipeline-host.py --output evidence/ple-mapped-host-fresh
python3 -B tools/run-ple-pipeline-host.py --san --output evidence/ple-mapped-san-fresh
```

The final dispatcher-alias guards refuse before copying source-row indices or
overwriting borrowed dispatch metadata. Their explicit malformed-input controls
pass in all three configurations; the preceding qualified source remains
immutable in the earlier receipt.

The [qualified receipt](benchmarks/2026-10-06/read-ahead/mapped-gather-host-qualified-r2.json),
SHA256`d63a6083a64f1dc9c1d80c798fbfc5b57bd4062c1df4f9d2a44fa9b4908ecf73`,
binds47 tested sources,33 binaries,164 raw files, command exits and all oracle
results. It accepts only these HOST byte/job/lifetime gates. Earlier actual
128K model witnesses bind preceding sources and do not qualify this new gather.
No remote connection/build, GPU lease/run, model hash/conversion, service
activation, tuning or publication occurs in this checkpoint.
