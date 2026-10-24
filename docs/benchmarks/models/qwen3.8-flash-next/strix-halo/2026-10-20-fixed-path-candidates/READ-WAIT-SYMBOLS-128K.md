<!-- SPDX-License-Identifier: MIT -->
# R289: exact kernel ranges recover the saved reader wait

No new model run occurs. This analysis reuses the unchanged R285 capture and
rechecks all 31 collected hashes. Both failed full reviews and the 13 missing
wrapper reads at 6K/10K remain failures; naming existing frames does not recover
missing events. Normal R223 and all numerical kernels remain unchanged.

## Observed blocking site

The dominant stack is now bounded by the complete installed kernel ELF:

```text
entry_SYSCALL_64 -> do_syscall_64 -> __x64_sys_pread64
  -> filemap_read.cold -> folio_wait_bit_common
  -> io_schedule -> schedule -> __schedule
```

This stack owns **99.996274% of the summed off-CPU read duration**. The actual
call instructions pass bit 0; the matching installed header identifies it as
`PG_locked`. The wait state is `TASK_KILLABLE` (0x102). The reader waits for a
file-cache folio to unlock. This is neither a GPU block barrier nor evidence
that adding host threads or changing a numerical reduction will remove it.

The percentage is not a prefill wall-time fraction: the 32 readers overlap.
Across the captured reads, summed off-CPU time is 2,626.717 seconds while its
interval union is 84.830 seconds. Physical I/O, compressed-read completion,
codec execution and upstream worker scheduling are not separated by a blocking
stack alone. No compression-only cause or throughput improvement is claimed.

## Depth ledger from the same instrumented run

Each frontier appends 2,048 physical prompt tokens and performs TG128 ordinary
AR. These are diagnostic clocks from the saved trace, not a new unprofiled
benchmark or a comparison with the historical production throughput.

| Context | Instrumented prefill ms | Explicit core reader wait ms | Page-lock share of summed read suspension | Read association |
|---|---:|---:|---:|---|
| 2K | 1299.724 | 77.465 | 99.72340% | complete |
| 8K | 1612.818 | 278.677 | 99.99774% | complete |
| 10K | 2294.437 | 954.883 | 99.99746% | 3 unmatched reads |
| 12K | 2307.606 | 959.842 | 99.99740% | complete |
| 16K | 2302.858 | 936.857 | 99.99698% | complete |
| 32K | 2500.016 | 1101.677 | 99.99837% | complete |
| 64K | 2883.715 | 1449.029 | 99.99811% | complete |
| 128K | 3029.459 | 1520.558 | 99.99782% | complete |

The fully associated 8K-to-12K points increase prefill by 694.788 ms and the
explicit core reader wait by 681.165 ms. The earlier 8K-to-10K observation
remains valid for wrapper/core clocks, with three missing syscall records.
[All 64 saved depth rows](READ-WAIT-SYMBOLS-128K.csv).

## Identity and independent checks

The installed `vmlinux` GNU build ID matches `/sys/kernel/notes` exactly:
`8f95df4f779a817611a8b97fb6e508d3238138d4`. Its BTF hash matches both the
running kernel and R285's same-boot record. All **53,846 kernel ftrace
addresses** match the ELF's recorded mcount sites under one relocation,
including 53,234 unambiguous named witnesses. Mcount sites account for ENDBR
offsets; no guessed four-byte shift is applied. The 30,334 module witnesses
are not used to relocate the main kernel.

Resolution uses explicit symbol size and executable-section bounds, including
size-bearing `STT_NOTYPE` cold blocks and assembly entries. Zero-size labels do
not replace enclosing ranges. Real aliases are retained; gaps and ambiguous
overlaps stay unresolved. The old nearest-ftrace labels could name an unrelated
preceding function: its `is_mmconf_reserved` becomes `__schedule`, and its
`btrfs_file_mmap_prepare` becomes `folio_wait_bit_common`. The old partial
analysis explicitly warned that those names were not authoritative.

Independent `nm` output matches 137 ranges for 131 reached names. Every saved
stack ID and PC is re-extracted from the immutable raw capture. Of 1,579
distinct PCs, 1,539 resolve to bounded kernel ranges. Forty addresses outside
those ranges remain unresolved, affecting 287 stacks with 9.901 ms of summed
suspension. No module or retired JIT identity is invented for them. The entire
dominant stack is resolved.

Sixteen adversarial parser cases reject incorrect build/boot/BTF identities,
relocation, truncated notes, missing mcount sites, out-of-range addresses and
nearest-name extrapolation. Five focused CTests pass normally and with the
existing ASan/UBSan/LSan fixtures; no C17 or GPU product is rebuilt. The first
full-kernel metadata transfer timed out before collection; its partial artifact
is retained as failed. The bounded metadata-only retry succeeds. No remote
configuration, model, tracing attachment or GPU state is changed.

## Remaining work

Bind the qualified v4 read observer to the original-model workload to establish
complete syscall/wrapper association. Attribute page-lock completion upstream
before choosing another reader policy. Preserve R287's positive asynchronous
reader aggregate and its negative contexts; this analysis does not admit it or
fit a context cutoff. The 256K admission envelope and the broader PP/AR goals
remain open.

[Exact identities, tests, failures and evidence](../../../../../development/validation/qwen-read-wait-symbols-2026-10-24.json).
