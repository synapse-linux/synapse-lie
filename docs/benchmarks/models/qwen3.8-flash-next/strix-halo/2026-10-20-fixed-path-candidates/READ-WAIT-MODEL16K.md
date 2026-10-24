<!-- SPDX-License-Identifier: MIT -->
# R290 original-model observation failure

The original Qwen Q2 model completes all eight PP2048/TG128 C1 AR frontiers
through 16K with the frozen physical IDs and all native output witnesses.
The numerical GPU module is unchanged. The collector exits 1 and the frozen
independent full review does not run. All 28 collected hashes and external
process/group/BPF retirement checks pass. This is **not a qualified complete
trace or a throughput comparison**.

The stricter v4 counters expose 485 skipped read-entry and 1,022 skipped
read-exit program invocations; scheduler programs report zero. These counters
precede target filters, so 1,507 is not a count of missing target reads.
The selected-frame state also records 46,544 nested-entry errors and seven
selected reads without completion. A missing entry/exit can unbalance that
state and affect subsequent calls. The original failure is not rewritten.

Saved native wrappers independently provide the following instrumented times.
The missing-record column is a descriptive identity join, not a reconstructed
or qualified wait trace. No duration is assigned to absent records.

| Physical context | Profiled PP ms | Native reader service ms | Native reads | Missing recorded identities |
|---:|---:|---:|---:|---:|
| 2048 | 2082.905 | 876.632 | 32055 | 0 |
| 4096 | 1305.301 | 17.969 | 31991 | 3717 |
| 6144 | 1330.978 | 13.598 | 31790 | 3984 |
| 8192 | 1347.078 | 18.960 | 31891 | 7524 |
| 10240 | 1352.827 | 15.480 | 31848 | 7749 |
| 12288 | 1414.492 | 81.417 | 31938 | 6672 |
| 14336 | 2057.168 | 717.164 | 31995 | 7744 |
| 16384 | 2333.070 | 988.270 | 31730 | 6779 |

No native read or BF16 decode error is observed. Even the fully matched 2K
subset does not make the failed whole capture pass. Instrumentation affects
execution; these times must not be compared with unprofiled R287 PP/TG rates.

The same-boot installed kernel disassembly confirms that syscall tracepoints
invoke `trace_call_bpf_faultable` before the surrounding perf path disables
preemption. Its per-program guard is per CPU. The Linux change introducing
[this faultable execution path](https://kernel.googlesource.com/pub/scm/linux/kernel/git/torvalds/linux/+/57918341dd19e5ca8a77622ffae3db19e5ba4cc7%5E%21/)
explains that separation. This is consistent with preemption-induced skipped
invocations; the captured data does not reconstruct the exact scheduling
sequence that caused each miss. The installed raw-tracepoint and fentry
helpers also retain per-CPU protection, so merely switching to either is not
accepted as a fix.

The actual `__x64_sys_pread64` function inlines the read body; its separately
emitted `ksys_pread64` sibling is not this syscall caller. The next instrument
therefore tests owned entry/return probes on the actual wrapper, adds link-level
missed-hit/return-instance accounting and retains all existing coverage gates.
Private synthetic-file qualification precedes any new model capture.

Strong closure: `2ebc58660cbc2657d0997fa8222a427ebe60a9862640bec6e80fe3d844739e36`.
Release: `c111ca3b595a7ff7829d50dd5451aada1f58384ae8f2c7455aac8f31af08dcff`.
No active job or future reservation remains. R02, admission of the retained
asynchronous-row candidate, the 256K envelope and overall PP/AR goals stay open.
MTP remains paused.

[Machine-readable results and exact audit hashes](../../../../../development/validation/qwen-read-wait-model-failure-2026-10-24.json).
