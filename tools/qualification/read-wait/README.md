<!-- SPDX-License-Identifier: MIT -->
# Private buffered-read wait observer

This tool observes one owned process and one frozen Btrfs file identity and
byte interval. It does not change a kernel, read policy, model or benchmark.
It is built separately from the product:

```sh
cmake -S tools/qualification/read-wait -B build/read-wait
cmake --build build/read-wait -j2
ctest --test-dir build/read-wait --output-on-failure
```

Use `-DLIE_RW_SANITIZERS=ON` for host ASan/UBSan/LSan checks. A sandbox that
prevents LSan from inspecting its process is a failed check, not a leak pass;
retain that failure and run the same checks in a permitted environment.

`read-wait-capture --help` lists the bounded capture arguments. A frozen
qualification plan must identify the boot/BTF, helper and BPF object hashes,
TGID, inode, kernel device ID, Btrfs root ID, byte interval, time/event limits
and the non-root UID/GID. The helper opens only FD-owned links/maps, drops root
before readiness and drains in-flight calls before closing links. SIGUSR1 asks
it to stop accepting new reads and drain. No maps or tracefs settings persist.

The actual `pread64` entry/exit tracepoints delimit reads. Raw scheduler edges
are paired offline and intersected with each read interval to derive scheduled
CPU and off-CPU time. Observer preemption outside the recorded read interval
remains counted separately; it is never added to an earlier read-end timestamp.
Wakeups are reported only when observed; an absent wakeup is unknown. Kernel
stacks locate where readers stop. They do not establish every upstream
completion dependency, physical I/O bytes or a model critical-path fraction.
Concurrent duration sums overlap; the decoder also returns interval unions.
These are instrumented durations, not unprofiled throughput measurements.

Wire v3 (`LIERDW03`) stores96-byte read/switch-in/wakeup records and608-byte
switch-out records containing up to64 kernel PCs. Stacks are deduplicated by
their complete PC sequence offline. No stack-map hash ID is reused: the Linux
[stack-map implementation](https://github.com/torvalds/linux/blob/master/kernel/bpf/stackmap.c)
can return EEXIST on a collision, and ID replacement could mislabel earlier
records. Missing PCs, malformed padding, unmatched scheduler edges and dropped
events invalidate the capture. Previous wire versions require their retained
decoders.

Use `read-wait-decode.py` with the exact config, binary capture and JSON
lifecycle. An optional kernel symbol table must belong to the same boot.
Foreign identities, missing parent reads, partial events, dropped records,
inconsistent accounting and incomplete retirement invalidate a capture.
Empty captures fail; they never establish zero model waits.

The private fixture uses two newly created 1 MiB files. Cache advice is limited
to those owned files. It checks full returned bytes, target/decoy and boundary
selection, independent userspace clock brackets, plus wrong-device, wrong-root
and wrong-TGID negative controls. A fifth capture uses32 owned reader threads
and16384 additional320-byte reads; every returned payload is checked and the
temperature/deadline is polled while they run. It performs no model or GPU work.

R283's first `vfs_read` probe missed actual calls. The initial syscall version
passed the single-reader fixture, but failed R284 model capture. The concurrent
private fixture reproduced an observer-preemption accounting error; the next
version exposed a stack-map collision. All failures remain retained. Version3
passes five private captures,29 collected hashes, exact offline replay and
external process/program/link retirement. Its parallel capture has16387 reads
across33 threads (32 workers plus the fixture thread). This qualifies the
instrument under that fixture, not model performance or the historical
prefill cause.

[Concurrent qualification and evidence](../../../docs/development/validation/qwen-read-wait-concurrent-2026-10-24.json);
[earlier single-reader qualification](../../../docs/development/validation/qwen-read-wait-private-2026-10-24.json).

R285 completed its model walk and recorder with exit0, but the full frozen
review remains failed. Hidden kernel symbols blocked the first review; a
separate strict replay found13 wrapper reads without a selected syscall
record at6K/10K. Zero recorder errors/loss did not detect this coverage gap.
Model qualification must independently match wrapper and syscall identities,
bounds and counts. Do not weaken that gate or treat a partial ftrace function
map as complete symbols. The saved-data analysis labels62 fully associated
frontiers and two incomplete frontiers; it is not a full qualification pass.
[Recorded model coverage and limits](../../../docs/development/validation/qwen-read-wait-model128k-r285-2026-10-24.json).
