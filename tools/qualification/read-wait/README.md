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

The actual `pread64` entry/exit tracepoints delimit reads. Scheduler switches
partition each selected read exactly into scheduled CPU and off-CPU time.
Wakeups are reported only when observed; an absent wakeup is unknown. Kernel
stacks locate where readers stop. They do not establish every upstream
completion dependency, physical I/O bytes or a model critical-path fraction.
Concurrent duration sums overlap; the decoder also returns interval unions.

Use `read-wait-decode.py` with the exact config, binary capture and JSON
lifecycle. An optional kernel symbol table must belong to the same boot.
Foreign identities, missing parent reads, partial events, dropped records,
inconsistent accounting and incomplete retirement invalidate a capture.
Empty captures fail; they never establish zero model waits.

The private fixture uses two newly created 1 MiB files. Cache advice is limited
to those owned files. It checks full returned bytes, target/decoy and boundary
selection, independent userspace clock brackets, plus wrong-device, wrong-root
and wrong-TGID negative controls. It performs no model or GPU work. R283's first
`vfs_read` probe missed actual calls and remains a retained failure. The
corrected syscall probe passed all four private captures and external process,
program and link retirement. This qualification does not establish model
performance or identify the cause of the historical prefill regression.

[Qualification and evidence identities](../../../docs/development/validation/qwen-read-wait-private-2026-10-24.json).
