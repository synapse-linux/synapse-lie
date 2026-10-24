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

By default the actual `pread64` entry/exit tracepoints delimit reads. Raw scheduler edges
are paired offline and intersected with each read interval to derive scheduled
CPU and off-CPU time. Observer preemption outside the recorded read interval
remains counted separately; it is never added to an earlier read-end timestamp.
Wakeups are reported only when observed; an absent wakeup is unknown. Kernel
stacks locate where readers stop. They do not establish every upstream
completion dependency, physical I/O bytes or a model critical-path fraction.
Concurrent duration sums overlap; the decoder also returns interval unions.
These are instrumented durations, not unprofiled throughput measurements.

Wire v4 (`LIERDW04`) stores112-byte read/switch-in/wakeup records and624-byte
switch-out records containing up to64 kernel PCs. Reads include the actual FD
and observed entry/exit CPU identities as well as offset and length. The
decoder also accepts retained v3 (`LIERDW03`,96/608-byte) captures, without
inventing their missing identity fields. Stacks are deduplicated by
their complete PC sequence offline. No stack-map hash ID is reused: the Linux
[stack-map implementation](https://github.com/torvalds/linux/blob/master/kernel/bpf/stackmap.c)
can return EEXIST on a collision, and ID replacement could mislabel earlier
records. Missing PCs, malformed padding, unmatched scheduler edges and dropped
events invalidate the capture. Versions before v3 require their retained
decoders.

Every observed target-TGID syscall entry must partition into selection, one
explicit rejection (stopping, FD, file, inode, device, Btrfs root, empty length
or byte range), or an entry error. Missing/overflowing/inconsistent counts
invalidate completeness. This partition cannot see a program that was never
entered. The collector therefore queries each of its four owned programs'
`bpf_prog_info.recursion_misses` before accepting reads and after detachment,
checking the program IDs and returned ABI length. Unavailable, decreasing or
nonzero-delta counters invalidate a complete capture. The
[Linux program-info API](https://github.com/torvalds/linux/blob/master/kernel/bpf/syscall.c)
exposes this counter separately from the observer's ring-buffer losses.
It covers program invocations **before** the target filter: a nonzero count is
not proof that a particular target read was lost. No global statistics/sysctl
setting is enabled, and this is not a retrospective explanation of R285.

The separately linked row-service wrapper now emits `LIRSVC02` 104-byte records
with FD, signed offset and observed CPU brackets. Its decoder still supports
the historical 80-byte R209 format. It preserves exact return values, errno,
EOF/errors and overlap rejection. `associate_reads` requires the v4 syscall
records and every explicitly supplied wrapper call to match by thread, FD,
offset, requested/returned bytes and time containment. Duplicated, missing or
foreign calls remain failures. CPU IDs need not agree across the user/kernel
bracket, because migration can occur between observations. No wrapper or BPF
observer is added to the normal product or throughput comparison.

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

R289 separately recovers the saved main-kernel PCs through
`kernel_symbol_ranges.py`. The installed ELF must match the running/captured
boot, GNU build ID and BTF. Ftrace addresses only establish relocation against
the ELF's actual mcount sites; they are never interpolated as function ranges.
Explicit nonempty ELF ranges include cold `STT_NOTYPE` blocks; labels do not
truncate their parent, aliases remain visible, and gaps/overlaps are unresolved.
Module and retired JIT addresses outside these ranges remain unclassified.

All 53,846 kernel relocation witnesses match; independent binutils verifies
137 ranges. The dominant saved stack is completely resolved to a `PG_locked`
wait, but the old 13 missing reads/full-review failures and upstream completion
mechanism remain open. Sixteen adversarial parser tests cover wrong identities,
relocations, note truncation, explicit boundaries and nearest-name rejection.
This is local saved-data analysis, not a new model qualification or speed claim.
[Exact symbol evidence](../../../docs/development/validation/qwen-read-wait-symbols-2026-10-24.json).

R288 qualifies this v4 accounting on the same-boot `.157` kernel, using five
new private-file captures. The parallel case matches all 16,387 selected reads
across 33 threads to independently recorded FD/offset/count/result/time brackets;
the single-reader case matches 3. The wrong-device/root/TGID captures remain
empty with expected exit 1. All 20 owned program statistics are readable after
root drop, with zero recursion-miss deltas. Entry outcomes reconcile exactly.
All 34 collected hashes, independent local replay and external process/group/
program/link retirement pass; the model registry is unchanged. Four CTests
pass normally and with ASan/UBSan/LSan, including 32 decoder tests, 15 CLI
refusals, real wrapper forwarding/errno/overlap and 7 corrupt-stream controls.
The first sandbox LSan failure is retained; no sanitizer was disabled.
Both historical v3 captures and two original R209 wrapper files replay exactly.

This closes the new instrument's private-file gate only. R285's 13 missing
calls and failed model reviews remain, kernel symbols are still a separate
attribution limitation, and neither a model performance gain nor complete
model coverage is established by R288.
[Exact R288 source, products, checks and closure](../../../docs/development/validation/qwen-read-wait-accounting-2026-10-24.json).

R290 binds that observer to the original model and verifies all eight native
output witnesses, but fails observer completeness: 1,507 skipped program
invocations and seven undrained selected reads. Its failed capture and all28
hashes remain retained. Exact installed-kernel disassembly locates the
preemptible syscall tracepoint and its per-CPU recursion guard. No model
algorithm or numerical kernel failed this diagnostic.

`-DLIE_RW_FUNCTION_HOOK=ON` selects the separately qualified x86-64 boundary:
the actual `__x64_sys_pread64` entry/return, with CO-RE register arguments.
The installed wrapper inlines the read body; its unused `ksys_pread64` sibling
is not a substitute. Both owned links must expose matching program/function
identities and unchanged missed-hit/return-instance counters. Program-recursion
counters and full independent user/kernel call association remain mandatory.

This mode also uses a raw `sched_wakeup` callback with a per-program guard,
checking its exact task-pointer BTF signature before attachment. It retains
the existing switch tracepoint/state encoding. Ring records use `NO_WAKEUP`
and explicit periodic consumption, avoiding collector wake notifications.
R291 r1/r2 record every parallel read but fail on1,952/158 missed wakeup
invocations respectively; neither failed capture is promoted. The raw wakeup
path in r3 passes all five captures and zero missed/error/loss counters. Its
32-reader fixture executes8,192 reads per worker, matches262,147 concurrent
and3 single-reader calls independently, and retains three empty negative
controls with expected exit1. All34 collected hashes and external retirement
pass. Twenty CTests pass across both attachment modes and sanitizer builds;
legacy v3/v4 captures replay exactly and failed R290 remains rejected.

R291 qualifies private CPU files only. Original-model association and causal
completion/residency attribution remain required. No observer enters the normal
product or throughput benchmark, and no performance gain follows from these
instrument tests.
[Source, products, complete private qualification and failures](../../../docs/development/validation/qwen-read-wait-function-2026-10-24.json).

`-DLIE_RW_WAKE_STACK=ON` additionally requires `LIE_RW_FUNCTION_HOOK=ON`.
This private v5 mode records the bounded kernel stack at each existing raw
`sched_wakeup` callback, together with the current TGID/TID and target TID.
It uses the same four owned hooks; it adds no product observer. Wakeup records
are624 bytes, with the same112-byte base and64-PC bound. Other v4 records keep
their layout. The decoder still accepts v3/v4; the opt-in is off by default.

The offline join retains all wakeups, including multiple wakes during one wait
and wakes outside a recorded read wait. The current task can be interrupted,
so its identity does not by itself identify the process responsible for I/O.
No device/codec latency follows from a wake stack alone. Exact installed-kernel
symbol ranges remain a separate requirement; v5 refuses nearest-name lookup.

R300 CPU checks pass in normal and ASan/UBSan/LSan modes and both legacy
attachment modes:20 CTests, including60 decoder cases. The new decoder exactly
replays both retained R291 reviews and their262,150 wrapper associations after
verifying all34 artifacts. Three empty controls still fail. The first sandbox
LSan failure and an offline replay-script schema error remain recorded.

The actual local private-file probe attempt stopped before attachment because
`sudo -n` required a password. No payload capture ran; its exit1, empty owned
retirement scans and unchanged KFD state are retained. This is CPU preparation,
not a passed live v5 fixture, model attribution, or a prefill fix. Qualification
on the target and the observed completion path remain open.
[Preparation and preserved failures](../../../docs/development/validation/qwen-read-wakeup-preparation-2026-10-24.json).
