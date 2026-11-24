<!-- SPDX-License-Identifier: MIT -->
# Private Btrfs decompression observation

These optional tools separate elapsed and scheduled-CPU time in
`zstd_decompress_bio`. They are qualification instruments, never linked into
LIE products. Compilation and private-file calibration establish neither model
performance nor the cause of a model's pending row-read service.

## Build and CPU checks

Use the already installed Clang BPF target and libbpf headers/library. Missing
dependencies are an explicit prerequisite, not permission to install them.

```sh
mkdir -p build/decompression-qualification
clang -target bpfel -D__BPF__ -g -O2 -Wall -Wextra -Werror \
  -Itools/qualification -c tools/qualification/decompression-probe.bpf.c \
  -o build/decompression-qualification/decompression-probe.bpf.o
cc -std=c17 -O2 -Wall -Wextra -Werror \
  tools/qualification/decompression-capture.c \
  -o build/decompression-qualification/decompression-capture \
  $(pkg-config --cflags --libs libbpf)
build/decompression-qualification/decompression-capture --self-test
python3 -B tools/qualification/test-decompression-decode.py
python3 -B tools/qualification/test-decompression-capture.py \
  --helper build/decompression-qualification/decompression-capture
```

ASan/UBSan/LSan can instrument the C17 collector's self-test. LSan under ptrace
is unsupported; preserve that failure and run the same test outside ptrace.
No CPU self-test loads a BPF program. The independent Python oracle rejects
wrong identity, partial records, impossible time partitions, overlap on one
thread, failed/empty captures and incomplete counters. Parallel callback sums
are deliberately not labelled critical-path elapsed time.

## Scope and lifecycle

Freeze and verify source, host/object bytes, same-boot BTF, native function
prototype and library identities before attachment. The measured x86-64 target
has `cb` as the **second** `zstd_decompress_bio` argument. The loader verifies
that BTF signature; CO-RE relocates minimal metadata fields and refuses missing
types/fields. It never assumes the structure offsets from a different kernel.

Admission uses inode **and superblock device** and overlap with a logical
request byte interval, plus the **Btrfs root object ID**. Btrfs's
`inode.i_sb.s_dev` can differ from `stat.st_dev`
for a subvolume; bind the former to a separately qualified same-boot filemap
observation. Do not guess it from `stat`. Kernel decompression workers need not
share the requesting process's UID or group, so filtering by caller UID loses
the work of interest. Only matching request metadata enters the event stream.
The current v2 filter obtains `btrfs_inode.root->root_key.objectid` through
CO-RE and requires `--root-id`. It distinguishes subvolumes that reuse an inode
number on one superblock. The older R239 v1 artifacts remain qualified only
for their private-file scope and are decoded with their saved v1 decoder.

The host opens bounded maps/ring and three links, reports their actual IDs,
drops root and sets `NO_NEW_PRIVS` before admitting target callbacks. Kprobes
require explicit `PROBE_ATTACH_MODE_LINK`: no legacy fallback, tracefs writes,
pinned objects, sysctl changes or persistent service. Maximum active frames4096,
ring4MiB, duration1800s and event count4million; a specific frozen run must use
tighter resource bounds as needed. SIGUSR1 requests bounded graceful closure;
other cancellation fails. Closing admission still tracks nested calls. Drain
all frames and selected returns before closing entry, return and scheduler
links in that order. Lost records, metadata/map/clock/nesting errors, outstanding
frames or zero selected events prevent success. Independently verify owned
PID/start/groups and reported program/link IDs absent after exit.

`decompression-wire.h` defines little-endian `LIEZSTD2` /96-byte records;
configuration is48bytes. Every event records the matched root ID.
The event's offset/bytes are the **original logical BIO request**, not compressed
device sectors, decompressed extent size or physical storage bytes. CPU time
comes from scheduler transitions within the inclusive callback. It includes
observer/inclusive callback work and interrupt residency between scheduler
transitions; it is not an isolated zstd algorithm cost or cycle count.
Workspace acquisition, block I/O and other work outside that callback remain
unmeasured. Correlate matching callbacks with independently observed read frames;
do not assign other activity or sum parallel callbacks as wall critical path.

## Calibrate before model use

`decompression-private-fixture.py` requires a frozen private plan and exclusively
creates two1MiB files. It verifies encoded FIEMAP extents without changing
compression policy, checks every read byte, and applies DONTNEED **only** to
those files. Correct-target cold/repeated reads must yield successful callbacks;
decoy and warm reads must yield no selected events. Separate wrong-device and
wrong-root captures must remain empty and exit1. An absent/unusable probe is
not a pass.
`review-decompression-private.py` independently replays the saved capture and
these controls, using the exact hash-bound decoder staged with the fixture.
Never apply this fixture's private eviction step to original model files or
global caches. Original-model observation requires a separate coordinated plan.

All first-party source is MIT. System libbpf headers/library retain their
BSD/LGPL licenses. Minimal kernel field names/types come from read-only target
BTF metadata; no kernel implementation is copied. The `Dual MIT/GPL` BPF ABI
string permits GPL-only kernel helpers and does not relabel third-party code.
The [upstream callback source](https://linux.googlesource.com/linux/kernel/git/torvalds/linux/+/441c63ff42c4e666304cdd32d23b5fc6bc1ea3cc/fs/btrfs/zstd.c)
is semantic reference, not proof of the running kernel's layout or timings.
