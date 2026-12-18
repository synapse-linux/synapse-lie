#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the December 11 Halo C8 code objects against the rebuilt benchmark."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from c8_retained import BINARY
from report import check, read, sha
from serving_images import extract, sections, signature


def diagnostic_change(left, right):
    """The two MMQ images place a diagnostic filename on opposite sides of its strings."""
    path_a, path_b = b"g01-halo-serving", b"g01-unified-qualification/build/g01-c8-parent-67bce4242-r1"
    base_a, old = left[".rodata"]
    base_b, new = right[".rodata"]
    check(base_a == base_b and old[:30784] == new[:30784], "MMQ data or descriptor drift")
    strings = old[30784:30879]
    file_a = old[30879:]
    file_b = new[30784:30940]
    check(len(file_a) == 114 and file_a.endswith(b"/kernels/hip/mmq_matrix.hpp\0") and
          file_b == file_a.replace(path_a, path_b) and b"ERROR: HIP kernel" in strings and
          new[30940:] == strings, "unexpected MMQ string set or layout")
    a, before = left[".text"]
    b, after = right[".text"]
    check(a == b and len(before) == len(after) and len(after) % 4 == 0, "MMQ text geometry")
    shifts = {i: len(file_b) for i in (56, 100, 6392, 15928, 19896)}
    shifts.update({i: -len(strings) for i in (10360, 10404, 10460, 10532)})
    predicted = bytearray(before)
    for i, shift in shifts.items():
        word = int.from_bytes(before[i:i+4], "little")
        predicted[i:i+4] = (word+shift).to_bytes(4, "little")
    check(predicted == after, "unexplained changes outside kernel entry points")
    return len(shifts)


def inspect(scope):
    proof = read(scope/"proof.log")
    check(proof["gpu_run"] is False, "static build proof expected")
    files = [scope/"archived.elf", scope/"parent"]
    check(sha(files[0]) == BINARY and sha(files[1]) == proof["images"]["old"]["binary"],
          "unidentified binaries")
    with TemporaryDirectory() as work:
        old, rebuilt = [extract(p, Path(work)/str(i)) for i, p in enumerate(files)]
        check(len(old) == len(rebuilt) == 46, "unexpected object count")
        total, changed = 0, {}
        for i, (a, b) in enumerate(zip(old, rebuilt, strict=True)):
            entries = sorted(signature(a))
            check(entries == sorted(signature(b)), f"device entry changed in {i}")
            total += len(entries)
            x, y = sections(a), sections(b)
            if x != y:
                check(i == 38 and len(entries) == 433, "unexpected object delta")
                changed[i] = diagnostic_change(x, y)
        check(total == 1373 and changed == {38: 9}, "unexpected MMQ comparison")
    return dict(archived=BINARY, rebuilt=sha(files[1]), entry_points=total,
                matched_image_sections=45, diagnostic_word_deltas=changed,
                build_proof=sha(scope/"proof.log"), gpu_run=False)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
