# SPDX-License-Identifier: MIT
"""Audit the isolated Point Q5_K grouped decode experiment."""
import re
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from serving_images import signature, extract, sections, readelf


def check(ok, label):
    if not ok:
        raise ValueError(label)


def entry(image, name):
    addr, data = sections(image)[".text"]
    pairs = {(int(f[1], 16), int(f[2])) for line in readelf(image, "-sW").splitlines()
             if len(f := line.split()) == 8 and f[3] == "FUNC" and f[-1] == name}
    (start, length), = pairs
    return start, data[start-addr:start-addr+length]


def relocated(before, after, name):
    """Only allow s_getpc_b64 followed by s_add_u32 of the same PC-relative target."""
    x, old = entry(before, name)
    y, new = entry(after, name)
    check(x != y and len(old) == len(new) and len(old) % 4 == 0, name)
    count = 0
    for i in range(0, len(old), 4):
        if old[i:i+4] == new[i:i+4]:
            continue
        check(i >= 8 and old[i-8:i] == new[i-8:i], name)
        pc, add, off = struct.unpack_from("<IIi", old, i-8)
        reg = (pc >> 16) & 127
        check(pc == (0xbe804700 | reg << 16) and add == (0x8000ff00 | reg << 16 | reg)
              and x+off == y + struct.unpack_from("<i", new, i)[0], (name, i, hex(pc), hex(add)))
        count += 1
    return count


def compare(control, candidate):
    with TemporaryDirectory() as work:
        a, b = [extract(path, Path(work)/str(i)) for i, path in enumerate((control, candidate))]
        check(len(a) == len(b) == 33, "module count")
        diff = [i for i in range(len(a)) if a[i].read_bytes() != b[i].read_bytes()]
        check(diff == [23], "expected only the routed vector module")
        original, modified = a[23], b[23]
        before, after = [dict(signature(p)) for p in (original, modified)]
        check(before.keys() == after.keys(), "entry set")
        changed, moves = {}, {}
        for name, old in before.items():
            current = after[name]
            if old == current:
                continue
            grouped = re.search(r'mul_mat_vec_moe_groupedILNS1_9QuantTypeE13ELi([2-8])ELb0ELb0EE', name)
            if grouped:
                changed[grouped[1]] = [old, current]
            else:
                check("QuantTypeE16E" in name and old[1:] == current[1:], name)
                moves[name] = relocated(original, modified, name)
        check(set(changed) == set("2345678") and len(moves) == 9 and sum(moves.values()) == 37,
              "unaccounted arithmetic or relocations")
        return dict(module=23, objects=len(b), q5_grouped=changed, iq2_relocations=moves,
                    before_sha256=sha256(original.read_bytes()).hexdigest(),
                    after_sha256=sha256(modified.read_bytes()).hexdigest())
