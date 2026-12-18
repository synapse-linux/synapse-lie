# SPDX-License-Identifier: MIT
"""Compare gfx1151 entry instructions and descriptors across the two HTTP builds."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from report import check
from seed_peers.images import extract, readelf, sections


def signature(image):
    chunks = sections(image)
    base, text = chunks[".text"]
    symbols = {}
    for line in readelf(image, "-sW").splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[3] in ("FUNC", "OBJECT"):
            name = fields[7]
            value = (int(fields[1], 16), int(fields[2]))
            if name in symbols and (name.endswith(".kd") or name+".kd" in symbols):
                check(symbols[name] == value, "ambiguous symbol")
            symbols[name] = value
    for name, (value, length) in symbols.items():
        if not name.endswith(".kd"):
            continue
        ro, data = chunks[".rodata"]
        check(ro <= value and length == 64, "invalid GPU entry descriptor")
        kd = data[value-ro:value-ro+length]
        addr, size = symbols[name[:-3]]
        check(len(kd) == length and addr == value + struct.unpack_from("<q", kd, 16)[0],
              "descriptor does not resolve to entry")
        code = text[addr-base:addr-base+size]
        check(addr >= base and len(code) == size > 0, "wrong function extent")
        # Offset 16 holds the relative entry address. Keep all other fields.
        yield name[:-3], (sha256(code).hexdigest(), sha256(kd[:16]+kd[24:]).hexdigest(), size)


def inventory(server, dest):
    images = extract(server, dest)
    entries = {}
    for image in images:
        for name, record in signature(image):
            entries.setdefault(name, []).append(record)
    return len(images), {k:tuple(sorted(v)) for k, v in entries.items()}


def reconcile(a, b):
    common = a.keys() & b.keys()
    check(all(a[name] == b[name] for name in common), "shared entry bytes changed")
    renamed = {}
    candidates = b.keys() - common
    for name in sorted(a.keys() - common):
        matches = [key for key in candidates if b[key] == a[name]]
        check(len(matches) == 1, "missing or ambiguous renamed entry")
        renamed[name] = matches[0]
        candidates.remove(matches[0])
    before, after = [Counter(x for group in table.values() for x in group) for table in (a, b)]
    check(not (before - after), "missing entry multiplicity")
    return dict(common=len(common), renamed=renamed, added=sorted(candidates),
                prior_entries=before.total(), current_entries=after.total())


def inspect(previous, current):
    with TemporaryDirectory() as work:
        old, a = inventory(previous, Path(work)/"before")
        new, b = inventory(current, Path(work)/"now")
    data = reconcile(a, b)
    check((old, new, data["common"], len(data["renamed"]), len(data["added"])) ==
          (46, 47, 1167, 4, 13), "unexpected image set")
    return dict(prior_objects=old, current_objects=new, **data)
