# SPDX-License-Identifier: MIT
"""Compare the two retained gfx1151 executables, accounting for relocated descriptors."""
import hashlib
from pathlib import Path
import re
import runpy
import struct
import subprocess
import tempfile

extract = runpy.run_path(str(Path(__file__).resolve().parents[2]/"hip_codeobjects.py"))["extract_codeobjects"]


def readelf(path, option):
    return subprocess.check_output(["readelf", option, path], text=True)


def sections(path):
    data = path.read_bytes()
    result = {}
    pattern = r"\[\s*\d+\]\s+(\.text|\.rodata)\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)"
    for name, address, offset, size in re.findall(pattern, readelf(path, "-SW")):
        start, length = int(offset, 16), int(size, 16)
        if name in result or not length or start+length > len(data):
            raise ValueError(f"{path.name} invalid {name}")
        result[name] = (int(address, 16), data[start:start+length])
    if ".text" not in result:
        raise ValueError("missing device text")
    return result


def normalized_descriptors(path, section):
    """Check all six HSA entry offsets against named functions. Compare remaining bytes."""
    address, raw = section
    symbols = {}
    for line in readelf(path, "-sW").splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[3] in ("FUNC", "OBJECT"):
            symbols[fields[7]] = (int(fields[1], 16), int(fields[2]))
    table = {}
    for name, (value, size) in symbols.items():
        if not name.endswith(".kd"):
            continue
        index = value-address
        if size != 64 or index < 0 or index+size > len(raw):
            raise ValueError("descriptor span")
        record = raw[index:index+size]
        entry = value+struct.unpack_from("<q", record, 16)[0]
        if symbols[name[:-3]][0] != entry:
            raise ValueError("relative offset does not resolve to the kernel")
        table[name] = (index, entry, record[:16]+record[24:])
    if len(raw) != 384 or sorted(r[0] for r in table.values()) != list(range(0, 384, 64)):
        raise ValueError("unaccounted read-only data")
    return table


def compare(before, after):
    with tempfile.TemporaryDirectory() as tmp:
        a, b = [extract(path, Path(tmp)/str(i)) for i, path in enumerate((before, after))]
        return compare_objects(a, b)


def compare_objects(a, b):
    """Check unpacked device files, allowing only the six known relative relocations."""
    equal = []
    moved = {}
    for old, new in zip(a, b, strict=True):
        left, right = sections(old), sections(new)
        if left[".text"] != right[".text"]:
            raise ValueError(f"{old.name} device code changed")
        equal.append(hashlib.sha256(left[".text"][1]).hexdigest())
        if left.get(".rodata") != right.get(".rodata"):
            first = normalized_descriptors(old, left[".rodata"])
            if first != normalized_descriptors(new, right[".rodata"]):
                raise ValueError("changed descriptor contents")
            moved[old.name] = len(first)
    if len(equal) != 47 or moved != {"co35.hsaco": 6}:
        raise ValueError("unexpected image set")
    return dict(text_sha256=equal, relocated=moved)
