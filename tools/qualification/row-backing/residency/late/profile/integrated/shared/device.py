# SPDX-License-Identifier: MIT
"""Compare the native HIP code and kernel metadata across two Q4 builds."""
import hashlib
import re
import struct


def objects(binary):
    data = binary.read_bytes()
    for match in re.finditer(b"__CLANG_OFFLOAD_BUNDLE__", data):
        pos = match.start() + 32
        for _ in range(2):
            offset, length, size = struct.unpack_from("<QQQ", data, pos)
            pos += 24 + size
        blob = data[match.start()+offset:match.start()+offset+length]
        if offset != 4096 or len(blob) != length or not blob.startswith(b"\x7fELF\x02\x01"):
            raise ValueError("unexpected native bundle")
        yield blob


def sections(data):
    start, = struct.unpack_from("<Q", data, 40)
    size, count, strings = struct.unpack_from("<HHH", data, 58)
    if size != 64:
        raise ValueError("expected ELF64 sections")
    entries = [struct.unpack_from("<IIQQQQIIQQ", data, start + i*size) for i in range(count)]
    names = data[entries[strings][4]:][:entries[strings][5]]
    result = {}
    for idx, typ, flags, va, offset, length, *_ in entries:
        if not flags & 2:
            continue
        name = names[idx:].split(b"\0", 1)[0].decode()
        payload = b"" if typ == 8 else data[offset:offset+length]
        if name in result or (typ != 8 and len(payload) != length):
            raise ValueError("invalid allocated section")
        result[name] = (typ, flags, va, length, payload)
    return result


def normalized(table):
    # Rebuilding in a new directory changes the HIP compilation unit ID.
    strings = table[".dynstr"][-1]
    symbols = []
    for idx, *fields in struct.iter_unpack("<IBBHQQ", table[".dynsym"][-1]):
        name = strings[idx:].split(b"\0", 1)[0]
        if re.fullmatch(b"__hip_cuid_[0-9a-f]+", name):
            name = b"__hip_cuid"
        symbols.append((name, *fields))
    dynamic = []
    for key, value in struct.iter_unpack("<QQ", table[".dynamic"][-1]):
        if key == 10:  # DT_STRSZ
            if value != len(strings):
                raise ValueError("string table length")
        else:
            dynamic.append((key, value))
    return sorted(symbols), dynamic


def compare_device(old, new):
    index = {".dynstr", ".dynsym", ".dynamic", ".hash", ".gnu.hash"}
    rows = []
    for before, after in zip(objects(old), objects(new), strict=True):
        base, trial = sections(before), sections(after)
        if (base.keys() != trial.keys() or normalized(base) != normalized(trial)
                or not {".text", ".note"} <= trial.keys()
                or any(base[key] != trial[key] for key in base.keys() - index)):
            raise ValueError(f"device change in object {len(rows)}")
        rows.append([hashlib.sha256(blob).hexdigest()
                     for blob in (before, after, trial[".text"][-1], trial[".note"][-1])])
    if len(rows) != 47:
        raise ValueError("native object count")
    return rows
