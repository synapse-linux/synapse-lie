# SPDX-License-Identifier: MIT
"""Compare the loadable sections of the two gfx1151 images in each linker position."""
import hashlib
import re
import struct

from c1_hc_quality import device_payload
from report import check, read, sha

ELF_SECTION = struct.Struct("<IIQQQQIIQQ")
LINKER = {".hash", ".gnu.hash", ".dynstr", ".dynsym", ".dynamic"}


def sections(image):
    check(image[:6] == b"\x7fELF\x02\x01" and len(image) >= 64
          and struct.unpack_from("<H", image, 18)[0] == 224, "expected AMDGPU ELF64")
    offset, = struct.unpack_from("<Q", image, 40)
    size, count, names = struct.unpack_from("<HHH", image, 58)
    check(size == ELF_SECTION.size and names < count and offset + size*count == len(image),
          "unexpected section table")
    rows = list(ELF_SECTION.iter_unpack(image[offset:]))
    start, length = rows[names][4:6]
    check(start + length <= offset, "invalid string table")
    table = image[start:start+length]
    result = {}
    for tag, kind, flags, address, pos, n, _, _, _, _ in rows:
        check(tag < length and (kind == 8 or pos + n <= offset), "invalid image range")
        key = table[tag:table.index(b"\x00", tag)].decode("ascii")
        check(key not in result, "duplicate section")
        result[key] = (flags, address, n, image[pos:pos+n] if kind != 8 else b"")
    return result


def dynamic_entries(parts):
    """Compare bindings by symbol even when a build-specific identifier moves."""
    def normalized(name):
        return re.sub(rb"^__hip_cuid_[0-9a-f]{1,16}$", b"__hip_cuid_", name)

    strings = parts[".dynstr"][3]
    symbols = []
    for index, *info in struct.iter_unpack("<IBBHQQ", parts[".dynsym"][3]):
        check(index < len(strings), "bad symbol index")
        symbols.append((normalized(strings[index:strings.index(b"\0", index)]), *info))
    entries = []
    for tag, value in struct.iter_unpack("<QQ", parts[".dynamic"][3]):
        if tag == 10:  # DT_STRSZ describes this image's actual string table.
            check(value == len(strings), "wrong DT_STRSZ")
        else:
            entries.append((tag, value))
    return sorted(map(normalized, filter(bool, strings.split(b"\0")))), sorted(symbols), entries


def compare_sections(old, new):
    check(old.keys() == new.keys() and LINKER <= old.keys(), "different section inventory")
    same = {}
    for key in old:
        # Either side becoming loadable must be checked, even when the name is unchanged.
        if key in LINKER or not ((old[key][0] | new[key][0]) & 2 or key == ".AMDGPU.gpr_maximums"):
            continue
        check(old[key] == new[key], "changed device section "+key)
        same[key] = hashlib.sha256(new[key][3]).hexdigest()
    check({".text", ".note", ".rodata"} <= same.keys(), "missing device data")
    check(dynamic_entries(old) == dynamic_entries(new), "changed dynamic bindings")
    return same


def images(raw, record):
    start = 0
    for row in record["objects"]:
        start += -start % 4096
        end = start + row["before"]
        yield row["name"], sections(raw[start+4096:end])
        start = end
    check(start == len(raw), "trailing device data")


def compare_links(previous, current):
    records, payloads = [], []
    for folder in (previous, current):
        record = read(folder/"bench-compact.json")
        raw = device_payload(folder/"remote/bench", record)
        probe = device_payload(folder/"remote/probe", read(folder/"probe-compact.json"))
        check(raw == probe, "observer has a different device image")
        payloads.append(raw)
        records.append(record)
    result = []
    for (a, old), (b, new) in zip(*(images(r, p) for r, p in zip(payloads, records)), strict=True):
        check(a == b, "different device link order")
        result.append(dict(object=a, sha256=compare_sections(old, new)))
    return dict(old=hashlib.sha256(payloads[0]).hexdigest(),
                new=hashlib.sha256(payloads[1]).hexdigest(), compared=result)


def audit(previous, current, plan):
    record = read(current/"proof.json")
    check(sha(current/"proof.json") == plan["build_receipt_sha256"]
          and sha(current/"same-code.log") == plan["isa_receipt_sha256"], "changed build proof")
    for kind in ("bench", "probe"):
        binary = plan["assets"][kind]
        compact = read(current/(kind+"-compact.json"))
        check(binary["identity"]["build_id"] == record["source"]
              and binary["sha256"] == record["sha256"][kind] == compact["sha256"]
              and compact["original"] == record["sha256"]["native"]
              and compact["bytes"] == binary["bytes"], "wrong linker inputs")
    check(sha(current/"observer.c") == record["sha256"]["observer"] == sha(previous/"observer.c"),
          "observer change")
    witness = compare_links(previous, current)
    check(witness == read(current/"same-code.log"), "device comparison drift")
    return dict(build=record["source"], binaries=record["sha256"], images=len(witness["compared"]),
                previous_device_sha256=witness["old"], device_sha256=witness["new"])
