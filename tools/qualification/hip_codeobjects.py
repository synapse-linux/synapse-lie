# SPDX-License-Identifier: MIT
"""Bounded AMDGPU ELF extraction for qualification, never an ISA/performance claim."""
from pathlib import Path
import struct
import subprocess
import tempfile


def codeobject_spans(data):
    """Return disjoint AMDGPU ELF spans; skip padding, never rescan an object.

    A malformed AMDGPU header/section fails rather than silently dropping a
    module. Non-AMDGPU ELF records are not kernel code objects. Section offsets
    are relative to their ELF start, including when that start follows padding.
    """
    spans = []
    cursor = 0
    while True:
        start = data.find(b"\x7fELF", cursor)
        if start < 0:
            return spans
        if start + 64 > len(data):
            raise ValueError("Truncated ELF header")
        if data[start + 4:start + 6] != b"\x02\x01":
            raise ValueError("Expected little-endian ELF64")
        if struct.unpack_from("<H", data, start + 18)[0] != 224:
            cursor = start + 4
            continue
        offset = struct.unpack_from("<Q", data, start + 40)[0]
        entry, count = struct.unpack_from("<HH", data, start + 58)
        available = len(data) - start
        if offset < 64 or entry != 64 or not count or offset + entry * count > available:
            raise ValueError("Invalid AMDGPU section table")
        extent = offset + entry * count
        for index in range(count):
            section = struct.unpack_from("<IIQQQQIIQQ", data, start + offset + index * entry)
            if section[1] == 8:  # SHT_NOBITS occupies memory, not file bytes.
                continue
            end = section[4] + section[5]
            if end > available:
                raise ValueError("Truncated AMDGPU section")
            extent = max(extent, end)
        spans.append((start, extent))
        cursor = start + extent


def extract_codeobjects(binary, destination):
    """Extract to separate files; objcopy always receives an explicit output.

    These are executable bytes only, never model payloads. The caller owns the
    destination and must independently validate target, symbols and metadata.
    """
    binary, destination = Path(binary), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="hip-extract-", dir=destination) as temporary:
        raw = Path(temporary) / "fatbin.bin"
        result = subprocess.run(
            ["objcopy", "-O", "binary", "--only-section=.hip_fatbin", str(binary), str(raw)],
            capture_output=True, check=False)
        if result.returncode:
            raise ValueError("Cannot read HIP fatbin: " + result.stderr.decode(errors="replace"))
        data = raw.read_bytes()
        if not data:
            data = binary.read_bytes()  # A standalone AMDGPU ELF is also accepted.
    spans = codeobject_spans(data)
    if not spans:
        raise ValueError("No AMDGPU code objects")
    output = []
    for index, (start, size) in enumerate(spans):
        path = destination / f"co{index:02d}.hsaco"
        with path.open("xb") as stream:
            stream.write(data[start:start + size])
        output.append(path)
    return output
