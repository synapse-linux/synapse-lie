# SPDX-License-Identifier: MIT
"""Bounded AMDGPU ELF extraction for qualification, never an ISA/performance claim."""
from pathlib import Path
import hashlib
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
    with binary.open('rb') as stream:
        header = stream.read(64)
    if (len(header) == 64 and header[:6] == b'\x7fELF\x02\x01' and
            struct.unpack_from('<H', header, 18)[0] == 224):
        # GNU objcopy may support the enclosing host object but not EM_AMDGPU.
        # A standalone device ELF needs no section extraction. It still passes
        # the same bounded section-table/span validation below.
        data = binary.read_bytes()
    else:
        with tempfile.TemporaryDirectory(prefix="hip-extract-", dir=destination) as temporary:
            raw = Path(temporary) / "fatbin.bin"
            result = subprocess.run(
                ["objcopy", "-O", "binary", "--only-section=.hip_fatbin", str(binary), str(raw)],
                capture_output=True, check=False)
            if result.returncode:
                raise ValueError("Cannot read HIP fatbin: " + result.stderr.decode(errors="replace"))
            data = raw.read_bytes()
            if not data:
                data = binary.read_bytes()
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


def verify_expected_codeobjects(binary, destination, roles):
    """Bind complete expected images AND reached function bytes to the binary.

    Equal function/ABI metadata does not imply equal code-object files: a later
    header rebuild can change debug data while preserving every instruction.
    The post-main HSA capture compares whole images, so catch a stale role file
    before staging. This is a static gate, not proof of a runtime launch/load.
    """
    from amdgpu_function_isa import function_extent

    if not isinstance(roles, dict) or not 1 <= len(roles) <= 3:
        raise ValueError('Expected one to three numerical image roles')
    actual = extract_codeobjects(binary, destination)
    images = [(path, path.read_bytes()) for path in actual]
    result = {}
    for role, contract in roles.items():
        if (not isinstance(role, str) or not role or not isinstance(contract, dict) or
                set(contract) != {'path', 'symbol', 'function_sha256'}):
            raise ValueError('Invalid numerical role contract')
        expected = Path(contract['path'])
        raw = expected.read_bytes()
        matches = [path for path, body in images if body == raw]
        if not matches:
            raise ValueError('Expected complete image is absent from binary: ' + role)
        _, size, body = function_extent(expected, contract['symbol'])
        if hashlib.sha256(body).hexdigest() != contract['function_sha256']:
            raise ValueError('Expected reached function differs: ' + role)
        result[role] = {
            'expected_image_sha256': hashlib.sha256(raw).hexdigest(),
            'expected_image_bytes': len(raw),
            'embedded_image_paths': [str(path) for path in matches],
            'reached_symbol': contract['symbol'],
            'function_sha256': contract['function_sha256'],
            'function_bytes': size,
        }
    return result
