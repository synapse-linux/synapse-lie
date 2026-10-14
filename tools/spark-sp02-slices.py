# SPDX-License-Identifier: MIT
"""Read only three first-expert 32-row GGUF slices; emit a tiny GGUF fixture."""
import hashlib
import json
import os
import struct
import sys

MODEL = "/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf"
NAMES = (
    "blk.0.ffn_gate_exps.weight",
    "blk.0.ffn_up_exps.weight",
    "blk.0.ffn_down_exps.weight",
)
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def main():
    fd = os.open(MODEL, os.O_RDONLY | os.O_CLOEXEC)
    try:
        before = os.fstat(fd)
        header = os.pread(fd, 32 * 1024 * 1024, 0)
        at = 0

        def take(n):
            nonlocal at
            if n < 0 or at + n > len(header):
                raise ValueError("GGUF metadata exceeds bounded header read")
            part = header[at:at + n]
            at += n
            return part

        def number(fmt):
            return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

        def string():
            length = number("<Q")
            return take(length).decode("utf-8")

        def value(kind):
            if kind in SCALAR:
                return take(SCALAR[kind])
            if kind == 8:
                return string()
            if kind == 9:
                element, count = number("<I"), number("<Q")
                if element in SCALAR:
                    take(SCALAR[element] * count)
                else:
                    for _ in range(count):
                        value(element)
                return None
            raise ValueError(f"unsupported GGUF metadata type {kind}")

        if take(4) != b"GGUF" or number("<I") != 3:
            raise ValueError("expected GGUF v3")
        tensors, metadata = number("<Q"), number("<Q")
        alignment = 32
        for _ in range(metadata):
            key, kind = string(), number("<I")
            item = value(kind)
            if key == "general.alignment":
                if kind != 4:
                    raise ValueError("invalid alignment type")
                alignment = struct.unpack("<I", item)[0]
        if alignment < 8 or alignment % 8:
            raise ValueError("invalid alignment")
        found = {}
        for _ in range(tensors):
            name, rank = string(), number("<I")
            dims = tuple(number("<Q") for _ in range(rank))
            kind, offset = number("<I"), number("<Q")
            if name in NAMES:
                found[name] = (dims, kind, offset)
        if set(found) != set(NAMES):
            raise ValueError("original expert tensors missing")
        data_start = (at + alignment - 1) // alignment * alignment
        items = []
        for i, name in enumerate(NAMES):
            dims, kind, offset = found[name]
            if len(dims) != 3 or kind != (10 if i == 2 else 16):
                raise ValueError("unexpected original expert descriptor")
            if dims[1] < 32 or dims[2] < 1 or dims[0] % 256:
                raise ValueError("unusable original expert row slice")
            length = 32 * (dims[0] // 256) * (84 if i == 2 else 66)
            position = data_start + offset
            if position + length > before.st_size:
                raise ValueError("slice exceeds original model")
            payload = os.pread(fd, length, position)
            if len(payload) != length:
                raise ValueError("short original slice read")
            items.append((name, (dims[0], 32, 1), kind, payload, position))
        after = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
        ):
            raise ValueError("original model changed while collecting slices")
        descriptors = bytearray()
        data = bytearray()
        manifest = {"original_device": before.st_dev, "original_inode": before.st_ino,
                    "original_size": before.st_size, "original_mtime_ns": before.st_mtime_ns,
                    "slices": []}
        for name, dims, kind, payload, position in items:
            relative = (len(data) + 31) // 32 * 32
            data.extend(b"\0" * (relative - len(data)))
            data.extend(payload)
            encoded = name.encode()
            descriptors.extend(struct.pack("<Q", len(encoded)) + encoded)
            descriptors.extend(struct.pack("<IQQQI", 3, *dims, kind))
            descriptors.extend(struct.pack("<Q", relative))
            manifest["slices"].append({"name": name, "type": kind,
                "original_offset": position, "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest()})
        fixture = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 3, 0) + descriptors)
        fixture.extend(b"\0" * ((-len(fixture)) % 32))
        fixture.extend(data)
        sys.stdout.buffer.write(fixture)
        print(json.dumps(manifest, sort_keys=True), file=sys.stderr)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
