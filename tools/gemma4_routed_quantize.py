# SPDX-License-Identifier: MIT
"""Inspect or convert Gemma 4 26B-A4B-it, quantizing routed experts only.

The numerical converter is a pinned upstream llama.cpp build. This wrapper
checks the exact source layout, imatrix and final tensor types. The default
down format is experimental Q2_0; IQ4_NL is available for a quality comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


SOURCE_SHA256 = "463c88dbc5f692e812013e6449253eae4cff0fc10fbbd8d0f038d3690f03eb72"
SOURCE_BYTES = 50_505_137_152
IMATRIX_SHA256 = "8065033ecc77d819b6bca2fe1ae5e0b0e63b2ab2cb1221663a7d7265ee7f28e9"
LLAMA_CPP_COMMIT = "e60eff95fda7b6e46bf402a8e9f1e86d88ab29c8"
ROUTED = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|down)_exps\.weight$")
META = {
    "general.architecture": "gemma4",
    "gemma4.block_count": 30,
    "gemma4.expert_count": 128,
    "gemma4.expert_used_count": 8,
    "gemma4.embedding_length": 2816,
    "gemma4.feed_forward_length": 2112,
    "gemma4.expert_feed_forward_length": 704,
}
SCALAR_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
                7: 1, 10: 8, 11: 8, 12: 8}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_hash(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}: {actual} != {expected}")


def number(stream, fmt: str) -> int | float:
    size = struct.calcsize(fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated GGUF header")
    return struct.unpack("<" + fmt, data)[0]


def gguf_string(stream) -> str:
    size = number(stream, "Q")
    if size > 32 * 1024 * 1024:
        raise ValueError("Oversized GGUF string")
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated GGUF string")
    return data.decode("utf-8")


def metadata_value(stream, kind: int, keep: bool):
    if kind == 8:
        if keep:
            return gguf_string(stream)
        stream.seek(number(stream, "Q"), 1)
        return None
    if kind == 9:
        element = number(stream, "I")
        count = number(stream, "Q")
        if count > 10_000_000:
            raise ValueError("Oversized GGUF metadata array")
        if element in SCALAR_WIDTH:
            stream.seek(count * SCALAR_WIDTH[element], 1)
        elif element in (8, 9):
            for _ in range(count):
                metadata_value(stream, element, False)
        else:
            raise ValueError(f"Unknown GGUF array type {element}")
        return None
    fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
            7: "?", 10: "Q", 11: "q", 12: "d"}
    if kind not in fmts:
        raise ValueError(f"Unknown GGUF value type {kind}")
    if keep:
        return number(stream, fmts[kind])
    stream.seek(SCALAR_WIDTH[kind], 1)
    return None


def inspect_header(path: Path):
    """Read metadata and tensor directory; a bounded HTTP range is sufficient."""
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF" or number(stream, "I") != 3:
            raise ValueError("Expected GGUF version 3")
        n_tensors, n_fields = number(stream, "Q"), number(stream, "Q")
        if n_tensors != 658 or n_fields > 1000:
            raise ValueError(f"Unexpected tensor/metadata count: {n_tensors}/{n_fields}")
        metadata = {}
        for _ in range(n_fields):
            key = gguf_string(stream)
            value = metadata_value(stream, number(stream, "I"), key in META)
            if key in META:
                metadata[key] = value
        if metadata != META:
            raise ValueError(f"Unexpected model metadata: {metadata}")
        tensors = {}
        for _ in range(n_tensors):
            name = gguf_string(stream)
            dimensions = [number(stream, "Q") for _ in range(number(stream, "I"))]
            kind = number(stream, "I")
            number(stream, "Q")  # data offset
            if name in tensors:
                raise ValueError(f"Duplicate tensor: {name}")
            if kind not in (0, 30):
                raise ValueError(f"Expected original F32/BF16 source: {name}: {kind}")
            tensors[name] = (dimensions, "F32" if kind == 0 else "BF16")
        header_end = stream.tell()
    if path.stat().st_size < header_end:
        raise ValueError("Truncated tensor directory")
    seen = set()
    for name, (shape, source_type) in tensors.items():
        match = ROUTED.fullmatch(name)
        if not match:
            if "_exps.weight" in name:
                raise ValueError(f"Unclassified routed tensor: {name}")
            continue
        layer, projection = int(match[1]), match[2]
        expected_shape = [2816, 1408, 128] if projection == "gate_up" else [704, 2816, 128]
        if layer >= 30 or (layer, projection) in seen or shape != expected_shape or source_type != "BF16":
            raise ValueError(f"Unexpected routed tensor: {name}: {shape}/{source_type}")
        seen.add((layer, projection))
    if seen != {(layer, projection) for layer in range(30) for projection in ("gate_up", "down")}:
        raise ValueError("Missing routed expert tensors")
    for layer in range(30):
        for projection, shape in (("gate", [2816, 2112]), ("up", [2816, 2112]),
                                  ("down", [2112, 2816])):
            name = f"blk.{layer}.ffn_{projection}.weight"
            if tensors.get(name) != (shape, "BF16"):
                raise ValueError(f"Shared expert layout changed: {name}")
        name = f"blk.{layer}.ffn_down_exps.scale"
        if tensors.get(name) != ([128], "F32"):
            raise ValueError(f"Routed scale layout changed: {name}")
    return tensors, header_end


def inspect_imatrix(path: Path, llama_src: Path):
    checked_hash(path, IMATRIX_SHA256)
    sys.path.insert(0, str(llama_src / "gguf-py"))
    from gguf import GGUFReader
    import numpy as np

    reader = GGUFReader(path)
    chunk_field = reader.get_field("imatrix.chunk_count")
    if chunk_field is None or chunk_field.contents() <= 0:
        raise ValueError("Imatrix has no calibration chunks")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise ValueError("Duplicate imatrix entries")
    missing = []
    for layer in range(30):
        for projection, width in (("gate_up", 2816), ("down", 704)):
            name = f"blk.{layer}.ffn_{projection}_exps.weight"
            sums = tensors.get(name + ".in_sum2")
            counts = tensors.get(name + ".counts")
            if (sums is None or counts is None or list(sums.shape) != [width, 128]
                    or list(counts.shape) != [1, 128]
                    or sums.tensor_type.name != "F32" or counts.tensor_type.name != "F32"):
                raise ValueError(f"Missing or incompatible imatrix data: {name}")
            if not np.isfinite(sums.data).all() or not np.isfinite(counts.data).all() or np.any(counts.data < 0):
                raise ValueError(f"Invalid imatrix values: {name}")
            missing.extend((layer, projection, int(i)) for i in np.flatnonzero(counts.data == 0))
    return int(chunk_field.contents()), missing


def tensor_types(tensors: dict, down_type: str) -> dict[str, str]:
    selected = {}
    for name, (_, source_type) in tensors.items():
        match = ROUTED.fullmatch(name)
        if match:
            selected[name] = "IQ2_XXS" if match[2] == "gate_up" else down_type
        else:
            selected[name] = source_type
    return selected


def compare_bytes(left, left_offset: int, right, right_offset: int, length: int) -> bool:
    left.seek(left_offset)
    right.seek(right_offset)
    while length:
        size = min(length, 8 * 1024 * 1024)
        before, after = left.read(size), right.read(size)
        if len(before) != size or len(after) != size or before != after:
            return False
        length -= size
    return True


def audit(source: Path, output: Path, types: dict[str, str], llama_src: Path) -> dict[str, int]:
    sys.path.insert(0, str(llama_src / "gguf-py"))
    from gguf import GGUFReader

    original, result = GGUFReader(source), GGUFReader(output)
    before = {tensor.name: tensor for tensor in original.tensors}
    after = {tensor.name: tensor for tensor in result.tensors}
    if len(before) != len(original.tensors) or len(after) != len(result.tensors):
        raise ValueError("Duplicate tensor names in source or output")
    if set(before) != set(after) or set(before) != set(types):
        raise ValueError("Output tensor set changed")
    counts = {}
    with source.open("rb") as left, output.open("rb") as right:
        for name, actual in after.items():
            previous = before[name]
            expected_type = types[name]
            if list(previous.shape) != list(actual.shape) or actual.tensor_type.name != expected_type:
                raise ValueError(f"Output shape/type changed: {name}")
            if not ROUTED.fullmatch(name):
                if previous.n_bytes != actual.n_bytes or not compare_bytes(
                        left, previous.data_offset, right, actual.data_offset, previous.n_bytes):
                    raise ValueError(f"Fixed tensor bytes changed: {name}")
            counts[expected_type] = counts.get(expected_type, 0) + 1
    for key in META:
        if original.get_field(key).contents() != result.get_field(key).contents():
            raise ValueError(f"Output metadata changed: {key}")
    return counts


def run_logged(argv: list[str], log: Path) -> None:
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Quantizer exit {result.returncode}; see {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, help="First 16 MiB of pinned BF16 GGUF, for inspection only")
    parser.add_argument("--input", type=Path, help="Complete pinned BF16 GGUF")
    parser.add_argument("--imatrix", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--llama-src", type=Path, required=True)
    parser.add_argument("--down-type", choices=("Q2_0", "IQ4_NL"), default="Q2_0")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if bool(args.header) == bool(args.input) or (args.header and (args.output or args.dry_run or args.audit_only)):
        parser.error("Use exactly one of --header or --input; inspection accepts no output flags")
    if args.input and not args.output:
        parser.error("--input requires --output")
    if not 1 <= args.threads <= 32 or (args.dry_run and args.audit_only):
        parser.error("Invalid threads or mutually exclusive modes")
    llama_src = args.llama_src.resolve()
    commit = subprocess.check_output(["git", "-C", str(llama_src), "rev-parse", "HEAD"], text=True).strip()
    if commit != LLAMA_CPP_COMMIT:
        raise ValueError(f"Unexpected llama.cpp commit: {commit}")
    chunks, missing = inspect_imatrix(args.imatrix, llama_src)
    tensors, header_end = inspect_header(args.header or args.input)
    types = tensor_types(tensors, args.down_type)
    report = {"tensor_count": len(tensors), "header_bytes": header_end,
              "routed_gate_up": sum(t == "IQ2_XXS" for t in types.values()),
              "routed_down": sum(t == args.down_type for t in types.values()),
              "fixed_original": sum(not ROUTED.fullmatch(name) for name in types),
              "imatrix_chunks": chunks, "uncalibrated_entries": missing,
              "down_type": args.down_type}
    if args.header:
        print(json.dumps(report, indent=2))
        return 0
    if args.input.stat().st_size != SOURCE_BYTES:
        raise ValueError("Unexpected complete BF16 size")
    print("Verifying the complete pinned BF16 SHA-256", flush=True)
    checked_hash(args.input, SOURCE_SHA256)
    if args.audit_only:
        report["output_types"] = audit(args.input, args.output, types, llama_src)
        report["output_sha256"] = sha256(args.output)
        print(json.dumps(report, indent=2))
        return 0
    quantizer = llama_src / "build/bin/llama-quantize"
    if not quantizer.is_file():
        raise FileNotFoundError(f"Missing pinned quantizer: {quantizer}")
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".partial").exists():
        raise FileExistsError("Output or .partial already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    overrides = args.output.with_suffix(args.output.suffix + ".tensor-types.txt")
    overrides.write_text("\n".join(f"^{re.escape(name)}$={types[name]}" for name in sorted(types)) + "\n", encoding="ascii")
    # The Q8_0 base activates the pinned converter's manual type overrides.
    # Every fixed tensor is explicitly overridden to its original BF16/F32 type.
    base = [str(quantizer), "--pure", "--imatrix", str(args.imatrix),
            "--tensor-type-file", str(overrides), "--leave-output-tensor",
            "--token-embedding-type", tensors["token_embd.weight"][1],
            "--max-buffer-size", "512"]
    run_logged(base + ["--dry-run", str(args.input), str(args.output), "Q8_0", str(args.threads)],
               args.output.with_suffix(args.output.suffix + ".dry-run.log"))
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    run_logged(base + [str(args.input), str(partial), "Q8_0", str(args.threads)],
               args.output.with_suffix(args.output.suffix + ".quantize.log"))
    report["output_types"] = audit(args.input, partial, types, llama_src)
    report["source_sha256"] = SOURCE_SHA256
    report["imatrix_sha256"] = IMATRIX_SHA256
    report["llama_cpp_commit"] = commit
    report["output_bytes"] = partial.stat().st_size
    report["output_sha256"] = sha256(partial)
    partial.rename(args.output)
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
