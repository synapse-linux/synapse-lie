# SPDX-License-Identifier: MIT
"""Build and audit the Qwen3.6-35B-A3B routed-expert IQ2/Q2 recipe.

The numerical converter is a pinned upstream llama.cpp build. This wrapper
checks the exact source layout and imatrix, generates explicit per-tensor
overrides, and refuses to publish an output with unexpected tensor types.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


SOURCE_SHA256 = "2f33e1b02728bf63bde20fb675f734fd4e1e67f0f13aeeb92045f93f3512c9cf"
IMATRIX_SHA256 = "1ff7ed0501e6abe596ffe0be0d6756d15a433358ba7537e4dd75ca9084a2bed2"
LLAMA_CPP_COMMIT = "e60eff95fda7b6e46bf402a8e9f1e86d88ab29c8"
EXPERT = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
SINGLETON_GATE_INPUT = re.compile(r"^blk\.(\d+)\.ffn_gate_inp_shexp\.weight$")
HIGH_PRECISION = {"F32", "F16", "BF16", "Q8_0", "Q8_K"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=8 * 1024 * 1024) as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_digest(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")


def field(reader: Any, name: str) -> Any:
    value = reader.get_field(name)
    if value is None:
        raise ValueError(f"Missing GGUF field: {name}")
    return value.contents()


def inspect_source(reader: Any, imatrix: Any) -> tuple[dict[str, str], list[str]]:
    expected = {
        "general.architecture": "qwen35moe",
        "qwen35moe.block_count": 40,
        "qwen35moe.expert_count": 256,
        "qwen35moe.expert_used_count": 8,
    }
    for key, wanted in expected.items():
        actual = field(reader, key)
        if actual != wanted:
            raise ValueError(f"{key}: expected {wanted}, got {actual}")

    by_name = {tensor.name: tensor for tensor in reader.tensors}
    if len(by_name) != len(reader.tensors) or len(by_name) != 733:
        raise ValueError("Unexpected source tensor set")
    imatrix_by_name = {tensor.name: tensor for tensor in imatrix.tensors}
    if len(imatrix_by_name) != len(imatrix.tensors):
        raise ValueError("Duplicate imatrix tensor names")

    types: dict[str, str] = {}
    overrides: list[str] = []
    seen: set[tuple[int, str]] = set()
    import numpy as np

    for name, tensor in by_name.items():
        match = EXPERT.fullmatch(name)
        if not match:
            if "_exps.weight" in name:
                raise ValueError(f"Unclassified routed tensor: {name}")
            types[name] = "Q8_0" if len(tensor.shape) >= 2 and name.endswith(".weight") else tensor.tensor_type.name
            continue
        layer, projection = int(match[1]), match[2]
        if layer >= 40 or (layer, projection) in seen:
            raise ValueError(f"Unexpected routed tensor: {name}")
        seen.add((layer, projection))
        if list(tensor.shape) != ([512, 2048, 256] if projection == "down" else [2048, 512, 256]):
            raise ValueError(f"Unexpected routed tensor shape: {name} {list(tensor.shape)}")
        for suffix, shape in ((".in_sum2", [int(tensor.shape[0]), 256]), (".counts", [1, 256])):
            calibration = imatrix_by_name.get(name + suffix)
            if calibration is None or list(calibration.shape) != shape:
                raise ValueError(f"Missing or incompatible imatrix entry: {name + suffix}")
            if not np.isfinite(calibration.data).all():
                raise ValueError(f"Non-finite imatrix data: {name + suffix}")
            if suffix == ".counts" and not (calibration.data > 0).all():
                raise ValueError(f"Uncalibrated routed expert: {name}")
        target = "Q2_K" if projection == "down" else "IQ2_XXS"
        if int(tensor.shape[0]) % 256:
            raise ValueError(f"Low-bit block alignment failure: {name}")
        types[name] = target
        overrides.append(f"^{re.escape(name)}$={target}")

    if len(seen) != 120 or any((layer, projection) not in seen for layer in range(40) for projection in ("gate", "up", "down")):
        raise ValueError("Expected exactly gate, up and down routed tensors in every trunk layer")
    if field(imatrix, "imatrix.chunk_count") <= 0:
        raise ValueError("Imatrix has no calibration chunks")
    return types, sorted(overrides)


def audit(source: Any, output: Any, expected_types: dict[str, str]) -> tuple[dict[str, int], int]:
    source_by_name = {tensor.name: tensor for tensor in source.tensors}
    output_by_name = {tensor.name: tensor for tensor in output.tensors}
    if len(source_by_name) != len(source.tensors) or len(output_by_name) != len(output.tensors):
        raise ValueError("Duplicate tensor names in source or output")
    if set(source_by_name) != set(output_by_name):
        raise ValueError("Output tensor names differ from the pinned source")
    counts: dict[str, int] = {}
    byte_exact_singleton_reshapes = 0
    for name, tensor in output_by_name.items():
        original = source_by_name[name]
        if list(tensor.shape) != list(original.shape):
            match = SINGLETON_GATE_INPUT.fullmatch(name)
            if not (match and int(match[1]) < 40
                    and list(original.shape) == [2048, 1] and list(tensor.shape) == [2048]
                    and original.tensor_type.name == tensor.tensor_type.name == "F32"
                    and original.data.tobytes() == tensor.data.tobytes()):
                raise ValueError(f"Shape changed: {name}")
            byte_exact_singleton_reshapes += 1
        actual = tensor.tensor_type.name
        desired = expected_types[name]
        if EXPERT.fullmatch(name):
            if actual != desired:
                raise ValueError(f"Routed type mismatch: {name}: {actual} != {desired}")
        elif actual not in HIGH_PRECISION:
            raise ValueError(f"Non-routed tensor below Q8: {name}: {actual}")
        counts[actual] = counts.get(actual, 0) + 1
    for key in ("general.architecture", "qwen35moe.block_count", "qwen35moe.expert_count", "qwen35moe.expert_used_count"):
        if field(source, key) != field(output, key):
            raise ValueError(f"Output metadata changed: {key}")
    if byte_exact_singleton_reshapes != 40:
        raise ValueError(f"Expected 40 byte-exact singleton reshapes, got {byte_exact_singleton_reshapes}")
    return counts, byte_exact_singleton_reshapes


def run_logged(argv: list[str], log: Path) -> None:
    print(f"Running {' '.join(argv[:2])}; log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}; see {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Pinned ggml-org BF16 GGUF")
    parser.add_argument("--imatrix", type=Path, required=True, help="Pinned Unsloth Qwen3.6 imatrix")
    parser.add_argument("--output", type=Path, required=True, help="New mixed-precision GGUF")
    parser.add_argument("--llama-src", type=Path, default=Path(".deps/llama.cpp"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--finalize-existing-partial", action="store_true",
                        help="Audit and publish an already converted .partial after an interrupted final audit")
    parser.add_argument("--skip-source-hash", action="store_true", help="Use only after separately verifying the pinned BF16 SHA-256")
    args = parser.parse_args()
    if sum((args.dry_run, args.audit_only, args.finalize_existing_partial)) > 1:
        parser.error("--dry-run, --audit-only and --finalize-existing-partial are mutually exclusive")
    if args.threads < 1 or args.threads > 32:
        parser.error("--threads must be 1..32")
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    # Refuse existing artifacts before touching their override files or logs,
    # including a dry-run and dangling output symlinks.
    if not args.audit_only:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Refusing to replace output: {args.output}")
        if not args.finalize_existing_partial and (temporary.exists() or temporary.is_symlink()):
            raise FileExistsError(f"Review or remove interrupted output first: {temporary}")
    root = args.llama_src.resolve()
    sys.path.insert(0, str(root / "gguf-py"))
    from gguf import GGUFReader

    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != LLAMA_CPP_COMMIT:
        raise ValueError(f"Unexpected llama.cpp commit: {commit}")
    quantizer = root / "build/bin/llama-quantize"
    if not quantizer.is_file():
        raise FileNotFoundError(f"Build llama-quantize first: {quantizer}")
    if not args.skip_source_hash:
        print("Verifying pinned BF16 SHA-256", flush=True)
        check_digest(args.input, SOURCE_SHA256)
    check_digest(args.imatrix, IMATRIX_SHA256)
    source = GGUFReader(args.input)
    imatrix = GGUFReader(args.imatrix)
    expected_types, overrides = inspect_source(source, imatrix)
    print(f"Source: {len(source.tensors)} tensors; routed: {len(overrides)}; imatrix chunks: {field(imatrix, 'imatrix.chunk_count')}", flush=True)

    if args.audit_only:
        counts, singleton_reshapes = audit(source, GGUFReader(args.output), expected_types)
        print(json.dumps({"output": str(args.output), "tensor_types": counts,
                          "byte_exact_singleton_reshapes": singleton_reshapes}, indent=2))
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    overrides_file = args.output.with_suffix(args.output.suffix + ".tensor-types.txt")
    dry_log = args.output.with_suffix(args.output.suffix + ".dry-run.log")
    convert_log = args.output.with_suffix(args.output.suffix + ".quantize.log")
    if args.finalize_existing_partial:
        if args.output.exists():
            raise FileExistsError(f"Refusing to replace output: {args.output}")
        if not all(path.is_file() for path in (temporary, overrides_file, dry_log, convert_log)):
            raise FileNotFoundError("Existing partial, type overrides, dry-run log and conversion log are required")
        if overrides_file.read_text(encoding="ascii") != "\n".join(overrides) + "\n":
            raise ValueError("Existing type overrides differ from the pinned recipe")
        log_lines = convert_log.read_text(encoding="utf-8").rstrip().splitlines()
        if not log_lines or not log_lines[-1].startswith("llama_quantize:    total time = "):
            raise ValueError("Existing conversion log has no completion marker")
    else:
        overrides_file.write_text("\n".join(overrides) + "\n", encoding="ascii")
        base = [str(quantizer), "--pure", "--imatrix", str(args.imatrix), "--tensor-type-file", str(overrides_file),
                "--output-tensor-type", "Q8_0", "--token-embedding-type", "Q8_0", "--max-buffer-size", "512"]
        run_logged(base + ["--dry-run", str(args.input), str(args.output), "Q8_0", str(args.threads)], dry_log)
        if args.dry_run:
            return 0
        if args.output.exists():
            raise FileExistsError(f"Refusing to replace output: {args.output}")
        if temporary.exists():
            raise FileExistsError(f"Review or remove interrupted output first: {temporary}")
        run_logged(base + [str(args.input), str(temporary), "Q8_0", str(args.threads)], convert_log)
    counts, singleton_reshapes = audit(source, GGUFReader(temporary), expected_types)
    output_hash = sha256(temporary)
    manifest = {
        "recipe": "qwen36-routed-IQ2_XXS-Q2_K-other-Q8_0-or-higher",
        "source_sha256": SOURCE_SHA256,
        "imatrix_sha256": IMATRIX_SHA256,
        "llama_cpp_commit": commit,
        "source_bytes": args.input.stat().st_size,
        "output_bytes": temporary.stat().st_size,
        "output_sha256": output_hash,
        "tensor_types": counts,
        "byte_exact_singleton_reshapes": singleton_reshapes,
        "imatrix_chunks": field(imatrix, "imatrix.chunk_count"),
        "dry_run_log": str(dry_log),
        "quantize_log": str(convert_log),
    }
    os.replace(temporary, args.output)
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"qwen36 quantization: {error}", file=sys.stderr)
        raise SystemExit(1)
