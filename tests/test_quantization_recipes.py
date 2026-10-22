# SPDX-License-Identifier: MIT
"""Offline policy tests with tiny synthetic headers/readers, never model weights."""
import importlib.util
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gemma = load("gemma4_routed_quantize")
qwen = load("qwen36_antirez_quantize")
QWEN_META = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 40,
             "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8}


def tensor(name, shape, kind, data=b"data"):
    return NS(name=name, shape=shape, tensor_type=NS(name=kind),
              data=NS(tobytes=lambda: data), n_bytes=len(data), data_offset=0)


def reader(tensors, metadata):
    def get_field(name):
        return NS(contents=lambda: metadata[name]) if name in metadata else None
    return NS(tensors=tensors, get_field=get_field)


def gemma_tensors():
    tensors = []
    for layer in range(30):
        prefix = f"blk.{layer}.ffn_"
        for suffix, shape, kind in (
            ("gate_up_exps.weight", [2816, 1408, 128], 30),
            ("down_exps.weight", [704, 2816, 128], 30),
            ("gate.weight", [2816, 2112], 30),
            ("up.weight", [2816, 2112], 30),
            ("down.weight", [2112, 2816], 30),
            ("down_exps.scale", [128], 0),
        ):
            tensors.append((prefix + suffix, shape, kind))
    tensors.append(("token_embd.weight", [2816, 32], 30))
    tensors.extend((f"fixed.{i}", [1], 0) for i in range(658 - len(tensors)))
    return tensors


def header_bytes(tensors, metadata):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    result = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        result += string(key)
        result += struct.pack("<I", 8 if isinstance(value, str) else 4)
        result += string(value) if isinstance(value, str) else struct.pack("<I", value)
    for name, shape, kind in tensors:
        result += string(name) + struct.pack("<I", len(shape))
        result += struct.pack("<" + "Q" * len(shape), *shape)
        result += struct.pack("<IQ", kind, 0)
    return result


def qwen_tensors():
    items = []
    for layer in range(40):
        for projection in ("gate", "up", "down"):
            shape = [512, 2048, 256] if projection == "down" else [2048, 512, 256]
            items.append(tensor(f"blk.{layer}.ffn_{projection}_exps.weight", shape, "BF16"))
        items.append(tensor(f"blk.{layer}.ffn_gate_inp_shexp.weight", [2048, 1], "F32"))
    items.extend(tensor(f"fixed.{i}", [1], "F32") for i in range(733 - len(items)))
    return items


class GemmaPolicy(unittest.TestCase):
    def inspect(self, tensors=None, metadata=None, truncate=False):
        raw = header_bytes(tensors or gemma_tensors(), metadata or gemma.META)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny-header.gguf"
            path.write_bytes(raw[:-1] if truncate else raw)
            return gemma.inspect_header(path)

    def test_routed_only_selection_and_fixed_precision(self):
        tensors, _ = self.inspect()
        for down in ("Q2_0", "IQ4_NL"):
            selected = gemma.tensor_types(tensors, down)
            self.assertEqual(sum(value == "IQ2_XXS" for value in selected.values()), 30)
            self.assertEqual(sum(value == down for value in selected.values()), 30)
            self.assertEqual(sum(selected[name] == kind for name, (_, kind) in tensors.items()
                                 if not gemma.ROUTED.fullmatch(name)), 598)

    def test_wrong_architecture_rejected(self):
        metadata = dict(gemma.META, **{"general.architecture": "other"})
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.inspect(metadata=metadata)

    def test_invalid_tensor_directories_rejected(self):
        for change in ("shape", "duplicate", "unclassified", "precision", "shared", "missing"):
            with self.subTest(change=change):
                tensors = gemma_tensors()
                if change == "shape": tensors[0] = (tensors[0][0], [1, 1, 1], 30)
                if change == "duplicate": tensors[-1] = tensors[0]
                if change == "unclassified": tensors[-1] = ("blk.0.ffn_unknown_exps.weight", [1], 30)
                if change == "precision": tensors[0] = (tensors[0][0], tensors[0][1], 0)
                if change == "shared": tensors[2] = (tensors[2][0], [1], 30)
                if change == "missing": tensors[0] = ("fixed.replacement", [1], 0)
                with self.assertRaises(ValueError): self.inspect(tensors=tensors)

    def test_truncated_header_rejected(self):
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.inspect(truncate=True)

    def test_fixed_tensor_bytes_must_exist(self):
        self.assertTrue(gemma.compare_bytes(io.BytesIO(b"abcd"), 0, io.BytesIO(b"abcd"), 0, 4))
        self.assertFalse(gemma.compare_bytes(io.BytesIO(b"abcd"), 0, io.BytesIO(b"abce"), 0, 4))
        self.assertFalse(gemma.compare_bytes(io.BytesIO(b"ab"), 0, io.BytesIO(b"ab"), 0, 4))

    def test_duplicate_output_tensor_rejected(self):
        fixed = tensor("fixed", [1], "F32")
        source = reader([fixed], gemma.META)
        output = reader([fixed, fixed], gemma.META)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "four-bytes"
            path.write_bytes(b"data")
            (Path(tmp) / "output").write_bytes(b"data")
            with patch.dict(sys.modules, {"gguf": NS(GGUFReader=lambda p: source if p == path else output)}):
                with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
                    gemma.audit(path, Path(tmp) / "output", {"fixed": "F32"}, Path(tmp))


class QwenPolicy(unittest.TestCase):
    def source(self):
        return reader(qwen_tensors(), QWEN_META)

    def expected(self, source):
        return {t.name: ("Q2_K" if "down_exps" in t.name else "IQ2_XXS")
                if qwen.EXPERT.fullmatch(t.name) else "F32" for t in source.tensors}

    def output(self, source):
        expected = self.expected(source)
        return reader([tensor(t.name, [2048] if qwen.SINGLETON_GATE_INPUT.fullmatch(t.name)
                              else list(t.shape), expected[t.name]) for t in source.tensors], QWEN_META)

    def test_audit_rejects_precision_shape_and_metadata_changes(self):
        source = self.source()
        for change in ("routed", "fixed", "shape", "metadata", "singleton_bytes", "duplicate"):
            with self.subTest(change=change):
                output = self.output(source)
                if change == "routed": output.tensors[0].tensor_type.name = "Q8_0"
                if change == "fixed": output.tensors[-1].tensor_type.name = "Q2_K"
                if change == "shape": output.tensors[0].shape = [1]
                if change == "metadata": output.get_field = reader([], dict(QWEN_META, **{"qwen35moe.block_count": 41})).get_field
                if change == "singleton_bytes": output.tensors[3].data = NS(tobytes=lambda: b"xxxx")
                if change == "duplicate": output.tensors.append(output.tensors[-1])
                with self.assertRaises(ValueError): qwen.audit(source, output, self.expected(source))

    def test_audit_accepts_only_expected_singleton_reshapes(self):
        source = self.source()
        counts, reshapes = qwen.audit(source, self.output(source), self.expected(source))
        self.assertEqual((counts["IQ2_XXS"], counts["Q2_K"], reshapes), (80, 40, 40))
        self.assertEqual(sum(counts.values()), 733)

    def test_source_calibration_and_layout(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required by the offline quantization recipe")
        source = self.source()
        entries = []
        for t in source.tensors:
            if not qwen.EXPERT.fullmatch(t.name): continue
            for suffix, shape in ((".in_sum2", [t.shape[0], 256]), (".counts", [1, 256])):
                entry = tensor(t.name + suffix, shape, "F32")
                entry.data = np.ones(1, dtype=np.float32)
                entries.append(entry)
        calibration = reader(entries, {"imatrix.chunk_count": 76})
        types, overrides = qwen.inspect_source(source, calibration)
        self.assertEqual((len(types), len(overrides)), (733, 120))
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value):
                entries[1].data = np.array([value], dtype=np.float32)
                with self.assertRaises(ValueError): qwen.inspect_source(source, calibration)
        entries[1].data = np.ones(1, dtype=np.float32)
        entries.pop()
        with self.assertRaisesRegex(ValueError, "imatrix"):
            qwen.inspect_source(source, calibration)

    def test_existing_artifacts_are_not_overwritten_even_by_dry_run(self):
        for existing in ("output", "partial"):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); output = root / "result.gguf"
                original = output if existing == "output" else root / "result.gguf.partial"
                original.write_bytes(b"existing artifact")
                overrides = root / "result.gguf.tensor-types.txt"; overrides.write_text("old overrides")
                dry_log = root / "result.gguf.dry-run.log"; dry_log.write_text("old log")
                quantizer = root / "build/bin/llama-quantize"; quantizer.parent.mkdir(parents=True); quantizer.touch()
                argv = ["recipe", "--input", str(root / "input"), "--imatrix", str(root / "imatrix"),
                        "--output", str(output), "--llama-src", str(root), "--skip-source-hash", "--dry-run"]
                def fake_run(args, log): log.write_text("overwritten")
                with patch.object(sys, "argv", argv), patch.object(sys, "path", list(sys.path)), \
                     patch.dict(sys.modules, {"gguf": NS(GGUFReader=lambda p: self.source())}), \
                     patch.object(qwen.subprocess, "check_output", return_value=qwen.LLAMA_CPP_COMMIT), \
                     patch.object(qwen, "check_digest"), patch.object(qwen, "inspect_source", return_value=({}, ["new override"])), \
                     patch.object(qwen, "field", return_value=76), patch.object(qwen, "run_logged", side_effect=fake_run) as run:
                    with self.assertRaises(FileExistsError): qwen.main()
                    run.assert_not_called()
                self.assertEqual(original.read_bytes(), b"existing artifact")
                self.assertEqual(overrides.read_text(), "old overrides")
                self.assertEqual(dry_log.read_text(), "old log")


class RecipeCLIAndProvenance(unittest.TestCase):
    def test_help_and_invalid_arguments_do_not_need_model_files(self):
        for name in ("gemma4_routed_quantize", "qwen36_antirez_quantize"):
            path = ROOT / "tools" / (name + ".py")
            with self.subTest(name=name):
                result = subprocess.run([sys.executable, "-B", str(path), "--help"], capture_output=True)
                self.assertEqual(result.returncode, 0)
                result = subprocess.run([sys.executable, "-B", str(path)], capture_output=True)
                self.assertEqual(result.returncode, 2)

    def test_quantizer_failure_retains_log_and_exit_code(self):
        for module in (gemma, qwen):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "failure.log"
                with self.assertRaisesRegex(RuntimeError, "7"):
                    module.run_logged([sys.executable, "-c", "print('fixture failure'); raise SystemExit(7)"], path)
                self.assertIn("fixture failure", path.read_text())

    def test_huggingface_manifest_matches_recipe_and_checksums(self):
        root = ROOT / "data/model-recipes/qwen36/huggingface"
        manifest = json.loads((root / "quantization.json").read_text())
        self.assertEqual(manifest["source"]["sha256"], qwen.SOURCE_SHA256)
        self.assertEqual(manifest["imatrix"]["sha256"], qwen.IMATRIX_SHA256)
        self.assertEqual(manifest["quantizer"]["revision"], qwen.LLAMA_CPP_COMMIT)
        self.assertEqual(sum(manifest["output"]["tensor_types"].values()), 733)
        digest, filename = (root / "SHA256SUMS").read_text().split()
        self.assertEqual((digest, filename), (manifest["output"]["sha256"], manifest["output"]["filename"]))
        self.assertFalse((root / filename).exists())
        provenance = json.loads((root.parent / "provenance.json").read_text())
        for item in provenance["files_copied_verbatim"]:
            self.assertEqual(hashlib.sha256((root.parent / item["file"]).read_bytes()).hexdigest(),
                             item["sha256"])


if __name__ == "__main__":
    unittest.main()
