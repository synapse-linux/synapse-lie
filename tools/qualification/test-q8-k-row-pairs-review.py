# SPDX-License-Identifier: MIT
"""CPU-only adversarial tests of the saved-array and actual-graph reviewer.

The exact integer-valued toy operands below test the reviewer, not inference
or GPU numerical correctness. No measured fixture record is synthesized.
"""
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "row_pairs_review", Path(__file__).with_name("review-q8-k-row-pairs.py"))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def graph_records():
    symbols = {"native": "qualified-native", "candidate": "qualified-pair"}
    result = []
    for label, m, arm in [("changed", 16384, None)] + [
            (f"timing-{m}-{a}", m, a)
            for m in (16384, 13312) for a in (0, 1)]:
        for bank in range(2 if arm is None else 3):
            base = 0x10000000 + m * 0x100000 + bank * 0x8000000
            if arm is None:
                base = 0x100000
            a = bank if arm is None else arm
            weights, activation = base, base + 0x4000000
            output = base + 0x5000000 + a * 0x100000
            result.append(dict(graph_bank=label, bank=bank, m=m, k=2560,
                weights=weights, input=activation, output=output,
                weight_bytes=m*80*34, input_bytes=2880, output_bytes=m*4))
            result.append(dict(graph_node=label, bank=bank, arm=a,
                symbol=symbols["candidate" if a else "native"],
                grid=[m//2 if a else m, 1, 1], block=[64, 1, 1],
                dynamic_lds=0, arguments=[weights, activation, output]))
        for bank in range((2 if arm is None else 3)-1):
            result.append(dict(graph_edge=label, **{"from": bank, "to": bank+1}))
    return result, symbols


def timing_records():
    return [dict(timing_round=i, m=m, warmup=i < 2, first=i % 2,
        calls=96, native_ms=96.0+i, paired_ms=95.0+i)
        for m in (16384, 13312) for i in range(14)]


def output(m, value):
    return (review.oracle.CANARY * review.G + struct.pack("<f", value)*m +
            review.oracle.CANARY*(review.COUNT-review.G-m))


def toy_archive(path, defect=None):
    """Integer toy dot products with an independent closed-form answer."""
    x = (struct.pack("<ee", 1, 0) + bytes([1])*32)*(80+2*review.G)
    initial = x
    refs = {}
    with gzip.open(path, "wb", compresslevel=1) as stream:
        stream.write(b"LIEQ8R01")
        for ordinal in range(103):
            m = 16384 if ordinal < 5 or 10 <= ordinal < 58 else 13312
            kind = 0 if ordinal < 13 else 1 if ordinal in (13,14,15,58,59,60) else 2
            ref = (ordinal-13 if ordinal < 16 else ordinal-58) if kind == 1 else (
                (13+(ordinal-16) % 3 if m == 16384 else 58+(ordinal-61) % 3)
                if kind == 2 else 0)
            code = ref+1 if kind == 1 else 1
            if kind == 0:
                if ordinal < 10:
                    x = initial
                else:
                    previous = bytearray(initial if ordinal == 10 else x)
                    replay = ordinal-10
                    for i in range(80+2*review.G):
                        struct.pack_into("<H", previous, i*36, 0x3000+replay*32)
                        for j in range(32):
                            previous[i*36+4+j] = (previous[i*36+4+j]*3+replay+7)&255
                    x = bytes(previous)
            elif kind == 1:
                x = initial
            if kind == 2:
                a, b = refs[ref], refs[ref]
                w = encoded_x = b""
                nw = nx = 0
            else:
                w = (struct.pack("<e", 1)+bytes([code])*32)*(m*80+2*review.G)
                encoded_x = x
                value = 2560*code*struct.unpack_from("<e", x)[0]*struct.unpack_from("b", x, 4)[0]
                a = b = output(m, value)
                nw, nx = m*80+2*review.G, 80+2*review.G
                if kind == 1:
                    refs[ordinal] = a
            if defect == "candidate-bit" and ordinal == 0:
                b = bytearray(b); b[review.G*4] ^= 1
            elif defect == "matching-wrong-answers" and ordinal == 0:
                a = b = output(m, 8192)
            elif defect == "guard" and ordinal == 0:
                a = b = bytes(4)+a[4:]
            elif defect == "nonfinite" and ordinal == 0:
                a = b = output(m, float("nan"))
            elif defect == "order" and ordinal == 0:
                ordinal = 1
            elif defect == "short" and ordinal == 0:
                return
            stream.write(struct.pack("<8Q", ordinal, m, kind, ref, nw, nx, review.COUNT, 0))
            for value in (w, encoded_x, a, b):
                stream.write(value)


class ReviewerTests(unittest.TestCase):
    def test_actual_graph_contract_and_adversaries(self):
        logs, symbols = graph_records()
        self.assertEqual(review.graph_contract(logs, symbols)["explicit_pointer_arguments"], 42)
        for field, value in [("symbol", "old-function"), ("grid", [16384,1,1]),
                ("block", [32,1,1]), ("dynamic_lds", 1),
                ("arguments", [1,2,3]), ("arm", 0), ("bank", 7)]:
            bad = copy.deepcopy(logs)
            next(x for x in bad if x.get("graph_node") == "changed" and x["arm"] == 1)[field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                review.graph_contract(bad, symbols)
        for mutate in (lambda rows: rows.pop(),
                lambda rows: rows.append(copy.deepcopy(rows[0])),
                lambda rows: next(x for x in rows if "graph_edge" in x).__setitem__("to", 0),
                lambda rows: next(x for x in rows if "graph_bank" in x).__setitem__("output", 0x100000)):
            bad = copy.deepcopy(logs); mutate(bad)
            with self.assertRaises(AssertionError): review.graph_contract(bad, symbols)

    def test_all_timing_pairs_and_order(self):
        rows = timing_records()
        measured = review.timing(rows)
        self.assertEqual(measured["16384"]["measured_pairs"], 12)
        for field, value in [("warmup", True), ("first", 1), ("calls", 95),
                ("native_ms", 0), ("paired_ms", float("nan"))]:
            bad = copy.deepcopy(rows); bad[2][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError): review.timing(bad)
        with self.assertRaises(AssertionError): review.timing(rows[:-1])

    def test_loaded_complete_image_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); image = root/"loaded-images"; image.mkdir()
            code = b"independent-module-identity-test"
            targets = []
            wanted = dict(bytes=len(code), sha256=hashlib.sha256(code).hexdigest())
            for role in ("parent", "candidate"):
                (image/f"expected-{role}.hsaco").write_bytes(code)
                (image/f"loaded-{role}-storage.hsaco").write_bytes(code+bytes(32))
                targets.append(dict(name=role, expected_prefix_bytes=len(code), loaded_storage_bytes=len(code)+32))
            (image/"loaded-codeobjects.json").write_text(json.dumps(dict(passed=True, memory_objects_observed=1, targets=targets)))
            plan = {"loaded_images": {r: wanted for r in ("parent", "candidate")}}
            self.assertEqual(len(review.loaded(root, plan)), 2)
            (image/"loaded-candidate-storage.hsaco").write_bytes(b"x"+code[1:]+bytes(32))
            with self.assertRaises(AssertionError): review.loaded(root, plan)

    def test_complete_archive_and_independent_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"toy.gz"
            toy_archive(path)
            result = review.arrays(path)
            self.assertEqual(result["fp64_witnesses"], 76)
            self.assertEqual(result["timed_complete_arrays"], 168)
            self.assertEqual(result["fp64_max_abs"], 0)
            for defect in ("candidate-bit", "matching-wrong-answers", "guard", "nonfinite", "order", "short"):
                toy_archive(path, defect)
                with self.subTest(defect=defect), self.assertRaises(AssertionError): review.arrays(path)


if __name__ == "__main__":
    unittest.main()
