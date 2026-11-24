# SPDX-License-Identifier: MIT
"""CPU rejection controls only; fabricated records never qualify a GPU launch."""
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

PATH = Path(__file__).with_name("review-q2-tile32.py")
spec = importlib.util.spec_from_file_location("tile32_reader_controls", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def records():
    """Independent event producer for protocol controls, without GPU claims."""
    contract = dict(graph_symbols={name: dict(symbol="_Z" + name, display_name=name + "()")
                    for name in ("parent", "candidate", "preparation")})
    events = [dict(case=i, **s, values=(s["slots"] + 13) * 2560 + 33,
                   exact_bits=True, guards=True, required_stores=True, map_exact=True,
                   fp64_samples=32, fp64_relative_rms=0., fp64_relative_peak=0.)
              for i, s in enumerate(m.SPECS)]
    for pattern, first in [(7, 8), (8, 25)]:
        for scope_index, scope in enumerate(("prepared", "complete")):
            for sample in range(8):
                events.append(dict(timing=True, pattern=pattern, scope=scope, sample=sample,
                    warmup=sample < 2, order="BA" if sample % 2 else "AB", repeats=8,
                    conditioning_calls=2, case=first + scope_index * 8 + sample,
                    route="captured_graph_GPU_events", native_ms=10., candidate_ms=9.))
    for pattern in (7, 8):
        geometry = next(row for row in m.SPECS if row["pattern"] == pattern)
        base = 0x100000000 * pattern
        a = [base + i * 0x10000000 for i in range(1, 13)]
        a[5] = a[4]; a[6] = a[8] = 0; a[9:11] = [2560, 640]
        b = a.copy(); b[2] = base + 0xe0000000; b[7] = base + 0xf0000000
        prep = [b[3], b[2], base + 0xd0000000, geometry["candidate_tiles"]]
        graphs = [(str(pattern) + "-native", [0]), (str(pattern) + "-prepared", [1]),
                  (str(pattern) + "-complete", [1, 2])]
        if pattern == 8: graphs.append(("paired", [0, 1, 2]))
        for name, roles in graphs:
            for role in roles:
                label = ("parent", "candidate", "preparation")[role]
                events.append(dict(graph_node=True, graph=name, role=role, symbol="_Z" + label,
                    grid=[1, 1, 1] if role == 2 else [20, geometry["candidate_tiles" if role else "native_tiles"], 1],
                    block=[32, 1, 1] if role == 2 else [256, 1, 1], dynamic_lds=0,
                    arguments=[a, b, prep][role].copy()))
            edges = [[0, 2], [2, 1]] if name == "paired" else [[2, 1]] if name.endswith("complete") else []
            events.append(dict(graph_edges=True, graph=name, edges=edges))
    for i in range(3):
        events.append(dict(map_negative=i, counter_before=0x7f7f7f7f,
            counter_after=0xffffffff, expected_tiles=2 if i == 2 else 1,
            bounds_witness=[0, -1 if i == 0 else 0, 0x7fffffff if i == 1 else 16], tiles=[0x7f7f7f7f]))
    events.append(dict(complete=True, cases=48, timing_pairs=32, graph_replays=3,
        refusals=104, map_negative_controls=3, closed=True, archive_closed=True,
        operator_performance_assessed=True, model_performance_assessed=False))
    return events, contract


class Review(unittest.TestCase):
    def test_case_envelope(self):
        self.assertEqual(len(m.SPECS), 48)
        self.assertEqual([(s["slots"], s["native_tiles"], s["candidate_tiles"])
                         for s in m.SPECS[:7]],
                         [(1, 1, 1), (48, 3, 3), (96, 3, 4), (144, 4, 6),
                          (192, 6, 7), (288, 7, 10), (197, 7, 9)])
        self.assertEqual((m.SPECS[7]["slots"], m.SPECS[7]["native_tiles"],
                          m.SPECS[7]["candidate_tiles"]), (20480, 512, 1024))
        self.assertEqual(sum(s["graph"] for s in m.SPECS), 3)
        self.assertEqual([i for i, s in enumerate(m.SPECS) if s["zero_input"]], [45])

    def test_protocol_and_rejections(self):
        events, contract = records()
        result = m.log_check(events, contract)
        self.assertEqual(result["actual_graph_nodes"], 11)
        self.assertEqual(result["actual_graph_arguments"], 108)
        self.assertEqual(sum(g["edges"] for g in result["graphs"].values()), 4)
        for row in result["timing"].values():
            self.assertAlmostEqual(row["latency_delta_percent"], -10.)
            self.assertEqual(row["favorable_pairs"], 6)
        # Wrong shape, absent output checks, nonfinite oracle and protocol types.
        defects = [(0, "slots", 2), (0, "case", False), (0, "exact_bits", False),
                   (0, "map_exact", False), (0, "fp64_relative_rms", float("nan")),
                   (45, "zero_input", False), (41, "graph", False),
                   (48, "warmup", False), (48, "scope", "kernel_only"),
                   (48, "repeats", 7), (48, "conditioning_calls", 0),
                   (48, "case", 9), (48, "native_ms", 0.),
                   (48, "candidate_ms", float("inf")), (49, "order", "AB")]
        for key in ("complete", "closed", "archive_closed"):
            defects.append((len(events) - 1, key, False))
        for index, key, value in defects:
            wrong = copy.deepcopy(events); wrong[index][key] = value
            with self.subTest(index=index, key=key):
                with self.assertRaises((AssertionError, KeyError)): m.log_check(wrong, contract)
        for wrong in (events[:-1], events + events[:1], events[:48] + events[49:]):
            with self.assertRaises(AssertionError): m.log_check(wrong, contract)
        n = next(i for i, row in enumerate(events) if row.get("graph_node") and row["graph"] == "paired" and row["role"] == 1)
        for arg in range(12):
            wrong = copy.deepcopy(events); wrong[n]["arguments"][arg] += 4
            with self.subTest(arg=arg):
                with self.assertRaises(AssertionError): m.log_check(wrong, contract)
        for key, value in [("symbol", "_Zstale"), ("grid", [20, 1024, 1]),
                           ("block", [128, 1, 1]), ("dynamic_lds", False),
                           ("role", True), ("graph_node", 1)]:
            wrong = copy.deepcopy(events); wrong[n][key] = value
            with self.subTest(key=key):
                with self.assertRaises((AssertionError, KeyError)): m.log_check(wrong, contract)
        edge = next(i for i, row in enumerate(events) if row.get("graph_edges") and row["graph"] == "paired")
        wrong = copy.deepcopy(events); wrong[edge]["edges"] = [[0, 1], [1, 2]]
        with self.assertRaises(AssertionError): m.log_check(wrong, contract)
        negative = next(i for i, row in enumerate(events) if "map_negative" in row)
        for key, value in [("counter_before", 0xffffffff), ("counter_after", 1),
                           ("bounds_witness", [0, 0, 16]), ("tiles", [0]),
                           ("expected_tiles", 2)]:
            wrong = copy.deepcopy(events); wrong[negative][key] = value
            with self.subTest(key=key):
                with self.assertRaises(AssertionError): m.log_check(wrong, contract)

    def test_full_archive_and_encoded_oracle(self):
        weights = bytearray(252); inputs = []
        for group in range(3):
            weights[group * 84:group * 84 + 16] = bytes([0x21]) * 16
            weights[group * 84 + 16:group * 84 + 80] = bytes([255]) * 64
            struct.pack_into("<2e", weights, group * 84 + 80, (group + 1) / 64, (group + 1) / 128)
            inputs += [struct.unpack("<H", struct.pack("<e", group + 1))[0]] * (256 if group < 2 else 128)
        witness = dict(weights=list(weights), input_bits=inputs, inverse=.5,
                       output_bits=struct.unpack("<H", struct.pack("<e", 38.))[0])
        self.assertEqual(m.oracle.witness_check(witness), (38., 38.))
        wrong = copy.deepcopy(witness); wrong["output_bits"] = 0
        with self.assertRaises(AssertionError): m.oracle.witness_check(wrong)
        total = 14 * 2560 + 33
        a = bytearray(b"\x7f" * (total * 2)); a[32:32 + 5120] = bytes(5120)
        witnesses = [dict(case=0, slot=0, row=(i * 67 + 13) % 2560, offset=16,
            weights=[0] * 252, input_bits=[0] * 640, inverse=-.5, output_bits=0) for i in range(32)]
        def payload(left, right, header=(0, 1, 0, total)):
            data = bytearray(struct.pack("<4Q", *header))
            for offset in range(0, len(left), 16384):
                data += left[offset:offset + 16384] + right[offset:offset + 16384]
            return data
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp, "arrays.gz"); witness_path = Path(temp, "witness.jsonl")
            witness_path.write_text("\n".join(map(json.dumps, witnesses)) + "\n")
            def check(data):
                with gzip.open(archive, "wb") as stream: stream.write(data)
                return m.array_records(archive, witness_path, [dict(slots=1, zero_input=True)])
            self.assertEqual(check(payload(a, a))["full_array_pairs"], 1)
            wrong = a.copy(); wrong[40] ^= 1
            defects = [payload(a, wrong), payload(a, a)[:-1], payload(a, a) + b"!",
                       payload(a, a, (0, 2, 0, total))]
            for offset, bits in [(0, 0), (32, 0x7c00), (32, 0x7f7f),
                                 (32, 0x3c00), (32 + 5120, 0)]:
                wrong = a.copy(); struct.pack_into("<H", wrong, offset, bits)
                defects.append(payload(wrong, wrong))
            for data in defects:
                with self.assertRaises(AssertionError): check(data)
            for key, value in [("case", False), ("row", 14), ("offset", 0),
                               ("output_bits", 0x3c00), ("inverse", float("nan")),
                               ("input_bits", [0] * 639), ("weights", [0] * 251)]:
                wrong = copy.deepcopy(witnesses); wrong[0][key] = value
                witness_path.write_text("\n".join(map(json.dumps, wrong)) + "\n")
                with self.assertRaises((AssertionError, ValueError)): check(payload(a, a))

    def test_three_whole_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); directory = root / "loaded-images"; directory.mkdir()
            pins = {}; rows = []
            for i, role in enumerate(("parent", "candidate", "carry")):
                blob = b"\x7fELF" + bytes([i + 1]) * 256  # CPU transport control only.
                Path(root, "expected-" + role + ".hsaco").write_bytes(blob)
                Path(directory, "loaded-" + role + "-storage.hsaco").write_bytes(blob)
                pins[role] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
                rows.append(dict(name=role, expected_prefix_bytes=len(blob), loaded_storage_bytes=len(blob)))
            Path(directory, "loaded-codeobjects.json").write_text(json.dumps(dict(passed=True, memory_objects_observed=3, targets=rows)))
            self.assertEqual(len(m.loaded_check(root, dict(images=pins))), 3)
            for role in pins:
                path = Path(directory, "loaded-" + role + "-storage.hsaco"); original = path.read_bytes()
                for bad in (original[:-1], original + b"suffix", b"wrong" + original[5:]):
                    path.write_bytes(bad)
                    with self.assertRaises(AssertionError): m.loaded_check(root, dict(images=pins))
                path.write_bytes(original)

    def test_missing_gpu_evidence_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, "-B", str(PATH), temp, "0" * 64], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            record = json.loads(Path(temp, "independent-review.json").read_text())
            self.assertIs(record["passed"], False)
            self.assertIs(record["actual_GPU_launch_proven"], False)


if __name__ == "__main__":
    unittest.main()
