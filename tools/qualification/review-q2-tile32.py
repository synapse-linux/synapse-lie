# SPDX-License-Identifier: MIT
"""Strict complete-array, graph and charged-width review; no model speed claim."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys
import traceback

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


io = load("tile32_strict_io", HERE / "review-attention-mask-union-run.py")
oracle = load("tile32_original_encoded_oracle", HERE / "q2-array-oracle.py")
M, K, G = 2560, 640, 16
STAGED = {"fixture", "core-case.py", "review.py", "review-q2-tile32.py",
          "q2-array-oracle.py", "review-attention-mask-union-run.py",
          "expected-parent.hsaco", "expected-candidate.hsaco", "expected-carry.hsaco"}


def exact(actual, expected):
    """Type-exact recursive comparison, including list items and booleans."""
    assert type(actual) is type(expected)
    if type(expected) is dict:
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            exact(actual[key], value)
    elif type(expected) is list:
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            exact(left, right)
    else:
        assert actual == expected


def patterns():
    result = [[0, 1], [15, 16, 17], [31, 32, 33], [47, 48, 49], [63, 64, 65],
              [95, 96, 97], [1, 129, 3, 64, 0], [40] * 512,
              [[0, 1, 15, 17, 33, 49, 97][e % 7] for e in range(512)],
              [1, 17, 49], [1, 17, 49], [0] * 511 + [33], [0] * 17 + [2048]]
    return result


def case_specs():
    result = []
    for pattern, counts in enumerate(patterns()):
        item = dict(pattern=pattern, slots=sum(counts),
            native_tiles=sum(((n + 15) // 16 * 16 + 47) // 48 for n in counts),
            candidate_tiles=sum(((n + 15) // 16 * 16 + 31) // 32 for n in counts),
            zero_input=pattern == 10)
        result.append(dict(item, graph=False))
        if pattern in (7, 8):
            result.extend(dict(item, graph=False) for _ in range(16))
        if pattern == 8:
            result.extend(dict(item, graph=True) for _ in range(3))
    assert len(result) == 48
    return result


SPECS = case_specs()


def positive(value):
    assert type(value) in (int, float) and math.isfinite(value) and value > 0
    return value


def log_check(events, contract):
    assert type(events) is list and len(events) == 102
    assert all(type(row) is dict for row in events)
    cases = [row for row in events if "case" in row and not row.get("timing")]
    assert len(cases) == len(SPECS)
    for case, (row, spec) in enumerate(zip(cases, SPECS, strict=True)):
        expected = dict(case=case, **spec, values=(spec["slots"] + 13) * M + 2 * G + 1,
            exact_bits=True, guards=True, required_stores=True, map_exact=True, fp64_samples=32)
        assert set(row) == set(expected) | {"fp64_relative_rms", "fp64_relative_peak"}
        exact({key: row[key] for key in expected}, expected)
        for key in ("fp64_relative_rms", "fp64_relative_peak"):
            assert type(row[key]) in (int, float) and math.isfinite(row[key]) and 0 <= row[key] <= .002
    timings = [row for row in events if row.get("timing")]
    assert len(timings) == 32
    timing_result = {}
    for pattern, first in [(7, 8), (8, 25)]:
        for scope_index, scope in enumerate(("prepared", "complete")):
            rows = [row for row in timings if row["pattern"] == pattern and row["scope"] == scope]
            assert len(rows) == 8
            for sample, row in enumerate(rows):
                expected = dict(timing=True, pattern=pattern, scope=scope, sample=sample,
                    warmup=sample < 2, order="BA" if sample & 1 else "AB", repeats=8,
                    conditioning_calls=2, case=first + scope_index * 8 + sample,
                    route="captured_graph_GPU_events")
                assert set(row) == set(expected) | {"native_ms", "candidate_ms"}
                exact({key: row[key] for key in expected}, expected)
                positive(row["native_ms"]); positive(row["candidate_ms"])
            native = sum(row["native_ms"] for row in rows[2:]) / 6
            candidate = sum(row["candidate_ms"] for row in rows[2:]) / 6
            timing_result[f"{pattern}-{scope}"] = dict(native_ms=native, candidate_ms=candidate,
                latency_delta_percent=100 * (candidate / native - 1), samples=rows,
                favorable_pairs=sum(row["candidate_ms"] < row["native_ms"] for row in rows[2:]),
                order_strata={order: dict(native_ms=sum(row["native_ms"] for row in rows[2:] if row["order"] == order) / 3,
                    candidate_ms=sum(row["candidate_ms"] for row in rows[2:] if row["order"] == order) / 3)
                    for order in ("AB", "BA")})
    nodes = [row for row in events if row.get("graph_node")]
    edges = [row for row in events if row.get("graph_edges")]
    graphs = {f"{p}-{name}": roles for p in (7, 8) for name, roles in
              [("native", [0]), ("prepared", [1]), ("complete", [1, 2])]}
    graphs["paired"] = [0, 1, 2]
    assert len(nodes) == 11 and len(edges) == 7
    graph_results = {}
    arguments_checked = 0
    role_name = {0: "parent", 1: "candidate", 2: "preparation"}
    shared = {}
    for name, roles in graphs.items():
        group = [row for row in nodes if row["graph"] == name]
        assert sorted(row["role"] for row in group) == roles
        pattern = 8 if name == "paired" else int(name[0])
        spec = next(item for item in SPECS if item["pattern"] == pattern)
        for row in group:
            role = row["role"]
            assert type(role) is int
            assert set(row) == {"graph_node", "graph", "role", "symbol", "grid", "block", "dynamic_lds", "arguments"}
            exact(row["graph_node"], True)
            assert row["symbol"] in contract["graph_symbols"][role_name[role]].values()
            width = spec["candidate_tiles"] if role == 1 else spec["native_tiles"]
            exact(row["grid"], [1, 1, 1] if role == 2 else [20, width, 1])
            exact(row["block"], [32, 1, 1] if role == 2 else [256, 1, 1])
            exact(row["dynamic_lds"], 0)
            args = row["arguments"]
            assert len(args) == (4 if role == 2 else 12)
            for value in args:
                io.integer(value, 0, 2**64 - 1)
            arguments_checked += len(args)
            key = pattern, role
            if key in shared: assert args == shared[key]
            shared[key] = args
            if role == 2:
                assert args[3] == spec["candidate_tiles"]
                assert all(value > 0 for value in args[:3]) and len(set(args[:3])) == 3
            else:
                assert args[6] == args[8] == 0 and args[9:11] == [M, K] and args[4] == args[5]
                assert all(args[i] > 0 for i in [0, 1, 2, 3, 4, 7, 11])
                assert len({args[i] for i in [0, 1, 2, 3, 4, 7, 11]}) == 7
        expected_edges = [[0, 2], [2, 1]] if name == "paired" else [[2, 1]] if name.endswith("complete") else []
        found = [row for row in edges if row["graph"] == name]
        assert len(found) == 1
        exact(found[0], dict(graph_edges=True, graph=name, edges=expected_edges))
        graph_results[name] = dict(nodes=len(roles), edges=len(expected_edges))
    for pattern in (7, 8):
        a, b, prep = (shared[pattern, role] for role in (0, 1, 2))
        assert all(a[i] == b[i] for i in [0, 1, 3, 4, 5, 6, 8, 9, 10, 11])
        assert a[2] != b[2] and a[7] != b[7]
        assert prep[:2] == [b[3], b[2]] and prep[2] not in set(a + b)
    negative = [row for row in events if "map_negative" in row]
    assert len(negative) == 3
    for index, row in enumerate(negative):
        exact(row, dict(map_negative=index, counter_before=0x7f7f7f7f,
            counter_after=2**32 - 1, expected_tiles=2 if index == 2 else 1,
            bounds_witness=[0, -1 if index == 0 else 0, 2**31 - 1 if index == 1 else 16],
            tiles=[0x7f7f7f7f]))
    exact(events[-1], dict(complete=True, cases=48, timing_pairs=32,
        graph_replays=3, refusals=104, map_negative_controls=3, closed=True,
        archive_closed=True, operator_performance_assessed=True, model_performance_assessed=False))
    assert len(cases) + len(timings) + len(nodes) + len(edges) + len(negative) + 1 == len(events)
    return dict(timing=timing_result, actual_graph_nodes=len(nodes),
                actual_graph_arguments=arguments_checked, graphs=graph_results,
                independent_map_negative_snapshots=3)


def array_records(archive, witness_path, specs):
    """Stream every byte; small CPU controls use this same archive parser."""
    witnesses = [io.decode(line) for line in witness_path.read_bytes().splitlines()]
    assert len(witnesses) == len(specs) * 32
    by_case = {case: [] for case in range(len(specs))}
    for index, row in enumerate(witnesses):
        case, sample = divmod(index, 32)
        assert set(row) == {"case", "slot", "row", "offset", "inverse", "output_bits", "weights", "input_bits"}
        expected = dict(case=case, slot=sample * 9973 % specs[case]["slots"],
                        row=(sample * 67 + 13) % M, offset=G)
        exact({key: row[key] for key in expected}, expected)
        assert type(row["inverse"]) in (int, float) and math.isfinite(row["inverse"])
        io.integer(row["output_bits"], 0, 65535)
        assert type(row["weights"]) is list and len(row["weights"]) == 252
        assert type(row["input_bits"]) is list and len(row["input_bits"]) == K
        for value in row["weights"]: io.integer(value, 0, 255)
        for value in row["input_bits"]: io.integer(value, 0, 65535)
        oracle.witness_check(row); by_case[case].append(row)
    if len(specs) == 48:
        assert by_case[41][0]["input_bits"] != by_case[40][0]["input_bits"]
        assert by_case[42][0]["inverse"] != by_case[41][0]["inverse"]
        assert by_case[43][0]["weights"] != by_case[42][0]["weights"]
    rows = []; total_bytes = 0
    with gzip.open(archive, "rb") as stream:
        for case, spec in enumerate(specs):
            count = (spec["slots"] + 13) * M + 2 * G + 1
            header = stream.read(32)
            assert len(header) == 32 and struct.unpack("<4Q", header) == (case, spec["slots"], 0, count)
            digests = [hashlib.sha256(), hashlib.sha256()]
            for offset in range(0, count * 2, 16384):
                length = min(16384, count * 2 - offset)
                a, b = stream.read(length), stream.read(length)
                oracle.chunk_check(a, b, offset, spec["slots"], count, G, zero=spec["zero_input"])
                for witness in by_case[case]:
                    at = (G + witness["slot"] * M + witness["row"]) * 2 - offset
                    if 0 <= at < len(a): assert struct.unpack_from("<H", a, at)[0] == witness["output_bits"]
                digests[0].update(a); digests[1].update(b)
            rows.append(dict(case=case, parent_sha256=digests[0].hexdigest(), candidate_sha256=digests[1].hexdigest()))
            total_bytes += count * 2
        assert stream.read(1) == b""
    return dict(full_array_pairs=len(specs), compared_bytes_per_arm=total_bytes,
                encoded_FP64_witnesses=len(witnesses), arrays=rows, archive_sha256=io.digest(archive))


def arrays_check(root):
    return array_records(io.plain(root, "arrays.bin.gz", 8 * 1024**3),
        io.plain(root, "arrays.bin.gz.witness.jsonl", 16 * 1024**2), SPECS)


def loaded_check(root, contract):
    directory = root / "loaded-images"
    observed = io.json_file(directory, "loaded-codeobjects.json")
    assert set(observed) == {"passed", "memory_objects_observed", "targets"}
    assert observed["passed"] is True and len(observed["targets"]) == 3
    io.integer(observed["memory_objects_observed"], 3, 100000)
    assert {row["name"] for row in observed["targets"]} == {"parent", "candidate", "carry"}
    result = {}
    for role in ("parent", "candidate", "carry"):
        pin = contract["images"][role]
        expected = io.plain(root, "expected-" + role + ".hsaco", 16 * 1024**2).read_bytes()
        assert expected[:4] == b"\x7fELF" and len(expected) == pin["bytes"]
        assert hashlib.sha256(expected).hexdigest() == pin["sha256"]
        actual = io.plain(directory, "loaded-" + role + "-storage.hsaco", 64 * 1024**2).read_bytes()
        assert actual == expected
        row = next(row for row in observed["targets"] if row["name"] == role)
        exact(row, dict(name=role, expected_prefix_bytes=len(expected), loaded_storage_bytes=len(actual)))
        result[role] = dict(sha256=pin["sha256"], full_storage_exact=True)
    return result


def check(root, expected_sha):
    root = Path(root)
    assert type(expected_sha) is str and re.fullmatch(r"[0-9a-f]{64}", expected_sha)
    assert io.digest(io.plain(root, "plan.json", 1024**2)) == expected_sha
    plan = io.json_file(root, "plan.json")
    assert plan["schema"] == "synapse-lie.q2-tile32.v1" and plan["cases"] == ["fixture"]
    assert plan["fixture_argv"] == ["./fixture", "--qualify", "arrays.bin.gz"]
    assert set(plan["staged_sha256"]) == set(plan["staged_sizes"]) == STAGED
    for name, digest in plan["staged_sha256"].items():
        path = io.plain(root, name, 64 * 1024**2)
        assert io.digest(path) == digest and path.stat().st_size == plan["staged_sizes"][name]
    contract = plan["numerical_contract"]
    assert contract["operator"] == "q2-tile32" and contract["target"] == "gfx1151"
    assert contract["m"] == M and contract["logical_k"] == K and contract["physical_k"] == 768
    assert contract["fixture_binary_sha256"] == plan["staged_sha256"]["fixture"]
    exact(io.json_file(root, "fixture-exit.json"), dict(actual_exit_code=0, timed_out=False))
    assert io.plain(root, "fixture.stderr", 1024**2, minimum=0).read_bytes() == b""
    events = [io.decode(line) for line in io.plain(root, "fixture.jsonl", 1024**2).read_bytes().splitlines()]
    log = log_check(events, contract)
    return dict(passed=True, **log, **arrays_check(root), loaded_images=loaded_check(root, contract),
        actual_GPU_launch_proven=True, model_inference=False, quality_assessed=False,
        model_performance_assessed=False, operator_performance_assessed=True,
        production_default_changed=False, plan_sha256=expected_sha)


if __name__ == "__main__":
    result = dict(passed=False, actual_GPU_launch_proven=False, model_inference=False,
                  quality_assessed=False, model_performance_assessed=False)
    try:
        result.update(check(Path(sys.argv[1]), sys.argv[2]))
    except Exception as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (Path(sys.argv[1]) / "independent-review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(passed=result["passed"], error=result.get("error"))))
    raise SystemExit(0 if result["passed"] else 1)
