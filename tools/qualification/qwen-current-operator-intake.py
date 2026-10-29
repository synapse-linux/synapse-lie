# SPDX-License-Identifier: MIT
"""Price exact current operators from closed R570 traces; no GPU or model work."""
import bisect
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence/q2-ar-prefill-recovery-20261019"
HOME = EVIDENCE / "r571-q2-tile32-preparation"
PARENT = EVIDENCE / "r570-hc-moe-balanced-model256k"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


model_path = ROOT / "docs/development/validation/qwen-hc-moe-balanced-model256k-2026-10-29.json"
model = read(model_path)
assert model["passed"] and model["exact_frozen_CPU_replay"]
run = PARENT / model["label"]
strong = read(run / "strong-closure.json")
review = read(run / "independent-review.json")
assert strong["passed"] and review["passed"]
assert sha(run / "strong-closure.json") == model["strong_sha256"]
out = []
first_targets = []
for profile in review["profiles"]:
    path = run / profile["path"]
    assert sha(path) == profile["sha256"] == strong["artifact_hashes"][profile["path"]]
    boundaries = []
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if "::EmbedKernel(" in row["Kernel_Name"]:
                boundaries.append((int(row["Start_Timestamp"]), int(row["Grid_Size_X"])))
    boundaries.sort()
    assert len(boundaries) == 129
    assert all(grid == 2048 * 256 for _, grid in boundaries[:-1])
    assert boundaries[-1][1] == 256
    starts = [start for start, _ in boundaries]
    scopes = collections.defaultdict(collections.Counter)
    calls = collections.defaultdict(collections.Counter)
    geometries = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    ledger = collections.Counter()
    all_calls = collections.Counter()
    selected = {2048, 8192, 16384, 131072, 262144}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            at = bisect.bisect_right(starts, int(row["Start_Timestamp"])) - 1
            if not 0 <= at < 128:
                continue
            assert int(row["End_Timestamp"]) <= starts[at + 1]
            name = row["Kernel_Name"]
            duration = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            assert duration > 0
            ledger[name] += duration
            all_calls[name] += 1
            depth = (at + 1) * 2048
            keys = ["full256K"] + ([str(depth)] if depth in selected else [])
            geometry = tuple(int(row[field]) for field in
                ["Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z", "Workgroup_Size_X",
                 "Workgroup_Size_Y", "Workgroup_Size_Z", "LDS_Block_Size", "Scratch_Size",
                 "VGPR_Count", "SGPR_Count"])
            for key in keys:
                scopes[key][name] += duration
                calls[key][name] += 1
                geometries[key][name][geometry] += 1
    assert dict(ledger) == profile["prefill_durations_ns"]
    assert dict(all_calls) == profile["prefill_counts"]
    assert sum(ledger.values()) == profile["prefill"]["kernel_ns"]
    for scope, times in scopes.items():
        total = sum(times.values())
        for rank, (name, ns) in enumerate(times.most_common(), 1):
            out.append(dict(case=profile["case"], scope=scope, rank=rank, symbol=name,
                milliseconds=ns / 1e6, share_percent=100 * ns / total, calls=calls[scope][name],
                phase_kernel_ns=total,
                geometry_and_trace_allocation=json.dumps([
                    dict(grid=list(geometry[:3]), workgroup=list(geometry[3:6]),
                         trace_LDS_bytes=geometry[6], trace_scratch_bytes=geometry[7],
                         trace_VGPR=geometry[8], trace_SGPR=geometry[9], calls=count)
                    for geometry, count in sorted(geometries[scope][name].items())], separators=(",", ":"))))
    if not profile["candidate"]:
        first_targets = [row for row in out if row["case"] == profile["case"] and row["scope"] == "2048"]
assert len(first_targets) > 10

# Independent retained count geometry: historical real routing metadata only.
# It neither captures current activations nor substitutes for R570 live maps.
capture_path = ROOT / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json"
assert sha(capture_path) == "aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee"
routes = read(capture_path)["routes"]
assert len(routes) == 48
tiles = {32: 0, 48: 0}
live_steps = 0
for route in routes:
    counts = route["counts"]
    assert len(counts) == 512 and sum(counts) == 20480
    for value in counts:
        padded = (value + 15) // 16 * 16
        live_steps += padded // 16
        for width in tiles:
            tiles[width] += (padded + width - 1) // width
assert tiles[48] == 28956 and live_steps == 68667

csv_path = HOME / "current-kernel-costs.csv"
with csv_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(out)
budgets = {
    "SSM": dict(M=16384, K=2560, tokens=2048, storage="Q8_0", activation="existing F16",
        unique_weight_bytes=16384 * 2560 // 32 * 34,
        logical_global_weight_payload_bytes=16 * 16384 * 2560 // 32 * 34,
        logical_global_input_payload_bytes=64 * 2048 * 2560 * 2,
        normal_source="kernels/hip/qwen_flash/f16_projection_body.inc"),
    "HC_down": dict(M=320, K=10240, tokens=2048, storage="F16", activation="existing F16",
        unique_weight_bytes=320 * 10240 * 2,
        logical_global_weight_payload_bytes=64 * 320 * 10240 * 2,
        logical_global_input_payload_bytes=5 * 2048 * 10240 * 2,
        normal_source="kernels/hip/qwen_flash/hc_down_fixed_surface.hip"),
    "Q2_down": dict(M=2560, logical_K=640, physical_K=768, storage="Q2_K",
        activation="existing scaled F16", output="existing F16",
        source_bytes_per_physical_row=252,
        source_logical_weight_requests_per_CTA=128 * 20 * (32 + 4 + 2),
        full_tile_input_bytes={str(width): width * 640 * 2 for width in tiles},
        stage_LDS_bytes={str(width): 128 * 4 * 16 + 4 * 2 * 128 * 4 + 2 * 4 * (width + 1) * 16 for width in tiles},
        accumulator_F32_values_per_lane={str(width): 8 * (width // 16) for width in tiles},
        normal_source="kernels/hip/qwen_flash/routed.hpp")}
record = dict(passed=True, GPU_used=False, original_model_inference=False,
    source_profile=model["label"], source_model_receipt_sha256=sha(model_path),
    profiles_rehashed=2, complete_kernel_count_and_duration_closure=True,
    first2K_top_kernels=first_targets[:12], source_level_budgets=budgets,
    logical_payload_is_not_measured_DRAM_traffic=True, measured_bandwidth=None,
    measured_bandwidth_ceiling=None, trace_allocation_is_not_compiler_metadata=True,
    historical_map_scope="R347 PP2048 metadata; not current R570 payloads/maps",
    historical_descriptors={str(key): value for key, value in tiles.items()},
    historical_live16_steps_unchanged=live_steps,
    historical_logical_weight_request_multiplier=tiles[32] / tiles[48],
    hypothesis="Private Q2 BN32 between native16/48: smaller accumulator/LDS extent in exchange for more weight reconstruction. Same original numerical template and borrowed compact bounds/rows; no new precision or permanent model mirror.",
    expected_speedup=None, model_default_changed=False, next_gate="CPU map and private code-object/ISA gates; then complete operator qualification including descriptor preparation before any model admission.",
    kernel_CSV=str(csv_path.relative_to(ROOT)), kernel_CSV_sha256=sha(csv_path),
    source_sha256={path: sha(ROOT / path) for path in [
        "kernels/hip/qwen_flash/routed.hpp", "kernels/hip/qwen_flash/routed.hip",
        "kernels/hip/qwen_flash/f16_projection_body.inc", "kernels/hip/qwen_flash/hc_down_fixed_surface.hip",
        "src/models/qwen_routed.c", "src/models/qwen_route.c", "tools/qualification/qwen-current-operator-intake.py"]})
(HOME / "intake.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(passed=True, GPU_used=False, ranked_kernel_rows=len(out),
    historical_tiles=record["historical_descriptors"],
    charged_weight_request_multiplier=record["historical_logical_weight_request_multiplier"],
    first2K=[dict(ms=row["milliseconds"], name=row["symbol"]) for row in first_targets[:4]])), flush=True)
