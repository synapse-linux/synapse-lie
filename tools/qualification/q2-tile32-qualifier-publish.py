# SPDX-License-Identifier: MIT
"""Publish checked local preparation; this never qualifies a device launch."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "evidence/q2-ar-prefill-recovery-20261019"
H = E / "r572-q2-tile32-qualifier"
D = ROOT / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates"
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


build, mapping = (read(H / name) for name in ("fixture-result.json", "map-result.json"))
assert build["passed"] and mapping["passed"]
assert not build["GPU_used"] and not build["numerical_objects_recompiled"]
for name, value in build["source_sha256"].items(): assert sha(ROOT / name) == value, name
assert sha(ROOT / build["fixture"]["path"]) == build["fixture"]["sha256"]
for row in build["objects"].values(): assert sha(ROOT / row["path"]) == row["sha256"]
assert len(build["linked_images"]) == 3 and build["exact_three_whole_images"]
assert "Ran 5 tests" in (H / "reader-thermal/command.log").read_text()
assert (H / "reader-thermal/command.log").read_text().endswith("\nOK\n")
assert "100% tests passed out of 2" in (H / "CTest-graph.log").read_text()
peaks = []
for name in ("map-thermal", "reader-thermal", "fixture-thermal"):
    result, plan = (read(H / name / x) for x in ("result.json", "plan.json"))
    assert result["exit_code"] == result["child_exit_code"] == 0 and result["reason"] is None
    paths = {row["path"] for row in plan["sensors"] if row["name"] in ("k10temp", "coretemp")}
    assert paths
    peaks.extend(value for path, value in result["peak_c"].items() if path in paths)
assert peaks and max(peaks) < 98
spec = importlib.util.spec_from_file_location("q2_t32_frozen_cases", ROOT / "tools/qualification/review-q2-tile32.py")
reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
raw_bytes = sum(32 + ((row["slots"] + 13) * 2560 + 33) * 4 for row in reader.SPECS)
sources = dict(build["source_sha256"])
sources.update({"tools/qualification/q2-tile32-map-prepare.py": sha(ROOT / "tools/qualification/q2-tile32-map-prepare.py"),
                "tools/qualification/q2-tile32-qualifier-publish.py": sha(Path(__file__))})
members = [ROOT / build["fixture"]["path"], ROOT / mapping["object"]["path"],
           ROOT / mapping["image"]["path"]]
archive = H / "qualified-fixture.tar.zst"
with archive.open("xb") as output, (H / "archive.log").open("xb") as log:
    process = subprocess.Popen(["zstd", "-3", "-T1", "-q", "-c"], stdin=subprocess.PIPE, stdout=output, stderr=log)
    with tarfile.open(fileobj=process.stdin, mode="w|") as tar:
        for path in members: tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    process.stdin.close(); actual = process.wait(timeout=120)
assert actual == 0
logs = sorted(H.glob("*.log")) + sorted(H.glob("*-thermal/command.log"))
envelope = {str(path.relative_to(H)): dict(sha256=sha(path), bytes=path.stat().st_size,
            encoding="base64", data=base64.b64encode(path.read_bytes()).decode()) for path in logs}
(H / "logs.raw.json").write_text(json.dumps(envelope, indent=2) + "\n")
record = dict(schema="synapse-lie.q2-tile32-qualifier-preparation.v1", passed=True,
    state="LOCAL_COMPLETE_OPERATOR_QUALIFIER_READY_GPU_GATE_PENDING", GPU_used=False,
    model_inference=False, actual_launch_verified=False, numerical_GPU_qualified=False,
    operator_performance_assessed=False, model_performance_assessed=False,
    normal_default_changed=False, MTP_paused=True, CPU_peak_C=max(peaks), local_CPU_limit_C=98,
    numerical_objects_recompiled=False, original_R571_objects_unchanged=True,
    host_normal_and_sanitizer_CTests=2, CPU_reader_test_groups=5, ASan_UBSan_LSan=True,
    fixture=build["fixture"], linked_images=build["linked_images"],
    map_metadata=dict(VGPR=25, SGPR=24, LDS=0, scratch=0, wave=32),
    image_role_carry="integer-only descriptor preparation, not alternate numerical arithmetic",
    planned_GPU=dict(full_array_pairs=48, encoded_FP64_witnesses=1536,
        changed_input_graph_replays=3, timing_pairs=32, warmup_pairs_per_scope=2,
        measured_pairs_per_scope=6, repeats_per_arm=8, conditioning_calls_per_arm=2,
        timed_patterns=[7, 8], scopes=["prepared", "complete"],
        complete_scope="GPU descriptor preparation plus candidate matrix; native uses existing native descriptor map",
        actual_graph_nodes=11, actual_graph_arguments=108, actual_graph_edges=4,
        invalid_candidate_refusals=104, invalid_GPU_map_controls=3,
        array_archive_uncompressed_bytes=raw_bytes),
    runtime_fault_scope="Invalid map payloads are tested without a consumer launch; valid-bounds captured graphs do not establish device-fault recovery",
    source_sha256=sources, build_proof_sha256=sha(H / "fixture-result.json"),
    map_proof_sha256=sha(H / "map-result.json"),
    retained_fixture=dict(path=str(archive.relative_to(ROOT)), sha256=sha(archive), bytes=archive.stat().st_size,
        members=[dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for path in members]),
    next="Freeze bounded full synthetic operator scope, verify live ownership/state, then measure numerical validity and prepared/charged timing. Model integration remains conditional.",
    future_grant=False)
destination = ROOT / "docs/development/validation/qwen-q2-tile32-qualifier-2026-10-29.json"
destination.write_text(json.dumps(record, indent=2) + "\n")
(H / "result.json").write_text(json.dumps(record, indent=2) + "\n")
(D / "Q2-TILE32-R572-QUALIFIER.md").write_text('''<!-- SPDX-License-Identifier: MIT -->
# Q2 BN32 complete-operator qualifier preparation — R572

Local GPU-masked build and CPU checks only. No new GPU launch, numerical or
performance acceptance, model inference or normal default change. MTP stays paused.

The client links the exact R571 native BN48 and private BN32 objects without
recompiling their numerical code. All three embedded whole images and exact
function bodies match their pins. The additional integer GPU map borrows the
existing compact bounds and preserves expert/tile order; its compiler allocation
is25VGPR,24SGPR,zero LDS/scratch,one32-thread wave. This is static metadata,
not a speed or occupancy result.

Two normal/ASan/UBSan/LSan graph CTests pass. Five CPU reader control groups
exercise complete archives, original encoded FP64 witnesses, output corruption,
poison/guards/nonfinite/zero-input failure, every actual matrix argument,
graph dependencies, balanced timing/warmup protocol and three whole-image
substitution/truncation failures. Missing GPU evidence fails explicitly.
The new reader's event inventory and recursive protocol types were corrected
before the first run; no GPU outcome has been reinterpreted or accepted.

The prepared GPU scope requires48full output pairs,1536encoded FP64 witnesses,
three changed graph replays,11actual nodes/108arguments/four edges,104entry
refusals and three invalid-map snapshots without partial publication. It compares
prepared consumer timing separately from GPU map preparation plus consumer.
Both scopes retain two warmup and six measured balanced AB/BA pairs per pattern,
eight repetitions and equal conditioning. Transfers, full-array copying and
independent CPU review stay outside GPU timing in both arms.

The two large routing patterns are synthetic. Historical route metadata used
by R571 does not establish current model activations. Invalid map tests do not
establish consumer fault recovery; that remains an integration contract.
No model/default route follows from this build. Actual device correctness,
complete-operator benefit and later shared-core model delivery remain pending.

[Receipt](../../../../../development/validation/qwen-q2-tile32-qualifier-2026-10-29.json).
''')
current = read(E / "CURRENT.json")
current.update(latest_completed_block="R572local complete BN32 operator qualifier links exact3images;2normal/sanitizer CTests and5reader groups pass;actualGPU pending",
    current_work="R572complete numerical/graph/loaded-image/timing client ready locally;GPU qualification and charged timing remain",
    next_action=record["next"], next=record["next"], next_available_safe_action=record["next"],
    current_goal_turn_classification="progress: completed and verified R572exact-object qualifier and rejecting CPU reader controls",
    r572=dict(receipt=str(destination.relative_to(ROOT)), sha256=sha(destination), GPU_used=False))
(E / "CURRENT.json").write_text(json.dumps(current, indent=2) + "\n")
provenance_path = ROOT / "third_party/gufo/qwen-q2-tile32.json"
provenance = read(provenance_path)
provenance.update(complete_operator_qualifier=str(destination.relative_to(ROOT)),
                  complete_operator_qualifier_sha256=sha(destination),
                  integer_map_preparation="tools/qualification/q2-tile32-device-map.hip; Synapse MIT integer retiling only")
provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
print(json.dumps(dict(passed=True, GPU_used=False, receipt_sha256=sha(destination), raw_bytes=raw_bytes)))
