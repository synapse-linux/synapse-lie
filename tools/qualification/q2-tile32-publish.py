# SPDX-License-Identifier: MIT
"""Retain the bounded CPU/build/ISA preparation, including its initial failure."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence/q2-ar-prefill-recovery-20261019"
HOME = EVIDENCE / "r571-q2-tile32-preparation"
DOCS = ROOT / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


build, audit, intake = (read(HOME / name) for name in ("build-result.json", "ISA-proof.json", "intake.json"))
assert build["passed"] and audit["passed"] and intake["passed"]
assert build["first_audit_exit_code"] == 1 and build["CPU_sources_and_accepted_tests_unchanged"]
assert read(HOME / "publication-thermal/result.json")["child_exit_code"] == 1
assert read(HOME / "first-publication-source.raw.json")["sha256"]
assert all(sha(ROOT / name) == digest for name, digest in build["source_sha256"].items())
tests = (HOME / "CTest.log").read_text()
actual = [json.loads(line.split(": ", 1)[1]) for line in tests.splitlines()
          if re.match(r"^[12]: \{", line)]
assert len(actual) == 2 and actual[0] == actual[1] and actual[0]["passed"]
assert "100% tests passed out of 2" in tests
assert actual[0]["native48_descriptors"] == intake["historical_descriptors"]["48"]
assert actual[0]["candidate32_descriptors"] == intake["historical_descriptors"]["32"]
thermal = {name: read(HOME / (name + "/result.json")) for name in
           ("build-thermal", "intake-thermal", "audit-thermal", "isolate-thermal", "isolated-audit-thermal")}
assert all(value["exit_code"] == (1 if name == "audit-thermal" else 0)
           for name, value in thermal.items())
peaks = []
for name, item in thermal.items():
    sensors = read(HOME / (name + "/plan.json"))["sensors"]
    cpu_paths = {sensor["path"] for sensor in sensors if sensor["name"] in ("k10temp", "coretemp")}
    assert cpu_paths
    peaks.extend(value for path, value in item["peak_c"].items() if path in cpu_paths)
assert peaks and max(peaks) < 98
source_names = [str(path.relative_to(ROOT)) for path in (ROOT / "tools/qualification").glob("q2-tile32*")
                if path.is_file()]
source_names += ["tools/qualification/test-q2-tile32.c",
                 "tools/qualification/q2_tile32/CMakeLists.txt",
                 "tools/qualification/qwen-current-operator-intake.py"]

members = [ROOT / audit["objects"][role]["path"] for role in ("selected", "candidate")]
members += [ROOT / audit["images"][role]["path"] for role in ("selected", "candidate")]
members += [HOME / "first-candidate.o", HOME / "candidate-images/co00.hsaco"]
archive = HOME / "qualified-objects.tar.zst"
if archive.exists():
    retained = read(HOME / "result.json")["retained_objects"]
    assert sha(archive) == retained["sha256"] and archive.stat().st_size == retained["bytes"]
    assert retained["members"] == [dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for path in members]
else:
    with archive.open("xb") as stream, (HOME / "archive.log").open("xb") as log:
        process = subprocess.Popen(["zstd", "-3", "-T1", "-q", "-c"], stdin=subprocess.PIPE,
                                   stdout=stream, stderr=log)
        with tarfile.open(fileobj=process.stdin, mode="w|") as tar:
            for path in members:
                tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        process.stdin.close()
        code = process.wait(timeout=120)
    assert code == 0

logs = [path for path in HOME.glob("*.log")]
logs += [path for path in HOME.glob("*-thermal/command.log")]
logs += [path for path in HOME.glob("*first-audit-function.txt")]
logs += [path for path in (HOME / "isolated-audit").glob("*-ISA.txt")]
envelope = {str(path.relative_to(HOME)): dict(sha256=sha(path), bytes=path.stat().st_size,
            encoding="base64", data=base64.b64encode(path.read_bytes()).decode()) for path in logs}
(HOME / "logs.raw.json").write_text(json.dumps(envelope, indent=2) + "\n")
record = dict(schema="synapse-lie.q2-tile32-preparation.v1", passed=True,
    state="PRIVATE_SOURCE_HOST_ISA_READY_COMPLETE_GPU_OPERATOR_GATE_PENDING",
    GPU_used=False, original_model_inference=False, numerical_GPU_qualified=False,
    model_performance_measured=False, actual_launch_verified=False, normal_default_changed=False,
    private_qualification_only=True, canonical_routed_source_unchanged=True,
    selected_native_functions_reused_unchanged=audit["selected_functions_exact"],
    shared_original_numerical_template=True, new_precision_conversion=False,
    extra_model_weight_mirror_bytes=0, actual_CTests=2, ASan_UBSan_LSan=True,
    CPU_integer_checks=actual[0], CPU_peak_C=max(peaks), local_CPU_limit_C=98,
    resource_scope="Static code-object metadata and byte-complete ISA; not occupancy or dynamic memory counters",
    resources={role: dict(VGPR=value["metadata"][".vgpr_count"],
        SGPR=value["metadata"][".sgpr_count"], LDS=value["metadata"][".group_segment_fixed_size"],
        scratch=value["metadata"][".private_segment_fixed_size"],
        packets=value["ISA"]["instruction_packets"]) for role, value in audit["resources"].items()},
    hypothesis_tradeoff="Smaller per-lane accumulator and LDS footprint but actual VGPR allocation rises, and the historical descriptor/weight-reconstruction count rises33.889%. No acceleration is established.",
    first_audit_exit_code=1, first_audit_failure_preserved=True,
    first_publication_writer_exit_code=1, first_publication_source_retained=True,
    corrected_only_new_candidate_rebuilt=True, accepted_CPU_checks_not_repeated=True,
    intake=str((HOME / "intake.json").relative_to(ROOT)), intake_sha256=sha(HOME / "intake.json"),
    ISA_proof=str((HOME / "ISA-proof.json").relative_to(ROOT)), ISA_proof_sha256=sha(HOME / "ISA-proof.json"),
    build_receipt_sha256=sha(HOME / "build-result.json"),
    retained_objects=dict(path=str(archive.relative_to(ROOT)), sha256=sha(archive), bytes=archive.stat().st_size,
        members=[dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for path in members]),
    source_sha256={name: sha(ROOT / name) for name in sorted(source_names)},
    next="Prepare complete native48/private32 numerical/FP64/graph/loaded-image qualifier and balanced full operator timing, charging descriptor preparation separately and in the combined scope. No model window before a qualified useful component result.",
    MTP_paused=True, future_grant=False)
destination = ROOT / "docs/development/validation/qwen-q2-tile32-preparation-2026-10-29.json"
destination.write_text(json.dumps(record, indent=2) + "\n")
(HOME / "result.json").write_text(json.dumps(record, indent=2) + "\n")
report = DOCS / "Q2-TILE32-R571-PREPARATION.md"
report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# Q2 down BN32 preparation — R571

CPU/build/ISA preparation only. No new GPU launch, numerical qualification,
model run or performance result. Normal R509/R520 and the MTP pause remain.

## Current paid operators

The closed R570 native profile is rehashed and all per-symbol counts/durations
close exactly. These are diagnostic kernel sums, not unprofiled model rates.
At the first physical2K chunk the leading individual operators are:

| Operator | Milliseconds | Kernel share |
| --- | ---: | ---: |
| Q8-stored SSM projection | 153.688 | 12.709% |
| Q2_K down, native BN48 | 148.939 | 12.317% |
| IQ2 paired feature-wide BN128 | 129.790 | 10.733% |
| F16 HC down | 86.385 | 7.144% |

The [complete kernel table](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation/current-kernel-costs.csv)
retains both profiles at2/8/16/128/256K and whole-prefill256K, including all
observed grids and trace allocation fields. Those allocation fields are distinct
from compiler metadata. Long-context attention ranking does not replace the2K
projection priorities.

SSM M16384/K2560 has44,564,480unique Q8_0 weight bytes. The existing tiling
requests713,031,680logical weight bytes and671,088,640input bytes per2048-row
projection. HC down M320/K10240 has6,553,600unique F16 weight bytes, with
419,430,400logical weight and209,715,200input bytes. These are source-level
requests and reuse budgets, not measured DRAM traffic or a memory ceiling.
Existing direct-B, striped-B, panel and lifetime experiments retain their
qualified scopes; none is rerun unchanged here.

## One distinct width axis

The Q2 consumer reuses the canonical `RoutedQ2HalfStorageKernel` template,
original Q2_K scale/min/code decoder, K640/physical768, F16 operand/storage,
ordered K16 WMMA and original output epilogue. Only BN48 becomes BN32.
There is no new weight copy or quantization. The existing normal C17 plan still
rejects BN32; a qualification-only C17 entry validates exact borrowed bindings.
It borrows the same compact bounds and row permutation and creates descriptors
with an explicit32-row stride. Empty experts create no descriptors.

| Static/source quantity | Native48 | Private32 |
| --- | ---: | ---: |
| Accumulator F32 values per lane | 24 | 16 |
| Compiler VGPR | 96 | 108 |
| Compiler SGPR | 38 | 32 |
| LDS bytes | 18560 | 16512 |
| Scratch/spills | 0 | 0 |
| Function instruction packets | 2641 | 2097 |
| Historical48-map descriptor count | 28956 | 38769 |

The compiler allocation contradicts an assumed register saving. Historical
descriptor/weight reconstruction requests grow33.889%; all68667live16-row
matrix steps already exist in the native route. No new WMMA-work saving or
acceleration is asserted. Static barrier totals include alternative epilogues;
their difference is not proof of fewer executed barriers on the selected path.
Actual current R570 gather payloads/maps were not captured; the retained48map
workload is explicitly historical metadata with synthetic gather permutations.

## Evidence and retained failure

Two CTests pass normal and ASan/UBSan/LSan. They verify2,197,344rows,
1,966,080live assignments and231,264padding positions across48banks/two
gather modes, stable ordering, exact ends, empty maps, capacity/overflow/overlap
refusal without partial publication, exact shape and borrowed-pointer guards.
This is integer host ownership, not CPU model inference or GPU numerical proof.

The first complete-module audit exits1: the first rejected4080-byte IQ2
function differs at two PC-relative lookup-table immediates after the new kernel
changes module layout. The first source, object, image, actual failure and logs
remain. The corrected candidate instantiates only BN32 in a separate module;
the selected parent object is reused. All42original functions/full metadata
match the rebuilt native control. Only the new candidate was rebuilt; unchanged
CPU checks were retained. No device command ran in either attempt.
A later publication writer exits1 on an undefined local path alias; its exact
source/failure are retained. The corrected writer reuses and hash-verifies the
existing object archive and accepted checks, without recompilation or retesting.

Local builds are GPU-masked, nice10 and at most2jobs; maximum sampled CPU90.5C
under98C. The source/host/ISA gate closes this preparation only. Remaining:
complete guarded output/FP64/changed-input/actual graph and loaded-image checks,
then balanced full-operator timing including preparation cost. Model/default
delivery remains conditional on that result.

[Receipt](../../../../../development/validation/qwen-q2-tile32-preparation-2026-10-29.json).
''')
provenance = dict(**{"SPDX-License-Identifier": "MIT"},
    upstream="gufo-org/gufo selected Q2_K routed WMMA numerical family",
    source_pin="f783fedb9bea2ec7de941f6da4e02f4a4596b29e",
    upstream_family="qwen38_flash_next/kernels/rocm/q2_down_half_storage.inc: RoutedQ2HalfStorageKernel",
    shared_numerical_body="kernels/hip/qwen_flash/routed.hpp",
    candidate="tools/qualification/q2-tile32-probe.hip: lie_qualify_q2_tile32",
    adapter="Qualification-only C17 descriptor stride32 over existing compact bounds/rows. Original decoder, rounding, ordered K16 products and F16 output retained. Private new module; selected native object reused.",
    scope="gfx1151 wave32; Q2_K down M2560 Klogical640 Kphysical768 BM128 BN32 BK2; synthetic qualifier only",
    default_enabled=False, model_selector=False, numerical_GPU_qualified=False,
    performance_claim=False, source_host_ISA_qualification=str(destination.relative_to(ROOT)),
    qualification_sha256=sha(destination))
(ROOT / "third_party/gufo/qwen-q2-tile32.json").write_text(json.dumps(provenance, indent=2) + "\n")
current_path = EVIDENCE / "CURRENT.json"
current = read(current_path)
assert current["active_gpu_window"] is None and current["active_runtime"] is None
current["r571"] = dict(status=record["state"], record=str(destination.relative_to(ROOT)),
                        sha256=sha(destination), GPU_used=False, normal_default_changed=False)
current["latest_completed_block"] = "R571current-kernel pricing/privateBN32 source+2CPU-sanitizer tests+42native exact-function/metadata audit;GPU operator qualification pending"
current["current_work"] = "R571private Q2BN32 source/host/ISA prepared; actual VGPR rises despite smaller accumulator/LDS. Full numerical/operator result remains unverified."
current["current_goal_turn_classification"] = "progress: committed R570closure, repriced638kernel/context rows from both current profiles, implemented private BN32 and passed host/ISA with first audit failure preserved"
current["next_action"] = record["next"]
current["next"] = record["next"]
current["next_available_safe_action"] = record["next"]
current_path.write_text(json.dumps(current, indent=2) + "\n")
print(json.dumps(dict(passed=True, GPU_used=False, actual_CTests=2,
    native_functions_exact=42, result=str(destination.relative_to(ROOT)),
    archive_bytes=archive.stat().st_size)), flush=True)
