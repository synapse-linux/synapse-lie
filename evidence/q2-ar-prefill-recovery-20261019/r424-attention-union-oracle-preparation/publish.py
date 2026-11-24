# SPDX-License-Identifier: MIT
"""Publish compiled fixture/oracle preparation, not hardware qualification."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=load(H/'preparation.json')
    thermal=load(H/'preparation-thermal/result.json')
    assert p['passed'] and not p['GPU_used'] and not p['actual_GPU_launch_verified']
    assert thermal['exit_code']==0
    for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
    assert sha(R/p['binary']['path'])==p['binary']['sha256']
    toy=json.loads((H/'oracle-thermal/command.log').read_text())
    assert toy['passed'] and toy['CPU_only'] and not toy['GPU_used']
    assert toy['toy_complete_records']==3 and toy['rejecting_controls']==25
    directory=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report=directory/'ATTENTION-MASK-UNION-QUALIFIER-PREPARATION.md'
    assert not report.exists()
    report.write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# Full mask-union counter fixture preparation — R424

The synthetic counter fixture compiles and its independent complete-array
reader passes CPU method checks. No GPU counter has executed, no original
model hook is implemented and no attention variant/default changes.
The active R421 model comparison is unchanged.

The compiled fixture declares 35 complete records: thirty short/tail row
cases across8K/32K/256K, two full2048-row cases, and three changed-input
replays of one captured counter graph. Inputs use deterministic empty, full,
correlated and xorshift32 recipes. Saved records retain full input before/
after arrays, all seven counters per quad, an independent C++ bit-at-a-time
witness, output guards and a bounded little-endian inventory/trailer. A
failing numerical record is saved before failure is reported. Resource
closure errors change the fixture exit code; no performance is measured.

The independent Python oracle represents each entire mask row as one large
integer and applies unions/tails/visibility as bitsets. It neither imports
the GPU word helper nor uses the saved C++ answer as truth. Three CPU toy
records agree with a separate bit-by-bit oracle. Twenty-five altered-header,
input, count/witness, guard, truncation, trailer and inventory controls fail.
The full35-record hardware inventory cannot be replaced by those toy cases.
These method checks are not actual device/module/graph evidence.

The qualifier contains the exact R423 compiled counter image and no other
GPU module. Its masked build-info passes; C17/HIP C++20 source and all original
R423 primitive sources remain bound. Build/test CPU peak is
{max(thermal['peak_c'].values()):.3f} C under98 C. One focused CTest and the
standalone CPU oracle check pass. No remote build/install or model access.

Before GPU qualification, freeze an independent run reviewer for the actual
exit, complete graph arguments/geometry, loaded-module bytes and full archive.
Actual counters/guards/immutability, changed-input graph execution, loaded
HSA capture, all hashes and unchanged CPU replay remain unverified. The
original-model diagnostic hook is separate pending work. A new bounded
window can be prepared only after R421 closes and its delivery decision is
made; this preparation is not admission or a future grant. Synchronized mask
diagnostics must never supply model throughput numbers.

No additional narrowing/quantization, production linkage, MTP resumption or
new attention implementation. All21 frozen R421 runtime sources stay exact.

[Private counter primitive](ATTENTION-MASK-UNION-PREPARATION.md).
[Source, compiled image and pending gates](../../../../../development/validation/qwen-attention-union-qualifier-preparation-2026-10-26.json).
''')
    receipt=dict(schema='synapse-lie.qwen-attention-union-qualifier-preparation.v1',passed=True,
        GPU_used=False,model_inference=False,new_performance_result=False,
        full_fixture_compiled=True,expected_GPU_records=35,expected_graph_replays=3,
        CPU_oracle_CTests=1,CPU_toy_complete_records=3,CPU_rejecting_controls=25,
        independent_whole_row_bitset_oracle=True,actual_GPU_launch_verified=False,
        frozen_independent_run_reviewer_ready=False,model_hook_implemented=False,
        actual_model_overlap_measured=False,compiled_counter_image_exact_R423=True,
        image_sha256=p['image_sha256'],binary=p['binary'],source_sha256=p['source_sha256'],
        old_counter_source_sha256=p['old_counter_source_sha256'],CPU_peak_C=max(thermal['peak_c'].values()),
        report=str(report.relative_to(R)),report_sha256=sha(report),
        evidence=str(H.relative_to(R)),preparation_sha256=sha(H/'preparation.json'),
        publication_source_sha256=sha(__file__),normal_default_changed=False,
        additional_quantization=False,F32_narrowed=False,MTP_optimization_paused=True,
        frozen_R421_sources_unchanged=21,future_grant=False,
        remaining=['Freeze/reject-test the independent exit/graph/loaded-image/full-array run reviewer.']+p['remaining'])
    path=R/'docs/development/validation/qwen-attention-union-qualifier-preparation-2026-10-26.json'
    assert not path.exists();path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_used=False,full_fixture_compiled=True,CPU_rejecting_controls=25,
                         actual_GPU_launch_verified=False,model_hook_implemented=False)))


if __name__=='__main__':
    main()
