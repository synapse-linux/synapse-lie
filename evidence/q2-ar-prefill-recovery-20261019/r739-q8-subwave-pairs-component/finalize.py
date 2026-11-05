# SPDX-License-Identifier: MIT
"""Retain actual failed GPU evidence and the complete independently replayed cause."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

home = Path(__file__).resolve().parent
root = home.parents[2]
build_home = home.parent / 'r738-q8-subwave-pairs-qualifier'
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
build_plan = read(build_home / 'masked-build-plan.json')
build_run = build_home / build_plan['label']
build_verified = read(build_home / 'verification.json')
assert build_verified['passed'] and build_verified['external_passed']
for name, digest in read(build_run / 'strong-closure.json')['artifact_hashes'].items():
    assert sha(build_run / name) == digest
build_receipt = read(build_run / 'workspace/build-receipt.json')
assert build_receipt['actual_CTests'] == 5 and build_receipt['numerical_translation_units_compiled'] == 0
plan = read(home / 'window-plan.json')
run = home / plan['label']
verified = read(home / 'verification.json')
strong, release, external = read(run / 'strong-closure.json'), read(run / 'release.json'), read(home / 'external-check.json')
assert not verified['passed'] and not strong['passed'] and not release['passed']
assert verified['actual_launch_exit'] == 1 and verified['external_passed'] and external['passed']
assert sha(run / 'strong-closure.json') == release['strong_closure_sha256'] == verified['strong_sha256']
assert sha(run / 'release.json') == verified['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2 and all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
for name, digest in strong['artifact_hashes'].items():
    path = home / 'failed-arrays.bin.gz' if name == 'numerical/arrays.bin.gz' else run / name
    assert sha(path) == digest, name
failure = read(home / 'failure-replay-result.json')
diagnosis = failure['complete_failure_diagnosis']
assert failure['passed'] and failure['normal_and_sanitized_identical']
assert diagnosis['ordered_replay_matches_parent'] == diagnosis['emitted_replay_matches_candidate'] == diagnosis['rows'] == 16384
assert diagnosis['parent_candidate_different'] == 4320 and diagnosis['compiler_reassociation_explains_all_rows']
assert diagnosis['guards_unchanged'] and diagnosis['GPU_used'] is False and not diagnosis['model_forward']
assert read(home / 'ordered-epilogue-source-thermal/result.json')['exit_code'] == 0
spec = importlib.util.spec_from_file_location('actual_loaded_failure_images', root / 'tools/qualification/review-q8-subwave-pairs.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
loaded = reader.loaded(run / 'numerical', plan['child_plans']['numerical'])
record = dict(schema='lie.qualification.v1', experiment='R739',
    scope='Actual failed first synthetic Q8 GPU case and exact CPU compiler diagnosis',
    passed=False, GPU_used=True, numerical_test_executed=True, numerical_test_passed=False,
    qualified_cases=0, qualified_graph_replays=0, measured_timing_samples=0,
    first_failed_output_rows=16384, different_output_rows=4320,
    complete_failure_diagnosis=diagnosis, failure_replay_sha256=sha(home / 'failure-replay-result.json'),
    exact_loaded_modules=loaded, artifact_hashes_verified=len(strong['artifact_hashes']),
    strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
    external_retirement_passed=True, planned_checks_not_relabelled=True,
    source_correction=dict(final_partial_materialization=True,
        composer_sha256=sha(root / 'tools/qualification/q8-subwave-pairs-compose.py'),
        CPU_source_checks_passed=True, HIP_compiled=False, GPU_retested=False),
    model_inference=False, quality_assessed=False, operator_performance_measured=False,
    model_performance_measured=False, normal_default_changed=False, normal_selected='R718',
    MTP_optimization_paused=True, future_grant=False, goal_complete=False)
validation = root / 'docs/development/validation/qwen-q8-subwave-pairs-component-r739-2026-11-05.json'
validation.write_text(json.dumps(record, indent=2) + '\n')
build_validation = root / 'docs/development/validation/qwen-q8-subwave-pairs-qualifier-r738-2026-11-05.json'
build_validation.write_text(json.dumps(dict(schema='lie.qualification.v1', experiment='R738', passed=True,
    scope='GPU-masked qualifier link and C17/reader/CLI tests over exact imported numerical objects',
    GPU_used=False, numerical_objects_recompiled=False, actual_CTests=5,
    artifact_hashes_verified=build_verified['artifact_hashes_verified'],
    strong_sha256=build_verified['strong_sha256'], release_sha256=build_verified['release_sha256'],
    external_retirement_passed=True, operator_performance_measured=False,
    model_performance_measured=False, future_grant=False), indent=2) + '\n')
p = root / 'third_party/gufo/qwen-q8-subwave-pairs.json'
provenance = read(p)
provenance.update(HIP_compiled=False, current_source_HIP_compiled=False,
    GPU_numerical_test_executed=True, GPU_numerics_verified=False,
    previous_compiled_candidate_image_sha256=provenance.get('candidate_image_sha256') or provenance.get('previous_compiled_candidate_image_sha256'),
    last_GPU_test='R739 failed: compiler reassociation exactly explains every saved row',
    last_GPU_test_qualification=str(validation.relative_to(root)),
    last_GPU_test_qualification_sha256=sha(validation),
    current_source_correction='Materialize both final F32 partial reductions before their final addition;new HIP/GPU gates pending.',
    candidate_image_sha256=None, operator_performance_measured=False,
    actual_runtime_caller='Private qualification C entry only;R739 failed first parity gate. Corrected source not yet compiled or selected by model.')
p.write_text(json.dumps(provenance, indent=2) + '\n')
p = home.parent / 'CURRENT.json'
state = read(p)
state.setdefault('historical_latest_release_before_R739', state['latest_release'])
latest = dict(label=plan['label'], plan_sha256=sha(home / 'window-plan.json'),
    strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
    released_at=release['released_at'], passed=False, retirement_passed=True,
    actual_launch_exit=1, GPU_used=True, leases=[], ports=[], lease_policy='owner-waived-five-fds',
    external_scans=2, future_grant=False, verification=str((home / 'verification.json').relative_to(root)),
    external_verification=str((home / 'external-check.json').relative_to(root)))
state['latest_release'] = state['latest_remote_window'] = latest
state['latest_completed_block'] = 'R738 exact-object qualifier/five CTests passes. R739 actual first GPU output fails4320/16384 values;full first record/modules retained. Strict C17/sanitizer replay proves compiler reassociation on all16384rows;private source now materializes both final partials. Corrected HIP/GPU gates pending;no timings,no default change,normalR718 selected,MTP paused.'
state['latest_q8_subwave_GPU_result'] = dict(label='R739', passed=False,
    actual_GPU_test=True, qualified_cases=0, measured_timing_samples=0,
    full_failure_rows=16384, different_rows=4320, complete_compiler_diagnosis_passed=True,
    all_artifact_hashes_verified=25, record=str(validation.relative_to(root)),
    report='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SUBWAVE-PAIRS-COMPONENT-R739.md')
state['latest_q8_subwave_preparation'].update(label='R739 source correction',
    state='COMPILER_REASSOCIATION_PROVEN_SOURCE_FIXED_NEW_HIP_UNVERIFIED',
    HIP_compiled=False, current_source_HIP_compiled=False, GPU_used=False,
    previous_compiled_candidate='R737', previous_candidate_GPU_test_failed='R739',
    source_rounding_boundaries_fixed=True, CPU_source_checks_passed=True,
    report=state['latest_q8_subwave_GPU_result']['report'], verification=str(validation.relative_to(root)))
state['next'] = state['next_action'] = 'Compile the corrected private Q8 composer with explicit final low/high rounding boundaries and relink the unchanged qualifier/native object. Inspect actual ordered epilogue and exact images;then fresh full GPU numeric/FP64/guard/graph/module gate before per-shape timings. Do not retry the old reassociated image. No default/model promotion;R735 latest model throughput,normalR718 selected,MTP paused.'
p.write_text(json.dumps(state, indent=2) + '\n')
report = root / state['latest_q8_subwave_GPU_result']['report']
for doc in (root / 'README.md', root / 'docs/PROGRESS.md', report,
            report.with_name('LATEST-EXPERIMENT-TESTS.md'), root / 'docs/development/REFACTORING-ROADMAP-2026-10-14.md'):
    assert 'R739' in doc.read_text()
    for link in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
        if 'Q8-SUBWAVE-PAIRS' in link:
            assert (doc.parent / link).is_file()
selected = []
for directory, closed_name, thermal_names in (
    (build_home, build_plan['label'], ('local-reader-thermal','local-graph-thermal','package-thermal','method-thermal')),
    (home, plan['label'], ('prepare-thermal','method-thermal','method-r2-thermal','failure-replay-thermal','ordered-epilogue-source-thermal')),
):
    selected.extend(p for p in directory.iterdir() if p.is_file() and
        p.suffix in ('.py','.json','.jsonl','.sha256','.log','.stdout','.stderr') and
        p.name not in ('retention.json','commit-paths.json') and not p.name.endswith('.raw.json'))
    for folder in thermal_names:
        selected.extend(p for p in (directory / folder).iterdir() if p.is_file())
    closed = directory / closed_name
    selected.extend(p for p in closed.iterdir() if p.is_file() and p.suffix in ('.py','.json','.log'))
    if directory == build_home:
        workspace = closed / 'workspace'
        selected.extend(workspace / name for name in ('commands.json','contract.json','build-receipt.json',
            'ctest.xml','command-0.stdout','command-0.stderr','command-1.stdout','command-1.stderr',
            'command-2.stdout','command-2.stderr','masked-build-info.stdout.json','masked-build-info.stderr',
            'build/compile_commands.json','build/Testing/Temporary/LastTest.log'))
    else:
        selected.extend(p for p in (closed / 'numerical').iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log'))
inventory = []
for p in sorted(set(selected)):
    assert p.is_file()
    raw = p.read_bytes()
    assert len(raw) < 512 * 1024 and b'\x00' not in raw
    text, chosen = raw.decode(), p
    if text.endswith('\n\n') or any(line.rstrip() != line for line in text.splitlines()):
        chosen = p.with_name(p.name + '.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1', original_path=str(p.relative_to(root)),
            sha256=sha(p), utf8=text, unchanged_frozen_source=True), indent=2) + '\n')
    inventory.append(dict(path=str(chosen.relative_to(root)), bytes=chosen.stat().st_size, sha256=sha(chosen)))
(home / 'retention.json').write_text(json.dumps(dict(passed=True, paths=inventory,
    retained_bytes=sum(x['bytes'] for x in inventory), raw_array_bytes=(home / 'failed-arrays.bin.gz').stat().st_size,
    raw_array_sha256=sha(home / 'failed-arrays.bin.gz'), raw_array_in_Git=False,
    complete_build_archive_retained_outside_Git=True, deleted_files=[]), indent=2) + '\n')
(home / 'commit-paths.json').write_text(json.dumps([x['path'] for x in inventory] + [
    str((home / 'retention.json').relative_to(root)),str((home / 'commit-paths.json').relative_to(root))], indent=2) + '\n')
print(json.dumps(dict(passed=True, failed_GPU_case_remains_failed=True, complete_compiler_diagnosis=True,
    source_corrected=True, corrected_HIP_compiled=False, corrected_GPU_tested=False,
    files_to_retain=len(inventory), retained_bytes=sum(x['bytes'] for x in inventory), performance_measured=False)))
