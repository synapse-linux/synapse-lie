# SPDX-License-Identifier: MIT
"""Reconcile this failed build window with its independent artifact qualification."""
import hashlib
import json
from pathlib import Path
import re

home = Path(__file__).resolve().parent
root = home.parents[2]
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan = read(home / 'masked-build-plan.json')
run = home / plan['label']
closed = read(home / 'verification.json')
post = read(home / 'post-release-audit.json')
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
external = read(home / 'external-check.json')
assert not closed['passed'] and closed['external_passed'] and external['passed']
assert not strong['passed'] and not release['passed']
assert post['passed'] and not post['frozen_window_passed'] and post['frozen_review_exit_code'] == 1
assert post['compile_and_CTest_exit_codes'] == [0, 0, 0]
assert len(post['actual_CTests']) == 5 and post['CTest_negative_controls_refused'] == 10
assert len(external['scans']) == 2
assert all(not s['owned_pids'] and not s['kfd'] and not any(s['groups'].values()) for s in external['scans'])
assert sha(run / 'strong-closure.json') == closed['strong_sha256']
assert sha(run / 'release.json') == closed['release_sha256'] == external['release_sha256']
assert sha(home / 'collected.tar.zst') == closed['archive_sha256']
for name, digest in strong['artifact_hashes'].items():
    assert sha(run / name) == digest
artifacts = post['objects']
record = dict(schema='lie.qualification.v1', experiment='R737',
    scope='GPU-masked private HIP compilation and independent post-release artifact qualification only',
    passed=True, frozen_window_passed=False, frozen_review_exit_code=1,
    original_failure_retained=True, compile_and_CTest_exit_codes=[0, 0, 0],
    actual_CTests=5, reader_negative_controls=10,
    artifact_hashes_verified=closed['artifact_hashes_verified'],
    GPU_used=False, HIP_compiled=True, selected_native_control_recompiled=False,
    selected_native_image_exact=True, objects=artifacts,
    post_release_audit=str((home / 'post-release-audit.json').relative_to(root)),
    post_release_audit_sha256=sha(home / 'post-release-audit.json'),
    plan_sha256=sha(home / 'masked-build-plan.json'), strong_sha256=closed['strong_sha256'],
    release_sha256=closed['release_sha256'], external_retirement_passed=True,
    GPU_numerics_verified=False, GPU_graphs_verified=False,
    operator_performance_measured=False, model_performance_measured=False,
    normal_default_changed=False, normal_selected='R718', MTP_optimization_paused=True,
    future_grant=False, goal_complete=False)
validation = root / 'docs/development/validation/qwen-q8-subwave-pairs-build-r737-2026-11-05.json'
validation.write_text(json.dumps(record, indent=2) + '\n')
p = root / 'third_party/gufo/qwen-q8-subwave-pairs.json'
provenance = read(p)
provenance.update(HIP_compiled=True,
    actual_runtime_caller='Qualification-only C entry compiled into one private object; no GPU launch or model registration yet.',
    build_qualification=str(validation.relative_to(root)), build_qualification_sha256=sha(validation),
    frozen_build_review_exit_code=1, post_release_artifact_audit_passed=True,
    selected_native_image_sha256=artifacts['parent']['image_sha256'],
    candidate_image_sha256=artifacts['candidate']['image_sha256'])
p.write_text(json.dumps(provenance, indent=2) + '\n')
p = home.parent / 'CURRENT.json'
state = read(p)
state.setdefault('historical_latest_release_before_R737', state['latest_release'])
latest = dict(label=plan['label'], plan_sha256=sha(home / 'masked-build-plan.json'),
    strong_sha256=closed['strong_sha256'], release_sha256=closed['release_sha256'],
    released_at=release['released_at'], passed=False, retirement_passed=True,
    build_exit_code=0, frozen_review_exit_code=1, GPU_masked=True,
    post_release_artifact_audit_passed=True, leases=[], ports=[],
    lease_policy='owner-waived-five-fds', external_scans=2, future_grant=False,
    verification=str((home / 'verification.json').relative_to(root)),
    external_verification=str((home / 'external-check.json').relative_to(root)))
state['latest_release'] = state['latest_remote_window'] = latest
state['latest_completed_block'] = 'R737 private HIP compile/five actual CTests and independent618hash/full-image/ISA artifact audit complete. Frozen reviewer exit1 retained. GPU numerics/graphs/operator/model timings not run;normalR718 unchanged,MTP paused,broader objective open.'
state['latest_q8_subwave_preparation'].update(label='R737', HIP_compiled=True, GPU_used=False,
    state='HIP_COMPILED_POST_RELEASE_ARTIFACT_AUDIT_PASSED_GPU_EXECUTION_UNVERIFIED',
    frozen_window_passed=False, frozen_review_exit_code=1, actual_CTests=5,
    report='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SUBWAVE-PAIRS-BUILD-R737.md',
    verification=str((home / 'post-release-audit.json').relative_to(root)))
state['next'] = state['next_action'] = 'Qualify the exact R737 private Q8 object against the exact imported R718 native module on GPU:complete arrays/FP64/guards/changed-input graphs/loaded images,then per-shape AB/BA operator timings. Reuse numerical objects without recompilation. No default/model promotion before required gates;R735 remains latest model throughput,normalR718 selected,MTP paused. Fresh bounded admission is required.'
p.write_text(json.dumps(state, indent=2) + '\n')
report = root / state['latest_q8_subwave_preparation']['report']
assert report.is_file()
docs = [root / 'README.md', root / 'docs/PROGRESS.md',
        root / 'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
        report, report.with_name('LATEST-EXPERIMENT-TESTS.md')]
for doc in docs:
    assert 'R737' in doc.read_text()
    for link in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
        if 'Q8-SUBWAVE-PAIRS' in link:
            assert (doc.parent / link).is_file()
selection = []
for path in sorted(home.iterdir()):
    if path.is_file() and path.suffix in ('.py', '.json', '.txt', '.log', '.stderr', '.sha256', '.jsonl'):
        if path.name not in ('retention.json', 'commit-paths.json') and not path.name.endswith('.raw.json'):
            selection.append(path)
for directory in home.iterdir():
    if directory.is_dir() and directory.name in (
        'package-thermal', 'method-thermal', 'post-release-audit-thermal',
        'post-release-audit-with-existing-yaml-thermal', 'post-release-audit-v2-thermal'):
        selection.extend(p for p in directory.iterdir() if p.is_file())
selection.extend(run / name for name in ('admission.json', 'plan.json', 'strong-closure.json', 'release.json',
    'build-case-result.json', 'independent-review.json', 'build.log', 'review.log'))
workspace = run / 'workspace'
selection.extend(workspace / name for name in ('contract.json', 'commands.json', 'build-receipt.json',
    'command-0.stdout', 'command-0.stderr', 'command-1.stdout', 'command-1.stderr',
    'command-2.stdout', 'command-2.stderr', 'build/compile_commands.json',
    'build/Testing/Temporary/LastTest.log'))
for role in ('parent', 'candidate'):
    selection.extend((workspace / 'numerical-images' / role / name) for name in ('notes.txt', 'target-ISA.txt'))
inventory = []
for path in sorted(set(selection)):
    assert path.is_file()
    raw = path.read_bytes()
    assert len(raw) < 512 * 1024 and b'\x00' not in raw
    text = raw.decode()
    chosen = path
    if text.endswith('\n\n') or any(line.rstrip() != line for line in text.splitlines()):
        chosen = path.with_name(path.name + '.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1', original_path=str(path.relative_to(root)),
            sha256=sha(path), utf8=text, unchanged_frozen_source=True), indent=2) + '\n')
    inventory.append(dict(path=str(chosen.relative_to(root)), bytes=chosen.stat().st_size, sha256=sha(chosen)))
(home / 'retention.json').write_text(json.dumps(dict(passed=True, paths=inventory,
    total_bytes=sum(x['bytes'] for x in inventory), complete_archive_retained_outside_Git=True,
    archive_sha256=closed['archive_sha256'], archive_bytes=closed['archive_bytes'],
    binaries_objects_and_raw_arrays_in_Git=False, deleted_files=[]), indent=2) + '\n')
(home / 'commit-paths.json').write_text(json.dumps([x['path'] for x in inventory] + [
    str((home / 'retention.json').relative_to(root)),str((home / 'commit-paths.json').relative_to(root))], indent=2) + '\n')
print(json.dumps(dict(passed=True, frozen_window_passed=False, static_artifact_qualification_passed=True,
    files_to_retain=len(inventory), retained_bytes=sum(x['bytes'] for x in inventory),
    GPU_used=False, GPU_numerics_verified=False, performance_measured=False, goal_complete=False)))
