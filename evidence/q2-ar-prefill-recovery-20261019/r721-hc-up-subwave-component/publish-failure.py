# SPDX-License-Identifier: MIT
"""Preserve the first actual HC-up GPU failure without weakening its oracle."""
import gzip
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


p = read(H / 'window-plan.json')
run = H / p['label']
verification, external = read(H / 'verification.json'), read(H / 'external-check.json')
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
driver = read(H / 'actual-window-driver-result.json')
assert not verification['passed'] and verification['external_passed'] and external['passed']
assert driver['actual_child_exit_code'] == 1 and not driver['timeout'] and driver['error'] is None
assert strong['commands'] == [dict(index=0, case='numerical', actual_exit_code=1)]
assert sha(run / 'plan.json') == sha(H / 'window-plan.json') == strong['plan_sha256'] == release['plan_sha256']
assert sha(run / 'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
assert sha(run / 'release.json') == verification['release_sha256'] == external['release_sha256']
assert release['future_grant'] is False
assert len(external['scans']) == 2
assert all(not scan['owned_pids'] and not scan['kfd'] and not any(scan['groups'].values()) for scan in external['scans'])
for name, digest in strong['artifact_hashes'].items():
    assert sha(run / name) == digest, name
case = run / 'numerical'
assert read(case / 'fixture-exit.json')['actual_exit_code'] == 1
assert (case / 'fixture.stderr.log').read_text().strip() == 'HC-up subwave qualification: Complete output bits differ'
events = [json.loads(row) for row in (case / 'fixture.stdout.jsonl').read_text().splitlines()]
assert len(events) == 1 and events[0]['complete'] is False
assert events[0]['cases'] == events[0]['records'] == events[0]['graph_replays'] == events[0]['timed_complete_arrays'] == 0
assert events[0]['closed'] and events[0]['archive_closed']
assert gzip.decompress((case / 'arrays.bin.gz').read_bytes()) == b'LIEHCUSW'
assert not (case / 'loaded-codeobjects.json').exists()
sources = {}
for name, digest in p['source_sha256'].items():
    source = ROOT / name
    assert sha(source) == digest, name
    copy = H / 'failed-source-snapshot' / name
    copy.parent.mkdir(parents=True, exist_ok=True)
    with copy.open('xb') as output:
        output.write(source.read_bytes())
    sources[name] = dict(path=str(copy.relative_to(ROOT)), sha256=digest)
result = dict(label='R721', passed=False, actual_GPU_fixture_executed=True,
              actual_GPU_fixture_exit=1, failure='Complete output bits differ',
              completed_numerical_cases=0, completed_raw_array_records=0,
              complete_loaded_images_verified=False, numerical_qualification=False,
              operator_performance_assessed=False, model_inference=False,
              model_performance_assessed=False, quality_assessed=False,
              private_option_enabled=False, normal_default_changed=False,
              artifact_hashes_verified=len(strong['artifact_hashes']),
              failure_artifacts_collected=True, external_retirement_passed=True,
              frozen_reviewer_changed=False, numerical_tolerance_changed=False,
              plan_sha256=sha(H / 'window-plan.json'), strong_sha256=verification['strong_sha256'],
              release_sha256=verification['release_sha256'], released_at=release['released_at'],
              source_snapshot=sources, driver_elapsed_s=driver['elapsed_s'],
              GPU_work_remaining=False, future_grant=False,
              next='Retain full input and both output arrays before the failing exact comparison, then diagnose the same numerical objects in a new bounded scope. Preserve the strict oracle and this original failure.')
(H / 'failure-result.json').write_text(json.dumps(result, indent=2) + '\n')
(ROOT / 'docs/development/validation/qwen-hc-up-subwave-component-r721-2026-11-05.json').write_bytes((H / 'failure-result.json').read_bytes())
text = f'''<!-- SPDX-License-Identifier: MIT -->
# R721: first actual HC-up GPU comparison fails exact output parity

The GPU fixture exits1 at `Complete output bits differ` in its first eager
case. Zero complete numerical cases,graphs or timing rounds are qualified.
The strict oracle stops the run;the private HC-up candidate stays excluded.
No operator speed,model PP/TG,full numerical pass or actual loaded-image
qualification follows from the earlier CPU/static tests.

Both masked preflight and GPU launch proceed under the bounded owned keeper.
The first native/candidate calls complete before the host exact check fails.
The fixture's old ordering checks before archiving,so the saved gzip contains
only its8-byte header. No full failed output array exists in this run. The
post-main loaded-image wrapper also intentionally skips a failed main;there
is no claim to a verified loaded-image capture. These gaps require improved
failure retention,not a relaxed comparison or a retrospective pass.

All{result['artifact_hashes_verified']} collected artifact hashes and two independent
external retirement scans pass. Driver exits1 without timeout after
{driver['elapsed_s']:.3f}s. Owned identities/groups absent,KFD empty,boot/model
metadata and registry/receipt links verify. Plan `{result['plan_sha256']}`;
strong `{result['strong_sha256']}`;release `{result['release_sha256']}`
at{release['released_at']}. Source snapshots preserve every original frozen
input before any diagnostic edit. No new model inference,build,install,tuning,
model hash/conversion,foreign cleanup or future grant. Leases=[]/ports=[]
under the owner waiver;no waived-lock or port-scan claim.

R720's independent full256K attention model comparison passes and is not
affected by this separate private HC-up failure. Next:save complete arrays
before refusal and capture exact numerical modules without masking exit1;
diagnose the unchanged numerical objects before another variant or timing run.
'''
(D / 'HC-UP-SUBWAVE-COMPONENT-R721.md').write_text(text)
print(json.dumps(dict(passed=False, failure_retained=True, hashes_verified=len(strong['artifact_hashes']),
                      independent_retirement_passed=True, new_GPU_work=False)), flush=True)
