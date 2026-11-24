# SPDX-License-Identifier: MIT
"""Freeze corrected normal build after the verified failed R783 release."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
assert not (H / 'masked-build-plan.json').exists()
export = read(H / 'workspace-export.json')
assert export['passed'] and export['native_control_copy_required_exact']
assert sha(H / 'workspace.tar.gz') == export['archive_sha256']
assert sha(H / 'workspace-inputs.json') == export['manifest_sha256']
prior_path = E / 'r783-attention-uniform-keys-normal-build-r2'
prior = read(prior_path / 'masked-build-plan.json')
v, x = read(prior_path / 'verification.json'), read(prior_path / 'external-check.json')
assert not v['passed'] and v['external_passed'] and x['passed']
assert v['artifact_hashes_verified'] == 7226
assert read(prior_path / 'failure-diagnosis.json')['actual_build_exit_code'] == 1
assert read(prior_path / 'failure-diagnosis.json')['actual_CTests'] == 16
assert read(prior_path / 'failure-diagnosis.json')['actual_HIP_compile_exit_code'] == 0
assert read(H / 'reused-host-checks.json')['passed']
assert read(H / 'actual-export-check.json')['passed']
assert read(H / 'actual-export-check.json')['package_sha256'] == export['archive_sha256']
assert len(x['scans']) == 2 and all(not r['owned_pids'] and not r['kfd']
    and not any(r['groups'].values()) for r in x['scans'])
r = prior_path / prior['label']
strong, release = read(r / 'strong-closure.json'), read(r / 'release.json')
assert not strong['passed'] and not release['passed'] and release['future_grant'] is False
assert strong['commands'] == [dict(role='build', actual_exit_code=1)]
assert sha(r / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(r / 'release.json') == v['release_sha256'] == x['release_sha256']
spec = importlib.util.spec_from_file_location('hc_masked_controller', H / 'build-controller.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
tree = ast.parse((E / 'r718-attention-tagged-normal-preparation/prepare-build-plan.py').read_bytes())
queries = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
    and isinstance(n.value, str) and n.value.startswith('from pathlib import Path\n')
    and 'CPU_mc=thermal()' in n.value]
assert len(queries) == 1
query = queries[0].replace('PATHS', repr(c.INSTALLED)).replace('REGISTRY', repr(prior['registry_path'])).replace(
    'BOOT', repr(prior['boot_id'])).replace('ASSETS', repr(prior['model_assets']))
live = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=query.encode(), capture_output=True, timeout=90)
(H / 'masked-build-preflight.stdout.json').write_bytes(live.stdout)
(H / 'masked-build-preflight.stderr').write_bytes(live.stderr)
(H / 'masked-build-preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=live.returncode)) + '\n')
assert live.returncode == 0, live.stderr.decode(errors='replace')
live = json.loads(live.stdout)
assert live['passed'] and live['previous_registry_event']['label'] == prior['label']
assert live['previous_registry_event']['receipt_sha256'] == v['release_sha256']
assert live['previous_registry_event']['strong_closure_sha256'] == v['strong_sha256']
local = {n: str((H / n).relative_to(ROOT)) for n in sorted(c.STAGED)}
p = dict(schema='synapse-lie.attention-uniform-keys-normal-build.v1', label=c.LABEL,
    lease_policy='owner-waived-five-fds', leases=[], ports=[], GPU_masked=True,
    model_inference=False, model_payload_access=False, remote_installation=False,
    normal_artifact_promoted=False, future_grant=False, cpu_limit_mc=100000,
    build_seconds=1800, review_seconds=300, whole_seconds=2400,
    min_memory_available_kib=8 * 1024**2, runtime_min_memory_available_kib=4 * 1024**2,
    min_disk_free_bytes=8 * 1024**3, boot_id=live['boot_id'], registry_path=prior['registry_path'],
    previous_registry_event=live['previous_registry_event'], previous_registry_sha256=live['previous_registry_sha256'],
    installed_files=live['installed_files'], model_assets=live['model_assets'], local_inputs=local,
    staged_sha256={n: sha(ROOT / path) for n, path in local.items()},
    staged_sizes={n: (ROOT / path).stat().st_size for n, path in local.items()},
    runner_source_sha256=sha(H / 'build-controller.py'),
    authorization='Standing user authorization for all necessary .157 tests, CPU100C, GLM off and owner-waived leases/ports. One masked normal-source build correcting only standalone linked-key dependency: one uniform-key numerical TU, eighteen host/linked-key CTests, exact R777/R780 function bytes/metadata/descriptors, all38 unrelated R757 images and unchanged executor/C17 owners retained, only the tagged attention archive member replaced, three normal clients linked. No GPU/model forward, model payload hash/conversion, installation, tuning, foreign cleanup, deployment or future grant.',
    diagnostic_predecessor=dict(label=prior['label'], plan_sha256=sha(prior_path / 'masked-build-plan.json'),
        workload_passed=False, failure_preserved=True, independent_retirement_verified=True,
        strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256']),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    local_dirty_source_inventory_sha256=sha(H / 'workspace-inputs.json'))
c.validate(p)
with (H / 'masked-build-plan.json').open('x') as f:
    json.dump(p, f, sort_keys=True, indent=2)
    f.write('\n')
(H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
    stage_bytes=sum(p['staged_sizes'].values()), GPU_work_started=False)))
