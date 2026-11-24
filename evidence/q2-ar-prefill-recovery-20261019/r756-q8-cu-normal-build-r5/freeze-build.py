# SPDX-License-Identifier: MIT
"""Freeze one masked normal Q8 build against the actual failed R755 receipt."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H / 'masked-build-plan.json').exists()
export = read(H / 'workspace-export.json')
assert export['passed'] and not export['native_numerical_recompile_planned']
assert sha(H / 'workspace.tar.gz') == export['archive_sha256']
assert sha(H / 'workspace-inputs.json') == export['manifest_sha256']
actual_export = read(H / 'actual-export-check.json')
assert actual_export['passed'] and actual_export['actual_stage_decoder_used']
assert actual_export['pristine_source_files_verified'] == 1014
assert len(actual_export['excluded_non_source_pristine_metadata']) == 5
assert actual_export['package_sha256'] == export['archive_sha256']
assert actual_export['manifest_sha256'] == export['manifest_sha256']
assert read(H / 'export-check-thermal/result.json')['exit_code'] == 0
prior_path = E / 'r755-q8-cu-normal-build-r4'
prior = read(prior_path / 'masked-build-plan.json')
verified, external = read(prior_path / 'verification.json'), read(prior_path / 'external-check.json')
assert not verified['passed'] and verified['external_passed'] and external['passed']
assert len(external['scans']) == 2 and all(not r['owned_pids'] and not r['kfd']
    and not any(r['groups'].values()) for r in external['scans'])
run = prior_path / prior['label']
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
assert not strong['passed'] and not release['passed']
assert sha(run / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
assert sha(run / 'release.json') == verified['release_sha256'] == external['release_sha256']
assert strong['commands'] == [dict(role='build', actual_exit_code=8)]
assert read(prior_path / 'failure-diagnosis.json')['failed_CTests'] == ['q8-cu-caller-OFF', 'q8-cu-caller-REPLAY']
spec = importlib.util.spec_from_file_location('ssm_build_controller', H / 'build-controller.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
tree = ast.parse((E / 'r718-attention-tagged-normal-preparation/prepare-build-plan.py').read_bytes())
queries = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
    and isinstance(n.value, str) and n.value.startswith('from pathlib import Path\n')
    and 'CPU_mc=thermal()' in n.value]
assert len(queries) == 1
query = queries[0].replace('PATHS', repr(controller.INSTALLED)).replace(
    'REGISTRY', repr(prior['registry_path'])).replace('BOOT', repr(prior['boot_id'])).replace(
    'ASSETS', repr(prior['model_assets']))
checked = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o',
    'ConnectTimeout=10', '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'python3 -B -'], input=query.encode(), capture_output=True, timeout=90)
(H / 'masked-build-preflight.stdout.json').write_bytes(checked.stdout)
(H / 'masked-build-preflight.stderr').write_bytes(checked.stderr)
(H / 'masked-build-preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=checked.returncode)) + '\n')
assert checked.returncode == 0, checked.stderr.decode(errors='replace')
live = json.loads(checked.stdout)
assert live['passed'] and live['previous_registry_event']['label'] == prior['label']
assert live['previous_registry_event']['receipt_sha256'] == verified['release_sha256']
assert live['previous_registry_event']['strong_closure_sha256'] == verified['strong_sha256']
assert live['disk_free_bytes'] >= 8 * 1024**3
local = {n: str((H / n).relative_to(ROOT)) for n in sorted(controller.STAGED)}
p = dict(schema='synapse-lie.q8-cu-normal-build.v1', label=controller.LABEL,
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
    authorization='Standing user authorization for necessary .157 work, CPU100C and owner-waived leases/ports. One masked automatic Q8 CU normal build, one CU numeric TU and shared C17/host glue; protected native numerical modules exact. No GPU/model forward/install/tuning/cleanup/deployment/future grant.',
    diagnostic_predecessor=dict(label=prior['label'], plan_sha256=sha(prior_path / 'masked-build-plan.json'),
        workload_passed=False, failure_preserved=True, independent_retirement_verified=True,
        strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256']),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    local_dirty_source_inventory_sha256=sha(H / 'workspace-inputs.json'))
controller.validate(p)
with (H / 'masked-build-plan.json').open('x') as output:
    json.dump(p, output, sort_keys=True, indent=2)
    output.write('\n')
(H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
    stage_bytes=sum(p['staged_sizes'].values()), GPU_work_started=False)), flush=True)
