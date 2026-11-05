# SPDX-License-Identifier: MIT
"""Freeze the host qualifier link over exact R737 objects after verified failure retirement."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r718-attention-tagged-normal-preparation'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert not (H / 'masked-build-plan.json').exists()
export = read(H / 'workspace-export.json')
assert export['passed'] and export['qualifier_link_planned'] and not export['numerical_recompile_planned'] and not export['native_control_recompile_planned']
assert sha(H / 'workspace.tar.gz') == export['archive_sha256']
assert sha(H / 'workspace-inputs.json') == export['manifest_sha256']
for name, digest in export['source_sha256'].items():
    assert sha(ROOT / name) == digest, name
prior_path = E / 'r737-q8-subwave-pairs-build'
prior = read(prior_path / 'masked-build-plan.json')
verified, external = read(prior_path / 'verification.json'), read(prior_path / 'external-check.json')
driver = read(prior_path / 'actual-masked-build-driver-result.json')
assert verified['passed'] is False and verified['external_passed'] and external['passed']
post=read(prior_path/'post-release-audit.json')
assert post['passed'] and post['frozen_review_exit_code']==1 and not post['frozen_window_passed']
assert driver['actual_child_exit_code'] == 1 and not driver['timeout'] and driver['error'] is None
assert len(external['scans']) == 2 and all(not row['owned_pids'] and not row['kfd'] and not any(row['groups'].values()) for row in external['scans'])
run = prior_path / prior['label']
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
assert strong['commands']==[dict(role='build',actual_exit_code=0),dict(role='review',actual_exit_code=1)]
assert sha(run / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
assert sha(run / 'release.json') == verified['release_sha256'] == external['release_sha256']
for name, digest in strong['artifact_hashes'].items():
    artifact = run / name
    if not artifact.is_file():
        # R735 deliberately retained its exact staged executable at the original
        # pinned local input, rather than duplicate it in the metadata archive.
        assert name in prior['local_inputs'] and prior['staged_sha256'][name] == digest, name
        artifact = ROOT / prior['local_inputs'][name]
    assert sha(artifact) == digest, name
prior_result = dict(plan_sha256=sha(prior_path / 'masked-build-plan.json'), strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'])
spec = importlib.util.spec_from_file_location('diagnostic_host_build', H / 'build-controller.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
# Reuse the qualified read-only query without changing its live gates.
tree = ast.parse((OLD / 'prepare-build-plan.py').read_bytes())
queries = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
           and node.value.startswith('from pathlib import Path\n') and 'CPU_mc=thermal()' in node.value]
assert len(queries) == 1
query = queries[0].replace('PATHS', repr(controller.INSTALLED)).replace('REGISTRY', repr(prior['registry_path']))
query = query.replace('BOOT', repr(prior['boot_id'])).replace('ASSETS', repr(prior['model_assets']))
checked = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                          '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
                         input=query.encode(), capture_output=True, timeout=90)
(H / 'masked-build-preflight.stdout.json').write_bytes(checked.stdout)
(H / 'masked-build-preflight.stderr').write_bytes(checked.stderr)
(H / 'masked-build-preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=checked.returncode)) + '\n')
assert checked.returncode == 0, checked.stderr.decode(errors='replace')
live = json.loads(checked.stdout)
assert live['passed'] and live['previous_registry_event']['label'] == prior['label']
assert live['previous_registry_event']['receipt_sha256'] == prior_result['release_sha256']
assert live['previous_registry_event']['strong_closure_sha256'] == prior_result['strong_sha256']
assert live['disk_free_bytes'] >= 8 * 1024**3
local = {name: str((H / name).relative_to(ROOT)) for name in sorted(controller.STAGED)}
p = dict(schema='synapse-lie.q8-subwave-pairs-qualifier-build.v1', label=controller.LABEL,
         lease_policy='owner-waived-five-fds', leases=[], ports=[], GPU_masked=True,
         model_inference=False, model_payload_access=False, remote_installation=False,
         normal_artifact_promoted=False, future_grant=False, cpu_limit_mc=100000,
         build_seconds=1800, review_seconds=300, whole_seconds=2400,
         min_memory_available_kib=8 * 1024**2, runtime_min_memory_available_kib=4 * 1024**2,
         min_disk_free_bytes=8 * 1024**3, boot_id=live['boot_id'], registry_path=prior['registry_path'],
         previous_registry_event=live['previous_registry_event'], previous_registry_sha256=live['previous_registry_sha256'],
         installed_files=live['installed_files'], model_assets=live['model_assets'],
         local_inputs=local, staged_sha256={name: sha(ROOT / path) for name, path in local.items()},
         staged_sizes={name: (ROOT / path).stat().st_size for name, path in local.items()},
         runner_source_sha256=sha(H / 'build-controller.py'),
         authorization='Standing user authorization for necessary .157 work and CPU100C, owner-waived leases/ports. One GPU-masked qualifier link of two unchanged numerical objects, C17 graph and independent reader CTests, no model or GPU forward/install/tuning/cleanup/deployment/future grant.',
         diagnostic_predecessor=dict(label=prior['label'], plan_sha256=prior_result['plan_sha256'],
                                     workload_passed=False, post_release_artifact_qualification_passed=True, independent_retirement_verified=True,
                                     strong_sha256=prior_result['strong_sha256'], release_sha256=prior_result['release_sha256']),
         source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         local_dirty_source_inventory_sha256=sha(H / 'workspace-inputs.json'))
controller.validate(p)
with (H / 'masked-build-plan.json').open('x') as output:
    json.dump(p, output, sort_keys=True, indent=2)
    output.write('\n')
(H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
                      stage_bytes=sum(p['staged_sizes'].values()), GPU_work_started=False)), flush=True)
