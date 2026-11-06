# SPDX-License-Identifier: MIT
"""Freeze one masked metadata-only build against the independently verified failed-build release."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
PRIOR = E / 'r789-mtp-matrix-views-normal-build'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert not (H / 'masked-build-plan.json').exists()
export = read(H / 'workspace-export.json')
assert export['passed'] and sha(H / 'workspace.tar.gz') == export['archive_sha256']
assert sha(H / 'workspace-inputs.json') == export['manifest_sha256']
assert read(H / 'actual-export-check.json')['passed']
assert read(H / 'actual-export-check.json')['package_sha256'] == export['archive_sha256']
prior = read(PRIOR / 'masked-build-plan.json')
v = read(PRIOR / 'verification.json')
root = PRIOR / prior['label']
external = read(PRIOR / 'external-check.json')
assert not v['passed'] and v['full_build_outputs_collected'] and v['external_passed'] and external['passed']
assert v['artifact_hashes_verified'] == 7086
assert read(root / 'build-case-result.json')['actual_exit_code'] == 1
assert read(root / 'workspace/commands.json')[-1]['label'] == 'build-host-contracts'
assert not (root / 'workspace/build-receipt.json').exists()
assert sha(root / 'strong-closure.json') == v['strong_sha256']
assert sha(root / 'release.json') == v['release_sha256']
assert len(external['scans']) == 2
assert all(not row['owned_pids'] and not row['kfd'] and not any(row['groups'].values())
           for row in external['scans'])
checks = read(E / 'r788-mtp-matrix-view-recovery/host-checks.json')
assert checks['passed'] and checks['ASan_UBSan_LSan_enabled']
for name, digest in checks['source_sha256'].items():
    assert sha(ROOT / name) == digest, name
spec = importlib.util.spec_from_file_location('view_build_controller', H / 'build-controller.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
tree = ast.parse((E / 'r718-attention-tagged-normal-preparation/prepare-build-plan.py').read_bytes())
queries = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
    and isinstance(n.value, str) and n.value.startswith('from pathlib import Path\n')
    and 'CPU_mc=thermal()' in n.value]
assert len(queries) == 1
query = queries[0].replace('PATHS', repr(c.INSTALLED)).replace('REGISTRY', repr(prior['registry_path'])).replace(
    'BOOT', repr(prior['boot_id'])).replace('ASSETS', repr(prior['model_assets']))
result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
    input=query.encode(), capture_output=True, timeout=90)
(H / 'masked-build-preflight.stdout.json').write_bytes(result.stdout)
(H / 'masked-build-preflight.stderr').write_bytes(result.stderr)
(H / 'masked-build-preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode)) + '\n')
assert result.returncode == 0, result.stderr.decode(errors='replace')
live = json.loads(result.stdout)
assert live['passed'] and live['previous_registry_event']['label'] == prior['label']
assert live['previous_registry_event']['receipt_sha256'] == v['release_sha256']
assert live['previous_registry_event']['strong_closure_sha256'] == v['strong_sha256']
assert live['disk_free_bytes'] >= 8 * 1024**3
inputs = {name: str((H / name).relative_to(ROOT)) for name in sorted(c.STAGED)}
p = dict(schema='synapse-lie.mtp-matrix-views-normal-build.v1', label=c.LABEL,
    lease_policy='owner-waived-five-fds', leases=[], ports=[], GPU_masked=True,
    model_inference=False, model_payload_access=False, remote_installation=False,
    normal_artifact_promoted=False, future_grant=False, cpu_limit_mc=100000,
    build_seconds=1800, review_seconds=300, whole_seconds=2400,
    min_memory_available_kib=8 * 1024**2, runtime_min_memory_available_kib=4 * 1024**2,
    min_disk_free_bytes=8 * 1024**3, boot_id=live['boot_id'], registry_path=prior['registry_path'],
    previous_registry_event=live['previous_registry_event'], previous_registry_sha256=live['previous_registry_sha256'],
    installed_files=live['installed_files'], model_assets=live['model_assets'], local_inputs=inputs,
    staged_sha256={name: sha(ROOT / path) for name, path in inputs.items()},
    staged_sizes={name: (ROOT / path).stat().st_size for name, path in inputs.items()},
    runner_source_sha256=sha(H / 'build-controller.py'),
    authorization='Standing direct user authorization for necessary .157 work and owner-requested original Mini nothink/MTP. GLM-off and owner-waived leases/ports remain; all fresh boot/registry/KFD/model-stat/SDK/RAM/disk/CPU checks, bounded owned groups and independent review/retirement/release stay mandatory. One fresh masked normal-source host-executor build for the unchanged three metadata-only transient matrix-view sites; correct only function-section/dead-section link options in the isolated CTest target after preserving R789 failure; four normal/sanitized CTests, three frontend links, all39 retained GPU images and every other model archive member exact. No numerical TU compile, GPU/model forward, model payload hash/conversion, install, tuning, foreign cleanup, deployment or future grant.',
    predecessor=dict(label=prior['label'], plan_sha256=sha(PRIOR / 'masked-build-plan.json'),
        original_operational_passed=False, failure_preserved=True,
        strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'], external_retirement_passed=True),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    local_source_inventory_sha256=sha(H / 'workspace-inputs.json'))
c.validate(p)
with (H / 'masked-build-plan.json').open('x') as stream:
    json.dump(p, stream, sort_keys=True, indent=2)
    stream.write('\n')
(H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
    stage_bytes=sum(p['staged_sizes'].values()), GPU_admitted=False, future_grant=False)))
