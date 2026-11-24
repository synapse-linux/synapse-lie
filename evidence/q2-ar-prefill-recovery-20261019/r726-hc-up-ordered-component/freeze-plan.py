# SPDX-License-Identifier: MIT
"""Freeze the corrected private image after actual compiled-ISA and fresh live gates."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r721-hc-up-subwave-component'
B = E / 'r725-hc-up-ordered-intrinsics-preparation'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert not (H / 'window-plan.json').exists()
p = read(H / 'method-draft.json')
c = read(H / 'method-checks.json')
assert c['passed'] and c['CPU_only'] and not c['GPU_used']
assert c['plan_sha256'] == sha(H / 'method-draft.json') and len(c['negative_controls']) == 68
assert len(c['unchanged_owned_helpers']) == 18 and c['actual_nonzero_child_exit7_preserved'] and c['actual_owned_child_timeout124_preserved']
assert read(H / 'method-r2-thermal/result.json')['exit_code'] == 0
for name, digest in c['source_sha256'].items():
    assert sha(H / name) == digest, name
for name, path in p['local_inputs'].items():
    assert sha(ROOT / path) == p['staged_sha256'][name] and (ROOT / path).stat().st_size == p['staged_sizes'][name], name
for name, digest in p['source_sha256'].items():
    assert sha(ROOT / name) == digest, name
prior = read(B / 'masked-build-plan.json')
verified, external = read(B / 'verification.json'), read(B / 'external-check.json')
build = read(H / 'local-build-verification.json')
driver = read(B / 'actual-masked-build-driver-result.json')
assert verified['passed'] is False and verified['external_passed'] and external['passed'] and build['passed']
assert driver['actual_child_exit_code'] == 1 and not driver['timeout'] and driver['error'] is None
run = B / prior['label']
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
assert strong['passed'] is False and release['future_grant'] is False
assert strong['commands'] == [dict(role='build', actual_exit_code=1)]
assert sha(run / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
assert sha(run / 'release.json') == verified['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2 and all(not row['owned_pids'] and not row['kfd'] and not any(row['groups'].values()) for row in external['scans'])
for name, digest in strong['artifact_hashes'].items():
    assert sha(run / name) == digest, name
assert build['native_image_exact'] and build['candidate_recompiled_with_ordered_chains']
assert build['independent_post_release_static_audit_passed'] and build['frozen_build_gate_passed'] is False
assert build['actual_compile_commands_exit0'] and build['original_failed_build_retained']
assert build['compiler_chain_audit_sha256'] == sha(H / 'compiler-chain-audit.json')
assert read(H / 'compiler-chain-audit.json')['passed']
assert p['staged_sha256']['fixture-numerical'] == build['binary']['sha256']
# The fresh-state predicate and query are unchanged from the qualified scope.
spec = importlib.util.spec_from_file_location('qualified_fresh_state', OLD / 'freeze-plan.py')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
tree = ast.parse((OLD / 'freeze-plan.py').read_bytes())
tails = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
         and node.value.startswith("\nraw=Path(p['registry_path'])")]
assert len(tails) == 1
source = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
query = source + '\nimport shutil\nsignal.alarm(30)\np=' + repr(p) + tails[0]
checked = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                          '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
                         input=query.encode(), capture_output=True, timeout=45)
(H / 'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=checked.returncode,
                                                    stdout=checked.stdout.decode(errors='replace'),
                                                    stderr=checked.stderr.decode(errors='replace')), indent=2) + '\n')
assert checked.returncode == 0, checked.stderr.decode(errors='replace')
live = json.loads(checked.stdout)
shared.accept_live(p, prior, verified, live)
p.pop('predecessor_pending')
p.update(method_only_draft=False, previous_registry_event=live['tail'], previous_registry_sha256=live['registry_sha256'],
         predecessor=dict(label=prior['label'], plan_sha256=sha(B / 'masked-build-plan.json'),
                          strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
                          workload_passed=False, independent_retirement_verified=True, independent_saved_static_audit_passed=True),
         method_checks_sha256=sha(H / 'method-checks.json'),
         shared_fresh_predicate_source_sha256=sha(OLD / 'freeze-plan.py'),
         source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         analysis_source_sha256={str(path.relative_to(ROOT)): sha(path) for path in H.glob('*.py')})
spec = importlib.util.spec_from_file_location('current_hcu_keeper', H / 'window-runner.py')
keeper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(keeper)
keeper.validate_scope(p, H / 'not-created')
with (H / 'window-plan.json').open('x') as output:
    json.dump(p, output, sort_keys=True, indent=2)
    output.write('\n')
(H / 'window-plan.sha256').write_text(sha(H / 'window-plan.json') + '\n')
(H / 'freeze-live.json').write_text(json.dumps(live, indent=2) + '\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'window-plan.json'), GPU_work_started=False,
                      numerical_candidate_recompiled=True, original_failed_gate_preserved=True)), flush=True)
