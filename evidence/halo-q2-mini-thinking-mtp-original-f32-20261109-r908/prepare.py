# SPDX-License-Identifier: MIT
"""One original Mini on the selected original-F32 server; no kernel tuning."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
OLD = H.parent / 'halo-q2-mini-thinking-mtp-20261108-r895'
E = H.parent / 'q2-ar-prefill-recovery-20261019'
BUILD = E / 'r897-original-f32-matched-build-kit'
LABEL = 'lie-original-f32-matched-build-20261109-r897'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


assert not (H / 'plan-draft.json').exists()
verified = read(BUILD / 'verification.json')
assert verified['passed'] and verified['external_passed']
root = BUILD / LABEL
strong = read(root / 'strong-closure.json')
assert sha(root / 'strong-closure.json') == verified['strong_sha256']
proof = root / 'workspace/build/build-result.json'
assert sha(proof) == strong['artifact_hashes'][str(proof.relative_to(root))]
build = read(proof)
assert build['passed'] and build['all_39_model_numerical_images_exact']
client = build['arms']['original-f32']['clients']['server']
server = root / 'workspace' / client['path']
assert sha(server) == client['sha256'] == 'b6ffc38b0b84c50a16718b9e6fe21f667e300abb128164f7ccc03bf6802d4f41'
assert strong['artifact_hashes'][str(server.relative_to(root))] == sha(server)
binding = dict(label=LABEL, plan_sha256=sha(root/'plan.json'),
    strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
    build_result_sha256=sha(proof), server_sha256=sha(server),
    original_F32_loader=True, existing_39_numerical_images_exact=True,
    new_tiled_kernel_selected=False, task_quality_pending=True, future_grant=False)
(H / 'normal-build-binding.json').write_text(json.dumps(binding, indent=2)+'\n')

same = ['common.py', 'external-check.py', 'q2_process.py', 'trial_result.py',
        'executor_outcomes.py', 'launch-window.py', 'read-status.py', 'collect.py',
        'session.py', 'review.py', 'make-summary.py', 'test-preparation.py']
for name in same:
    (H/name).write_bytes((OLD/name).read_bytes())
runner = (OLD/'window-runner.py').read_text().replace(
    'lie-q2-mini-thinking-mtp-r895-', 'lie-q2-mini-thinking-mtp-r908-')
old_ast = ast.parse((OLD/'window-runner.py').read_text())
new_ast = ast.parse(runner)
functions = lambda t: {n.name:ast.dump(n) for n in t.body if isinstance(n,ast.FunctionDef)}
before, after = functions(old_ast), functions(new_ast)
assert before.keys() == after.keys() and {n for n in before if before[n] != after[n]} == {'validate'}
(H/'window-runner.py').write_text(runner)
p = read(OLD/'window-plan.json')
p.pop('local_validation', None)
p.pop('thinking_comparison', None)
p['label'] = H.name
p['server_sha256'] = sha(server)
p['server_build_proof_sha256'] = sha(proof)
p['normal_build_binding_sha256'] = sha(H/'normal-build-binding.json')
p['local_inputs']['synapse-lie-server'] = str(server.relative_to(R))
for i, job in enumerate(p['evaluation']['jobs']):
    job['job_name'] = 'lie-q2-mini-thinking-mtp-r908-' + str(i+1).zfill(2) + '-' + job['task']
p['inference_profile'] = 'qwen-original-F32-thinking-on-embedded-MTP-context256K-C1-chunk2048-KVauto-liveON'
p['quality_validation'] = dict(reference_label=read(OLD/'window-plan.json')['label'],
    reference_plan_sha256=sha(OLD/'window-plan.json'), same_server_binary=False,
    current_server_original_F32=True, candidate_tiled_kernel_unqualified_and_excluded=True,
    original_test_settings_unchanged=True, no_speed_or_quality_gain_claim=True)
p['scope'] = ('Owner: close optimizations and verify correctness with original Terminal Bench Mini. '
    'Exactly19 original Core-19 tasks in retained order, one attempt, C1, thinkingON, embeddedMTP, '
    'context262144/Yarn2/chunk2048/output16384/KVauto/liveON/ds4. Selected saved R897 original-F32 '
    'server; no F32-to-F16 loader narrowing and no unqualified tiled kernel. Original Mini/Harbor '
    'prompts, sampling, verifiers, history, timeouts and failure outcomes unchanged. Reuse the '
    'existing unscored reasoning/MTP/prefix admission probes. No harness patch, kernel variant, '
    'build, install, host tuning, model conversion/hash, foreign cleanup or future grant. '
    'Fresh latest R907 retirement/registry/KFD/model/resource/CPU100C gates before stage; '
    'owner-waived FD/ports explicit. Keeper owns review, process/group/container closure, '
    'release and external verification, including native failures.')
p['owner_direction'] = p['scope']
for name in p['local_inputs']:
    if name != 'synapse-lie-server':
        p['local_inputs'][name] = str((H/name).relative_to(R))
    p['staged_sha256'][name] = sha(R/p['local_inputs'][name])
p['runner_source_sha256'] = sha(H/'window-runner.py')
(H/'plan-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2)+'\n')
preparation = dict(passed=True, GPU_used=False, admitted=False, remote_stage=False,
    original_harness_pins_identical=True, unchanged_helper_sha256={n:sha(H/n)for n in same},
    server_sha256=sha(server), normal_build_binding_sha256=sha(H/'normal-build-binding.json'),
    reference_scope=OLD.name, original_F32=True, tiled_candidate_excluded=True,
    scoped_runner_functions_changed=['validate'], future_grant=False)
(H/'preparation.json').write_text(json.dumps(preparation,indent=2)+'\n')
print(json.dumps(dict(prepared=True, original_tasks=19, thinking='on', MTP='embedded',
    original_F32=True, new_GPU_work=False, future_grant=False)))
