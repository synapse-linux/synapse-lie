# SPDX-License-Identifier: MIT
"""Bind one complete BN32 operator comparison to the qualified owned keeper."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
O = H.parent / 'r567-hc-moe-balanced-component'
P = H.parent / 'r570-hc-moe-balanced-model256k'
Q = H.parent / 'r572-q2-tile32-qualifier'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def replace(source, name, text):
    old = function(source, name)
    assert source.count(old) == 1
    return source.replace(old, text.rstrip() + '\n')


def put(name, text):
    with (H / name).open('x') as stream:
        stream.write(text)


receipt_path = R / 'docs/development/validation/qwen-q2-tile32-qualifier-2026-10-29.json'
receipt = read(receipt_path)
assert receipt['passed'] and not receipt['GPU_used']
assert read(Q / 'publication-checks.json')['receipt_sha256'] == sha(receipt_path)
for name, digest in receipt['source_sha256'].items(): assert sha(R / name) == digest, name
build, mapping = read(Q / 'fixture-result.json'), read(Q / 'map-result.json')
assert sha(R / build['fixture']['path']) == build['fixture']['sha256']
old, prior = read(O / 'window-plan.json'), read(P / 'window-plan.json')
label = 'lie-q2-tile32-20261029-r573'
for name in ('launch-window.py', 'drive-window.py', 'replay.py', 'test-freeze.py'):
    put(name, (O / name).read_text())
put('external-check.py', (O / 'external-check.py').read_text().replace(old['label'], label))
put('core-case.py', (O / 'core-case.py').read_text().replace("('parent','candidate')", "('parent','candidate','carry')"))
put('review.py', '''# SPDX-License-Identifier: MIT
"""Frozen entry to the complete-array and actual-image Q2 operator reader."""
import importlib.util
import json
from pathlib import Path
import sys
spec=importlib.util.spec_from_file_location('tile32_full_reader',Path(__file__).with_name('review-q2-tile32.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
check=module.check
if __name__=='__main__':
    root=Path(sys.argv[1]);expected=sys.argv[2]
    result=dict(passed=False,plan_sha256=expected,actual_GPU_launch_proven=False,model_inference=False,quality_assessed=False,model_performance_assessed=False)
    try:result.update(check(root,expected))
    except Exception as error:result['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))));raise SystemExit(0 if result['passed']else 1)
''')
local = dict(fixture=build['fixture']['path'], **{name: str((H / name).relative_to(R)) for name in ('core-case.py', 'review.py')})
for name in ('review-q2-tile32.py', 'q2-array-oracle.py', 'review-attention-mask-union-run.py'):
    local[name] = 'tools/qualification/' + name
images = {}
for role, row in build['images'].items():
    local['expected-' + role + '.hsaco'] = row['path']
    images[role] = dict(sha256=row['sha256'], bytes=(R / row['path']).stat().st_size)
contract = dict(operator='q2-tile32', target='gfx1151', m=2560, logical_k=640, physical_k=768,
    graph_grid=dict(matrix=[20, 'tile_count', 1], preparation=[1, 1, 1]),
    actual_arguments=dict(parent=12, candidate=12, preparation=4), images=images,
    graph_symbols=mapping['graph_symbols'], fixture_binary_sha256=build['fixture']['sha256'])
plan = copy.deepcopy(old)
for key in ('analysis_source_sha256', 'previous_registry_event', 'previous_registry_sha256', 'method_checks_sha256',
            'predecessor', 'source_has_frozen_uncommitted_qualification_updates', 'live_state_verified_for_new_scope',
            'function_symbols'):
    plan.pop(key, None)
plan.update(schema='synapse-lie.q2-tile32.v1', label=label,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    authorization=prior['authorization'], method_only_draft=True,
    predecessor_pending=prior['label'], predecessor_pending_plan_sha256=sha(P / 'window-plan.json'),
    boot_id=prior['boot_id'], registry_path=prior['registry_path'],
    model_path=prior['model_path'], model_assets=prior['model_assets'],
    operation_contract=receipt['planned_GPU'], numerical_contract=contract,
    comparison_contract=dict(arms=['selected-native48', 'private32'],
        scopes=['prepared', 'complete'], patterns=[7, 8], warmup_pairs=2, measured_pairs=6,
        repeats=8, conditioning_calls=2, all_samples_retained=True, minimum_gain_threshold=None,
        descriptor_preparation_charged_in_complete=True, model_throughput_assessed=False,
        timing_scope='captured graph GPU events; consumer-only and integer-map-plus-consumer separately; equal conditioning, alternating AB/BA; no CPU transfer/oracle time'),
    array_archive_uncompressed_bytes=receipt['planned_GPU']['array_archive_uncompressed_bytes'],
    loaded_images=images, image_role_purpose=dict(parent='selected native BN48 matrix',
        candidate='original arithmetic with BN32 matrix', carry='integer-only compact bounds to BN32 descriptor map'),
    graph_symbols=mapping['graph_symbols'], expected_image_sha256={role: row['sha256'] for role, row in images.items()},
    local_inputs=local, staged_sha256={name: sha(R / path) for name, path in local.items()},
    staged_sizes={name: (R / path).stat().st_size for name, path in local.items()},
    source_sha256=receipt['source_sha256'], build_proof_sha256=sha(Q / 'fixture-result.json'),
    prior_CPU_static_preparation_sha256=sha(receipt_path),
    hypothesis='Only Q2 down row width48 to32; original decoder, K16 WMMA and epilogue unchanged. Charge integer descriptor preparation and extra descriptors; no model speed, new quantization or occupancy claim.')
assert len(local) == 9
runner = (O / 'window-runner.py').read_text()
stage = function(runner, 'stage_bundle'); a = stage.index('    if set(expected) != '); z = stage.index(':\n', a)
runner = replace(runner, 'stage_bundle', stage[:a] + '    if set(expected) != ' + repr(set(local)) + stage[z:])
identity = read(Q / 'masked-preflight.log')
runner = replace(runner, 'validate_preflight', 'def validate_preflight(info):\n    if info != ' + repr(identity) + ':\n        raise RuntimeError("fixture identity differs")')
scope = function(runner, 'validate_scope')
node = next(n for n in ast.parse(scope).body[0].body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
expected = {key: plan[key] for key in ast.literal_eval(node.value)}
a = scope.index('    expected='); z = scope.index('\n', a)
put('window-runner.py', replace(runner, 'validate_scope', scope[:a] + '    expected=' + repr(expected) + scope[z:]))
freeze = (O / 'freeze-plan.py').read_text().replace("P = H.parent / 'r565-q2-panel-row-component'", "P = H.parent / 'r570-hc-moe-balanced-model256k'")
fn = function(freeze, 'closed_predecessor')
a = fn.index('        replay = read('); z = fn.index("    assert plan['predecessor_pending']", a)
fn = fn[:a] + '''        replay = read(P / 'independent-exact-CPU-replay.json')
        assert replay['passed'] and replay['saved_review_exactly_reproduced'] and replay['actual_CPU_replay']
        assert replay['strong_sha256'] == verified['strong_sha256']
        assert replay['plan_sha256'] == sha(P / 'window-plan.json')
        assert replay['artifact_hashes_verified'] == verified['artifact_hashes_verified'] == 148
''' + fn[z:]
put('freeze-plan.py', replace(freeze, 'closed_predecessor', fn))
tests = (O / 'test-method.py').read_text().replace("{'parent':16,'candidate':16,'extra':1}", "{'parent':12,'candidate':12,'preparation':1}")
tests = tests.replace("['review-hc-moe-balanced.py','expected-candidate.hsaco','core-case.py']", "['review-q2-tile32.py','expected-carry.hsaco','core-case.py']")
tests = tests.replace("target='review-hc-moe-next.py'", "target='q2-array-oracle.py'")
tests = tests.replace("for role in ('parent','candidate'):", "for role in ('parent','candidate','carry'):")
put('test-method.py', tests)
collector = (O / 'collect.py').read_text()
a = collector.index("assert saved['exact_parent_array_pairs']"); z = collector.index("for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name", a)
collector = collector[:a] + '''assert saved['full_array_pairs']==48 and saved['encoded_FP64_witnesses']==1536
assert saved['actual_graph_nodes']==11 and saved['actual_graph_arguments']==108
assert len(saved['loaded_images'])==3 and len(saved['timing'])==4
assert all(len(row['samples'])==8 for row in saved['timing'].values())
''' + collector[z:]
put('collect.py', collector)
for key, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'), ('local_driver_sha256', 'drive-window.py')]:
    plan[key] = sha(H / name)
put('method-draft.json', json.dumps(plan, sort_keys=True, indent=2) + '\n')
print(json.dumps(dict(prepared=True, staged_files=len(local), GPU_started=False, SSH_used=False)))
