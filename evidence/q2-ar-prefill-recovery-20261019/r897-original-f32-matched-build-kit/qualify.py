# SPDX-License-Identifier: MIT
"""Check the actual new source capsule and scope guards on CPU, without admission."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent / 'r894-ssm-weight-stream-build-kit'
F = R / 'evidence/q2-original-f32-stacks-host-20261108-r896'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def functions(path):
    return {n.name: ast.dump(n) for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef)}


assert not (H / 'masked-build-method-checks.json').exists()
preparation = read(H / 'preparation.json')
for name, pin in preparation['source_sha256'].items():
    assert sha(H / name) == pin, name
preserved = {}
for name in ('launch-build.py', 'drive-build.py', 'collect-build.py',
             'external-build-check.py', 'safe-extraction.py'):
    assert functions(H / name) == functions(OLD / name), name
    preserved[name] = sorted(functions(H / name))
case = load('actual_f32_build_case', H / 'build-case.py')
for name in ('safe_name', 'unpack'):
    assert functions(H / 'build-case.py')[name] == functions(OLD / 'build-case.py')[name]
controller = load('actual_f32_controller', H / 'build-controller.py')
assert controller.HELPER_SOURCE == load('old_masked_controller', OLD / 'build-controller.py').HELPER_SOURCE
manifest = read(H / 'workspace-inputs.json')
local = H / 'capsule-validation'
local.mkdir()
workspace = local / 'workspace'
case.unpack(H / 'workspace.tar.gz', manifest, workspace)
sys.path.insert(0, str(workspace / 'tools/qualification'))
import qwen_f32_stack_build as builder
import qwen_f32_stack_build_review as reviewer
contract = builder.inputs(workspace)
client, recipe = read(workspace / 'client-recipe.json'), read(workspace / 'loader-recipes.json')
assert client['fixture_source_sha256'] == sha(workspace / 'tools/qualification/qwen_f32_stack_gpu.c')
assert client['oracle_source_sha256'] == sha(workspace / 'tools/qualification/qwen_f32_stack_oracle.h')
assert all(sha(workspace / n) == pin['sha256'] for n, pin in manifest.items())
assert len(contract['expected_model_image_sha256']) == 39
assert len(contract['expected_fixture_image_sha256']) == 6
routes = reviewer.expected_commands(recipe, client, workspace)
assert len(routes) == 254
live = read(F / 'fresh-build-inputs-read.json')
assert live['actual_exit_code'] == 0 and live['observation']['passed']
prior = read(F / 'actual-mini-predecessor.json')
p = dict(schema='synapse-lie.original-f32-matched-build.v1', label=controller.LABEL,
    lease_policy='owner-waived-five-fds', leases=[], ports=[], GPU_masked=True,
    model_inference=False, model_payload_access=False, remote_installation=False,
    normal_artifact_promoted=False, future_grant=False, cpu_limit_mc=100000,
    build_seconds=2700, review_seconds=600, whole_seconds=3600,
    min_memory_available_kib=8 * 1024**2, runtime_min_memory_available_kib=4 * 1024**2,
    min_disk_free_bytes=8 * 1024**3, boot_id=prior['boot_id'], registry_path=prior['registry_path'],
    model_assets=prior['model_assets'], previous_registry_event=prior['registry_tail'],
    previous_registry_sha256=live['observation']['previous_registry_sha256'],
    predecessor={k: prior[k] for k in ('label', 'plan_sha256', 'strong_sha256', 'release_sha256',
        'original_operational_passed', 'original_tasks', 'reward_one', 'native_exceptions')},
    actual_predecessor_read_sha256=sha(F / 'actual-mini-predecessor.json'),
    actual_build_input_read_sha256=sha(F / 'fresh-build-inputs-read.json'),
    numerical_contract=dict(host_CPP20_translations=2, C17_numerical_client_translations=1,
        model_clients_linked=6, numerical_clients_linked=1, new_numerical_GPU_translations=0,
        original_F32_weight_values_preserved_in_candidate=True,
        actual_GPU_numerics_or_model_quality_qualified=False),
    installed_files=[dict(path=name, bytes=row['bytes'], sha256=row['sha256'])
                     for name, row in sorted(live['observation']['observed_files'].items())],
    local_inputs={n: str((H / n).relative_to(R)) for n in controller.STAGED},
    staged_sha256={n: sha(H / n) for n in controller.STAGED},
    staged_sizes={n: (H / n).stat().st_size for n in controller.STAGED},
    runner_source_sha256=sha(H / 'build-controller.py'),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    authorization='Standing direct owner authorization for .157 optimization qualification; '
        'CPU100C, owner-waived leases/ports. This fixture is not a frozen scope or admission. '
        'A later fresh registry/boot/KFD/model/resource/SDK barrier remains required. '
        'Only two matched host-loader translations, six model-client links and one C17 '
        'numerical-client translation/link, all GPU-masked. No model payload access or '
        'GPU execution, dependency installation, tuning, deployment or foreign cleanup. '
        'No quality/performance promotion or future grant.',
    test_fixture_only_not_admission=True)
controller.validate(p)
refusals = []
for field, value in [('schema', 'synapse-lie.ssm-weight-stream-build.v1'), ('GPU_masked', False),
                     ('model_inference', True), ('model_payload_access', True),
                     ('future_grant', True), ('leases', ['unexpected']),
                     ('ports', [8000]), ('cpu_limit_mc', 110000),
                     ('label', 'obsolete-scope'), ('installed_files', p['installed_files'][:-1])]:
    changed = copy.deepcopy(p);changed[field] = value
    try:
        controller.validate(changed)
    except (AssertionError, ValueError):
        refusals.append(field)
    else:
        raise AssertionError('Invalid scope accepted: ' + field)
assert len(refusals) == 10
missing_admission_refused = False
try:
    builder.require_admission(workspace)
except (ValueError, FileNotFoundError):
    missing_admission_refused = True
assert missing_admission_refused
with (H / 'validation-fixture.json').open('x') as out:
    json.dump(p, out, indent=2);out.write('\n')
source_names = sorted(preparation['source_sha256']) + ['qualify.py', 'preparation.json',
    'validation-fixture.json', 'workspace-inputs.json', 'workspace.tar.gz']
record = dict(passed=True, CPU_only=True, new_GPU_work=False, future_grant=False,
    actual_capsule_members_verified=len(manifest), actual_contract_sources_verified=True,
    immutable_recipes_and_original_F32_source_verified=True,
    fixture_and_oracle_source_recipe_pins_verified=True,
    unchanged_owned_lifecycle_functions=18, exact_reused_function_ASTs=preserved,
    new_scope_mutations_refused=refusals, missing_admission_refused=missing_admission_refused,
    expected_actual_build_commands=len(routes), actual_target_build=False,
    scope_frozen=False, admitted=False, numerical_or_quality_or_performance_qualified=False,
    source_sha256={n: sha(H / n) for n in source_names})
with (H / 'masked-build-method-checks.json').open('x') as out:
    json.dump(record, out, indent=2);out.write('\n')
print(json.dumps({k: v for k, v in record.items() if k not in ('source_sha256', 'exact_reused_function_ASTs')}))
