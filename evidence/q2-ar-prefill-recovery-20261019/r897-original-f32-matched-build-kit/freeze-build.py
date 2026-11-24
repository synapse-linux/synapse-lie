# SPDX-License-Identifier: MIT
"""Freeze one masked matched build after actual Mini retirement and fresh live checks."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
F = R / 'evidence/q2-original-f32-stacks-host-20261108-r896'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


assert not (H / 'masked-build-plan.json').exists(), 'Never refreeze or restart an existing scope'
checks = read(H / 'masked-build-method-checks.json')
assert checks['passed'] and checks['CPU_only'] and checks['new_GPU_work'] is False
assert len(checks['new_scope_mutations_refused']) == 10 and checks['missing_admission_refused']
for name, pin in checks['source_sha256'].items():
    assert sha(H / name) == pin, name
prior = read(F / 'actual-mini-predecessor.json')
assert sha(F / 'actual-mini-predecessor.json') == 'dc423c5f42fe1bf8dc7e6c936cce989e3712998dcab0bab7b5439dd7dad14430'
retirement = read(F / 'actual-mini-retirement-thermal/result.json')
assert retirement['child_exit_code'] == retirement['exit_code'] == 0
assert prior['original_tasks'] == 19 and prior['reward_one'] == 18
assert prior['native_failures_preserved'] and not prior['quality_promoted']
assert sha(R / 'evidence/halo-q2-mini-thinking-mtp-20261108-r895/thinking-off-vs-on.json') == prior['final_comparison_sha256']
assert prior['final_comparison_sha256'] == '226c8474379e4673295fdd87a09221c3dd4b619316610d2ca59f3faf206d6765'
live = read(F / 'fresh-build-inputs-read.json')
assert live['actual_exit_code'] == 0 and live['observation']['passed'] and not live['observation']['errors']
p = read(H / 'validation-fixture.json')
assert p.pop('test_fixture_only_not_admission') is True
assert p['actual_predecessor_read_sha256'] == sha(F / 'actual-mini-predecessor.json')
assert p['actual_build_input_read_sha256'] == sha(F / 'fresh-build-inputs-read.json')
assert p['previous_registry_event'] == prior['registry_tail']
controller = load('frozen_original_F32_build_controller', H / 'build-controller.py')
controller.validate(p)
tree = ast.parse(controller.HELPER_SOURCE)
names = ('digest', 'sha_file', 'stat', 'kfd', 'group_members', 'thermal', 'precheck')
parts = {n.name: ast.get_source_segment(controller.HELPER_SOURCE, n) for n in tree.body
         if isinstance(n, ast.FunctionDef) and n.name in names}
assert set(parts) == set(names)
source = 'import hashlib,json,shutil\nfrom pathlib import Path\n'
source += '\n\n'.join(parts[n] for n in names)
source += '\np=' + repr(p) + '\nPRIOR=' + repr(prior) + '\nOBSERVED=' + repr(live['observation']['observed_files']) + '\n'
source += r'''
base=Path(PRIOR['remote_root'])
for name,pin in PRIOR['local_terminal_receipt_sha256'].items():assert sha_file(base/name)==pin,name
assert sha_file(base/'strong-closure.json')==PRIOR['strong_sha256']
assert sha_file(base/'release.json')==PRIOR['release_sha256']
def absent(pid,start):
 try:fields=Path('/proc',str(pid),'stat').read_text().rsplit(') ',1)[1].split()
 except (FileNotFoundError,ProcessLookupError):return
 assert int(fields[19])!=start,'Original identity is not retired'
absent(PRIOR['supervisor_pid'],PRIOR['supervisor_start_ticks'])
for row in PRIOR['owned_identities']:
 absent(row['pid'],row['start_ticks'])
 assert not group_members(row['process_group'])
before=precheck(p)
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
for name,row in OBSERVED.items():
 actual=stat(name)
 assert actual=={k:row[k]for k in('device','inode','bytes','mtime_ns','ctime_ns')},name
 assert str(Path(name).resolve())==row['resolved_path'],name
free=shutil.disk_usage(Path(PRIOR['remote_root']).parent).free
assert free>=p['min_disk_free_bytes']
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),
 registry_tail=PRIOR['registry_tail'],all_fresh_input_metadata_still_equal=True,
 full_input_SHA_recheck_mandatory_in_keeper=True,original_keeper_and_groups_retired=True,
 model_metadata_unchanged=True,KFD_empty=True,disk_free_bytes=free,
 temperatures=thermal(p['cpu_limit_mc']),remote_stage=False,admitted=False,GPU_used=False,future_grant=False)))
'''
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=55)
for suffix, raw in [('stdout', result.stdout), ('stderr', result.stderr)]:
    with (H / ('freeze-live.' + suffix)).open('xb') as target:
        target.write(raw)
with (H / 'freeze-live.json').open('x') as target:
    json.dump(dict(actual_exit_code=result.returncode, read_only=True,
        source_sha256=sha(Path(__file__)), remote_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        admitted=False, remote_stage=False, GPU_used=False, future_grant=False), target, indent=2)
    target.write('\n')
assert result.returncode == 0, result.stderr.decode(errors='replace')
fresh = json.loads(result.stdout)
assert fresh['passed'] and fresh['registry_tail'] == prior['registry_tail']
p['previous_registry_sha256'] = fresh['previous_registry_sha256']
p['source_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p['authorization'] = ('Standing direct owner authorization for .157 optimization qualification, '
    'CPU100C and owner-waived leases/ports. One bounded GPU-masked matched parent/original-F32 '
    'host-loader build after actual full thinking Mini retirement and final OFF/ON report. '
    'Two C++20 host translations, six model-client links and one C17 numerical-client '
    'translation/link; all 39 model/6 fixture numerical images retained exactly. '
    'Full input SHA checks repeat before stage and after build. No GPU execution, model '
    'payload access/hash/conversion, numerical GPU compilation, dependency installation, '
    'tuning, deployment, service or foreign cleanup. No quality/default promotion or future grant.')
p['local_freeze_validation'] = {n: sha(H / n) for n in ('freeze-build.py', 'preparation.json',
    'masked-build-method-checks.json', 'qualify.py', 'validation-fixture.json')}
controller.validate(p)
with (H / 'verified-predecessor.json').open('xb') as target:
    target.write((F / 'actual-mini-predecessor.json').read_bytes())
with (H / 'masked-build-plan.json').open('x') as target:
    json.dump(p, target, sort_keys=True, indent=2);target.write('\n')
with (H / 'masked-build-plan.sha256').open('x') as target:
    target.write(sha(H / 'masked-build-plan.json') + '\n')
names = ['masked-build-plan.json', 'masked-build-plan.sha256', 'build-controller.py',
    'owned-build-helpers.py', 'build-case.py', 'build-review.py', 'launch-build.py',
    'drive-build.py', 'external-build-check.py', 'collect-build.py', 'safe-extraction.py']
with (H / 'launcher-inputs.json').open('x') as target:
    json.dump({n: sha(H / n) for n in names}, target, indent=2);target.write('\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
    predecessor_label=prior['label'], full_input_SHA_recheck_mandatory_in_keeper=True,
    admitted=False, remote_stage=False, new_GPU_work=False, future_grant=False)))
