# SPDX-License-Identifier: MIT
"""Bind CPU report controls and preserve exact active experiment inputs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
read = lambda path: json.loads(path.read_bytes())
sources = ('mini_verifier_evidence.py','test-mini-verifier-evidence.py',
           'mini_thinking_comparison.py','test-mini-thinking-comparison.py')
inputs = {str(Path('tools/qualification')/name):sha(ROOT/'tools/qualification'/name) for name in sources}
thermal = {}
for name in ('verifier-evidence-controls-thermal','verifier-qualified-comparison-controls-thermal',
             'verifier-original-collection-thermal','verifier-live-classification-thermal'):
    result = read(HOME/name/'result.json')
    assert result['exit_code'] == result['child_exit_code'] == 0
    thermal[name] = result
    for file in ('plan.json','result.json','command.log'):
        path = HOME/name/file
        assert path.is_file() and path.stat().st_size < 200000
        inputs[str(path.relative_to(ROOT))] = sha(path)
runtime = {}
for label in ('halo-q2-mini-nothink-mtp-20261108-r893', HOME.name):
    directory = HOME.parent/label
    pins = read(directory/'host-controls.json')['source_sha256']
    assert all(sha(directory/name) == pin for name,pin in pins.items())
    runtime[label] = dict(all_source_pins_match=True, source_count=len(pins),
        start_controller_sha256=sha(directory/'start-when-ready.py'))
for name,pin in {'mini_continuation_retirement.py':'a87a1ec35d05f6a72191684adc2719c8be2856f3e28d0173a968a1df6a5a12af',
                 'mini_executor_outcomes.py':'9b829ad3bfc27bf63f593b5909d4daf67c29af7e1a20f20f6413842f9a95eb2a'}.items():
    assert sha(ROOT/'tools/qualification'/name) == pin
    runtime[name] = pin
name = 'tools/qualification/mini_thinking_comparison.py'
base = subprocess.run(['git','show','HEAD:'+name],cwd=ROOT,capture_output=True,check=True).stdout
functions = lambda raw: {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body
                        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
old,new = functions(base),functions((ROOT/name).read_bytes())
for key in ('same_scored_setup','prepared_on'):
    assert old[key] == new[key]
replay = read(HOME/'original-collected-verifier-replay.json')
assert replay['incomplete_comparison_actual_exit_code'] == 75
assert replay['original_reward_zero_timeout_preserved'] is True
live = read(HOME/'original-live-verifier-replay.json')
assert live['actual_exit_code'] == 0
assert live['classifier_source_sha256'] == sha(ROOT/'tools/qualification/mini_verifier_evidence.py')
rows = live['observation']['tasks']
assert sum(r['classification']=='VERIFIER_BOOTSTRAP_HTTP_503' for r in rows) == 4
assert next(r for r in rows if r['task']=='extract-elf')['native_CTRF_summary'] == dict(
    tests=2,passed=1,failed=1,skipped=0,pending=0,other=0)
for name in ('original-collected-verifier-replay.json','original-live-verifier-replay.json',
             'qualify-verifier-original-collection.py','inspect-live-verifier-classification.py'):
    inputs[str((HOME/name).relative_to(ROOT))] = sha(HOME/name)
record = dict(schema='lie.original-mini-verifier-report-delivery.v1',
    source_and_evidence_sha256=inputs,actual_thermal_commands=thermal,
    active_runtime_inputs=runtime,unchanged_comparison_guard_functions=['same_scored_setup','prepared_on'],
    original_reward_zero_timeout_preserved=True,actual_bootstrap_failures=4,
    actual_ELF_tests=2,actual_ELF_failed_tests=1,raw_native_scores_rewritten=False,
    inference_or_harness_changed=False,new_model_request=False,new_GPU_work=False,
    complete_thinking_comparison=False,quality_promoted=False,future_grant=False)
with (HOME/'verifier-report-delivery.json').open('x') as stream:
    json.dump(record,stream,indent=2);stream.write('\n')
print(json.dumps(dict(actual_command_exits=[r['exit_code'] for r in thermal.values()],
    runtime_scope_sources_preserved=sum(r['source_count'] for r in runtime.values() if isinstance(r,dict)),
    actual_bootstrap_failures=4,native_rewards_rewritten=False,new_GPU_work=False)))
