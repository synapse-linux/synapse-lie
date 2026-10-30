# SPDX-License-Identifier: MIT
"""Extend the qualified short same-binary method to every2K frontier through256K."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r622-ssm-lds-colour-model8k'
L = E / 'r612-ssm-tap-cache-model256k'
read = lambda path: json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source(name):
    path = O / name
    if path.exists():
        return path.read_bytes()
    record = read(path.with_name(path.name + '.raw.json'))
    data = base64.b64decode(record.get('data',record.get('base64')))
    assert hashlib.sha256(data).hexdigest() == record['sha256']
    return data


def replace_function(text, name, body):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    rows = text.splitlines(keepends=True)
    return ''.join(rows[:node.lineno-1]) + body.rstrip() + '\n' + ''.join(rows[node.end_lineno:])


assert not (H / 'method-draft.json').exists()
p = read(O / 'window-plan.json')
verified = read(O / 'verification.json')
assert verified['passed'] and verified['external_passed']
assert read(O / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert read(O / 'decision.json')['model_PP_benefit_consistent_across_order_pairs'] and read(O / 'decision.json')['aggregate_positive_retained']
for name, digest in p['analysis_source_sha256'].items():
    assert hashlib.sha256(source(Path(name).name)).hexdigest() == digest, name
for name, digest in p['source_sha256'].items():
    assert sha(R / name) == digest, name
for name, path in p['local_inputs'].items():
    assert sha(R / path) == p['staged_sha256'][name], name
for name in ['core-case.py', 'walk-review.py', 'storage-inspect.py', 'window_progress.py',
             'created-storage.json', 'launch-window.py', 'drive-window.py', 'replay.py', 'collect.py', 'observe.py']:
    (H / name).write_bytes(source(name))
old_label = p['label']
specs = p['case_specs']
for spec in specs:
    spec['maximum'] = 262144
    if spec['profiled']:
        spec['name'] = spec['name'].replace('8192', '262144')
        spec['start'] = 262144
review = source('review.py').decode()
review = replace_function(review, 'expected_specs', 'def expected_specs():\n return ' + repr(specs))
review = review.replace('range(2048,8193,2048)', 'range(2048,262145,2048)')
review = review.replace("p['profile_depths']==[8192]", "p['profile_depths']==[262144]")
review = review.replace('synapse-lie.ssm-lds-colour-model8k.v1', 'synapse-lie.ssm-lds-colour-model256k.v1')
review = review.replace('actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8,',
                        'actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256,')
review = review.replace("assert profiles[0]['output_ids']==profiles[1]['output_ids']", "assert profiles[0]['output_ids']==profiles[1]['output_ids']\n for profile in profiles:assert profile['output_ids']==runs[0]['points'][-1]['native_output_ids'][:1]")
(H / 'review.py').write_text(review)
profile = source('profile-review.py').decode()
profile = profile.replace('==8192', '==262144').replace('len(chunks)==4', 'len(chunks)==128')
profile = profile.replace('actual_prefill_chunks=4', 'actual_prefill_chunks=128').replace('dict(depth=8192,', 'dict(depth=262144,')
(H / 'profile-review.py').write_text(profile)

# R612's actual full control uses the selected R584 native SSM address body.
# Only its complete greedy output IDs are reference data; no timing is reused.
lp = read(L / 'window-plan.json')
lr = L / lp['label']
ls = read(lr / 'strong-closure.json')
case = lr / '2-control-warmup-case-review.json'
assert ls['passed'] and ls['independent_review_exit_code'] == 0
assert sha(case) == ls['artifact_hashes'][case.name]
assert p['local_inputs']['tokens.json'] == lp['local_inputs']['tokens.json']
assert p['staged_sha256']['tokens.json'] == lp['staged_sha256']['tokens.json']
points = read(case)['points']
assert [x['context'] for x in points] == list(range(2048, 262145, 2048))
assert all(len(x['native_output_ids']) == 128 for x in points)
reference = dict(source_run=lp['label'], source_role='R612 control warmup: selected R584 native SSM arithmetic;all128 prefixes/full128 greedy outputs,not historical timings',
    source_strong_sha256=sha(lr/'strong-closure.json'), source_case_review_sha256=sha(case), timings_reused=False,
    points=[dict(context=x['context'], native_output_ids=x['native_output_ids']) for x in points])
(H / 'reference-frontiers.json').write_text(json.dumps(reference, indent=2) + '\n')
binding = read(O / 'binding.json')
(H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
for key in ['predecessor', 'analysis_source_sha256', 'method_checks_sha256']:
    p.pop(key, None)
p.update(label='lie-ssm-lds-colour-model256k-20261030-r623', schema='synapse-lie.ssm-lds-colour-model256k.v1',
    depths=list(range(2048,262145,2048)), walk_ctx_max=262144, profile_depths=[262144],
    case_specs=specs,cases=[s['name']for s in specs],
    case_seconds={s['name']:900 if s['profiled'] else 1500 for s in specs},
    per_command_seconds=1500, whole_seconds=12000, review_seconds=300,
    expected_rows_by_point=[2048]*128,method_only_draft=True,binary_or_kernel_rebuilt=False,
    predecessor_pending=old_label,predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    base_acceptance_receipt='docs/development/validation/qwen-ssm-lds-colour-model8k-2026-10-30.json',
    prior_short_model_qualification=dict(receipt='docs/development/validation/qwen-ssm-lds-colour-model8k-2026-10-30.json',
        sha256=sha(R/'docs/development/validation/qwen-ssm-lds-colour-model8k-2026-10-30.json'),
        small_PP_positive_retained=True,strict_AR_noninferiority_proven=False),
    hypothesis='Qualify the retained K32-dependent SSM LDS-colour prefill candidate across all128context frontiers through256K, including complete outputs and unchanged AR guard; no fitted cutoff, minimum gain floor or MTP.',
    isolation='Same existing R622 captured bench binary/path OFF/ON,original physical corpus,PP2048/chunk2048/TG128,C1AR,RAM0/liveOFF/SSD0,capacity262273. Two256K/TG1diagnostic profiles,two process warmups,four full2K..256K ABBA walks;no default change.',
    qualification='R621 full numerical/FP64/coefficient-lifetime/graph/image with preserved frozen failure and corrected CPU replay;R622 shared C17/products and actual8Kmodel launch/outputs/148hashes/exact replay. This separate long scope proves all128frontiers without reusing historical performance.',
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
p['expected_identity'].update(ctx_max=262144,frontier_count=128)
for key in ['input','job','sample','walk_point']:
    p['expected_event_counts'][key]=128
for name in p['local_inputs']:
    if name not in ['tokens.json','qwen-control','qwen-candidate','expected-parent.hsaco','expected-candidate.hsaco']:
        p['local_inputs'][name]=str((H/name).relative_to(R))
p['staged_sha256']={name:sha(R/path)for name,path in p['local_inputs'].items()}
p['staged_sizes']={name:(R/path).stat().st_size for name,path in p['local_inputs'].items()}
runner=source('window-runner.py').decode()
runner=replace_function(runner,'expected_specs','def expected_specs():\n return '+repr(specs))
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=next(ast.literal_eval(x.value)for x in node.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in x.targets))
fixed={k:p[k]for k in fixed}
fixed['prior_short_model_qualification']=p['prior_short_model_qualification']
text=''.join(runner.splitlines(keepends=True)[node.lineno-1:node.end_lineno]);lines=text.splitlines()
lines[next(i for i,s in enumerate(lines)if s.strip().startswith('fixed = '))]='    fixed = '+repr(fixed)
runner=replace_function(runner,'validate_scope','\n'.join(lines))
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text(source('external-check.py').decode().replace(old_label,p['label']))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                 ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:
    p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
test=source('test-method.py').decode()
test=test.replace("OLD=E/'r600-output-q8-address-model8k'", "OLD=E/'r622-ssm-lds-colour-model8k'")
test=test.replace("q['case_specs'][7].__setitem__('maximum',16384)","q['case_specs'][7].__setitem__('maximum',8192)")
test=test.replace('ctx_start=8192,ctx_max=8192','ctx_start=262144,ctx_max=262144')
test=test.replace('tokens[:8192]','tokens[:262144]')
test=test.replace('prompt_tokens=8192,prefill_tokens=8192','prompt_tokens=262144,prefill_tokens=262144')
test=test.replace("result['actual_original_model_frontiers']==26", "result['actual_original_model_frontiers']==770")
(H/'test-method.py').write_text(test)
print(json.dumps(dict(prepared=True,GPU_started=False,admitted=False,frontiers=128,
    same_binary=True,source_frontier_IDs_verified=True,historical_timings_reused=False,cases=p['cases'])))
