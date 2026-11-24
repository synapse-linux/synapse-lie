# SPDX-License-Identifier: MIT
"""Extend the actual R652 model comparison without changing its executable."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r652-ssm-grid4-fixed-model8k';F=E/'r647-hc-up-panel-model256k'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def source(name):
    path=O/name
    if path.exists():return path.read_text()
    q=read(path.with_name(path.name+'.raw.json'));raw=q['utf8'].encode()
    assert hashlib.sha256(raw).hexdigest()==q['sha256'];return raw.decode()
def function(s,name,replacement):
    node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=s.splitlines(True);return ''.join(lines[:node.lineno-1])+replacement.rstrip()+'\n'+''.join(lines[node.end_lineno:])
assert not (H/'method-draft.json').exists()
p=read(O/'window-plan.json');oldlabel=p['label'];oldschema=p['schema']
assert read(O/'publication-verification.json')['passed'] and read(O/'decision.json')['retain_for_full_context']
assert read(O/'independent-exact-CPU-replay.json')['saved_artifact_hashes_reverified_after_replay']
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n],n
for n,want in p['source_sha256'].items():assert sha(R/n)==want,n
full=read(F/'window-plan.json');ref=read(F/'reference-frontiers.json')
assert read(F/'publication-verification.json')['passed'] and read(F/'independent-exact-CPU-replay.json')['passed']
fr=F/full['label'];strong=read(fr/'strong-closure.json')
assert sha(fr/'reference-frontiers.json')==strong['artifact_hashes']['reference-frontiers.json']==sha(F/'reference-frontiers.json')
assert p['staged_sha256']['tokens.json']==full['staged_sha256']['tokens.json']
short=read(O/'reference-frontiers.json')
assert [x['native_output_ids'] for x in ref['points'][:4]]==[x['native_output_ids'] for x in short['points']]
assert [x['context'] for x in ref['points']]==list(range(2048,262145,2048))
assert all(len(x['native_output_ids'])==128 for x in ref['points'])
label='lie-ssm-grid4-fixed-model256k-20261031-r653';schema='synapse-lie.ssm-grid4-fixed-model256k.v1'
for s in p['case_specs']:
    s['maximum']=262144
    if s['profiled']:s['start']=262144;s['name']=s['name'].replace('8192','262144')
p.update(label=label,schema=schema,method_only_draft=True,binary_or_kernel_rebuilt=False,
    depths=list(range(2048,262145,2048)),walk_ctx_max=262144,profile_depths=[262144],
    cases=[s['name'] for s in p['case_specs']],expected_rows_by_point=[2048]*128,
    case_seconds={s['name']:900 if s['profiled'] else 1500 for s in p['case_specs']},
    per_command_seconds=1500,whole_seconds=12000,review_seconds=600,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    hypothesis='Qualify the current fixed-four SSM block traversal through all128physical context frontiers;preserve normal HC,all order signs and native fallbacks without fitting a context cutoff.',
    isolation='Exact R652 captured bench executable/path and numerical objects OFF/ON;two256K/TG1diagnostic profiles,two full256K warmups,four2K..256K ABBA walks,PP2048/chunk2048/TG128,C1AR,noMTP,RAM0/liveOFF/SSD0,capacity262273/Yarn2.',
    qualification='R651 complete arrays/FP64/graphs and R652actual shared-model numerics/selection/images/148hashes/exact replay;require all768full output streams and128physical prefixes here,no historical timing reuse.',
    base_acceptance_receipt='docs/development/validation/qwen-ssm-grid4-fixed-model8k-r652-2026-10-31.json',
    prior_short_model_qualification=dict(receipt_sha256=sha(R/'docs/development/validation/qwen-ssm-grid4-fixed-model8k-r652-2026-10-31.json'),
        PP_delta_percent=read(O/'result.json')['aggregate']['PP']['delta_percent'],all8_PP_pairs_positive=True,
        both_PP_orders_positive=True,ordinary_AR_unchanged_dispatch_guard=True,strict_AR_noninferiority_proven=False),
    predecessor_pending=oldlabel,predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    reference_output_contract='All128retained full greedy output-ID vectors;first4matchR652,current control warmup independently establishes all128andall other arms must match;no reference timing reused.')
p['expected_identity'].update(ctx_max=262144,frontier_count=128)
for k in ['input','job','sample','walk_point']:p['expected_event_counts'][k]=128
for k in ['predecessor','previous_registry_event','previous_registry_sha256','method_checks_sha256','analysis_source_sha256',
          'predecessor_local_metadata_reverified','predecessor_remote_raw_archive_replay_receipt_sha256']:p.pop(k,None)
specbody='def expected_specs():\n return '+repr(p['case_specs'])
names=['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py',
    'created-storage.json','binding.json','launch-window.py','drive-window.py','replay.py','collect.py','external-check.py','observe.py','window-runner.py']
for name in names:
    s=source(name).replace(oldlabel,label).replace(oldschema,schema)
    if name in ['review.py','window-runner.py']:s=function(s,'expected_specs',specbody)
    if name=='review.py':
        s=s.replace('range(2048,8193,2048)','range(2048,262145,2048)').replace("p['profile_depths']==[8192]","p['profile_depths']==[262144]")
        s=s.replace('actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8',
            'actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256')
        s=s.replace("assert profiles[0]['output_ids']==profiles[1]['output_ids']", "assert profiles[0]['output_ids']==profiles[1]['output_ids']\n for profile in profiles:assert profile['output_ids']==runs[0]['points'][-1]['native_output_ids'][:1]")
    if name=='profile-review.py':
        s=s.replace('==8192','==262144').replace('len(chunks)==4','len(chunks)==128')
        s=s.replace('actual_prefill_chunks=4','actual_prefill_chunks=128').replace('dict(depth=8192,','dict(depth=262144,')
    (H/name).write_text(s)
(H/'reference-frontiers.json').write_bytes((F/'reference-frontiers.json').read_bytes())
for n in p['local_inputs']:
    if n not in ['tokens.json','qwen-control','qwen-candidate','expected-parent.hsaco','expected-candidate.hsaco']:
        p['local_inputs'][n]=str((H/n).relative_to(R))
p.update(staged_sha256={n:sha(R/path) for n,path in p['local_inputs'].items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in p['local_inputs'].items()})
runner=(H/'window-runner.py').read_text();node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef) and n.name=='validate_scope')
fixednode=next(n for n in node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fixed' for t in n.targets))
keys=set(ast.literal_eval(fixednode.value))|{'prior_short_model_qualification','binary_or_kernel_rebuilt','reference_output_contract'}
lines=runner.splitlines(True);lines[fixednode.lineno-1:fixednode.end_lineno]=['    fixed = '+repr({k:p[k] for k in sorted(keys)})+'\n']
(H/'window-runner.py').write_text(''.join(lines))
for k,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[k]=sha(H/n)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
s=source('test-method.py').replace("OLD=E/'r622-ssm-lds-colour-model8k'","OLD=E/'r652-ssm-grid4-fixed-model8k'")
s=s.replace("assert p['review_seconds']==300","assert p['review_seconds']==600")
s=s.replace("q['case_specs'][7].__setitem__('maximum',16384)","q['case_specs'][7].__setitem__('maximum',8192)")
s=s.replace('ctx_start=8192,ctx_max=8192','ctx_start=262144,ctx_max=262144').replace('tokens[:8192]','tokens[:262144]')
s=s.replace('prompt_tokens=8192,prefill_tokens=8192','prompt_tokens=262144,prefill_tokens=262144')
s=s.replace("result['actual_original_model_frontiers']==26","result['actual_original_model_frontiers']==770")
(H/'test-method.py').write_text(s)
print(json.dumps(dict(prepared=True,GPU_work=False,binary_or_kernel_rebuilt=False,frontiers=128,profile_SSM_calls=4608,profile_HC_calls=12032,cases=p['cases'])))
