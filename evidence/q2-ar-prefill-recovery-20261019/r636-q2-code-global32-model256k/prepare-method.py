# SPDX-License-Identifier: MIT
"""Extend the qualified same-binary Q2 screen to all128 canonical frontiers."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r635-q2-code-global32-model8k';L=E/'r623-ssm-lds-colour-model256k'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(source,name,body):
 n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name);lines=source.splitlines(True)
 return ''.join(lines[:n.lineno-1])+body.rstrip()+'\n'+''.join(lines[n.end_lineno:])
assert not (H/'method-draft.json').exists()
p=read(O/'window-plan.json');v=read(O/'verification.json');result=read(O/'result.json')
assert v['passed']and v['external_passed']and result['decision']['retain_small_positive_for_full_context_qualification']
assert all(x['PP_delta_percent']>0 for x in result['pairs'])
assert read(O/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
for n,f in p['local_inputs'].items():assert sha(R/f)==p['staged_sha256'][n],n
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','binding.json','window-runner.py','launch-window.py','drive-window.py','collect.py','replay.py','external-check.py']:
 (H/name).write_bytes((O/name).read_bytes())
oldlabel=p['label'];label='lie-q2-code-global32-model256k-20261030-r636';oldschema=p['schema'];schema='synapse-lie.q2-code-global32-model256k.v1'
specs=p['case_specs']
for s in specs:
 s['maximum']=262144
 if s['profiled']:s['start']=262144;s['name']=s['name'].replace('8192','262144')
long=read(L/'window-plan.json');longroot=L/long['label'];strong=read(longroot/'strong-closure.json');reference=L/'reference-frontiers.json'
assert strong['passed']and strong['independent_review_exit_code']==0
assert sha(reference)==strong['artifact_hashes']['reference-frontiers.json']
assert long['staged_sha256']['tokens.json']==p['staged_sha256']['tokens.json']
saved=read(reference);assert [x['context']for x in saved['points']]==list(range(2048,262145,2048))
assert all(len(x['native_output_ids'])==128 for x in saved['points'])
# Reuse only exact ID data, never historical performance. The current normal
# SSM numerical body/metadata is the previously qualified layout, unchanged.
(H/'reference-frontiers.json').write_bytes(reference.read_bytes())
p.update(label=label,schema=schema,method_only_draft=True,depths=list(range(2048,262145,2048)),walk_ctx_max=262144,profile_depths=[262144],
 case_specs=specs,cases=[s['name']for s in specs],case_seconds={s['name']:900 if s['profiled'] else 1500 for s in specs},per_command_seconds=1500,whole_seconds=12000,review_seconds=300,
 expected_rows_by_point=[2048]*128,expected_reader_owned_bytes=long['expected_reader_owned_bytes'],expected_q2_dispatch_counts={'Q2_down_per_chunk':48,'chunks_per_profile':128,'Q2_down_per_profile':6144},
 binary_or_kernel_rebuilt=False,predecessor_pending=oldlabel,predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
 base_acceptance_receipt='docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json',
 prior_short_model_qualification={'receipt':'docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json','sha256':sha(R/'docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json'),'small_PP_positive_in_both_orders_retained':True,'all_context_noninferiority_proven':False},
 hypothesis='Qualify original-Q2 global32 code addressing across all128canonical frontiers through256K,including complete outputs,actual phase/module identity and unchanged ordinary AR guard. Retain small gains and all opposing results;no fitted cutoff or gain floor.',
 isolation='Same existing R632 captured bench binary/path OFF/ON;no rebuild. Original physical corpus,C1AR/noMTP,PP2048/chunk2048/TG128,capacity262273/Yarn2,RAM0/liveOFF/SSD0,existing auto snapshots. Two256K/TG1profiles,two full process warmups,four full2K-256KABBA walks;normal R627 remains selected.',
 qualification={'preparation':'R632 sharedC17/bench/server/captured;three focused CPU/sanitizer/provider tests;36selected images and R631numerical full function/data/metadata unchanged. No rebuild in this scope.',
  'numerics':'R631complete arrays/FP64/graphs;R635actual8Koutputs/required loaded modules/replay/147hashes. Reuse only saved long-reference IDs,not timings;verify all768full128-IDwalk outputs and twoTG1outputs.',
  'launch':'48Q2down launches per2048chunk;6144/profile at256K. Same required native+candidate loaded bytes in BOTH arms;normalize only exact Q2name,other geometry and ordinary AR counts unchanged.'},
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
p['expected_identity'].update(ctx_max=262144,frontier_count=128)
for key in ['input','job','sample','walk_point']:p['expected_event_counts'][key]=128
for key in ['predecessor','previous_registry_sha256','previous_registry_event','analysis_source_sha256','method_checks_sha256']:p.pop(key,None)
for name in ['launch-window.py','collect.py','replay.py','external-check.py']:
 f=H/name;f.write_text(f.read_text().replace(oldlabel,label))
review=(H/'review.py').read_text().replace(oldschema,schema)
review=replace_function(review,'expected_specs','def expected_specs():\n return '+repr(specs))
review=review.replace('Frozen original-Q8 SSM shared-model comparison against saved R509; canonical original walks and exact per-chunk dispatch.', 'Frozen original-Q2 global32 shared-model comparison; all128canonical frontiers and exact per-chunk dispatch.')
review=review.replace('range(2048,8193,2048)','range(2048,262145,2048)').replace("p['profile_depths']==[8192]","p['profile_depths']==[262144]")
review=review.replace('actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8,','actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256,')
assert 'range(2048,8193,2048)'not in review
(H/'review.py').write_text(review)
# walk() takes the full geometry from its caller; unused historical wrappers
# remain visibly unchanged, rather than being invoked as an alternative bench.
for n,f in list(p['local_inputs'].items()):
 if n not in ['qwen-bench','tokens.json','expected-parent.hsaco','expected-candidate.hsaco']:p['local_inputs'][n]=str((H/n).relative_to(R))
p['staged_sha256']={n:sha(R/f)for n,f in p['local_inputs'].items()};p['staged_sizes']={n:(R/f).stat().st_size for n,f in p['local_inputs'].items()}
runner=(H/'window-runner.py').read_text();runner=replace_function(runner,'expected_specs','def expected_specs():\n return '+repr(specs))
tree=ast.parse(runner);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope');fixed=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets));keys=set(ast.literal_eval(fixed.value));keys|={'prior_short_model_qualification','expected_q2_dispatch_counts','expected_rows_by_point'}
lines=runner.splitlines(True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(keys)if k in p})+'\n'];(H/'window-runner.py').write_text(''.join(lines))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,no_rebuild=True,frontiers=128,cases=p['cases'],maximum_seconds=p['whole_seconds'])))
