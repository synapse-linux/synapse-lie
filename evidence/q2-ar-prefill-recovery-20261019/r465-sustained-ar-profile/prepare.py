# SPDX-License-Identifier: MIT
"""Prepare one sustained-AR attribution scope; no SSH, GPU or model read."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

H=Path(__file__).resolve().parent
R=H.parents[2]
OLD=H.parent/'r463-hc-fixed-surface-model256k'
load=lambda f:json.loads(Path(f).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(source,name,replacement):
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
 lines=source.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[replacement+'\n']
 return ''.join(lines)

assert not(H/'method-draft.json').exists()
(H/'retained-profile-review.py').write_text((OLD/'profile-review.py').read_text().rstrip()+'\n')
base=load(OLD/'window-plan.json');p=dict(base)
for k in ['previous_registry_event','previous_registry_sha256','predecessor','analysis_source_sha256',
 'method_checks_sha256','source_has_frozen_uncommitted_qualification_updates',
 'predecessor_failure_diagnosis_sha256','prior_failed_scope_plan_sha256']:
 p.pop(k,None)
review=(H/'review.py').read_text()
specnode=next(n for n in ast.parse(review).body if isinstance(n,ast.FunctionDef)and n.name=='expected_specs')
specsource=ast.get_source_segment(review,specnode)
ns={};exec(specsource,ns);specs=ns['expected_specs']()
p.update(schema='synapse-lie.sustained-ar-profile.v1',
 label='lie-sustained-ar-profile-20261027-r465',method_only_draft=True,
 predecessor_pending=base['label'],predecessor_pending_plan_sha256=sha(OLD/'window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 cases=[s['name']for s in specs],case_specs=specs,execute_case_indices=list(range(4)),
 depths=[8192,260096],profile_depths=[8192,260096],profile_tg=128,tg=128,
 fresh_process_warmups=0,new_model_processes=4,performance_assessed=False,
 case_seconds={s['name']:300 if s['start']==8192 else 900 for s in specs},
 per_command_seconds=900,whole_seconds=3000,binary_or_kernel_rebuilt=False,
 reuse_previous_measurements=False,normal_default_changed=False,
 source_policy='Exact R461 shared caller binary; same prefill HC OFF/ON, ordinary AR dispatch unchanged. No source, quantization, precision or default changes.',
 isolation='Four full-prefix diagnostic profiles at 8K and 254K with TG128. Not a suffix PP2048 throughput comparison or a reproduction proof of the historical 254K stall.',
 expected_event_counts={k:1 for k in base['expected_event_counts']},
 qualification=dict(scope='Four original-Q2 C1 full-prefix profiles, chunk2048/TG128, capacity262273/YaRN2, RAM0/liveOFF/SSD0/noMTP.',
  numerics='All 128 output IDs at each depth compared with the closed R463 retained-route witness. Original-F32 and task quality remain open.',
  launch='128 observed Embed steps, independently derived from 6144 router and 6144 MoE epilogue calls; per-step OFF/ON counts/geometry; actual selected full HC images.',
  decision='Rank sustained AR kernel families and preserve kernel/union/gap/overlap/span signed closure, chronological first and remaining127 separately. No traced-throughput, replay-route or historical-stall cause claim.',
  limits='No remote build/install/tuning/model payload hash/copy/conversion/mutation/foreign cleanup/MTP optimization/default change/future grant.'))
for k in ('input','job','sample','walk_point'):p['expected_event_counts'][k]=1
for n in ['core-case.py','walk-review.py','storage-inspect.py','window_progress.py','reference-frontiers.json',
 'created-storage.json','binding.json','expected-parent.hsaco','expected-candidate.hsaco',
 'launch-window.py','drive-window.py','collect.py']:
 assert(H/n).is_file()
external=(OLD/'external-check.py').read_text().replace(base['label'],p['label'])
(H/'external-check.py').write_text(external)
runner=replace_function((OLD/'window-runner.py').read_text(),'expected_specs',specsource)
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
keys=ast.literal_eval(assign.value)
fixed={k:p[k]for k in keys if k in p}
lines=runner.splitlines(keepends=True);lines[assign.lineno-1:assign.end_lineno]=['    fixed = '+repr(fixed)+'\n']
runner=''.join(lines)
names=set(base['local_inputs'])|{'retained-profile-review.py'}
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='names'for t in n.targets))
lines=runner.splitlines(keepends=True);lines[assign.lineno-1:assign.end_lineno]=['    names = '+repr(names)+'\n']
(H/'window-runner.py').write_text(''.join(lines))
p['local_inputs']={n:base['local_inputs'][n]if n in ['qwen-control','qwen-candidate','tokens.json']else str((H/n).relative_to(R)) for n in sorted(names)}
p['staged_sha256']={n:sha(R/path)for n,path in p['local_inputs'].items()}
p['staged_sizes']={n:(R/path).stat().st_size for n,path in p['local_inputs'].items()}
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
 ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r462-hc-fixed-surface-model256k'", "P = H.parent / 'r463-hc-fixed-surface-model256k'")
freeze=freeze.replace('after verified R462 failure retirement','after verified R463 complete retirement')
freeze=freeze.replace('method-final-thermal/result.json','method-whitespace-final-thermal/result.json')
closed='''def closed_predecessor(plan):
    prior, verified, external = read(P/'window-plan.json'), read(P/'verification.json'), read(P/'external-check.json')
    driver=read(P/'actual-window-driver-result.json');run=P/prior['label']
    strong,release=read(run/'strong-closure.json'),read(run/'release.json')
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==0 and not driver['timeout'] and driver['error']is None
    assert verified['passed']and verified['external_passed']and external['passed']and verified['artifact_hashes_verified']==216
    assert sha(run/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(run/'release.json')==verified['release_sha256']==external['release_sha256']
    assert strong['passed']and release['passed']and not strong.get('retirement_errors')and not strong.get('closure_error')and not strong.get('model_error')
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert release['future_grant']is False and release['lease_policy']=='owner-waived-five-fds'
    assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    assert len(strong['commands'])==12 and all(c['actual_exit_code']==0 for c in strong['commands'])
    assert plan['predecessor_pending']==prior['label']
    return prior,verified'''
freeze=replace_function(freeze,'closed_predecessor',closed)
(H/'freeze-plan.py').write_text(freeze)
shutil.copyfile(OLD/'test-freeze.py',H/'test-freeze.py')
for f in H.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
print(json.dumps(dict(prepared=True,GPU_used=False,admitted=False,cases=p['cases'],staged_files=len(names))))
