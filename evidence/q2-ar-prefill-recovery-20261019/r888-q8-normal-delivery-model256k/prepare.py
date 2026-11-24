# SPDX-License-Identifier: MIT
"""Prepare the retained canonical warmup+ABBA with two actual normal builds."""
import ast,copy,hashlib,json,re,subprocess,sys
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r870-q8-weight-hint-model256k';ROUTE=E/'r887-q8-normal-delivery-model-gates';BUILD=E/'r886-q8-weight-hint-normal-build-retry';CONTROL=E/'r790-mtp-matrix-views-normal-build-r2'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
LABEL='lie-q8-normal-delivery-model256k-20261108-r888'
assert not(H/'method-draft.json').exists()
rp=read(ROUTE/'window-plan.json');rv=read(ROUTE/'verification.json');rb=ROUTE/rp['label'];rq=read(ROUTE/'qualification.json')
assert rv['passed']and rv['external_passed']and rq['passed']and rq['actual_AR_hint_GPU_calls']==192 and rq['actual_MTP_hint_calls']==0
assert sha(rb/'strong-closure.json')==rv['strong_sha256']and sha(rb/'release.json')==rv['release_sha256']
for n,pin in read(rb/'strong-closure.json')['artifact_hashes'].items():assert sha(rb/n)==pin,n
bp=read(BUILD/'masked-build-plan.json');W=BUILD/bp['label']/'workspace';proof=read(W/'build/build-receipt.json');c=read(W/'contract.json')
cp=read(CONTROL/'masked-build-plan.json');CW=CONTROL/cp['label']/'workspace';control=read(CW/'build-receipt.json')
assert control['passed']and control['all39_GPU_images_exact']and control['numerical_TUs_compiled']==0
assert read(CONTROL/'verification.json')['passed']
clients={'control':CW/control['binaries']['captured']['path'],'candidate':W/proof['binaries']['captured']['path']}
for role,f in clients.items():assert sha(f)==(control if role=='control'else proof)['binaries']['captured']['sha256']
assert sha(clients['candidate'])==rq['actual_normal_binary_sha256']
old_link=control['link_commands']['captured'];new_link=proof['link_commands']['captured']
assert old_link['cwd']==new_link['cwd']
assert [a for a in old_link['argv']if a.endswith('.o')]==[a for a in new_link['argv']if a.endswith('.o')]
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
control_images=extract_codeobjects(clients['control'],H/'control-code-images')
cu,=[f for f in control_images if sha(f)=='d7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c']
assert Counter(sha(f)for f in control_images)==Counter(c['original38_image_sha256'])+Counter([sha(cu)])
hint,=[f for f in (W/'build/images-captured').glob('*.hsaco')if sha(f)==proof['normal_hint_image_sha256']]
for n in ['core-case.py','review.py','walk-review.py','launch-window.py','drive-window.py','collect.py','safe-extraction.py','observe-live.py','observe-progress.py']:(H/n).write_bytes((OLD/n).read_bytes())
source=(H/'core-case.py').read_text();assert source.count("str(root/'fixture-model')")==1
source=source.replace("str(root/'fixture-model')","str(root/spec['fixture'])")
old="""LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')),
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='0')"""
assert source.count(old)==1;source=source.replace(old,"LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')))")
source=source.replace('same_binary=True,profiled=False','same_binary=False,same_frontend_objects=True,profiled=False')
(H/'core-case.py').write_text(source)
source=(H/'review.py').read_text().replace("command['same_binary']and", "command['same_binary']is False and command['same_frontend_objects']and")
source=source.replace("argv[0]==str(root/'fixture-model')", "argv[0]==str(root/spec['fixture'])")
old="""LIE_DIAG_IQ2_NARROW_COMMIT='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')),
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='0')"""
assert source.count(old)==1;source=source.replace(old,"LIE_DIAG_IQ2_NARROW_COMMIT='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')))")
source=source.replace("'synapse-lie.q8-weight-hint-model256k.v1'","'synapse-lie.q8-normal-delivery-model256k.v1'")
source=source.replace('same_binary=True,actual_original_model_frontiers=768','same_binary=False,same_frontend_objects=True,actual_original_model_frontiers=768')
source=source.replace("normal_selected='R790 matched private leaf-only composition'","normal_selected='R886 normal delivery, pending throughput promotion'")
(H/'review.py').write_text(source)
p=copy.deepcopy(read(OLD/'window-plan.json'))
for k in ['runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256','method_checks_sha256','analysis_source_sha256','predecessor','previous_registry_event','previous_registry_sha256','symmetric_host_binding_sha256']:p.pop(k,None)
p.update(schema='synapse-lie.q8-normal-delivery-model256k.v1',label=LABEL,method_only_draft=True,predecessor_pending=rp['label'],
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 same_binary=False,same_frontend_objects=True,normal_selected='R886 normal delivery, pending throughput promotion',
 authorization='Standing user .157 optimization authorization,CPU100C,owner-waived FDs/ports. Six canonical original-Q2 C1 AR PP2048/TG128 walks at all128frontiers through256K: two process warmups and four ABBA. Compare saved normal R790 native-CU to qualified R886 hint delivery with identical frontend objects/protocol. No private hint override,build/install/tuning/conversion/model hash/foreign cleanup or future grant.',
 hypothesis='Measure net normal-build delivery including host-observability changes; isolated private-leaf attribution remains R870. No isolated numerical-kernel gain is inferred from this whole-build comparison.',
 numerical_contract='Original38 GPU images exact in both normal builds; only native-CU versus qualified hint module differs. Original weights and arithmetic preserved; no precision conversion.',
 route_qualification=dict(label=rp['label'],plan_sha256=sha(ROUTE/'window-plan.json'),qualification_sha256=sha(ROUTE/'qualification.json'),strong_sha256=rv['strong_sha256'],release_sha256=rv['release_sha256'],actual_hint_calls=192,actual_MTP_hint_calls=0),
 installed_files=rp['installed_files'],fixed_environment=rp['fixed_environment'],build_proof_sha256=sha(W/'build/build-receipt.json'))
p['comparison_contract'].update(same_executable_path=False,same_frontend_objects=True,selected_control='Qualified R790 normal native-CU build with MTP view fixes; R886 candidate includes normal hint and host observation integration',comparison_scope='net-normal-build-upgrade')
for sp in p['case_specs']:
 sp['fixture']='fixture-candidate'if sp['candidate']else'fixture-control'
 role='hint'if sp['candidate']else'cu';sp['loaded_roles']={'parent':role,'candidate':role}
p['fixture_names']=['fixture-control','fixture-candidate']
p['preflight_identities']={n:rp['preflight_identities']['fixture-model']for n in p['fixture_names']}
p['expected_images']={n:dict(bytes=f.stat().st_size,sha256=sha(f))for n,f in [('cu',cu),('hint',hint)]}
old=read(OLD/'window-plan.json')
inputs={n:R/path for n,path in old['local_inputs'].items()if n in ['tokens.json','storage-inspect.py','reference-frontiers.json']}
inputs.update({'fixture-control':clients['control'],'fixture-candidate':clients['candidate'],'expected-cu.hsaco':cu,'expected-hint.hsaco':hint})
inputs.update({n:H/n for n in ['core-case.py','review.py','walk-review.py']})
p['local_inputs']={n:str(f.relative_to(R))for n,f in inputs.items()};p['staged_sha256']={n:sha(f)for n,f in inputs.items()};p['staged_sizes']={n:f.stat().st_size for n,f in inputs.items()}
p['source_sha256']={str(f.relative_to(R)):sha(f)for f in inputs.values()if f.suffix=='.py'}
source=(OLD/'window-runner.py').read_text()
for name,value in [('validate_scope',{k:v for k,v in p.items()if k not in ['method_only_draft','predecessor_pending']}),('validate_preflight',p['preflight_identities'])]:
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
 a=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets));lines=source.splitlines(keepends=True);lines[a.lineno-1:a.end_lineno]=['    expected='+repr(value)+'\n'];source=''.join(lines)
source,count=re.subn(r'if set\(expected\) != \{[^\n]+\}:','if set(expected) != '+repr(set(inputs))+':',source);assert count==1
needle='env=dict(masked,LIE_DIAG_Q8_WEIGHT_CACHE_HINT=str(preflight_index))';assert source.count(needle)==1;source=source.replace(needle,'env=masked')
(H/'window-runner.py').write_text(source)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(old['label'],LABEL))
for key,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/n)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
intake=dict(passed=True,control_binary_sha256=sha(clients['control']),candidate_binary_sha256=sha(clients['candidate']),
 actual_control_images=39,original38_images_exact_in_both=True,frontend_link_object_coordinates_identical=True,
 control_image_sha256=sha(cu),candidate_image_sha256=sha(hint),canonical_walk_reader_sha256=sha(H/'walk-review.py'),
 canonical_reader_byte_exact_to_R870=True,comparison_scope='net-normal-build-upgrade-not-isolated-leaf',
 actual_AR_and_MTP_route_verified=True,processes=6,frontiers=768,remote_access=False,GPU_used=False,future_grant=False)
(H/'intake.json').write_text(json.dumps(intake,indent=2)+'\n');print(json.dumps(intake))
