# SPDX-License-Identifier: MIT
"""Prepare one original-format synthetic attention qualification window."""
import ast,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r460-hc-order-calibration';P=H.parent/'r477-attention-native-full-gpu';B=H.parent/'r478-attention-guard-capacity-preparation'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
build=load(B/'build-receipt.json');reference_file=R/build['literal_reference']['path'];assert build['passed']and build['new_numerical_GPU_compilations']==0
for n,d in build['source_sha256'].items():assert sha(R/n)==d,n
assert load(B/'reader-checks.json')['passed']and not load(B/'reader-checks.json')['GPU_used']
for n in ['launch-window.py','drive-window.py','external-check.py','collect.py']:
 shutil.copyfile(OLD/n,H/n)
(H/'external-check.py').write_bytes((R/'tools/qualification/external-owned-window-check.py').read_bytes())
collector=(H/'collect.py').read_text().replace("'--exclude=qwen-control'","'--exclude=fixture','--exclude=qwen-control'").replace("name in ('qwen-control','qwen-candidate')","name in ('fixture','qwen-control','qwen-candidate')")
collector=collector.replace("['python3','-B','-',(h/'window-plan.sha256').read_text().strip()]","['python3','-B','-',p['label'],(h/'window-plan.sha256').read_text().strip()]")
(H/'collect.py').write_text(collector)
(H/'component.json').write_bytes((B/'build-receipt.json').read_bytes())
(H/'review-attention-fixed-shape.py').write_bytes((R/'tools/qualification/review-attention-fixed-shape.py').read_bytes())
old=load(OLD/'window-plan.json');previous=load(P/'window-plan.json')
keep=['authorization','boot_id','model_assets','model_path','registry_path','leases','lease_policy','future_grant','ports','installed_files','fixed_environment','no_remote_build','no_install','no_tuning','no_model_hash','no_foreign_cleanup','MTP_optimization_paused']
p={k:old[k]for k in keep};p['boot_id']=previous['boot_id'];p['model_assets']=previous['model_assets']
info=load(B/'archive-masked-preflight.log')
cases=[[1024,0,0,0],[1025,1,1,1],[2048,0,2,2],[2049,262144,0,1],[4096,4096,1,0],[6144,131072,2,2],[8192,262144,0,2]]
uncompressed=8+sum(2*(64+2*(2*((n+127)//128*128+1)*6144*4+4*32*4+2*((position+n+3)*512+64)*2))for n,position,_,_ in cases)
p.update(exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True,schema='synapse-lie.attention-fixed-shape-window.v1',label='lie-attention-guarded-full-20261027-r479',cases=['fixture'],case_seconds={'fixture':900},per_command_seconds=900,whole_seconds=1800,cpu_limit_mc=100000,min_memory_available_kib=16777216,runtime_min_memory_available_kib=8388608,min_disk_free_bytes=17179869184,model_inference=False,performance_assessed=False,operator_performance_planned=True,production_default_changed=False,quality_assessed=False,component_sha256=sha(H/'component.json'),expected_build_info=info,loaded_images={role:dict(sha256=sha(B/('expected-'+role+'.hsaco')),bytes=(B/('expected-'+role+'.hsaco')).stat().st_size)for role in ['parent','candidate']},graph_symbols=build['exact_audited_symbols'],array_archive_uncompressed_bytes=uncompressed,operation_contract=dict(cases=cases,epochs=2,input_classes=3,timing_rounds=6,warmup_rounds=2,replays=8,prewarm_replays=8,graph_nodes=14,graph_arguments=12,graph_argument_bytes=160,descriptor_bytes=72,full_array_pairs=14,all_untouched_KV_saved=True,lossless_export_head_major=True,FP64_Q_K_diagnostic_only=True,native_candidate_full_bits_gate=True,exact_literal_gate_V_gate=False,exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True),prior_CPU_static_preparation_sha256=sha(B/'build-receipt.json'),reference_sha256=sha(reference_file),reference_semantics='Independent literal decode of all generated Q8/F16 payloads;359424 exact integer numerators',hypothesis='Only exact M13312/K2560 caller propagation over the canonical body; same binary/native control and original types',method_only_draft=True,predecessor_pending=previous['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'))
inputs={'fixture':build['qualifier']['path'],'component.json':str((H/'component.json').relative_to(R)),'expected-parent.hsaco':str((B/'expected-parent.hsaco').relative_to(R)),'expected-candidate.hsaco':str((B/'expected-candidate.hsaco').relative_to(R)),'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R)),'literal-reference.bin':str(reference_file.relative_to(R)),'review-attention-fixed-shape.py':str((H/'review-attention-fixed-shape.py').relative_to(R))}
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f)for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()})
source=(OLD/'window-runner.py').read_text();tree=ast.parse(source)
fixed={k:v for k,v in p.items()if k not in keep or k in ['leases','lease_policy','future_grant','ports','installed_files','fixed_environment','no_remote_build','no_install','no_tuning','no_model_hash','no_foreign_cleanup','MTP_optimization_paused']}
for k in ['method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','local_inputs','staged_sha256','staged_sizes']:fixed.pop(k,None)
validator="""def validate_scope(p,root,*,method_only=False):
    fixed=FIXED
    for key,value in fixed.items():
        if not exact_value(p.get(key),value):raise RuntimeError('scope differs: '+key)
    if root.exists():raise RuntimeError('scope already exists')
    if p.get('method_only_draft') is not method_only:raise RuntimeError('draft cannot admit')
    names=NAMES
    for key in ['local_inputs','staged_sha256','staged_sizes']:
        if set(p[key])!=names:raise RuntimeError('stage inventory differs')
    for name in names:
        if type(p['staged_sha256'][name])is not str or len(p['staged_sha256'][name])!=64 or any(c not in '0123456789abcdef'for c in p['staged_sha256'][name]):raise RuntimeError('invalid stage hash')
        if type(p['staged_sizes'][name])is not int or p['staged_sizes'][name]<=0:raise RuntimeError('invalid stage size')
    for name,digest in PINS.items():
        if p['staged_sha256'][name]!=digest:raise RuntimeError('stage byte identity differs')
    for role,pin in p['loaded_images'].items():
        if p['staged_sizes']['expected-'+role+'.hsaco']!=pin['bytes']:raise RuntimeError('image size differs')
    if not method_only and p.get('predecessor_pending'):raise RuntimeError('predecessor pending')
""".replace('FIXED',repr(fixed)).replace('NAMES',repr(set(inputs))).replace('PINS',repr(p['staged_sha256']))
lines=source.splitlines(keepends=True)
for n in sorted([n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in ['stage_bundle','validate_preflight','validate_scope']],key=lambda n:n.lineno,reverse=True):
 if n.name=='validate_scope':text=validator
 elif n.name=='validate_preflight':text="def validate_preflight(info):\n    if not exact_value(info,"+repr(info)+"):raise RuntimeError('fixture identity differs')\n"
 else:text=''.join(lines[n.lineno-1:n.end_lineno]).replace('reference.json','literal-reference.bin').replace('review-hc-order-calibration.py','review-attention-fixed-shape.py')
 lines[n.lineno-1:n.end_lineno]=[text+'\n']
(H/'window-runner.py').write_text(''.join(lines))
p.update(runner_source_sha256=sha(H/'window-runner.py'),launcher_sha256=sha(H/'launch-window.py'),local_driver_sha256=sha(H/'drive-window.py'),external_checker_sha256=sha(H/'external-check.py'),source_sha256={**build['source_sha256'],str((R/'tools/qualification/test-attention-fixed-shape-review.py').relative_to(R)):sha(R/'tools/qualification/test-attention-fixed-shape-review.py')},source_commit='METHOD_ONLY_NOT_ADMITTED',raw_array_collection='All native/candidate outputs including complete untouched KV; lossless head-major Q/gate export',prior_reader_refusals=len(load(B/'reader-checks.json')['wrong_records_rejected']))
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,cases=p['cases'],stage_files=len(inputs),uncompressed_array_bytes=uncompressed)))
