# SPDX-License-Identifier: MIT
"""Prepare the isolated three-kernel diagnostic; preserve the owned runner."""
import ast,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r473-attention-gate-diagnostic';B=H.parent/'r474-attention-arithmetic-preparation'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
build=load(B/'build-receipt.json');assert build['passed']and not build['GPU_used']and load(B/'reader-tests.json')['passed']
for n,d in build['source_sha256'].items():assert sha(R/n)==d,n
for n in ['launch-window.py','drive-window.py','external-check.py','collect.py']:
 shutil.copyfile(P/n,H/n)
(H/'component.json').write_bytes((B/'build-receipt.json').read_bytes())
(H/'review-attention-wmma-arithmetic.py').write_bytes((R/'tools/qualification/review-attention-wmma-arithmetic.py').read_bytes())
p=load(P/'window-plan.json')
for k in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','method_checks_sha256','predecessor','graph_symbols','reference_semantics','reference_sha256','raw_array_collection']:
 p.pop(k,None)
p.update(label='lie-attention-arithmetic-20261027-r475',schema='synapse-lie.attention-arithmetic-window.v1',
 cases=['fixture'],case_seconds={'fixture':180},per_command_seconds=180,whole_seconds=600,
 operator_performance_planned=False,array_archive_uncompressed_bytes=372296,
 expected_build_info=build['build_info'],component_sha256=sha(H/'component.json'),
 loaded_images=dict(parent=dict(bytes=(B/'expected-parent.hsaco').stat().st_size,sha256=sha(B/'expected-parent.hsaco'))),
 operation_contract=dict(weight_bank=0,input_bank=0,first_row=256,rows=16,tokens=16,K=2560,
  input_classes=3,WMMA_checkpoints=160,kernels=3,scalar_GPU_control=True,original_dequantizer=True,
  performance_assessed=False,numerical_qualification_claimed=False),
 hypothesis='Isolate the native first gate discrepancy: identical decoded operands, K16 WMMA checkpoints and scalar GPU FMA control',
 source_commit='METHOD_ONLY_NOT_ADMITTED',source_has_frozen_uncommitted_qualification_updates=False,
 source_sha256=build['source_sha256'],prior_CPU_static_preparation_sha256=sha(B/'build-receipt.json'),
 prior_reader_refusals=len(load(B/'reader-tests.json')['malformed_payloads_rejected']),
 method_only_draft=True,predecessor_pending=load(P/'window-plan.json')['label'],
 predecessor_pending_plan_sha256=sha(P/'window-plan.json'))
inputs={'fixture':build['qualifier']['path'],'component.json':str((H/'component.json').relative_to(R)),
 'expected-parent.hsaco':str((B/'expected-parent.hsaco').relative_to(R))}
for n in ['core-case.py','review.py','review-attention-wmma-arithmetic.py']:inputs[n]=str((H/n).relative_to(R))
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f)for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()})
source=(P/'window-runner.py').read_text();tree=ast.parse(source);lines=source.splitlines(keepends=True)
fixed={k:v for k,v in p.items()if k not in ['boot_id','model_assets','model_path','registry_path','authorization',
 'method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','local_inputs','staged_sha256','staged_sizes',
 'runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256','source_commit',
 'source_has_frozen_uncommitted_qualification_updates','source_sha256']}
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
for n in sorted([n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in ['stage_bundle','validate_preflight','validate_scope']],key=lambda n:n.lineno,reverse=True):
 if n.name=='validate_scope':text=validator
 elif n.name=='validate_preflight':text='def validate_preflight(info):\n    if not exact_value(info,'+repr(build['build_info'])+"):raise RuntimeError('fixture identity differs')\n"
 else:
  text=''.join(lines[n.lineno-1:n.end_lineno])
  start=text.index('if set(expected) != ');end=text.index(':',start)
  text=text[:start]+'if set(expected) != '+repr(set(inputs))+text[end:]
 lines[n.lineno-1:n.end_lineno]=[text+'\n']
(H/'window-runner.py').write_text(''.join(lines))
p.update(runner_source_sha256=sha(H/'window-runner.py'),launcher_sha256=sha(H/'launch-window.py'),
 local_driver_sha256=sha(H/'drive-window.py'),external_checker_sha256=sha(H/'external-check.py'))
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,stage_files=len(inputs),diagnostic_only=True)))
