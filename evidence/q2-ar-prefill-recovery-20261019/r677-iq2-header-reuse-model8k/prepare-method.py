# SPDX-License-Identifier: MIT
"""Rebind the same model comparison to the CPU-regressed two-module host fix."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r675-iq2-header-reuse-model8k';PREP=E/'r676-iq2-header-reuse-residency-fix'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
LABEL='lie-iq2-header-reuse-model8k-20261031-r677';SCHEMA='synapse-lie.iq2-header-reuse-model8k-r677.v1'
old=read(O/'window-plan.json');p=copy.deepcopy(old);b=read(PREP/'build-receipt.json');prep=read(PREP/'result.json')
assert prep['passed']and read(PREP/'verification.json')['passed']and not prep['GPU_used']
assert b['all38_GPU_images_and_same_fatbin_exact']and b['actual_CPU_interceptor_passed']and b['actual_old_single_module_mutant_rejected']
assert read(O/'failure-analysis.json')['passed']and read(O/'verification.json')['external_passed']
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*b['binaries'].values(),*b['archives'].values(),b['qualified_object'],b['candidate_image']]:assert sha(R/pin['path'])==pin['sha256']
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','launch-window.py','drive-window.py','collect.py','replay.py','external-check.py','test-method.py','test-freeze.py']:
 raw=(O/name).read_text().replace(old['label'],LABEL).replace(old['schema'],SCHEMA)
 (H/name).write_text(raw)
(H/'build-receipt.json').write_bytes((PREP/'build-receipt.json').read_bytes())
source=dict(old['source_sha256']);source.update(b['source_sha256'])
assert all(sha(R/name)==want for name,want in source.items())
for key in ['predecessor','previous_registry_event','previous_registry_sha256','analysis_source_sha256','method_checks_sha256']:p.pop(key,None)
p.update(label=LABEL,schema=SCHEMA,method_only_draft=True,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 hypothesis=old['hypothesis']+' Host-only correction now makes both native and private modules resident in both arms;no numerical/source arithmetic change.',
 base_preparation_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
 base_preparation_validation_sha256=sha(PREP/'result.json'),
 binary_source_sha256_at_build=b['source_sha256'],current_source_sha256=source,source_sha256=source,
 control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
 control_hip_fatbin_sha256=b['hip_fatbin_sha256'],hip_fatbin_sha256=b['hip_fatbin_sha256'],
 predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
 predecessor_artifact_hashes=read(O/old['label']/'strong-closure.json')['artifact_hashes'],
 predecessor_workload_failed_and_retired=True,
 qualification='R673 numerical/graph/image/operator qualified;R674shared C17 caller/three client links;R675failed strict image guard preserved;R676actual CPU two-symbol bridge and old-bridge mutant pass. New model fix/PP/TG pending.')
binding=read(O/'binding.json');binding.update(build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=p['control_binary_sha256'])
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={n:str((H/n).relative_to(R))if (H/n).exists()else path for n,path in old['local_inputs'].items()}
inputs['qwen-bench']=b['binaries']['captured']['path']
p.update(local_inputs=inputs,staged_sha256={n:sha(R/path)for n,path in inputs.items()},staged_sizes={n:(R/path).stat().st_size for n,path in inputs.items()},
 expected_build_info={n:read(PREP/'masked-captured.log')for n in ['qwen-control','qwen-candidate']})
# Preserve the complete owned keeper except its static experiment declaration.
runner=(O/'window-runner.py').read_text();node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
keys=ast.literal_eval(fixed.value);values={k:p[k]for k in keys};values['predecessor_workload_failed_and_retired']=True
lines=runner.splitlines(True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr(values)+'\n'];(H/'window-runner.py').write_text(''.join(lines))
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,same_numeric_images=True,changed_host_only_residency=True,predecessor_is_failed_but_retired=True)))
