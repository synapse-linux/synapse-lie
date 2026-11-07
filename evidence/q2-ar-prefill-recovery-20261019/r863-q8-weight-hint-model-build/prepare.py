# SPDX-License-Identifier: MIT
"""Export only original selected-model link inputs and new host-only glue."""
from pathlib import Path
import ast,hashlib,io,json,shutil,tarfile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r860-q8-weight-cache-hint-finish';P=E/'r757-q8-cu-normal-build-r6';C=E/'r861-q8-weight-cache-hint-component';A=E/'r862-q8-weight-hint-model-integration'
read=lambda p:json.loads(Path(p).read_bytes());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert read(C/'verification.json')['passed'] and read(C/'verification.json')['full_array_CPU_replay']
assert read(A/'host-checks.json')['passed'] and read(A/'sanitizer-resume-proof.json')['passed']
p=read(P/'masked-build-plan.json');w=P/p['label']/'workspace';parent=read(w/'build-receipt.json')
bp=read(O/'masked-build-plan.json');bw=O/bp['label']/'workspace';b=read(bw/'build/build-receipt.json')
obj=bw/'inputs/candidate.o';assert sha(obj)==b['numerical_audit']['objects']['candidate']['sha256']
for name in ['include/lie/qwen_vector.h','include/lie/hip_qwen_vector.h','src/models/qwen_vector.c']:assert (R/name).read_bytes()==(w/name).read_bytes()
refs=set()
for recipe in parent['link_commands'].values():
 for name in recipe['argv']:
  if name.endswith(('.o','.a'))and not name.startswith('-'):refs.add(str(Path(name)if name.startswith('/')else Path(recipe['cwd'])/name))
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'
known=[(remote+p['label']+'/workspace',w),(remote+'lie-attention-tagged-normal-build-20261105-r718-r2/workspace',R)]
pins=[]
for name in sorted(refs):
 matches=[local/name.removeprefix(prefix+'/')for prefix,local in known if name.startswith(prefix+'/')];assert len(matches)==1 and matches[0].is_file(),name
 f=matches[0];pins.append(dict(path=name,bytes=f.stat().st_size,sha256=sha(f)))
files={'LICENSE','third_party/gufo-NOTICE','src/models/qwen_vector.c'}|{str(x.relative_to(R))for x in(R/'include').rglob('*.h')}
files|={'tools/qualification/'+name for name in ['q8-weight-cache-hint-model-submit.c','q8-weight-cache-hint-model-residency.hip','test-q8-weight-cache-hint-model.c','test-q8-cu-mode-model-key.cpp','q8_weight_cache_hint_model/CMakeLists.txt','q8-weight-cache-hint-probe.h','q8-compact-scales-binding.h','q8-k-row-pairs-binding.h','hip_codeobjects.py']}
mapping={name:R/name for name in files};mapping.update({'build-model.py':H/'build-model.py','candidate.o':obj,'parent-build-receipt.json':w/'build-receipt.json'})
contract=dict(retained_link_inputs=pins,parent_workspace=remote+p['label']+'/workspace',parent_image_sha256=parent['parent_image_sha256']+[parent['normal_CU_image_sha256']],
 candidate_object_sha256=sha(obj),candidate_image_sha256=b['numerical_audit']['roles']['candidate']['image_sha256'],
 candidate_symbol=b['numerical_audit']['roles']['candidate']['notes']['fields']['.name'],
 original_model_executor_unchanged=True,original_model_ABI_headers_and_C17_vector_owner_exact=True,
 exact_operator_qualification_sha256=sha(C/'decision.json'),actual_boundary_host_checks_sha256=sha(A/'host-checks.json'),
 source_sha256={name:sha(f)for name,f in mapping.items()if f.suffix in {'.c','.h','.hip','.cpp','.py'}})
(H/'package').mkdir();data={name:f.read_bytes()for name,f in mapping.items()};data['contract.json']=(json.dumps(contract,indent=2)+'\n').encode()
with tarfile.open(H/'package/workspace.tar.gz','w:gz')as t:
 for name,bits in sorted(data.items()):
  info=tarfile.TarInfo(name);info.size=len(bits);info.mode=0o400;t.addfile(info,io.BytesIO(bits))
manifest={name:dict(bytes=len(bits),sha256=hashlib.sha256(bits).hexdigest())for name,bits in sorted(data.items())}
(H/'package/workspace-inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
(H/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
label='lie-q8-weight-hint-model-build-20261107-r863';old=bp['label'];schema='synapse-lie.q8-weight-hint-model-build.v1'
for name in ['build-controller.py','owned-build-helpers.py','helper-preservation.json','build-case.py','launch-build.py','drive-build.py','external-build-check.py','collect-build.py','safe-extraction.py','observe-live.py','test-build-method.py']:
 s=(O/name).read_text().replace(old,label).replace(bp['schema'],schema)
 if name=='build-case.py':s=s.replace('build-q8-weight-hint.py','build-model.py')
 (H/name).write_text(s)
sdk={x['path']:x for x in p['installed_files']}
for row in bp['installed_files']:
 if row['path']in sdk:assert sdk[row['path']]==row,row['path']
 sdk[row['path']]=row
for row in pins:
 if row['path']in sdk:assert sdk[row['path']]==row,row['path']
 sdk[row['path']]=row
s=(H/'build-controller.py').read_text();tree=ast.parse(s);n=next(x for x in tree.body if isinstance(x,ast.Assign)and any(isinstance(y,ast.Name)and y.id=='INSTALLED'for y in x.targets));lines=s.splitlines(keepends=True);lines[n.lineno-1:n.end_lineno]=['INSTALLED = '+repr(sorted(sdk))+'\n'];(H/'build-controller.py').write_text(''.join(lines))
f=read(O/'validation-fixture.json');f.update(label=label,schema=schema,installed_files=[sdk[k]for k in sorted(sdk)])
for name in f['local_inputs']:
 f['local_inputs'][name]=str(H.relative_to(R)/('package/'+name if name.startswith('workspace')else name));path=R/f['local_inputs'][name]
 f['staged_sha256'][name]=sha(path);f['staged_sizes'][name]=path.stat().st_size
f['runner_source_sha256']=f['staged_sha256']['build-controller.py'];f['local_source_inventory_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
(H/'validation-fixture.json').write_text(json.dumps(f,indent=2)+'\n')
(H/'package-verification.json').write_text(json.dumps(dict(passed=True,archive_sha256=sha(H/'package/workspace.tar.gz'),manifest_sha256=sha(H/'package/workspace-inputs.json'),source_files=len(data),GPU_used=False,numerical_compilation=False,original_link_inputs=len(pins),source_commit_at_preparation='e9a3dbd33'),indent=2)+'\n')
print(json.dumps(dict(passed=True,source_files=len(data),original_link_inputs=len(pins),installed_files=len(sdk),GPU_used=False)))
