# SPDX-License-Identifier: MIT
"""Package only new host sources; pin existing owned linker inputs read-only."""
from collections import Counter
import ast,hashlib,io,json,shutil,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r729-attention-chunk2048-qualifier';P=E/'r718-attention-tagged-normal-preparation';N=E/'r728-attention-chunk2048-preparation'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert read(H/'local-checks.json')['passed']and read(E/'r731-attention-chunk2048-model-preparation/local-sanitized-r2-thermal/result.json')['exit_code']==0
for n,want in read(H/'local-checks.json')['source_sha256'].items():assert sha(R/n)==want,n
assert read(E/'r730-attention-chunk2048-component/final-delivery-checks.json')['passed']
label='lie-attention-chunk2048-model-build-20261105-r733'
parent=read(P/'build-receipt.json');original='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace'
refs=set()
for recipe in parent['link_commands'].values():
 for arg in recipe['argv']:
  if arg.endswith(('.o','.a'))and not arg.startswith('-'):
   path=Path(arg)if arg.startswith('/')else Path(recipe['cwd'])/arg
   assert str(path).startswith(original+'/');refs.add(str(path))
refs=sorted(refs);pins=[]
for name in refs:
 local=R/name.removeprefix(original+'/');assert local.is_file()and not local.is_symlink()
 pins.append(dict(path=name,bytes=local.stat().st_size,sha256=sha(local)))
source=(O/'build-controller.py').read_text().replace('lie-attention-chunk2048-qualifier-build-20261105-r729',label).replace('synapse-lie.attention-chunk2048-qualifier-masked-build.v1','synapse-lie.attention-chunk2048-model-masked-build.v1')
tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='INSTALLED'for t in n.targets));paths=ast.literal_eval(node.value)+refs;assert len(paths)==len(set(paths))
lines=source.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(paths)+'\n'];(H/'build-controller.py').write_text(''.join(lines))
for name in ['owned-build-helpers.py','helper-preservation.json','build-controller-base.py','test-build-method.py','launch-build.py','drive-build.py','collect-build.py']:
 shutil.copyfile(O/name,H/name)
(H/'build-case.py').write_text((O/'build-case.py').read_text().replace('build-fixture.py','build-model.py'))
(H/'external-build-check.py').write_text((O/'external-build-check.py').read_text().replace('lie-attention-chunk2048-qualifier-build-20261105-r729',label))
package=H/'package-inputs';package.mkdir(exist_ok=False)
names=['LICENSE','third_party/gufo-NOTICE','tools/qualification/attention-chunk2048-model.h','tools/qualification/attention-chunk2048-model-submit.c','tools/qualification/attention-chunk2048-model-residency.hip','tools/qualification/test-attention-chunk2048-model.c','tools/qualification/test-attention-chunk2048-residency.cpp','tools/qualification/attention_chunk2048_model/CMakeLists.txt','tools/qualification/test-attention-tagged-linked-residency.cpp','tools/qualification/attention-chunk2048.h','tools/qualification/attention-chunk2048-plan.c','tools/qualification/attention-query-group.h','tools/qualification/attention-query-group-plan.c','tools/qualification/hip_codeobjects.py','tools/qualification/amdgpu_function_isa.py','src/models/qwen_attention_model.c','src/models/qwen_attention_view.c','src/models/qwen_attention.c','src/models/qwen_attention_tagged_submit.c','src/dispatch.c','kernels/hip/qwen_flash/attention_tagged_residency.hip']
names+=sorted(str(p.relative_to(R))for p in(R/'include').rglob('*.h'));mapping={n:R/n for n in names};mapping['build-model.py']=H/'build-model.py'
post=read(N/'post-release-static-review.json');candidate=post['objects']['candidate.o'];control=post['objects']['control-tagged.o'];assert sha(R/control['path'])==control['sha256'];mapping['control-tagged.o']=R/control['path'];assert sha(R/candidate['path'])==candidate['sha256'];mapping['candidate.o']=R/candidate['path'];mapping['parent-build-receipt.json']=P/'build-receipt.json'
for n,path in mapping.items():
 out=package/n;out.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(path,out)
images=sorted((P/'automatic-model-images').glob('*.hsaco'));assert len(images)==38 and post['static_audit']['objects']['parent']['image_sha256']in[sha(x)for x in images]
contract=dict(parent_workspace=original,retained_link_inputs=pins,parent_build_receipt_sha256=sha(P/'build-receipt.json'),parent_image_sha256=[sha(x)for x in images],candidate_object_sha256=candidate['sha256'],control_object_sha256=control['sha256'],candidate_image_sha256=post['static_audit']['objects']['candidate']['image_sha256'],candidate_symbols={k:v['symbol']for k,v in post['static_audit']['objects']['candidate']['functions'].items()},candidate_function_sha256={v['symbol']:v['code_sha256']for v in post['static_audit']['objects']['candidate']['functions'].values()},original_executor_recompile=False,normal_artifact_changed=False)
(package/'contract.json').write_text(json.dumps(contract,indent=2)+'\n');(H/'contract.json').write_bytes((package/'contract.json').read_bytes())
# Refuse missing CMake source members before any SSH or stage.
import re
cmake=(package/'tools/qualification/attention_chunk2048_model/CMakeLists.txt').read_text()
source_inputs=[]
for name in re.findall(r'\.\./[A-Za-z0-9_.-]+\.(?:c|cpp|hip)',cmake):
 path=(package/'tools/qualification/attention_chunk2048_model'/name).resolve();assert path.is_file(),path;source_inputs.append(str(path.relative_to(package)))
for name in re.findall(r'\$\{LIE_ROOT\}/([^"\s]+\.(?:c|cpp|hip))',cmake):
 assert(package/name).is_file(),name;source_inputs.append(name)
(H/'source-closure.json').write_text(json.dumps(dict(passed=True,all_CMake_sources_present=True,source_inputs=sorted(set(source_inputs)),GPU_used=False),indent=2)+'\n')
inventory={str(p.relative_to(package)):dict(bytes=p.stat().st_size,sha256=sha(p))for p in package.rglob('*')if p.is_file()}
(H/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
with tarfile.open(H/'workspace.tar.gz','w:gz')as t:
 for n,pin in sorted(inventory.items()):
  info=tarfile.TarInfo(n);info.size=pin['bytes'];info.mode=0o644;t.addfile(info,io.BytesIO((package/n).read_bytes()))
(H/'workspace-export.json').write_text(json.dumps(dict(passed=True,GPU_used=False,host_model_build_only=True,numerical_recompile_planned=False,archive_sha256=sha(H/'workspace.tar.gz'),manifest_sha256=sha(H/'workspace-inputs.json'),source_sha256={str(path.relative_to(R)):sha(path)for path in mapping.values()},read_only_existing_linker_inputs=pins,all105_existing_link_inputs_pinned=len(pins)==105,inputs=len(inventory)),indent=2)+'\n')
print(json.dumps(dict(passed=True,inputs=len(inventory),stage_bytes=(H/'workspace.tar.gz').stat().st_size,existing_link_inputs=len(pins),GPU_used=False)))
