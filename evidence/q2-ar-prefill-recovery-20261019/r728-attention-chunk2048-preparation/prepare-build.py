# SPDX-License-Identifier: MIT
"""Package one private complete-chunk build; preserve exact ownership helpers."""
import hashlib,io,json,shutil,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=E/'r725-hc-up-ordered-intrinsics-preparation'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
read=lambda p:json.loads(p.read_bytes())
assert read(H/'local-checks.json')['passed']
label='lie-attention-chunk2048-build-20261105-r728'
source=(B/'build-controller.py').read_text().replace('lie-hc-up-ordered-intrinsics-build-20261105-r725',label)
source=source.replace('synapse-lie.hc-up-ordered-chains-masked-build.v1','synapse-lie.attention-chunk2048-masked-build.v1')
(H/'build-controller.py').write_text(source)
for name in ['owned-build-helpers.py','helper-preservation.json','build-controller-base.py','test-build-method.py','launch-build.py','drive-build.py','collect-build.py']:
 shutil.copyfile(B/name,H/name)
(H/'build-case.py').write_text((B/'build-case.py').read_text().replace('build-ordered.py','build-chunk.py'))
(H/'external-build-check.py').write_text((B/'external-build-check.py').read_text().replace('lie-hc-up-ordered-intrinsics-build-20261105-r725',label))
normal=read(E/'r720-attention-tagged-normal-model256k/normal-admission.json');assert normal['passed']
controls=list((R/'build/attention-tagged-normal-r718/runtime/CMakeFiles/lie_attention_tagged_numeric.dir').rglob('attention-qk-tagged.hip.o'))
assert len(controls)==1;control=controls[0]
import sys
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images=extract_codeobjects(control,H/'selected-parent-images');assert len(images)==1;image=images[0]
model_plan=read(E/'r720-attention-tagged-normal-model256k/window-plan.json')
assert sha(image)==model_plan['staged_sha256']['expected-candidate.hsaco']
assert image.read_bytes()==(R/model_plan['local_inputs']['expected-candidate.hsaco']).read_bytes()
package=H/'package-inputs';package.mkdir(exist_ok=False)
names=['LICENSE','third_party/gufo-NOTICE','src/models/qwen_attention.c','src/models/qwen_attention_view.c','src/dispatch.c',
 'tools/qualification/attention-chunk2048.hip','tools/qualification/attention-chunk2048.h','tools/qualification/attention-chunk2048-plan.c',
 'tools/qualification/attention-chunk2048-entry.inc','tools/qualification/attention-chunk2048-compose.py',
 'tools/qualification/test-attention-chunk2048-entry.cpp','tools/qualification/test-attention-chunk2048-compose.py',
 'tools/qualification/attention_chunk2048/CMakeLists.txt','tools/qualification/attention-query-group-plan.c',
 'tools/qualification/attention-query-group.h','tools/qualification/attention-qk-tagged.h','tools/qualification/attention-qk-prune-entry.inc',
 'tools/qualification/hip_codeobjects.py','tools/qualification/amdgpu_function_isa.py',
 'kernels/hip/qwen_flash/attention_wmma.hpp','kernels/hip/qwen_flash/attention_qk_compact_tag.h',
 'kernels/hip/qwen_flash/scalar.hpp','kernels/hip/qwen_flash/f16_math.hpp']
names+=sorted(str(p.relative_to(R))for p in(R/'include').rglob('*.h'))
mapping={name:R/name for name in names}
mapping.update({'control-tagged.o':control,'build-chunk.py':H/'build-chunk.py','audit-object.py':H/'audit-object.py'})
for name,path in mapping.items():
 assert path.is_file()and not path.is_symlink(),path
 out=package/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
contract=dict(selected_parent_image_sha256=sha(image),selected_parent_object_sha256=sha(control),
 normal_admission_sha256=sha(E/'r720-attention-tagged-normal-model256k/normal-admission.json'),
 source_sha256={str(path.relative_to(R)):sha(path)for path in mapping.values()})
(package/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
inventory={str(p.relative_to(package)):dict(bytes=p.stat().st_size,sha256=sha(p))for p in package.rglob('*')if p.is_file()}
(H/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
with tarfile.open(H/'workspace.tar.gz','w:gz')as archive:
 for name,pin in sorted(inventory.items()):
  info=tarfile.TarInfo(name);info.size=pin['bytes'];info.mode=0o644
  archive.addfile(info,io.BytesIO((package/name).read_bytes()))
(H/'workspace-export.json').write_text(json.dumps(dict(passed=True,GPU_used=False,single_private_HIP_compile_planned=True,
 native_control_recompile_planned=False,archive_sha256=sha(H/'workspace.tar.gz'),manifest_sha256=sha(H/'workspace-inputs.json'),
 source_sha256=contract['source_sha256'],input_files=len(inventory)),indent=2)+'\n')
print(json.dumps(dict(passed=True,input_files=len(inventory),archive_bytes=(H/'workspace.tar.gz').stat().st_size,GPU_used=False)))
