# SPDX-License-Identifier: MIT
"""Freeze a host-only qualifier over the exact closed R728 numerical objects."""
import ast,hashlib,io,json,shutil,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=E/'r728-attention-chunk2048-preparation'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert read(H/'reader-verification.json')['passed']
assert read(H/'log-reader-thermal/result.json')['exit_code']==0
label='lie-attention-chunk2048-qualifier-build-20261105-r729'
source=(B/'build-controller.py').read_text().replace('lie-attention-chunk2048-build-20261105-r728',label).replace('synapse-lie.attention-chunk2048-masked-build.v1','synapse-lie.attention-chunk2048-qualifier-masked-build.v1')
tree=ast.parse(source);node=next(x for x in tree.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='INSTALLED'for t in x.targets))
installed=ast.literal_eval(node.value)
prior=read(E/'r726-hc-up-ordered-component/window-plan.json')
installed += [x['path']for x in prior['installed_files']if'numpy'in x['path']]
lines=source.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(installed)+'\n'];(H/'build-controller.py').write_text(''.join(lines))
for name in ['owned-build-helpers.py','helper-preservation.json','build-controller-base.py','test-build-method.py','launch-build.py','drive-build.py','collect-build.py']:
 shutil.copyfile(B/name,H/name)
(H/'build-case.py').write_text((B/'build-case.py').read_text().replace('build-chunk.py','build-fixture.py'))
(H/'external-build-check.py').write_text((B/'external-build-check.py').read_text().replace('lie-attention-chunk2048-build-20261105-r728',label))
post=read(B/'post-release-static-review.json');assert post['passed']and post['original_failure_preserved']and not post['original_frozen_build_gate_passed']
package=H/'package-inputs';package.mkdir(exist_ok=False)
names=['LICENSE','third_party/gufo-NOTICE','src/models/qwen_attention.c','src/models/qwen_attention_view.c','src/dispatch.c',
 'tools/qualification/attention-chunk2048.h','tools/qualification/attention-chunk2048-plan.c','tools/qualification/attention-chunk2048-entry.inc',
 'tools/qualification/attention-chunk2048-compose.py','tools/qualification/test-attention-chunk2048-entry.cpp','tools/qualification/test-attention-chunk2048-compose.py',
 'tools/qualification/attention_chunk2048/CMakeLists.txt','tools/qualification/attention-query-group-plan.c','tools/qualification/attention-query-group.h',
 'tools/qualification/attention-qk-tagged.h','tools/qualification/attention-qk-prune-entry.inc','tools/qualification/attention-query-group-gpu.cpp',
 'tools/qualification/attention-chunk2048-fixture-compose.py','tools/qualification/attention_chunk2048_cases.py',
 'tools/qualification/test-attention-chunk2048-fixture-compose.py','tools/qualification/test-attention-chunk2048-review.py',
 'tools/qualification/attention_chunk2048_qualification/CMakeLists.txt','tools/qualification/review-attention-query-group.py',
 'tools/qualification/test-attention-query-group-review.py','tools/qualification/hip_codeobjects.py','tools/qualification/amdgpu_function_isa.py',
 'tools/qualification/capture-loaded-hip-code.hpp','kernels/hip/qwen_flash/attention_wmma.hpp','kernels/hip/qwen_flash/attention_qk_compact_tag.h',
 'kernels/hip/qwen_flash/scalar.hpp','kernels/hip/qwen_flash/f16_math.hpp']
names+=sorted(str(p.relative_to(R))for p in(R/'include').rglob('*.h'))
mapping={n:R/n for n in names};mapping.update({'build-fixture.py':H/'build-fixture.py'})
for name,pin in post['objects'].items():
 path=R/pin['path'];assert sha(path)==pin['sha256'];mapping[name]=path
for name,path in mapping.items():
 assert path.is_file()and not path.is_symlink();out=package/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
contract=dict(objects_sha256={n:x['sha256']for n,x in post['objects'].items()},
 expected_image_sha256={r:v['image_sha256']for r,v in post['static_audit']['objects'].items()},
 expected_function_sha256={r:{f['symbol']:f['code_sha256']for f in v['functions'].values()}for r,v in post['static_audit']['objects'].items()},
 expected_build_info=dict(synthetic=True,model_inference=False,target='gfx1151',operator='attention-tagged-chunk2048',records=29,graph_replays=9,
 timed_cases=8,timing_samples_per_case=12,exactness_class='exact-to-parent',parent_queries_per_CTA=4,candidate_queries_per_CTA=4,pair_abs=0,pair_rel=0,
 FP64_abs=.001,FP64_rel=.001,model_performance_assessed=False))
(package/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
inventory={str(p.relative_to(package)):dict(bytes=p.stat().st_size,sha256=sha(p))for p in package.rglob('*')if p.is_file()}
(H/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
with tarfile.open(H/'workspace.tar.gz','w:gz')as archive:
 for name,pin in sorted(inventory.items()):
  info=tarfile.TarInfo(name);info.size=pin['bytes'];info.mode=0o644;archive.addfile(info,io.BytesIO((package/name).read_bytes()))
(H/'workspace-export.json').write_text(json.dumps(dict(passed=True,GPU_used=False,host_qualifier_only=True,numerical_recompile_planned=False,
 archive_sha256=sha(H/'workspace.tar.gz'),manifest_sha256=sha(H/'workspace-inputs.json'),
 source_sha256={str(p.relative_to(R)):sha(p)for p in mapping.values()},input_files=len(inventory)),indent=2)+'\n')
print(json.dumps(dict(passed=True,files=len(inventory),stage_bytes=(H/'workspace.tar.gz').stat().st_size,GPU_used=False)))
