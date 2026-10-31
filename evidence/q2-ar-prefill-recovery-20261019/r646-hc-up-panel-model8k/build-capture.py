# SPDX-License-Identifier: MIT
"""Only extend post-measurement capture to the three R644 whole images."""
from collections import Counter
import hashlib,json,os,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/hc-up-panel-model8k-r646'
B.mkdir(exist_ok=False)
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
parent=json.loads((H.parent/'r645-hc-up-panel-model-integration/linked-model-receipt.json').read_text())
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
source=R/'tools/qualification/indexer-carry-main.cpp';old=source.read_text()
a='    const auto scope = lie::qualify::LoadedImageScope::native_and_candidate;'
b='    const auto scope = lie::qualify::LoadedImageScope::three_arm_carry;'
assert old.count(a)==1
candidate=H/'capture-main.cpp';candidate.write_text(old.replace(a,b));assert candidate.read_text().replace(b,a)==old
commands=[]
def run(label,argv,cwd=R):
 with (H/(label+'.log')).open('xb')as out:
  result=subprocess.run(list(map(str,argv)),cwd=cwd,stdout=out,stderr=subprocess.STDOUT)
 commands.append(dict(label=label,argv=list(map(str,argv)),cwd=str(cwd),actual_exit_code=result.returncode))
 (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,result.returncode,flush=True)
 if result.returncode:raise SystemExit(result.returncode)
obj=B/'hc-up-panel-capture-main.o'
run('compile-capture',['/usr/bin/c++','-std=c++20','-O2','-Wall','-Wextra','-Werror',
 '-DLIE_QUALIFY_INDEXER_NORMAL_DELIVERY=1','-I/opt/rocm/include','-I'+str(R/'tools/qualification'),'-c',candidate,'-o',obj])
recipe=parent['link_commands']['captured'];a=recipe['argv']
oldobj=str(R/'build/q2-indexer-carry-normal-r406/indexer-carry-normal-main.o');assert a.count(oldobj)==1
argv=[str(obj)if x==oldobj else x for x in a];output=B/'synapse-lie-bench-captured';argv[argv.index('-o')+1]=str(output)
argv=[x.replace(str(R/'build/hc-up-panel-model-r645/captured-link'),str(B/'captured-link'))for x in argv]
run('link-captured',argv,Path(recipe['cwd']))
run('masked-captured',[output,'--suite','core','--build-info'])
with output.open('rb')as f:digest=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
assert digest==parent['hip_fatbin_sha256']
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
result=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
 capture_only_scope_change=True,canonical_source_sha256=sha(source),private_source_sha256=sha(candidate),
 numerical_GPU_objects_recompiled=False,model_or_core_source_recompiled=False,
 hip_fatbin_sha256=digest,all37_model_images_unchanged=True,
 binary=dict(path=str(output.relative_to(R)),sha256=sha(output)),
 wrapper_object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),
 retained_R645_receipt_sha256=sha(H.parent/'r645-hc-up-panel-model-integration/linked-model-receipt.json'),
 source_sha256={str(p.relative_to(R)):sha(p)for p in (source,candidate,R/'tools/qualification/capture-loaded-hip-code.hpp',R/'tools/qualification/prefill-boundary-probe.h')},
 link_command=dict(argv=argv,cwd=recipe['cwd']),commands=commands)
(H/'capture-build-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,binary=result['binary'],GPU_used=False)))
