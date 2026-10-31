# SPDX-License-Identifier: MIT
"""Link audited images with the synthetic fixture; only masked build-info runs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/hc-up-panel-qualifier-r643-arguments'
assert all(os.environ.get(x)=='-1' for x in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=json.loads((H/'build-receipt.json').read_bytes());a=json.loads((H/'isa-receipt.json').read_bytes())
assert b['passed'] and a['passed'] and not b['GPU_used'] and not a['GPU_used']
for p,want in b['source_sha256'].items():assert sha(R/p)==want,p
n=json.loads((H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json').read_bytes())
configure=['cmake','-G','Ninja','-S',str(R/'tools/qualification/hc_up_panel_component'),'-B',str(B),
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151']
for role in ('pack','deferred','view','core','matrix','model'):
    item=b['objects'][role] if role in b['objects'] else n['archives'][role]
    p=R/item['path'];assert sha(p)==item['sha256'],role
    configure+=['-DLIE_HCP_'+role.upper()+'='+str(p),'-DLIE_HCP_'+role.upper()+'_SHA256='+item['sha256']]
commands=[]
for label,argv in [('configure',configure),('link',['cmake','--build',str(B),'--parallel','2']),
    ('masked-build-info',[str(B/'lie-hc-up-panel-qualify'),'--build-info'])]:
    child=subprocess.run(argv,cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=600)
    (H/('qualifier-'+label+'.log')).write_bytes(child.stdout)
    commands.append(dict(label=label,argv=argv,actual_exit_code=child.returncode))
    (H/'qualifier-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(label=label,actual_exit_code=child.returncode)),flush=True)
    if child.returncode:
        print(child.stdout.decode(errors='replace')[-7000:],flush=True);raise SystemExit(child.returncode)
binary=B/'lie-hc-up-panel-qualify';frozen=H/'lie-hc-up-panel-qualify.frozen'
shutil.copyfile(binary,frozen);frozen.chmod(0o755)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images=extract_codeobjects(frozen,H/'qualifier-complete-images-arguments')
expected={}
for role,key in [('parent','deferred'),('candidate','view'),('carry','pack')]:
    item=a['complete_images'][key];raw=(R/item['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==item['sha256']
    assert sum(p.read_bytes()==raw for p in images)==1,(role,'complete embedded image absent')
    p=H/('expected-'+role+'.hsaco');p.write_bytes(raw)
    expected[role]=dict(path=str(p.relative_to(R)),sha256=sha(p),private_role=key,
        scope='Native and private consumer in one image' if key!='pack' else 'Raw integer packer image')
info=json.loads((H/'qualifier-masked-build-info.log').read_bytes())
assert info['exactness_class']=='exact-to-parent' and info['numerical_records']==35
sources=['tools/qualification/hc-up-panel-gpu.cpp','tools/qualification/hc-mix-fixture.hpp',
    'tools/qualification/hc_up_panel_component/CMakeLists.txt','tools/qualification/capture-loaded-hip-code.hpp']
record=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    commands=commands,build_info=info,binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary)),
    frozen_binary=dict(path=str(frozen.relative_to(R)),sha256=sha(frozen)),
    expected_images=expected,complete_embedded_images=len(images),
    all_three_exact_expected_images_embedded=True,
    source_sha256={p:sha(R/p) for p in sources},build_receipt_sha256=sha(H/'build-receipt.json'),
    isa_receipt_sha256=sha(H/'isa-receipt.json'),fixture_build_source_sha256=sha(__file__),
    actual_GPU_pack_or_consumer_launch_verified=False,GPU_numerical_parity_verified=False,
    model_caller_connected=False,normal_selected=False)
(H/'qualifier-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,exact_expected_images=3,complete_embedded_images=len(images))),flush=True)
