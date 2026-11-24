# SPDX-License-Identifier: MIT
"""Link exact R630 numerical objects into stronger complete operator clients."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-code-address-component-r631'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
prep_path=R/'docs/development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json'
prep=read(prep_path);audit=read(R/prep['ISA_audit'])
assert prep['passed']and not prep['GPU_used']and prep['normal_functions_exact']==42
for n,digest in prep['source_sha256'].items():assert sha(R/n)==digest,n
objects={role:R/audit['objects'][key]['path']for role,key in [('NATIVE','original'),('GLOBAL32','global32'),('BUFFER128','buffer128')]}
for role,key in [('NATIVE','original'),('GLOBAL32','global32'),('BUFFER128','buffer128')]:
    assert sha(objects[role])==audit['objects'][key]['sha256']
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/q2_code_address_component'),'-B',str(B),
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    *['-DLIE_Q2_'+k+'_OBJECT='+str(v)for k,v in objects.items()]],
    ['cmake','--build',str(B),'--parallel','2']]
results=[]
for i,command in enumerate(commands):
    with(H/('build-'+str(i)+'.log')).open('x')as log:
        p=subprocess.run(command,cwd=R,stdout=log,stderr=subprocess.STDOUT)
    results.append(dict(argv=command,actual_exit_code=p.returncode))
    (H/'build-commands.json').write_text(json.dumps(results,indent=2)+'\n')
    if p.returncode:raise SystemExit(p.returncode)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('component_fixture_composition',R/'tools/qualification/q2-code-address-compose.py')
composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
template=(R/'tools/qualification/q2-wave-gpu.cpp').read_text()
clients={}
for role,parent in [('global32','original'),('buffer128','global32')]:
    image_keys={'parent':parent,'candidate':role};contracts={};pins={}
    for name,key in image_keys.items():
        resource=audit['resources']['selected'if key=='original'else key]
        path=R/audit['images'][key]['path'];symbol=resource['symbol']
        _,_,body=function_extent(path,symbol)
        contracts[name]=dict(path=str(path),symbol=symbol,function_sha256=hashlib.sha256(body).hexdigest())
        pins[name]=dict(path=str(path.relative_to(R)),sha256=sha(path),bytes=path.stat().st_size,
            symbol=symbol,display_name=subprocess.check_output(['c++filt',symbol],text=True).strip())
    product=B/('lie-q2-code-'+role+'-component')
    embedded=verify_expected_codeobjects(product,H/(role+'-composed-images'),contracts)
    source=B/('q2-code-'+role+'-component.cpp')
    assert source.read_text()==composer.compose(template,role)
    r=subprocess.run([str(product),'--build-info'],capture_output=True,text=True,timeout=30)
    (H/(role+'-masked-preflight.json')).write_text(r.stdout)
    assert r.returncode==0 and not r.stderr
    info=json.loads(r.stdout)
    assert info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='q2-code-'+role,
        timing_conditioning_calls=2,timing_repeats=8,performance_assessed=False)
    clients[role]=dict(path=str(product.relative_to(R)),sha256=sha(product),bytes=product.stat().st_size,
        build_info=info,images=pins,embedded_images=embedded,composed_source_sha256=sha(source),
        parent_kind='native'if parent=='original'else parent)
sources=['tools/qualification/q2_code_address_component/CMakeLists.txt','tools/qualification/q2-code-address-compose.py',
    'tools/qualification/q2-wave-gpu.cpp','tools/qualification/q2-probe-common.hpp','tools/qualification/q2-full-array-proof.hpp',
    'tools/qualification/capture-loaded-main.cpp','tools/qualification/capture-loaded-hip-code.hpp',
    'tools/qualification/review-q2-code-address.py','tools/qualification/review-q2-code-address-window.py',
    'tools/qualification/review-q2-code-reuse.py','tools/qualification/q2-array-oracle.py',
    'tools/qualification/review-attention-mask-union-run.py','tools/qualification/test-q2-code-address-review.py']
record=dict(passed=True,GPU_used=False,clients=clients,numerical_objects_reused_exact=True,
    native_functions_preserved=42,prior_preparation_sha256=sha(prep_path),
    source_sha256={n:sha(R/n)for n in sources},commands=results,
    actual_loaded_module_capture=False,numerical_GPU_qualified=False,performance_assessed=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,clients=2,numerical_objects_reused_exact=True,
    complete_image_roles_verified=4,strict_graph_edge_checks_enabled=True)))
