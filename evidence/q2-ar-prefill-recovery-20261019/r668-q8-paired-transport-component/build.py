# SPDX-License-Identifier: MIT
"""Link the exact R667 object into the complete original Q8 qualification client."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
a=read(E/'r667-q8-paired-transport-preparation/static-audit.json');assert a['passed']and a['wide_LDS_pair_instructions_realized']
obj=a['objects']['paired_transport'];assert sha(R/obj['path'])==obj['sha256']
for n,w in a['source_sha256'].items():assert sha(R/n)==w
B=R/'build/q8-paired-transport-qualifier-r668'
args=['cmake','-G','Ninja','-S',str(R/'tools/qualification/q8_k_paired_transport_component'),'-B',str(B),
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DPython3_EXECUTABLE=/usr/bin/python3','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DLIE_VECTOR_OBJECT='+str(R/obj['path']),'-DLIE_VECTOR_OBJECT_SHA256='+obj['sha256'],
    '-DLIE_Q8_PAIRED_TRANSPORT_SYMBOL='+a['symbols']['candidate']]
commands=[]
def run(name,argv,expected=0):
    with(H/(name+'.log')).open('xb')as out:p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT)
    commands.append(dict(label=name,argv=argv,actual_exit_code=p.returncode,expected_exit_code=expected))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    if p.returncode!=expected:raise SystemExit(p.returncode or 1)
run('configure',args)
run('build',['cmake','--build',str(B),'-j','1'])
run('CTest',['ctest','--test-dir',str(B),'--output-on-failure','-j','1'])
wrong=[x.replace(str(B),str(B)+'-wrong-object')if x==str(B)else '-DLIE_VECTOR_OBJECT_SHA256='+'0'*64 if x.startswith('-DLIE_VECTOR_OBJECT_SHA256=')else x for x in args]
run('wrong-object-refusal',wrong,1)
assert 'The exact audited paired-transport object digest is required'in(H/'wrong-object-refusal.log').read_text()
binary=B/'lie-q8-k-paired-transport-qualify'
p=subprocess.run([str(binary),'--build-info'],capture_output=True,timeout=20)
(H/'build-info.stdout.json').write_bytes(p.stdout);(H/'build-info.stderr').write_bytes(p.stderr)
assert p.returncode==0;info=json.loads(p.stdout)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
from amdgpu_function_isa import function_extent
image=R/a['images']['paired_transport']['path']
roles={role:dict(path=str(image),symbol=symbol,function_sha256=hashlib.sha256(function_extent(image,symbol)[2]).hexdigest())
    for role,symbol in [('parent',a['symbols']['native']),('candidate',a['symbols']['candidate'])]}
images=verify_expected_codeobjects(binary,H/'binary-images',roles)
current=(R/'tools/qualification/q8-k-row-pairs-gpu.cpp').read_bytes()
before=subprocess.check_output(['git','show','8fefef55b:tools/qualification/q8-k-row-pairs-gpu.cpp'],cwd=R)
anchor=b' if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;'
assert before.count(anchor)==current.count(anchor)==1
assert before.split(anchor)[1]==current.split(anchor)[1],'Numerical and timed fixture body changed'
def graph(raw):return raw.split(b'static void graph_check(',1)[1].split(b'int main(',1)[0]
assert graph(before)==graph(current)
for n in ['q8-qualification-common.hpp','review-q8-k-row-pairs.py','review-q8-fixed-k.py','q8-compact-scales-graph.h']:
    original=subprocess.check_output(['git','show','8fefef55b:tools/qualification/'+n],cwd=R)
    assert original==(R/'tools/qualification'/n).read_bytes(),n
sources=['tools/qualification/q8-k-row-pairs-gpu.cpp','tools/qualification/q8-compact-scales-graph.h',
    'tools/qualification/q8_compact_scales_component/CMakeLists.txt','tools/qualification/q8_k_paired_transport_component/CMakeLists.txt',
    'tools/qualification/review-q8-compact-scales.py','tools/qualification/test-q8-compact-scales-review.py',
    'tools/qualification/review-q8-k-row-pairs.py','tools/qualification/review-q8-fixed-k.py',
    'tools/qualification/q8-qualification-common.hpp','tools/qualification/capture-loaded-main.cpp',
    'tools/qualification/capture-loaded-hip-code.hpp']
source_hashes=dict(a['source_sha256']);source_hashes.update({n:sha(R/n)for n in sources})
out=dict(passed=True,GPU_used=False,numerical_object_recompiled=False,object=obj,
    image=dict(a['images']['paired_transport'],bytes=image.stat().st_size),
    binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size,build_info=info),
    graph_symbols=dict(native=a['symbols']['native'],candidate=a['symbols']['candidate']),
    exact_linked_images=images,CPU_CTests=3,actual_wrong_object_digest_refused=True,
    complete_numerical_graph_and_timing_fixture_body_unchanged=True,
    original_array_FP64_and_rejection_oracles_unchanged=True,source_sha256=source_hashes,
    actual_GPU_numerics_qualified=False,performance_assessed=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_CTests=3,exact_object_linked=True,fixture_binary_sha256=sha(binary),GPU_used=False)))
