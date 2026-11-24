# SPDX-License-Identifier: MIT
"""Configure the real runtime leaf and inspect its selected compile/link inputs.

No runtime target is built here. Actual incremental host compiles/links are
retained separately; no extra numerical GPU compilation is requested.
"""
import hashlib,json,os,shlex,shutil,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-reuse4-binding-r661-r2';T=R/'build/q2-reuse4-model-contract-r661'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
qualified=read(E/'r659-q2-reuse4-preparation/static-audit.json')['candidate_object']
obj=R/qualified['path'];assert sha(obj)==qualified['sha256']
B.mkdir(exist_ok=True)
src=B/'source'
if not src.exists():
    shutil.copytree(R/'build/q2-indexer-carry-normal-r406/provider-source',src)
    shutil.copytree(R/'build/hc-up-panel-normal-r648/source',src,dirs_exist_ok=True)
executor=src/'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
assert executor.read_bytes()in[(T/'executor.cpp.native').read_bytes(),(T/'executor.cpp').read_bytes()]
executor.write_bytes((T/'executor.cpp').read_bytes())
commands=[]
def run(label,argv,expected=0):
    argv=list(map(str,argv))
    child=subprocess.run(argv,cwd=R,capture_output=True,text=True,timeout=300)
    (H/('final-'+label+'.stdout.log')).write_text(child.stdout);(H/('final-'+label+'.stderr.log')).write_text(child.stderr)
    commands.append(dict(label=label,argv=argv,actual_exit_code=child.returncode,expected_exit_code=expected))
    (H/'binding-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    assert child.returncode==expected,(label,child.stdout[-2000:],child.stderr[-3500:])
    return child
build=B/'runtime'
run('runtime-leaf-configure',['cmake','-G','Ninja','-S',R/'cmake/gufo-runtime','-B',build,
    '-DGUFO_SOURCE='+str(src),'-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DLIE_HIP_ARCHITECTURE=gfx1151',
    '-DENGINE_ENABLE_HIP=ON','-DLIE_QWEN_Q2_OPTIMIZED=ON','-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
    '-DLIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=ON',
    '-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT='+str(obj),
    '-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT_SHA256='+qualified['sha256'],
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
rows=read(build/'compile_commands.json')
selected={}
for role,end in [('executor','/executor.cpp'),('C17_submit','/qwen_q2_reuse4_submit.c'),('residency','/q2_reuse4_residency.hip')]:
    row,=[x for x in rows if x['file'].endswith(end)]
    argv=shlex.split(row['command']);assert '-DLIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1'in argv
    if role=='C17_submit':assert '-std=c17'in argv
    if role=='residency':assert '--offload-host-only'in argv
    selected[role]=row
assert not any(x['file'].endswith('/q2-reuse4-probe.hip')for x in rows)
assert str(obj)in(build/'build.ninja').read_text()
assert sha(build/'lie-q2-reuse4/q2-reuse4-generated.hpp')==sha(R/'build/q2-reuse4-r659/q2-reuse4-generated.hpp')
script=H/'object-check.cmake'
script.write_text('''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
include("${ROOT}/cmake/qwen-q2-reuse4-model.cmake")
lie_qwen_q2_reuse4_model_object_check()
''')
base=['cmake','-DROOT='+str(R),'-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT='+str(obj),
    '-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT_SHA256='+qualified['sha256']]
run('qualified-object-pin',base+['-P',script])
for label,path,digest in [('missing-object',B/'absent.o',qualified['sha256']),
    ('relative-object',Path('relative.o'),qualified['sha256']),('wrong-object-hash',obj,'0'*64),
    ('malformed-object-hash',obj,'g'*64)]:
    run(label,['cmake','-DROOT='+str(R),'-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT='+str(path),
        '-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT_SHA256='+digest,'-P',script],expected=1)
symlink=B/'linked.o';symlink.symlink_to(obj)
run('symlink-object',['cmake','-DROOT='+str(R),'-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT='+str(symlink),
    '-DLIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT_SHA256='+qualified['sha256'],'-P',script],expected=1)
source_files=list(read(H/'integration-tests.json')['source_sha256'])+['third_party/gufo/qwen-q2-reuse4-model.json']
out=dict(passed=True,GPU_used=False,configured_actual_runtime_leaf=True,runtime_target_built=False,
    executor_source_sha256=sha(executor),qualified_object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),
    retained_numerical_object_imported=True,numerical_GPU_object_compile_planned=False,
    actual_C17_owner_and_host_only_residency_selected=True,selected_compile_commands=selected,
    expected_object_refusals=5,commands=commands,
    source_sha256={name:sha(R/name)for name in source_files},model_inference=False,future_grant=False)
(H/'binding-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,actual_runtime_leaf=True,object_refusals=5,numerical_build=False)))
