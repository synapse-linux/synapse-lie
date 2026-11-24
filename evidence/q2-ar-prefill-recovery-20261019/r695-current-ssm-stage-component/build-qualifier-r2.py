# SPDX-License-Identifier: MIT
"""Link the exact R617 object; never rebuild numerical kernels for a qualifier."""
import hashlib,json,os,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
B=R/'build/ssm-current-stages-qualifier-r695'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
a=read(H.parent/'r694-current-ssm-stage-preparation/ISA-audit.json')
assert a['passed'];obj=R/a['object']['path'];assert sha(obj)==a['object']['sha256']
image=R/a['image']['path'];assert sha(image)==a['image']['sha256']
import sys;sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
import yaml
raw=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
meta=yaml.safe_load(raw[raw.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
boundary=[x['.name']for x in meta if 'SsmConvBoundaryKernel'in x['.name']];assert len(boundary)==1
symbols=dict(NATIVE=a['resources']['parent']['symbol'],CANDIDATE=a['resources']['candidate']['symbol'],BOUNDARY=boundary[0])
argv=['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_q8_tap_cache_component'),'-B',str(B),
    '-DLIE_SSM_COMPONENT=current-stages','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DPython3_EXECUTABLE=/usr/bin/python3','-DLIE_SSM_OBJECT='+str(obj),'-DLIE_SSM_OBJECT_SHA256='+sha(obj)]
argv+=['-DLIE_SSM_'+k+'_SYMBOL='+v for k,v in symbols.items()]
commands=[]
for label,call in[('configure-r2',argv),('build-r2',['cmake','--build',str(B),'--parallel','1']),
    ('CTest-r2',['ctest','--test-dir',str(B),'-V','--output-on-failure','-j','1'])]:
    with(H/('qualifier-'+label+'.log')).open('xb')as out:
        p=subprocess.run(call,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=900)
    commands.append(dict(label=label,argv=call,actual_exit_code=p.returncode))
    (H/'qualifier-build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,p.returncode,flush=True)
    if p.returncode:raise SystemExit(p.returncode)
assert sha(obj)==a['object']['sha256']
exe=B/'lie-ssm-current-stages-qualify';images=extract_codeobjects(exe,H/'qualifier-images')
found=[p for p in images if sha(p)==sha(image)];assert len(found)==1
p=subprocess.run([str(exe),'--build-info'],capture_output=True,timeout=20)
(H/'masked-build-info.log').write_bytes(p.stdout);assert p.returncode==0
info=json.loads(p.stdout);assert info['operator']=='ssm-current-stage-diagnostic'and not info['performance_assessed']
paths=['kernels/hip/qwen_flash/f16_projection_body.inc','kernels/hip/qwen_flash/ssm_q8_address_kernel.inc','kernels/hip/qwen_flash/ssm_q8_buffer.hpp','include/lie/qwen_ssm_q8_address.h','tools/qualification/ssm-current-stages-probe.hip','tools/qualification/ssm-wave16-gpu.cpp','tools/qualification/ssm-probe-graph.h',
    'tools/qualification/review-ssm-q8-tap-cache.py','tools/qualification/review-ssm-register-b.py',
    'tools/qualification/review-ssm-wave16.py','tools/qualification/ssm-current-stages-probe.h','tools/qualification/ssm-current-stages-entry.inc','tools/qualification/ssm-current-stages-graph.h','tools/qualification/ssm-current-stages-capture.hpp','tools/qualification/kernel-stage-capture.hpp','tools/qualification/kernel-stage-mark.hpp','tools/qualification/ssm-current-stages-compose.py','tools/qualification/review-ssm-stages.py','tools/qualification/test-ssm-stage-capture.cpp','tools/qualification/test-hc-moe-stage-capture.cpp',
    'tools/qualification/review-ssm-current-stages.py','tools/qualification/test-ssm-current-stages-review.py',
    'tools/qualification/capture-loaded-main.cpp','tools/qualification/ssm-compact-q8-graph.h',
    'src/models/qwen_f16_projection.c','src/models/qwen_stage.c','src/models/qwen_ssm_operand.c',
    'src/models/qwen_q8_planar.c',
    'tools/qualification/test-ssm-q8-tap-cache-review.py','tools/qualification/test-ssm-scale-register-graph.c',
    'tools/qualification/ssm_q8_tap_cache_component/CMakeLists.txt']
result=dict(passed=True,GPU_used=False,numerical_object_recompiled=False,
    object=a['object'],image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size),
    binary=dict(path=str(exe.relative_to(R)),sha256=sha(exe),bytes=exe.stat().st_size,build_info=info),
    symbols=symbols,CPU_CTests=20,source_sha256={p:sha(R/p)for p in paths},
    actual_GPU_numerics_qualified=False,performance_assessed=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=20,numerical_object_recompiled=False,binary_sha256=sha(exe))))
