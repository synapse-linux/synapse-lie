# SPDX-License-Identifier: MIT
"""Local masked build: unchanged native control plus one reuse-aware candidate."""
import hashlib,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-reuse4-r659'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
prior=read(H.parent/'r657-q2-grid4-preparation/static-audit.json')
native,=(R/'build/q2-grid4-r657').rglob('routed.hip.o')
assert sha(native)==prior['original_object_sha256']
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/q2_reuse4'),'-B',str(B),
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DPython3_EXECUTABLE='+sys.executable,
    '-DLIE_Q2_NATIVE_OBJECT='+str(native)],['cmake','--build',str(B),'--parallel','1']]
done=[]
for i,argv in enumerate(commands):
    with(H/f'corrected-build-{i}.log').open('x')as log:
        child=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT)
    done.append(dict(argv=argv,actual_exit_code=child.returncode))
    (H/'corrected-build-commands.json').write_text(json.dumps(done,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)
assert sha(native)==prior['original_object_sha256']
binary=B/'lie-q2-reuse4-qualify'
child=subprocess.run([str(binary),'--build-info'],capture_output=True,text=True,timeout=30)
(H/'masked-build-info.stdout.log').write_text(child.stdout)
(H/'masked-build-info.stderr.log').write_text(child.stderr)
assert child.returncode==0 and not child.stderr
info=json.loads(child.stdout)
assert info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='q2-reuse4',
    timing_conditioning_calls=2,timing_repeats=8,performance_assessed=False)
out=dict(passed=True,GPU_used=False,actual_numerical_GPU_build=True,remote_build=False,
    numerical_GPU_execution=False,performance_assessed=False,commands=done,
    binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size),
    native_object=dict(path=str(native.relative_to(R)),sha256=sha(native)),
    native_rebuild=False,build_info=info,normal_default_changed=False,future_grant=False)
(H/'corrected-build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
