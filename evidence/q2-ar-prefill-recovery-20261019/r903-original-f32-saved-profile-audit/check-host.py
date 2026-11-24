# SPDX-License-Identifier: MIT
"""CPU-only admission/ABI fixtures; no numerical model computation."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=H/'host-controls';B.mkdir(exist_ok=False)
base=['-Wall','-Wextra','-Werror','-pedantic','-I'+str(R/'include')]
cpp=B/'abi.cpp';cpp.write_text('#include "lie/qwen_f32_projection.h"\n#include "lie/hip_qwen_f32_projection.h"\nint main(){lie_qwen_f32_projection_plan p{};return lie_qwen_f32_projection_plan_make(nullptr,&p);}\n')
commands=[
 ['clang','-std=c17','-O2',*base,str(R/'tests/test_qwen_f32_projection.c'),'-o',str(B/'normal')],
 [str(B/'normal')],
 ['clang++','-std=c++20','-O2',*base,str(cpp),'-o',str(B/'abi')],
 [str(B/'abi')],
 ['clang','-std=c17','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer',*base,str(R/'tests/test_qwen_f32_projection.c'),'-o',str(B/'sanitized')],
 [str(B/'sanitized')]]
rows=[]
for index,argv in enumerate(commands):
 env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
 result=subprocess.run(argv,capture_output=True,env=env,timeout=30)
 (B/f'{index:02d}.stdout').write_bytes(result.stdout);(B/f'{index:02d}.stderr').write_bytes(result.stderr)
 rows.append(dict(argv=argv,actual_exit_code=result.returncode))
 (H/'host-checks.json').write_text(json.dumps(dict(passed=all(x['actual_exit_code']==0 for x in rows),commands=rows,source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest()for n in ['tests/test_qwen_f32_projection.c','include/lie/qwen_f32_projection.h','include/lie/hip_qwen_f32_projection.h','kernels/hip/qwen_flash/f32_projection.hip','kernels/hip/qwen_flash/matrix_runtime.cpp']},GPU_numerics_verified=False,GPU_speed_measured=False,new_GPU_run=False),indent=2)+'\n')
 if result.returncode:print(json.dumps(dict(step=index,actual_exit_code=result.returncode)));raise SystemExit(1)
print(json.dumps(dict(passed=True,C17_admission=True,CXX20_header_ABI=True,ASan_UBSan_LSan=True,GPU_numerics_verified=False,new_GPU_run=False)))
