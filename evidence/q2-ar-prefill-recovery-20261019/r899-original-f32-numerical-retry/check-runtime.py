# SPDX-License-Identifier: MIT
import json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
rows=[]
for name,extra in [('normal',['-O2']),('sanitized',['-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie'])]:
 out=H/('matrix-runtime-'+name)
 argv=['/usr/bin/cc','-std=c17','-g','-Wall','-Wextra','-Werror','-Iinclude',*extra,'tests/test_matrix_runtime.c','src/matrix_runtime.c','src/models/qwen_blas.c','-pthread','-o',str(out)]
 for phase,cmd in [('compile',argv),('run',[str(out)])]:
  with(H/(name+'-'+phase+'.stdout')).open('xb')as stdout,(H/(name+'-'+phase+'.stderr')).open('xb')as stderr:
   r=subprocess.run(cmd,cwd=R,stdout=stdout,stderr=stderr,timeout=90)
  rows.append(dict(name=name,phase=phase,argv=cmd,actual_exit_code=r.returncode))
  (H/'runtime-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
  assert r.returncode==0
(H/'runtime-controls.json').write_text(json.dumps(dict(passed=True,normal_and_ASan_UBSan=True,actual_C17_runtime=True,GPU_used=False,model_inference=False,future_grant=False),indent=2)+'\n')
