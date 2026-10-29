# SPDX-License-Identifier: MIT
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent; R=H.parents[2]; B=R/'build/q2-panel-owner-r552'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
def run(name,args):
 with (H/('accepted-'+name+'.log')).open('x') as f:
  p=subprocess.run(list(map(str,args)),cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=180)
 commands.append(dict(name=name,argv=list(map(str,args)),exit_code=p.returncode))
 (H/'accepted-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(name,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
run('configure',['cmake','-G','Ninja','-S','tools/qualification/q2_panel_owner','-B',B,'-DCMAKE_BUILD_TYPE=Debug'])
run('build',['cmake','--build',B,'--parallel','2'])
run('ctest',['ctest','--test-dir',B,'--output-on-failure','--parallel','1'])

run('cpp20-header',['c++','-std=c++20','-Wall','-Wextra','-Werror','-pedantic','-Iinclude','-x','c++','-fsyntax-only','-include','lie/qwen_q2_panel_owner.h','/dev/null'])
