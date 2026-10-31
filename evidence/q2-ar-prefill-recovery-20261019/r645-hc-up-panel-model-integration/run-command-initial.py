# SPDX-License-Identifier: MIT
"""Retain exact local command output and every observed exit, including failures."""
import json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
label=sys.argv[1];argv=sys.argv[2:]
log=H/(label+'.log');assert not log.exists(),log
start=time.monotonic()
p=subprocess.run(argv,cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
log.write_bytes(p.stdout)
path=H/'actual-commands.json'
commands=json.loads(path.read_text()) if path.exists() else []
commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode,seconds=time.monotonic()-start,GPU_visible=False))
path.write_text(json.dumps(commands,indent=2)+'\n')
print(json.dumps(commands[-1]),flush=True)
if p.returncode:print(p.stdout.decode(errors='replace')[-4000:],flush=True)
sys.exit(p.returncode)
