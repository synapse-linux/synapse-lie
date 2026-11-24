# SPDX-License-Identifier: MIT
"""Retain exact local command output and every observed exit, including failures."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
args=sys.argv[1:];cwd=R
if args[:1]==['--cwd']:
 cwd=Path(args[1]).resolve();assert cwd.is_relative_to(R)
 args=args[2:]
label=args[0];argv=args[1:]
log=H/(label+'.log');assert not log.exists(),log
inputs={}
if '-c' in argv:
 source=Path(argv[argv.index('-c')+1]).resolve()
 inputs[str(source.relative_to(R))]=hashlib.sha256(source.read_bytes()).hexdigest()
 for pattern in ('include/lie/*mirror*.h','include/lie/qwen*panel*.h',
                 'adapters/hip/qwen-hc-up-panel-*.inc',
                 'build/hc-up-panel-model-r645/source/**/*.hpp'):
  for p in R.glob(pattern):inputs[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
start=time.monotonic()
p=subprocess.run(argv,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
log.write_bytes(p.stdout)
for name,digest in inputs.items():
 assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,('input changed while compiling',name)
path=H/'actual-commands.json'
commands=json.loads(path.read_text()) if path.exists() else []
commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode,cwd=str(cwd),seconds=time.monotonic()-start,GPU_visible=False,input_sha256=inputs))
path.write_text(json.dumps(commands,indent=2)+'\n')
print(json.dumps(commands[-1]),flush=True)
if p.returncode:print(p.stdout.decode(errors='replace')[-4000:],flush=True)
sys.exit(p.returncode)
