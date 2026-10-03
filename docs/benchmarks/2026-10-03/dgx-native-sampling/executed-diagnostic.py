# SPDX-License-Identifier: MIT
from pathlib import Path
import fcntl,hashlib,importlib.util,json,os,sys,time
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark');CAP=ROOT/'capsules/c96f78d2659355ce'
BUILD=ROOT/'builds/native-sampling-cuda-r1';ORIGINAL=ROOT/'capsules/83a3df4992267f92'
OUT=ROOT/'evidence/native-sampling-diagnostic-r1';DRIVER=ROOT/'evidence/native-sampling-driver-r1';OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('diagnostic_container',CAP/'tools/spark-container.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
cache=ROOT/'cache/tensorfold-path-r1';lease=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW);fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
mounts=[(str(CAP),str(CAP),False),(str(ORIGINAL),str(ORIGINAL),False),(str(BUILD),str(BUILD),False),(str(DRIVER),str(DRIVER),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(OUT),str(OUT),True),(str(cache),str(cache),True)]
assert json.loads((ROOT/'evidence/native-sampling-model-r1/result.json').read_text())['exit_code']==0
(OUT/'prose.tokens').write_bytes((ROOT/'evidence/native-sampling-model-r1/prose.tokens').read_bytes())
commands=[['cc','-std=c17','-O3','-Wall','-Wextra','-Werror','-I'+str(CAP/'include'),'-c',str(DRIVER/'capture.c'),'-o',str(OUT/'capture.o')],
 ['g++','-Wl,--wrap=lie_sampler_bf16',str(OUT/'capture.o'),'@'+str(BUILD/'CMakeFiles/synapse-lie-bench.dir/objects1.rsp'),'-o',str(OUT/'capture-bench'),'@'+str(BUILD/'CMakeFiles/synapse-lie-bench.dir/linkLibs.rsp'),'-L/usr/local/cuda/targets/sbsa-linux/lib/stubs','-L/usr/local/cuda/targets/sbsa-linux/lib']]
body='import subprocess,sys,json\nfrom pathlib import Path\nimport os\nos.chdir('+repr(str(BUILD))+')\nfor argv in '+repr(commands)+':\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n'
record={'started_ns':time.time_ns(),'scope':'Diagnostic row observer, no performance evidence; original model/sampler source unchanged','arms':[],'exit_code':125}
try:
 p=OUT/'build';p.mkdir();code=runner.run(ROOT,CAP,p,['python3','-B','-c',body],mounts=mounts,env={'LC_ALL':'C'},budget_mib=4096,timeout=600,lease_fd=lease,thermal_profile='fan-controller-firmware-margin-v1');record['arms'].append({'name':'build','exit_code':code});assert code==0
 env={'LC_ALL':'C','LIE_CAPTURE_FILE':str(OUT/'native-logits.bf16'),'TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','TORCH_EXTENSIONS_DIR':str(cache/'torch'),'TRITON_CACHE_DIR':str(cache/'triton'),'MAX_JOBS':'2'}
 native=[str(OUT/'capture-bench'),'--model',str(MODEL),'--tokens',str(OUT/'prose.tokens'),'--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048','--output-tokens','21','--concurrency','1','--kv-bits','8','--io-workers','16','--memory-budget-mib','112640','--temperature','1','--top-k','20','--top-p','.95','--seed','1234','--sampling','host']
 for name,argv in [('native',native),('original',['python3','-B',str(DRIVER/'capture-original.py'),str(OUT),str(MODEL)])]:
  p=OUT/name;p.mkdir();print(json.dumps({'event':'start','arm':name}),flush=True)
  code=runner.run(ROOT,CAP,p,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=1800,lease_fd=lease,thermal_profile='fan-controller-firmware-margin-v1');record['arms'].append({'name':name,'exit_code':code});assert code==0
  assert (OUT/(name+'-logits.bf16')).stat().st_size==248320*2
 record['exit_code']=0
finally:
 record['ended_ns']=time.time_ns();(OUT/'result.json').write_text(json.dumps(record,indent=2)+'\n');os.close(lease)
print(json.dumps(record),flush=True);sys.exit(record['exit_code'])
