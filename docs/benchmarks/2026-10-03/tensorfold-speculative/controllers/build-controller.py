# SPDX-License-Identifier: MIT
from pathlib import Path
import importlib.util,json,sys
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
cap=root/'capsules/83a3df4992267f92'
proof=root/'evidence/tensorfold-drafts-build-r1';proof.mkdir(exist_ok=False)
build=root/'builds/tensorfold-drafts-r1';build.mkdir(parents=True,exist_ok=False)
spec=importlib.util.spec_from_file_location('owned_container',cap/'tools/spark-container.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
mounts=[(str(cap),str(cap),False),(str(build),str(build),True),(str(proof),str(proof),True)]
env={'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','LC_ALL':'C','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
for mode,kind,sanitize in [('debug','Debug','OFF'),('asan','Debug','ON'),('release','Release','OFF')]:
 b=build/mode
 commands=[['cmake','-S',str(cap),'-B',str(b),'-DLIE_TENSORFOLD_PATH=ON','-DLIE_CORE_ONLY=ON','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE='+kind,'-DLIE_SANITIZERS='+sanitize],['cmake','--build',str(b),'--parallel','2','--target','synapse-lie-bench','test-tensorfold-path'],['ctest','--test-dir',str(b),'--output-on-failure','-R','^(tensorfold-path-(owner|cli)|spark-fan-thermal)-cpu$']]
 body='import json,subprocess,sys\ncommands='+repr(commands)+'\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n'
 out=proof/mode;out.mkdir()
 code=runner.run(root,cap,out,['python3','-B','-c',body],mounts=mounts,env=env,budget_mib=4096,timeout=1800)
 print(json.dumps({'mode':mode,'exit_code':code}),flush=True)
 if code:sys.exit(code)
