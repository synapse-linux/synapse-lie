# SPDX-License-Identifier: MIT
"""Compile actual shared host callers; retain all qualified numerical objects."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/hc-up-panel-model-r645'
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
prior=json.loads((H.parent/'r482-attention-normal-delivery/build-receipt.json').read_text())
parent=json.loads((H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(R/'build/attention-fixed-surface-normal-tests-r482/executor.cpp')=='c14002eef37472c8581ad8f295dee99cdaa3831c0151e03d4b32ce7d5547a201'
for pin in parent['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
commands=json.loads((H/'actual-commands.json').read_text())
revalidate=sys.argv[1:]==['--revalidate'];assert not sys.argv[1:] or revalidate
before={str(p.relative_to(R)):sha(p)for p in B.glob('*.o')}
for role in ('core','matrix'):
 before.update({str(p.relative_to(R)):sha(p)for p in (B/role).glob('*.o')})
def run(label,argv):
 if revalidate:label+="-final"
 if (H/(label+'.log')).exists():
  saved=[c for c in json.loads((H/'actual-commands.json').read_text()) if c['label']==label]
  assert len(saved)==1 and saved[0]['argv']==list(map(str,argv)) and saved[0]['actual_exit_code']==0
  return
 p=subprocess.run([sys.executable,'-B',str(H/'run-command.py'),label,*map(str,argv)],cwd=R)
 if p.returncode:raise SystemExit(p.returncode)
def clean(argv,src,out):
 a=list(argv)
 for f in ('-MT','-MF'):
  if f in a:i=a.index(f);del a[i:i+2]
 if '-MD'in a:a.remove('-MD')
 a[a.index('-c')+1]=str(src);a[a.index('-o')+1]=str(out)
 return a
flags=['-DLIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=1','-I'+str(B/'source'),
 '-I'+str(R/'tools'),'-I'+str(R/'kernels/hip/qwen_flash')]
for name in ('device_model','executor','engine'):
 src=B/'source/src/models/qwen38_flash_next'/('engine.cpp' if name=='engine' else 'kernels/rocm/'+name+'.cpp')
 out=B/(name+'.cpp.o')
 a=clean(prior['compiler_commands']['executor'],src,out);a[1:1]=flags
 run('compile-host-'+name,a)
objects={}
for role in ('core','matrix'):
 (B/role).mkdir(exist_ok=True)
 command=next(x['argv'] for x in parent['commands'] if x['label']=='compile-C17-'+role)
 names=['src/gpu_weight_mirror_owner.c','src/gpu_weight_mirror_budget.c',
 'src/models/qwen_q2_panel_owner.c','src/models/qwen_q2_panel_model.c',
 'src/models/qwen_hc_up_panel_model.c','src/gpu_resources.c']
 for source in names:
  obj=B/role/(Path(source).name+'.o');a=clean(command,R/source,obj)
  run('compile-'+role+'-'+Path(source).stem,a);objects[str(obj.relative_to(R))]=sha(obj)
command=next(x['argv'] for x in parent['commands'] if x['label']=='compile-C17-core')
source=R/'tools/qualification/hc-up-panel-entry.c';obj=B/'hc-up-panel-entry.c.o'
a=clean(command,source,obj);a[1:1]=flags
run('compile-model-numerical-entry',a);objects[str(obj.relative_to(R))]=sha(obj)
if revalidate:
 after={str(p.relative_to(R)):sha(p)for p in B.glob('*.o')}
 for role in ('core','matrix'):
  after.update({str(p.relative_to(R)):sha(p)for p in (B/role).glob('*.o')})
 assert before==after,('recompiled current source differs',before,after)
 (H/'compilation-revalidation.json').write_text(json.dumps(dict(passed=True,
  actual_current_sources_recompiled=True,all_retained_objects_byte_exact=True,
  input_pins_recorded_per_actual_command=True,objects=after),indent=2)+'\n')
(H/'host-compile-receipt.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
 numerical_GPU_objects_recompiled=False,actual_device_model_executor_engine_compiled=True,
 shared_bench_server_owner=True,normal_default_changed=False,objects=objects),indent=2)+'\n')
