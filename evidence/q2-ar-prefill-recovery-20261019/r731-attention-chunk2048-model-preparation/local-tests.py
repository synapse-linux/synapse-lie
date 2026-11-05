# SPDX-License-Identifier: MIT
"""Local C17 request and actual reused host-bridge checks, never GPU inference."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/attention-chunk2048-model-contract-r731';B.mkdir(exist_ok=True,parents=True)
commands=json.loads((H/'local-commands.json').read_bytes())if(H/'local-commands.json').exists()else[]
def run(tag,argv,env):
 previous=[x for x in commands if x['label']==tag];expected=list(map(str,argv))
 if previous and previous[-1]['actual_exit_code']==0:
  assert previous[-1]['argv']==expected;return
 suffix=''if not previous else '.retry'+str(len(previous))
 with(H/(tag+suffix+'.stdout')).open('xb')as out,(H/(tag+suffix+'.stderr')).open('xb')as err:c=subprocess.run(argv,cwd=R,env=env,stdout=out,stderr=err,timeout=120)
 commands.append(dict(label=tag,argv=list(map(str,argv)),actual_exit_code=c.returncode));(H/'local-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert c.returncode==0,tag
base=['-O2','-g','-UNDEBUG','-Wall','-Wextra','-Werror','-ffunction-sections','-fdata-sections','-Iinclude','-Itools/qualification','-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=1','-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=0','-DLIE_QWEN_ATTENTION_CHUNK2048_MODEL_SCREEN=1']
env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
for mode in ['normal','sanitized']:
 extra=[]if mode=='normal'else['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
 binary=B/('model-'+mode)
 run('compile-model-'+mode,['/usr/bin/cc','-std=c17',*base,*extra,'tools/qualification/test-attention-chunk2048-model.c','tools/qualification/attention-chunk2048-model-submit.c','src/models/qwen_attention_model.c','src/models/qwen_attention_view.c','src/models/qwen_attention.c','src/dispatch.c','-Wl,--gc-sections','-o',str(binary)],env)
 for setting in [None,'0','1','invalid','']:
  own=dict(env);own.pop('LIE_DIAG_ATTENTION_CHUNK2048',None)
  if setting is not None:own['LIE_DIAG_ATTENTION_CHUNK2048']=setting
  run(mode+'-model-'+str(setting),[str(binary)],own)
 for kind,flag in [('normal',None),('null-early','-DLIE_TEST_CHUNK_NULL_EARLY=1'),('null-late','-DLIE_TEST_CHUNK_NULL_LATE=1')]:
  binary=B/('residency-'+kind+'-'+mode)
  run('compile-'+kind+'-'+mode,['/usr/bin/c++','-std=c++20',*base,*extra,*([flag]if flag else[]),'tools/qualification/test-attention-chunk2048-residency.cpp','-Wl,--gc-sections','-o',str(binary)],env)
  run(mode+'-'+kind,[str(binary)],env)
paths=['tools/qualification/attention-chunk2048-model.h','tools/qualification/attention-chunk2048-model-submit.c','tools/qualification/attention-chunk2048-model-residency.hip','tools/qualification/test-attention-chunk2048-model.c','tools/qualification/test-attention-chunk2048-residency.cpp','tools/qualification/attention_chunk2048_model/CMakeLists.txt','src/models/qwen_attention_model.c','src/models/qwen_attention_tagged_submit.c','src/models/qwen_attention_view.c','src/models/qwen_attention.c','src/dispatch.c','kernels/hip/qwen_flash/attention_tagged_residency.hip']
(H/'local-checks.json').write_text(json.dumps(dict(passed=True,GPU_used=False,model_inference=False,actual_checks=16,normal_and_ASan_UBSan_LSan=True,source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest()for n in paths}),indent=2)+'\n');print(json.dumps(dict(passed=True,actual_checks=16,GPU_used=False)))
