# SPDX-License-Identifier: MIT
"""Real C17 private shared-model boundary; no numerical leaf or model forward."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
(H/'local').mkdir()
source=[R/'tools/qualification'/name for name in ['test-q8-weight-cache-hint-model.c','q8-weight-cache-hint-model-submit.c']]+[R/'src/models/qwen_vector.c',R/'src/models/qwen_q8_cu_submit.c']
rows=[]
def run(name,argv,env=None):
 q=subprocess.run(list(map(str,argv)),capture_output=True,env=env,timeout=60)
 (H/'local'/(name+'.stdout')).write_bytes(q.stdout);(H/'local'/(name+'.stderr')).write_bytes(q.stderr)
 rows.append(dict(name=name,argv=list(map(str,argv)),actual_exit_code=q.returncode))
 (H/'host-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 assert q.returncode==0,(name,q.stderr.decode())
 return q
for mode in ['normal','sanitized']:
 exe=H/'local'/mode
 flags=['-O3','-std=c17','-Wall','-Wextra','-Werror','-Wpedantic','-pthread','-UNDEBUG','-DLIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1','-I'+str(R/'include'),'-I'+str(R/'tools/qualification'),'-Wl,--wrap=lie_hip_qwen_q8_cu_mode_enqueue']
 if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
 run('compile-'+mode,['/usr/bin/clang',*flags,*source,'-o',exe])
 for setting in ['unset','0','1','invalid','empty']:
  for state in ['ready','failed-parent','failed-hint']:
   env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
   env.pop('LIE_DIAG_Q8_WEIGHT_CACHE_HINT',None);env.pop('LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS',None)
   if setting!='unset':env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT']=''if setting=='empty'else setting
   q=run('-'.join([mode,setting,state]),[exe,*([]if state=='ready'else[state])],env)
   d=json.loads(q.stdout);assert d['passed']and not d['GPU_used']and d['matched_submissions']==256
# Actual retained compiled caller source, not an invented injection of AR=true.
E=H.parent;P=E/'r757-q8-cu-normal-build-r6';p=json.loads((P/'masked-build-plan.json').read_bytes());w=P/p['label']/'workspace'
proof=json.loads((w/'build-receipt.json').read_bytes())
cpp=w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
code=cpp.read_text();strong=json.loads((P/p['label']/'strong-closure.json').read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(cpp)==strong['artifact_hashes'][str(cpp.relative_to(P/p['label']))]
assert '-DLIE_QWEN_Q8_CU_MODE_ENABLED=1'in proof['normal_executor_compile_command']['argv']
for text in ['lie_qwen_vector_k_cooperative_eligible(&request, ordinary_decode)','lie_hip_qwen_q8_vector_k_cooperative_automatic(w.data, q.data, out, &request, stream_)','!Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg, ordinary_input_decode)','!Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg, ordinary_input_decode)']:
 assert code.count(text)==1,text
assert code.count('ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase')==2
r=dict(passed=True,GPU_used=False,model_inference=False,actual_commands=len(rows),actual_compile_commands=2,actual_C17_test_executions=30,
 numerical_leaf_mocked=True,actual_model_callsite_source_sha256=sha(cpp),actual_selected_executor_semantic_gates_unchanged=True,
 actual_CMake_CTest_unrun_locally=True,real_selected_C17_owner_linked=True,same_host_owner_path_in_both_arms=True,numerical_recompiled=False,source_sha256={str(f.relative_to(R)):sha(f)for f in source},
 model_link_verified=False,model_selection_verified=False,model_performance_measured=False,default_changed=False)
(H/'host-checks.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
