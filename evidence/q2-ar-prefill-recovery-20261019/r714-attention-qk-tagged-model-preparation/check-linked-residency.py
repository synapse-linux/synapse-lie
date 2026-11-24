# SPDX-License-Identifier: MIT
"""Intercept actual linked bridge and reject the stored-stub lookup mutation."""
import hashlib,json,os,resource,shlex,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/attention-tagged-model-r714'
read=lambda p:json.loads(p.read_bytes())
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
b=read(H/'build-receipt.json');assert b['passed']
recipe=b['actual_public_compile_commands']['residency'];compiler=shlex.split(recipe['command']);obj=B/'test-linked-residency.o'
argv=list(compiler);argv[argv.index('-c')+1]=str(R/'tools/qualification/test-attention-tagged-linked-residency.cpp');argv[argv.index('-o')+1]=str(obj);argv.insert(argv.index('-c'),'-UNDEBUG')
commands=[]
def run(name,argv,expected=0,cwd=R):
 argv=list(map(str,argv))
 with(H/(name+'.log')).open('xb')as log:code=subprocess.run(argv,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=300).returncode
 commands.append(dict(label=name,argv=argv,actual_exit_code=code,expected_exit_code=expected))
 (H/'linked-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert code==expected,(name,code)
run('compile-linked-interceptor',argv,cwd=recipe['directory'])
resident=R/b['host_residency_object']['path'];bound=R/b['bound_qualified_object']['path']
proxy=Path(recipe['directory'])/b['actual_public_compile_commands']['proxy']['output']
link=[compiler[0],'--hip-link','--offload-arch=gfx1151','-Wl,--wrap=hipFuncGetAttributes',obj,resident,bound,proxy,R/b['archives']['matrix']['path'],R/b['archives']['core']['path'],'-L/opt/rocm/lib','-Wl,-rpath,/opt/rocm/lib','-lamdhip64','-ldl','-lpthread','-o',B/'test-linked-residency']
run('link-actual-interceptor',link);run('test-actual-linked-key',[B/'test-linked-residency'])
text=(R/'kernels/hip/qwen_flash/attention_tagged_residency.hip').read_text();assert text.count('static_cast<const void*>(handle)')==1
bad=H/'residency-stored-stub-mutant.hip';bad.write_text(text.replace('static_cast<const void*>(handle)','*handle'))
wrong=B/'stored-stub-mutant.o';argv=list(compiler);argv[argv.index('-c')+1]=str(bad);argv[argv.index('-o')+1]=str(wrong)
run('compile-stored-stub-mutant',argv,cwd=recipe['directory'])
mutant=[wrong if x==resident else B/'test-stored-stub-mutant'if x==B/'test-linked-residency'else x for x in link]
run('link-stored-stub-mutant',mutant);run('reject-actual-stored-stub-key',[B/'test-stored-stub-mutant'],expected=-6)
record=dict(passed=True,GPU_used=False,actual_compiled_bridge_tested=True,actual_saved_object_linked=True,early_and_late_verified=True,
 errors_preserved=True,actual_stored_stub_mutant_rejected=True,commands=commands,
 source_sha256={p:hashlib.sha256((R/p).read_bytes()).hexdigest()for p in ['tools/qualification/test-attention-tagged-linked-residency.cpp','kernels/hip/qwen_flash/attention_tagged_residency.hip']})
(H/'linked-residency-proof.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,actual_old_key_rejected=True)))
