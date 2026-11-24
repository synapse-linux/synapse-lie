# SPDX-License-Identifier: MIT
"""Link unchanged selected-model archives to the qualified weight-hint object."""
from collections import Counter
import hashlib,json,os,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
W=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
c=read(W/'contract.json');parent=read(W/'parent-build-receipt.json');B=W/'build';B.mkdir()
for name,row in read(W.parent/'workspace-inputs.json').items():assert sha(W/name)==row['sha256']
for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256'],pin['path']
assert sha(W/'candidate.o')==c['candidate_object_sha256']
commands=[]
def run(name,argv,cwd=W):
 argv=list(map(str,argv))
 with (B/(name+'.stdout')).open('xb')as out,(B/(name+'.stderr')).open('xb')as err:r=subprocess.run(argv,cwd=cwd,stdout=out,stderr=err,timeout=600)
 commands.append(dict(name=name,argv=argv,cwd=str(cwd),actual_exit_code=r.returncode))
 (B/'commands.json').write_text(json.dumps(commands,indent=2)+'\n');assert r.returncode==0,name
 print(json.dumps(dict(name=name,actual_exit_code=0)),flush=True)
bound=B/'q8-weight-hint-bound.o'
run('bind-host-key',['/usr/bin/objcopy','--redefine-sym',c['candidate_symbol']+'=lie_q8_weight_cache_hint_host_key',
 '--globalize-symbol=lie_q8_weight_cache_hint_host_key',
 '--redefine-sym','lie_qualify_q8_weight_cache_hint=lie_hip_qwen_q8_weight_cache_hint_enqueue',W/'candidate.o',bound])
sys.path.insert(0,str(W/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images=extract_codeobjects(bound,B/'bound-images');assert len(images)==1 and sha(images[0])==c['candidate_image_sha256']
run('configure',['/usr/bin/cmake','-S',W/'tools/qualification/q8_weight_cache_hint_model','-B',B/'host','-G','Ninja',
 '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang',
 '-DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
 '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
 '-DLIE_Q8_HINT_BOUND_OBJECT='+str(bound),'-DLIE_Q8_HINT_BOUND_OBJECT_SHA256='+sha(bound)])
run('compile-host',['/usr/bin/cmake','--build',B/'host','--parallel','2'])
run('CTest',['/usr/bin/ctest','--test-dir',B/'host','--output-on-failure','--output-junit',B/'tests.xml'])
tests=ET.parse(B/'tests.xml').getroot().findall('.//testcase')
expected={'q8-hint-model-actual-key'}|{f'q8-hint-model-{m}-{s}-{f}'for m in ['normal','sanitized']for s in ['unset','0','1','invalid','empty']for f in ['ready','failed-parent','failed-hint']}
assert len(tests)==31 and {x.get('name')for x in tests}==expected
assert all(x.find(tag)is None for x in tests for tag in ['failure','error','skipped'])
submit=list((B/'host/CMakeFiles/q8_hint_submit.dir').rglob('*.c.o'));residency=list((B/'host/CMakeFiles/q8_hint_residency.dir').rglob('*.hip.o'))
assert len(submit)==len(residency)==1
for path in [submit[0],residency[0]]:
 assert '.hip_fatbin'not in subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(path)],text=True)
compiled=read(B/'host/compile_commands.json')
assert Counter(Path(x['file']).name for x in compiled)=={'q8-weight-cache-hint-model-submit.c':3,'q8-weight-cache-hint-model-residency.hip':1,'test-q8-cu-mode-model-key.cpp':1,'qwen_vector.c':3,'test-q8-weight-cache-hint-model.c':2,'qwen_q8_cu_submit.c':2}
for row in compiled:
 import shlex
 argv=shlex.split(row['command'])
 if Path(row['file']).suffix=='.c':assert '-std=c17'in argv
 else:assert '--offload-host-only'in argv and '-std=c++20'in argv
binaries={};links={};fatbins={};observed={}
for role,recipe in parent['link_commands'].items():
 argv=list(recipe['argv']);oldoutput=Path(argv[argv.index('-o')+1]);directory=B/role;directory.mkdir()
 if role=='server':
  old_response='CMakeFiles/synapse-lie-server.dir/src/http/response.c.o'
  assert argv.count(old_response)==1
  argv[argv.index(old_response)]=c['qualified_HTTP_response_object']['path']
  assert sha(c['qualified_HTTP_response_object']['path'])==c['qualified_HTTP_response_object']['sha256']
 for i,item in enumerate(argv):
  if i==argv.index('-o')+1 or item.startswith(('-Wl,-Map=','-Wl,--dependency-file=')):
   argv[i]=item.replace(str(oldoutput.parent),str(directory))
 argv[1:1]=['-Wl,--wrap=lie_hip_qwen_q8_cu_mode_enqueue',str(submit[0]),str(residency[0]),str(bound)]
 run('link-'+role,argv,recipe['cwd']);binary=Path(argv[argv.index('-o')+1])
 mapfile=directory/(role+'-link.map');mapped=mapfile.read_text()
 for symbol in ['__wrap_lie_hip_qwen_q8_cu_mode_enqueue','lie_hip_qwen_q8_weight_cache_hint_enqueue','lie_q8_weight_cache_hint_host_key','lie_hip_qwen_q8_weight_cache_hint_resident','lie_hip_qwen_q8_vector_k_cooperative_automatic']:
  assert symbol in mapped,symbol
 codeobjects=extract_codeobjects(binary,B/('images-'+role));counts=Counter(sha(x)for x in codeobjects)
 assert counts==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 observed[role]=dict(images=len(codeobjects),sha256_counts=dict(counts),all_original_images_exact=True,new_hint_image_exact=True)
 raw=directory/'fatbin.bin';run('fatbin-'+role,['/usr/bin/objcopy','-O','binary','--only-section=.hip_fatbin',binary,raw]);fatbins[role]=sha(raw)
 run('metadata-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
 binaries[role]=dict(path=str(binary.relative_to(W)),sha256=sha(binary),images=observed[role]);links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256'],pin['path']
result=dict(passed=True,GPU_used=False,model_inference=False,model_numerical_HIP_units_compiled=0,actual_host_only_HIP_units=2,actual_C17_units=10,actual_CTests=31,
 executor_and_all_parent_archives_unchanged=True,shared_C17_boundary=True,same_bench_server_captured_composition=True,
 symmetric_real_owner_path=True,numerical_leaf_wrap='lie_hip_qwen_q8_cu_mode_enqueue',
 current_HTTP_context_fix_preserved=True,HTTP_response_object=c['qualified_HTTP_response_object'],
 candidate_object_sha256=c['candidate_object_sha256'],candidate_image_sha256=c['candidate_image_sha256'],
 candidate_symbol=c['candidate_symbol'],all39_selected_images_exact=True,all40_images_shared=True,
 actual_loaded_module_verified=False,actual_model_selection_verified=False,model_performance_measured=False,normal_default_changed=False,
 source_sha256=c['source_sha256'],binaries=binaries,link_commands=links,shared_fatbin_sha256=next(iter(fatbins.values())),commands=commands,future_grant=False)
(B/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ['binaries','link_commands','commands','source_sha256']}))
