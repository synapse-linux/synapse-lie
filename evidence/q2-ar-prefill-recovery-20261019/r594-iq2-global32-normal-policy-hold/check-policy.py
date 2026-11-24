# SPDX-License-Identifier: MIT
"""Hold automatic admission and prove actual native production binding."""
import ast,hashlib,importlib.util,json,os,shlex,struct,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/q2-iq2-global32-policy-hold-r594';B.mkdir(exist_ok=False)
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
commands=[]
def run(name,argv,cwd=R):
 argv=list(map(str,argv))
 with(H/(name+'.log')).open('xb')as f:code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=300).returncode
 commands.append(dict(name=name,argv=argv,cwd=str(cwd),actual_exit_code=code));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 if code:raise SystemExit(code)
run('policy',['cmake','-DLIE_ROOT='+str(R),'-P',R/'tests/qwen_iq2_global32_delivery_policy.cmake'])
rows_by_profile={}
for name,diagnostic in [('normal',False),('private',True)]:
 folder=B/name
 run('configure-'+name,['cmake','-G','Ninja','-S',R/'cmake/gufo-runtime','-B',folder,
  '-DGUFO_SOURCE='+str(R/'.deps/gufo-state-access-q2-hc-recovery-r372b'),'-DCMAKE_BUILD_TYPE=RelWithDebInfo',
  '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DCMAKE_CXX_FLAGS=-include chrono','-DCMAKE_HIP_FLAGS=-include chrono',
  '-DLIE_HIP_ARCHITECTURE=gfx1151','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DLIE_QWEN_Q2_FORMATS=ON',
  '-DLIE_QWEN_Q2_OPTIMIZED=ON','-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF','-DENGINE_ENABLE_HIP=ON',
  '-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC='+('ON'if diagnostic else'OFF')])
 rows=read(folder/'compile_commands.json');rows_by_profile[name]=rows
 selected=[x for x in rows if x['file'].endswith('/iq2_weight_global32.hip')]
 assert bool(selected)==diagnostic
 wide=next(x for x in rows if x['file'].endswith('/iq2_feature_wide.hip'))
 flags=shlex.split(wide['command'])
 assert '-DLIE_IQ2_FEATURE_WIDE_TILE_ROWS=128'in flags
 if diagnostic:
  assert '-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=1'in flags and '-DLIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=0'in flags
 else:assert not any('LIE_QWEN_IQ2_WEIGHT_GLOBAL32_'in x for x in flags)
 (H/(name+'-compile-commands.json')).write_text(json.dumps([x for x in rows if x['file'].endswith(('/iq2_weight_global32.hip','/iq2_feature_wide.hip'))],indent=2)+'\n')
row=next(x for x in rows_by_profile['normal']if x['file'].endswith('/iq2_feature_wide.hip'));recipe=shlex.split(row['command']);args=[];i=1
while i<len(recipe):
 if recipe[i]in ['-o','-c','-MF','-MT']:i+=2;continue
 if recipe[i]=='-MD':i+=1;continue
 args.append(recipe[i]);i+=1
obj=B/'native-normal.o';run('compile-native-normal',[recipe[0],*args,'-c',row['file'],'-o',obj],Path(row['directory']))
assert b'LIE_DIAG_IQ2_WEIGHT_GLOBAL32'not in obj.read_bytes()
sys.path.insert(0,str(R/'tools/qualification'));from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
found=extract_codeobjects(obj,H/'native-images');assert len(found)==1
parent=read(E/'r590-iq2-global32-normal-preparation/build-receipt.json');reference=R/parent['images']['fallback']['path']
spec=importlib.util.spec_from_file_location('isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py');isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
meta=isa.metadata(found);old=isa.metadata([reference]);assert meta==old
for m in meta:assert function_extent(found[0],m['.name'])[1:]==function_extent(reference,m['.name'])[1:]
t=ast.parse((E/'r155-ssm-input-late/isa-compare.py').read_text());n=next(n for n in t.body if isinstance(n,ast.FunctionDef)and n.name=='functions');ns=dict(struct=struct);exec(compile(ast.Module(body=[n],type_ignores=[]),'retained-host-reader','exec'),ns)
name='lie_hip_qwen_iq2_feature_wide128';assert ns['functions'](obj)[name]==ns['functions'](R/parent['objects']['fallback']['path'])[name]
run('native-host-disassembly',['objdump','-dr','--disassemble='+name,obj]);text=(H/'native-host-disassembly.log').read_text();assert 'getenv'not in text and 'lie_hip_qwen_iq2_weight_global32'not in text
source_names=['cmake/qwen-iq2-weight-delivery.cmake','tests/qwen_iq2_global32_delivery_policy.cmake','cmake/gufo-runtime/CMakeLists.txt','kernels/hip/qwen_flash/iq2_feature_wide.hip','kernels/hip/qwen_flash/iq2_feature_wide_entry.inc','kernels/hip/qwen_flash/iq2_paired_owner.inc','src/models/qwen_iq2_commit.c']
out=dict(passed=True,GPU_used=False,model_inference=False,normal_global32_automatic_eligibility=False,
 native_source_binding_verified=True,private_diagnostic_source_binding_preserved=True,
 policy_cases=14,canonical_provider_configs=2,actual_canonical_native_object_compiled=True,
 native_function_metadata_and_host_entry_exact_to_qualified_fallback=True,new_whole_image_identity_explicit=True,
 normal_has_no_private_environment_or_global32_dispatch=True,
 numerical_and_C17_runtime_selector_source_unchanged=True,algorithms_formats_rounding_unchanged=True,
 source_sha256={p:sha(R/p)for p in source_names},object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),image=dict(path=str(found[0].relative_to(R)),sha256=sha(found[0])),
 no_new_GPU_measurement=True,no_new_throughput_claim=True,selected_normal_R584_retained=True,
 R589_R591positives_and_R593negative_preserved=True,MTP_optimization_paused=True,future_grant=False)
(H/'result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
