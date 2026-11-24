# SPDX-License-Identifier: MIT
"""Host-only qualifier build around the exact R459 numerical object."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];REF=H.parent/'r470-attention-full-gpu-preparation'
parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--link-only',action='store_true');args=parser.parse_args();assert args.link_only;prefix='archive-'if args.link_only else'final-'if args.resume else''
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
witness=load(H.parent/'r475-attention-arithmetic-gpu/native-witness-analysis.json');assert witness['passed']and witness['native_error_reproduced_in_isolated_WMMA']and witness['isolated_WMMA_native_different_values']==0
prior=H.parent/'r459-attention-fixed-shape-preparation';build=load(prior/'build.json');audit=load(prior/'audit.json')
assert build['passed']and audit['passed']and audit['native_device_functions_exact']==23
for name,digest in build['source_sha256'].items():assert sha(R/name)==digest,name
selected=load(H.parent/'CURRENT.json')['selected_normal_build']
for b in selected['binaries'].values():assert sha(R/b['path'])==b['sha256']
model=R/'build/hc-fixed-surface-normal-r467/libgufo_qwen38_flash_next.a'
actual_parent=subprocess.check_output(['ar','p',str(model),'f16_projection.hip.o'])
assert hashlib.sha256(actual_parent).hexdigest()==build['objects']['selected-parent']['sha256']
obj=R/build['objects']['candidate']['path'];assert sha(obj)==build['objects']['candidate']['sha256']
core=R/'build/hc-fixed-surface-normal-r467/libgufo_core.a'
assert sha(core)=='c0244d8e471a69cbec169d6c0c1832f440e15c30a6682c7e05f4bd988ab38911'
symbols={role:audit['resources'][role]['symbol']for role in ['native','candidate']}
(H/'attention-fixed-shape-symbols.h').write_text('// SPDX-License-Identifier: MIT\n#pragma once\n'+''.join('inline constexpr const char* '+name+'='+json.dumps(symbols[role])+';\n'for role,name in [('native','AttentionNativeSymbol'),('candidate','AttentionPrivateSymbol')]))
B=R/'build/attention-fixed-shape-native-contract-r476';assert B.exists() is args.resume
commands=[]
def run(name,argv):
 began=time.monotonic()
 with(H/(prefix+name+'.log')).open('x')as f:r=subprocess.run([str(x)for x in argv],cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=300)
 commands.append(dict(name=name,argv=[str(x)for x in argv],actual_exit_code=r.returncode,elapsed_s=time.monotonic()-began))
 (H/(prefix+'commands.json')).write_text(json.dumps(commands,indent=2)+'\n');print(json.dumps(commands[-1]),flush=True)
 if r.returncode:raise SystemExit(r.returncode)
run('configure',['cmake','-S',R/'tools/qualification/attention_fixed_shape_gpu','-B',B,'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_C_COMPILER=clang','-DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DLIE_NUMERICAL='+str(obj),'-DLIE_NUMERICAL_SHA256='+sha(obj),'-DLIE_CORE='+str(core),'-DLIE_CORE_SHA256='+sha(core),'-DLIE_SYMBOLS='+str(H)])
run('build',['cmake','--build',B,'--target','lie-attention-fixed-shape','--parallel','2'])
exe=B/'lie-attention-fixed-shape';run('masked-preflight',[exe,'--build-info'])
run('half-converter',[exe,'--check-half-converter'])
if not args.link_only:
 for mode in ['normal','sanitized']:
  run('literal-reference-'+mode,[B/('attention-literal-reference-'+mode),H/('literal-reference-'+mode+'.bin')])
assert sha(REF/'literal-reference-normal.bin')==sha(REF/'literal-reference-sanitized.bin')

sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
old_images=extract_codeobjects(obj,H/(prefix+'object-images'));new_images=extract_codeobjects(exe,H/(prefix+'linked-images'))
assert len(old_images)==len(new_images)==1 and sha(old_images[0])==sha(new_images[0])
for role in ['parent','candidate']:(H/('expected-'+role+'.hsaco')).write_bytes(new_images[0].read_bytes())
sources=['tools/qualification/attention-fixed-shape-gpu.cpp','tools/qualification/attention-fixed-shape-reference.c','tools/qualification/review-attention-fixed-shape.py','tools/qualification/attention_fixed_shape_gpu/CMakeLists.txt','tools/qualification/attention-fixed-shape-oracle.h','tools/qualification/attention-fixed-shape-data.h','tools/qualification/attention-fixed-shape-binding.h','tools/qualification/hc-fixture-resources.hpp','tools/qualification/capture-loaded-hip-code.hpp','src/artifact_sha256.c','src/artifact_sha256.h']
result=dict(exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True,literal_bit_failure_preserved=True,passed=True,CPU_only=True,GPU_used=False,model_inference=False,normal_default_changed=False,performance_assessed=False,new_numerical_GPU_compilations=0,selected_parent_object_exact=True,native_functions_exact=23,numerical_object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),C17_archive=dict(path=str(core.relative_to(R)),sha256=sha(core)),qualifier=dict(path=str(exe.relative_to(R)),sha256=sha(exe)),numerical_image_sha256=sha(new_images[0]),both_roles_alias_same_complete_24_function_image=True,literal_reference=dict(path=str((REF/'literal-reference-normal.bin').relative_to(R)),sha256=sha(REF/'literal-reference-normal.bin'),normal_sanitized_bytes_equal=True),archive_encoding='LIEAQF02 lossless head-major Q/gate; native device storage and timing unchanged',exact_audited_symbols=symbols,source_sha256={n:sha(R/n)for n in sources},builder_sha256=sha(Path(__file__)),actual_GPU_arrays_checked=False,actual_GPU_graphs_verified=False,actual_loaded_module_verified=False,independent_reader_pending=True,MTP_optimization_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
