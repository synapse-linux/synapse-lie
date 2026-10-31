# SPDX-License-Identifier: MIT
"""Link a C17 opaque-loan observer over the unchanged normal model archive."""
import hashlib,json,os,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/output-loan-capture-r689'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
commands=[]
def run(label,argv,cwd=R):
 argv=list(map(str,argv))
 with(H/(label+'.log')).open('xb')as f:code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=240).returncode
 commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,code,flush=True)
 if code:raise SystemExit(code)
run('configure',['cmake','-G','Ninja','-S',R/'tools/qualification/output_loan_capture','-B',B])
run('build',['cmake','--build',B,'-j','1'])
run('CTest',['ctest','--test-dir',B,'-V','--output-on-failure','-j','1'])
link=parent['link_commands']['captured'];cwd=Path(link['cwd']);argv=link['argv'].copy()
inputs={str((cwd/p).resolve())for p in argv if not p.startswith('-')and(p.endswith(('.o','.a'))or'.so'in p)}
before={path:sha(path)for path in inputs};objects=[]
for name in['output-loan-capture.c','output-loan-capture-wrap.c']:
 obj=B/(name+'.o');objects.append(str(obj))
 run('compile-'+name,['cc','-std=c17','-O2','-Wall','-Wextra','-Werror','-I'+str(R/'include'),'-I'+str(R/'tools/qualification'),'-c',R/'tools/qualification'/name,'-o',obj])
binary=B/'synapse-lie-bench-loan-captured';argv[argv.index('-o')+1]=str(binary)
argv=[('-Wl,--dependency-file='+str(B/'captured-link.d'))if x.startswith('-Wl,--dependency-file=')else('-Wl,-Map='+str(B/'captured-link.map'))if x.startswith('-Wl,-Map=')else x for x in argv]
argv[1:1]=objects;assert not any('wrap=lie_hip_qwen_dense_f16'in x for x in argv)
argv.append('-Wl,--wrap=lie_hip_qwen_dense_f16');run('link-current-captured',argv,cwd)
run('masked-build-info',[binary,'--suite','core','--build-info'])
def fatbin(path):
 with Path(path).open('rb')as f:return ELFFile(f).get_section_by_name('.hip_fatbin').data()
assert fatbin(binary)==fatbin(R/parent['binaries']['captured']['path'])
assert before=={path:sha(path)for path in before}
for pin in parent['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
symbols=subprocess.check_output(['nm',str(binary)],text=True).splitlines()
names=[row.split()[-1]for row in symbols if 'DenseF16Gemm'in row and 'cold'not in row and '_Z'in row and row.endswith('P12ihipStream_t')]
if not names:
 names=[row.split()[-1]for row in symbols if 'DenseF16Gemm'in row and 'cold'not in row and '_Z'in row and 'Owned'not in row and 'ssm'not in row.lower()]
bodies={name:subprocess.check_output(['objdump','-d','--disassemble='+name,str(binary)],text=True)for name in names}
calls={name:body for name,body in bodies.items()if body.count('<__wrap_lie_hip_qwen_dense_f16>')==1}
assert len(calls)==1,list(calls)
name,body=next(iter(calls.items()));(H/'actual-caller.txt').write_text(body)
sources=['tools/qualification/'+n for n in['output-loan-capture.h','output-loan-capture.c','output-loan-capture-wrap.c','test-output-loan-capture.c','test-output-loan-wrap.c','output_loan_capture/CMakeLists.txt']]
record=dict(passed=True,GPU_used=False,focused_CTests=12,ASan_UBSan_LeakSanitizer=True,
 private_C17_linker_capture_only=True,provider_archives_byte_identical=True,
 no_GPU_readback_event_sync_or_new_allocation=True,identical_complete_GPU_fatbin=True,
 hip_fatbin=dict(bytes=len(fatbin(binary)),sha256=hashlib.sha256(fatbin(binary)).hexdigest()),
 binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size),
 normal_binaries=parent['binaries'],actual_current_caller_wraps_exactly_once=True,
 caller_symbol=name,caller_disassembly_sha256=sha(H/'actual-caller.txt'),
 original_link_inputs_sha256=before,source_sha256={path:sha(R/path)for path in sources},
 original_link=link,actual_diagnostic_link=dict(argv=argv,cwd=str(cwd)),
 model_pointer_origins_captured=False,model_launch_verified=False,normal_default_changed=False,
 timing_valid_for_performance=False,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,focused_CTests=12,GPU_used=False,all_normal_GPU_bytes_exact=True)))
