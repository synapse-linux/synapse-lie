# SPDX-License-Identifier: MIT
"""Attach the same tested observer to R685's exact OFF/ON model composition."""
import hashlib,json,os,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/output-loan-capture-r689'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
observer=read(H/'build-receipt.json');assert observer['passed']and observer['focused_CTests']==12
parent=read(E/'r684-output-complete-tile-model-preparation/build-receipt.json')
link=parent['link_commands']['captured'];argv=link['argv'].copy();cwd=Path(link['cwd'])
inputs={str((cwd/p).resolve())for p in argv if not p.startswith('-')and(p.endswith(('.o','.a'))or'.so'in p)}
before={p:sha(p)for p in inputs}
objects=[str(B/(name+'.o'))for name in['output-loan-capture.c','output-loan-capture-wrap.c']]
binary=B/'synapse-lie-bench-output-loans-matched';argv[argv.index('-o')+1]=str(binary)
argv=[('-Wl,--dependency-file='+str(B/'matched-link.d'))if x.startswith('-Wl,--dependency-file=')else('-Wl,-Map='+str(B/'matched-link.map'))if x.startswith('-Wl,-Map=')else x for x in argv]
argv[1:1]=objects;assert not any('wrap=lie_hip_qwen_dense_f16'in x for x in argv)
argv.append('-Wl,--wrap=lie_hip_qwen_dense_f16');commands=[]
for label,args in[('link-matched-captured',argv),('masked-matched-build-info',[str(binary),'--suite','core','--build-info'])]:
 with(H/(label+'.log')).open('xb')as f:code=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=240).returncode
 commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=code));(H/'matched-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert code==0,label
def fatbin(path):
 with Path(path).open('rb')as f:return ELFFile(f).get_section_by_name('.hip_fatbin').data()
assert fatbin(binary)==fatbin(R/parent['binaries']['captured']['path'])
assert before=={p:sha(p)for p in before}
for pin in[*parent['binaries'].values(),*observer['normal_binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
body=subprocess.check_output(['objdump','-d','--disassemble='+observer['caller_symbol'],str(binary)],text=True)
assert body.count('<__wrap_lie_hip_qwen_dense_f16>')==1
(H/'matched-caller.txt').write_text(body)
entry=subprocess.check_output(['objdump','-d','--disassemble=lie_hip_qwen_dense_f16',str(binary)],text=True)
assert '<lie_qualify_output_fixed>'in entry and '<lie_hip_qwen_dense_f16_retained>'in entry
(H/'matched-C17-entry.txt').write_text(entry)
record=dict(observer,normal_origin_preparation_preserved=True,
 binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size),
 hip_fatbin=dict(bytes=len(fatbin(binary)),sha256=hashlib.sha256(fatbin(binary)).hexdigest()),
 parent='R684/R685 exact same-binary native/full-tile composition',all38_GPU_images_preserved=True,
 original_link_inputs_sha256=before,original_link=link,actual_diagnostic_link=dict(argv=argv,cwd=str(cwd)),
 caller_disassembly_sha256=sha(H/'matched-caller.txt'),private_C17_entry_disassembly_sha256=sha(H/'matched-C17-entry.txt'),
 matched_parent_binaries=parent['binaries'],no_numerical_or_executor_rebuild=True,
 actual_model_pointer_origins_observed=False)
(H/'matched-build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_CTests=12,actual_model_pointer_origins_observed=False,all38_images_exact=True,GPU_used=False)))
