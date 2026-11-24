# SPDX-License-Identifier: MIT
"""Complete ELF/ISA audit of imported control and private complete-chunk object."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
import yaml

def sha(path):
 with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()
def audit(w,destination):
 w,destination=Path(w),Path(destination);sys.path.insert(0,str(w/'tools/qualification'))
 from hip_codeobjects import extract_codeobjects
 from amdgpu_function_isa import count_function
 c=json.loads((w/'contract.json').read_bytes());result={}
 for role,filename,stem in [('parent','control-tagged.o','WmmaQkTaggedAttentionKernel'),('candidate','candidate.o','WmmaTaggedChunk2048Kernel')]:
  images=extract_codeobjects(w/filename,destination/role);assert len(images)==1
  image=images[0]
  if role=='parent':assert sha(image)==c['selected_parent_image_sha256']
  notes=subprocess.check_output(['/usr/bin/llvm-readelf','--notes',str(image)],text=True)
  (destination/role/'notes.txt').write_text(notes)
  meta=yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])
  kernels={row['.name']:row for row in meta['amdhsa.kernels']};assert len(kernels)==2
  functions={}
  for symbol,row in kernels.items():
   assert stem in symbol and 'ILj4ELj16ELb1ELb' in symbol and 'ELj2048EEE' in symbol
   phase='late'if 'ELb1ELb1E'in symbol else'early'
   assert phase not in functions
   text=subprocess.check_output(['/usr/bin/llvm-objdump','--disassemble-symbols='+symbol,str(image)],text=True)
   (destination/role/(phase+'-ISA.txt')).write_text(text)
   counted=count_function(image,symbol,text)
   assert row['.wavefront_size']==32 and row['.max_flat_workgroup_size']==256
   explicit=[a for a in row['.args']if not a['.value_kind'].startswith('hidden_')]
   hidden=[a for a in row['.args']if a['.value_kind'].startswith('hidden_')]
   assert len(explicit)==10 and len(hidden)==13 and row['.private_segment_fixed_size']==0
   assert [a['.offset']for a in explicit]==[0,8,16,24,32,40,48,56,60,64]
   assert counted['instructions']['v_wmma_f32_16x16x16_f16']==14
   assert counted['instructions']['s_barrier']==7
   functions[phase]=dict(**counted,full_metadata=row)
  result[role]=dict(image_sha256=sha(image),bytes=image.stat().st_size,functions=functions)
 for phase in ['early','late']:
  a,b=result['parent']['functions'][phase],result['candidate']['functions'][phase]
  assert a['code_sha256']!=b['code_sha256'],'No actual compiled specialization'
  for key in ['.kernarg_segment_size','.wavefront_size','.max_flat_workgroup_size']:
   assert a['full_metadata'][key]==b['full_metadata'][key]
  assert a['full_metadata']['.args']==b['full_metadata']['.args']
 return dict(passed=True,GPU_used=False,selected_parent_image_exact=True,objects=result,
  arithmetic_qualification=False,operator_timing=False,normal_default_changed=False)
