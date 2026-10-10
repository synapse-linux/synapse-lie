#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline audit of the saved Q2 pipeline candidate; no model or GPU access."""
from collections import Counter
import hashlib,json,re,shutil,subprocess,tempfile
from pathlib import Path
from elftools.elf.elffile import ELFFile
LLVM=Path('/opt/rocm/llvm/bin')
OUT=Path(__file__).parent
FIELDS=('group_segment_fixed_size','private_segment_fixed_size','sgpr_count','sgpr_spill_count','vgpr_count','vgpr_spill_count','wavefront_size')
def run(*cmd):
 r=subprocess.run(cmd,capture_output=True,text=True)
 if r.returncode: raise RuntimeError((cmd,r.returncode,r.stderr))
 return r.stdout
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inspect(exe):
 selected=[]
 with tempfile.TemporaryDirectory(prefix='glm53-packed-isa-') as d:
  copy=Path(d)/'bench';shutil.copyfile(exe,copy)
  run(str(LLVM/'llvm-objdump'),'--offloading',str(copy))
  for bundle in Path(d).glob('bench.*.hipv4-*'):
   if 'gfx1151' not in bundle.name: continue
   with bundle.open('rb') as stream:
    elf=ELFFile(stream)
    symbols=[s for s in elf.get_section_by_name('.symtab').iter_symbols() if s['st_info']['type']=='STT_FUNC' and s['st_size'] and ('q8_decode_pipeline' in s.name or ('mul_mat_vec_q_moe' in s.name and 'E8ELi1' in s.name))]
    if not symbols: continue
    notes=run(str(LLVM/'llvm-readelf'),'--notes',str(bundle))
    for s in symbols:
     block=next(b for b in re.split(r'(?=^  - \.args:)',notes,flags=re.M) if re.search(r'^    \.name:\s+'+re.escape(s.name)+r'\s*$',b,re.M))
     fields={key:int(re.search(r'^    \.'+key+r':\s+(\d+)',block,re.M).group(1)) for key in FIELDS}
     asm=run(str(LLVM/'llvm-objdump'),'--no-show-raw-insn','--disassemble-symbols='+s.name,str(bundle))
     (OUT / (s.name + '.asm')).write_text(asm)
     op=Counter(re.findall(r'^\t([a-z][a-z0-9_]*)\s',asm,re.M))
     sec=elf.get_section(s['st_shndx']); off=s['st_value']-sec['sh_addr']; body=sec.data()[off:off+s['st_size']]
     selected.append({'symbol':s.name,'demangled':run(str(LLVM/'llvm-cxxfilt'),s.name).strip(),'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest(),'resources':fields,'static_opcodes':dict(sorted(op.items())),'static_total':sum(op.values())})
 return {'binary':str(exe),'binary_sha256':sha(exe),'functions':selected}
arms={name:inspect(Path(exe)) for name,exe in (
 ('saved-composite','.deps/glm53-composed-mtp-admission-20261010-r1/synapse-lie-bench'),
 ('q8-pipeline','.deps/glm53-q8-decode-pipeline-20261010-r1/synapse-lie-bench'))}
result={'schema':'synapse-lie.glm53-q8-pipeline-device-audit.v1','arms':arms,'gpu_access':False,'model_read':False,'limits':['Static instructions and resources are not elapsed time, dynamic memory traffic or achieved occupancy.','Measured performance, not this report, determines the candidate comparison.']}
(OUT/'device-audit.json').write_text(json.dumps(result,indent=2)+'\n')
for arm,data in arms.items():
 for f in data['functions']:print(json.dumps({'arm':arm,'kernel':f['demangled'],'resources':f['resources'],'instructions':f['static_total'],'sha256':f['sha256']}))
