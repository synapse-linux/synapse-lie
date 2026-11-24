# SPDX-License-Identifier: MIT
"""Full selected-function preservation and packed-LDS/token-reuse machine-code audit."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import yaml
from elftools.elf.elffile import ELFFile

R = Path(__file__).resolve().parents[3]
H = Path(__file__).resolve().parent
sys.path.insert(0, str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
def metadata(path):
    notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    raw = notes[notes.index('amdhsa.kernels:'):].split('\n...')[0]
    rows = yaml.safe_load(raw)['amdhsa.kernels']
    assert len({x['.name'] for x in rows}) == len(rows)
    return {x['.name']: x for x in rows}
def descriptor(path, symbol):
    with path.open('rb') as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name('.symtab').get_symbol_by_name(symbol+'.kd')
        assert len(symbols) == 1 and symbols[0]['st_size'] == 64
        s = symbols[0]
        section = elf.get_section(s['st_shndx'])
        offset = s['st_value']-section['sh_addr']
        raw = section.data()[offset:offset+64]
        entry, = elf.get_section_by_name('.symtab').get_symbol_by_name(symbol)
        assert s['st_value']+struct.unpack_from('<q', raw, 16)[0] == entry['st_value']
        return raw

build = json.loads((H/'build-result.json').read_bytes())
obj = R/build['object']['path']
assert build['passed'] and sha(obj) == build['object']['sha256']
old_audit=json.loads((H.parent/'r625-hc-down-buffer-preparation/ISA-audit.json').read_bytes())
native=old_audit['resources']['parent']['symbol']
want=old_audit['parent_from_closed_R622_control']['module_sha256']
current=H.parent/'r654-ssm-grid4-normal-preparation/normal-complete-images'
hits=[p for p in current.glob('*.hsaco') if sha(p)==want]
assert len(hits)==1
parent=hits[0]
images=extract_codeobjects(obj,H/'images-audited');assert len(images)==1
image=images[0];old,new=metadata(parent),metadata(image)
assert set(old)=={native} and len(new)==3 and old[native]==new[native]
assert function_extent(parent,native)[2]==function_extent(image,native)[2]
a,b=descriptor(parent,native),descriptor(image,native)
assert a[:16]+a[24:]==b[:16]+b[24:]
roles={'native':native}
for role,part in [('matched','HcDownPackedControlKernel'),('wide','HcDownPackedWideKernel')]:
    candidates=[n for n in new if part in n];assert len(candidates)==1;roles[role]=candidates[0]
resources={}
for role,symbol in roles.items():
    m=new[symbol]
    assert m['.args']==new[native]['.args'] and m['.kernarg_segment_size']==32
    assert m['.wavefront_size']==32 and m['.max_flat_workgroup_size']==256
    assert m['.group_segment_fixed_size']==dict(native=50688,matched=49152,wide=65536)[role]
    assert m['.private_segment_fixed_size']==m['.vgpr_spill_count']==m['.sgpr_spill_count']==0
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+symbol,'-d',str(image)],text=True)
    path=H/(role+'-ISA.txt');path.write_text(text)
    counted=count_function(image,symbol,text);assert counted['full_function_byte_coverage']
    kd=descriptor(image,symbol)
    reserved=((struct.unpack_from('<I',kd,48)[0]&63)+1)*8
    assert reserved>=m['.vgpr_count']
    ops=counted['instructions'];ratio=2 if role=='wide' else 1
    assert ops['s_barrier']==3 and ops['v_wmma_f32_16x16x16_f16']==2*ratio
    for op in ('global_store_b32','global_store_b16','v_cvt_f16_f32_e32','v_exp_f32_e32','v_rcp_f32_e32'):
        assert ops[op]==8*ratio,(role,op,ops.get(op))
    assert ops['global_load_b128']>0 and ops['ds_load_b128']>0 and ops['ds_store_b128']>0
    resources[role]=dict(symbol=symbol,metadata=m,ISA=counted,descriptor_hex=kd.hex(),reserved_VGPR=reserved,
        disassembly=str(path.relative_to(R)),disassembly_sha256=sha(path),occupancy_measured=False,runtime_module_captured=False)
command,=[x['command']for x in json.loads((R/'build/hc-down-packed-r679-r2/compile_commands.json').read_bytes())if x['file'].endswith('/hc-down-packed-probe.hip')]
for flag in ('-O3','-ffast-math','-fno-finite-math-only','--offload-arch=gfx1151','-std=c++20'):assert flag in command
composition=json.loads((R/'build/hc-down-packed-r679-r2/hc-down-packed-body.composition.json').read_bytes())
assert composition['reverse_projection_exact'] and composition['reversible_edits']==5
record=dict(passed=True,GPU_used=False,normal_R654_function_and_full_metadata_exact=True,
    original_native_descriptor_resource_bytes_exact=True,only_descriptor_relative_entry_relocated=True,
    normal_module=dict(path=str(parent.relative_to(R)),sha256=sha(parent)),object=build['object'],
    image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size),resources=resources,
    resolved_HIP_command=command,composition=composition,arithmetic_rounding_and_publications_preserved=True,
    source_layout_control_separates_tile_reuse=True,numerical_GPU_qualified=False,performance_assessed=False,
    normal_default_changed=False,MTP_paused=True,actual_model_caller_not_integrated=True)
(H/'ISA-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,normal_control_exact=True,
    resources={r:dict(VGPR=v['metadata']['.vgpr_count'],reserved_VGPR=v['reserved_VGPR'],SGPR=v['metadata']['.sgpr_count'],LDS=v['metadata']['.group_segment_fixed_size'],scratch=v['metadata']['.private_segment_fixed_size'],packets=v['ISA']['instruction_packets'])for r,v in resources.items()})))
