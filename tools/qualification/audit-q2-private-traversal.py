# SPDX-License-Identifier: MIT
"""Audit a private exact-body Q2 traversal against the current native control.

Full-function and metadata checks follow the retained R657 audit. These are
static observations, never GPU execution, measured occupancy or throughput.
"""
import argparse,hashlib,json,struct,subprocess
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile
from hip_codeobjects import extract_codeobjects,verify_expected_codeobjects
from amdgpu_function_isa import function_extent,count_function

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metadata(image):
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
    text=text[text.index('amdhsa.kernels:'):].split('\n...',1)[0]
    return {x['.name']:x for x in yaml.safe_load(text)['amdhsa.kernels']}
def numeric_opcodes(instructions):
    return {k:v for k,v in instructions.items()if any(t in k for t in ['_f16','_f32','_f64','wmma','cvt'])}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['native-object','candidate-object','binary','output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--symbol-tag',required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[2];h=a.output.resolve();h.mkdir(exist_ok=True)
    old=json.loads((root/'evidence/q2-ar-prefill-recovery-20261019/r656-selected-kernel-intake/q2-current.json').read_bytes())
    parent=root/old['module'];assert sha(parent)==old['module_sha256']
    original,=extract_codeobjects(a.native_object,h/'original-images')
    candidate,=extract_codeobjects(a.candidate_object,h/'candidate-images')
    before=metadata(parent);after=metadata(original);assert before.keys()==after.keys()
    for symbol in before:
        assert before[symbol]==after[symbol],symbol
        assert function_extent(parent,symbol)[2]==function_extent(original,symbol)[2],symbol
    new=metadata(candidate);symbol,=[x for x in new if a.symbol_tag in x]
    md=new[symbol];native=old['metadata'];args=md['.args']
    assert len(args)==13 and args[:12]==native['.args']
    assert not any(x['.value_kind'].startswith('hidden_')for x in args)
    assert args[12]['.size']==4 and args[12]['.offset']==96 and args[12]['.value_kind']=='by_value'
    assert md['.kernarg_segment_size']==100 and md['.wavefront_size']==32 and md['.max_flat_workgroup_size']==256
    assert md['.group_segment_fixed_size']==native['.group_segment_fixed_size']==18560
    assert md['.private_segment_fixed_size']==md['.vgpr_spill_count']==md['.sgpr_spill_count']==0
    with candidate.open('rb')as f:
        elf=ELFFile(f);desc,=elf.get_section_by_name('.symtab').get_symbol_by_name(md['.symbol'])
        section=elf.get_section(desc['st_shndx']);at=desc['st_value']-section['sh_addr']
        data=section.data()[at:at+64];reserved=((struct.unpack_from('<I',data,48)[0]&63)+1)*8
    asm=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151',
        '--disassemble-symbols='+symbol,str(candidate)],text=True)
    (h/'candidate.isa.txt').write_text(asm);isa=count_function(candidate,symbol,asm)
    native_asm=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151',
        '--disassemble-symbols='+old['symbol'],str(original)],text=True)
    native_isa=count_function(original,old['symbol'],native_asm)
    assert numeric_opcodes(isa['instructions'])==numeric_opcodes(native_isa['instructions'])
    assert isa['instructions'].get('s_barrier',0)==native_isa['instructions'].get('s_barrier',0)==8
    contracts={role:dict(path=str(path),symbol=key,function_sha256=hashlib.sha256(function_extent(path,key)[2]).hexdigest())
        for role,path,key in [('parent',original,old['symbol']),('candidate',candidate,symbol)]}
    embedded=verify_expected_codeobjects(a.binary,h/'linked-images',contracts)
    out=dict(passed=True,GPU_used=False,numerical_GPU_execution=False,performance_assessed=False,
        original_control_GPU_functions_exact=len(before),original_full_metadata_exact=True,
        native_object=dict(path=str(a.native_object.relative_to(root)),sha256=sha(a.native_object)),
        candidate_object=dict(path=str(a.candidate_object.relative_to(root)),sha256=sha(a.candidate_object)),
        original_image=str(original.relative_to(root)),original_sha256=sha(original),
        candidate_image=str(candidate.relative_to(root)),candidate_sha256=sha(candidate),
        candidate_symbol=symbol,metadata=md,user_arguments=13,kernarg_bytes=100,
        original12_argument_prefix_exact=True,explicit_descriptor_count_bytes=4,
        implicit_grid_arguments=False,used_VGPR=md['.vgpr_count'],reserved_VGPR=reserved,
        SGPR=md['.sgpr_count'],static_LDS_bytes=18560,scratch_bytes=0,ISA=isa,
        native_instruction_packets=native_isa['instruction_packets'],
        numerical_opcode_multiset_exact=True,barrier_count=8,
        numeric_opcodes=numeric_opcodes(isa['instructions']),
        actual_occupancy_or_bandwidth_measured=False,embedded_images=embedded,
        binary=dict(path=str(a.binary.relative_to(root)),sha256=sha(a.binary),bytes=a.binary.stat().st_size),
        actual_loaded_images_verified=False,normal_default_changed=False,MTP_paused=True,future_grant=False)
    (h/'static-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k]for k in ['passed','original_control_GPU_functions_exact','used_VGPR',
        'reserved_VGPR','SGPR','static_LDS_bytes','scratch_bytes','native_instruction_packets','numerical_opcode_multiset_exact']}))
if __name__=='__main__':main()
