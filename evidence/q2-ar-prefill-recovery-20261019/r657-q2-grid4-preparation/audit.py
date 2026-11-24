# SPDX-License-Identifier: MIT
"""Complete native preservation and byte-bounded private Q2 ISA/resource audit."""
import hashlib,json,struct,subprocess,sys
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-grid4-r657'
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metadata(image):
    s=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
    s=s[s.index('amdhsa.kernels:'):].split('\n...',1)[0]
    return {x['.name']:x for x in yaml.safe_load(s)['amdhsa.kernels']}
old=read(H.parent/'r656-selected-kernel-intake/q2-current.json')
parent=R/old['module'];assert sha(parent)==old['module_sha256']
original_obj,=B.rglob('routed.hip.o');candidate_obj,=B.rglob('q2-grid4-probe.hip.o')
original_image,=extract_codeobjects(original_obj,H/'explicit-original-images')
candidate_image,=extract_codeobjects(candidate_obj,H/'explicit-candidate-images')
before=metadata(parent);after=metadata(original_image);assert set(before)==set(after)
for symbol in before:
    assert before[symbol]==after[symbol],symbol
    assert function_extent(parent,symbol)[2]==function_extent(original_image,symbol)[2],symbol
new=metadata(candidate_image)
symbol,=[x for x in new if 'RoutedQ2Grid4Kernel' in x]
md=new[symbol];native=old['metadata']
args=[x for x in md['.args'] if not x['.value_kind'].startswith('hidden_')]
assert len(args)==13 and args[:12]==native['.args']
assert len(md['.args'])==13 and args[12]['.size']==4 and args[12]['.offset']==96
assert args[12]['.value_kind']=='by_value' and md['.kernarg_segment_size']==100
assert md['.wavefront_size']==32 and md['.max_flat_workgroup_size']==256
assert md['.group_segment_fixed_size']==native['.group_segment_fixed_size']==18560
assert md['.private_segment_fixed_size']==md['.vgpr_spill_count']==md['.sgpr_spill_count']==0
with candidate_image.open('rb') as f:
    elf=ELFFile(f);desc,=elf.get_section_by_name('.symtab').get_symbol_by_name(md['.symbol'])
    section=elf.get_section(desc['st_shndx']);at=desc['st_value']-section['sh_addr']
    data=section.data()[at:at+64];reserved=((struct.unpack_from('<I',data,48)[0]&63)+1)*8
assembly=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151',
    '--disassemble-symbols='+symbol,str(candidate_image)],text=True)
(H/'candidate.isa.txt').write_text(assembly)
isa=count_function(candidate_image,symbol,assembly);assert isa['full_function_byte_coverage']
binary=B/'lie-q2-grid4-qualify';images=extract_codeobjects(binary,H/'explicit-linked-images')
assert any(sha(x)==sha(original_image) for x in images)
assert any(sha(x)==sha(candidate_image) for x in images)
out=dict(passed=True,GPU_used=False,operator_numerics_qualified=False,performance_assessed=False,
    original_control_GPU_functions_exact=len(before),original_full_metadata_exact=True,
    parent_image=old['module'],parent_sha256=sha(parent),
    original_image=str(original_image.relative_to(R)),original_sha256=sha(original_image),
    candidate_image=str(candidate_image.relative_to(R)),candidate_sha256=sha(candidate_image),
    candidate_symbol=symbol,metadata=md,user_arguments=len(args),kernarg_bytes=100,
    original12_argument_prefix_exact=True,explicit_descriptor_count_bytes=4,
    implicit_grid_arguments=False,
    used_VGPR=md['.vgpr_count'],reserved_VGPR=reserved,static_LDS_bytes=18560,
    scratch_bytes=0,SGPR=md['.sgpr_count'],ISA=isa,
    native_instruction_packets=old['ISA']['instruction_packets'],
    actual_occupancy_or_bandwidth_measured=False,
    binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size),
    original_object_sha256=sha(original_obj),candidate_object_sha256=sha(candidate_obj),
    both_complete_images_statically_linked=True,actual_loaded_images_verified=False,
    composition=read(B/'q2-grid4-generated.composition.json'),
    source_sha256={str(p.relative_to(R)):sha(p) for p in [
        R/'tools/qualification/q2-grid4-map.h',R/'tools/qualification/q2-grid4-probe.h',
        R/'tools/qualification/q2-grid4-entry.inc',R/'tools/qualification/q2-grid4-probe.hip',
        R/'tools/qualification/q2-grid4-compose.py',R/'tools/qualification/q2_grid4/CMakeLists.txt',
        R/'kernels/hip/qwen_flash/routed.hpp',R/'kernels/hip/qwen_flash/routed.hip',R/'src/models/qwen_routed.c']},
    no_default_or_model_change=True,MTP_paused=True,future_grant=False)
(H/'static-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ['passed','original_control_GPU_functions_exact','used_VGPR','reserved_VGPR','static_LDS_bytes','scratch_bytes','SGPR','native_instruction_packets','performance_assessed']}))
