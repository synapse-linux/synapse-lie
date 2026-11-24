# SPDX-License-Identifier: MIT
"""Audit the row-coordinate axis against the exact native/panel objects."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in (
    'HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
receipt=read(H/'build-result.json')
assert receipt['passed'] and not receipt['GPU_used']
for mapping in ('source_sha256','retained_source_sha256'):
    for name,digest in receipt[mapping].items():assert sha(R/name)==digest,name
old=read(H.parent/'r561-q2-panel-native-decode/HIP-receipt.json')
objects=dict(native=old['objects']['control'],panel=receipt['parent_panel'],candidate=receipt['candidate'])
needles=dict(native='Q2PanelRowmajorDownRowsKernel',panel='Q2PanelNativeDownRowsKernel',
             candidate='Q2PanelRowCoordinatesDownRowsKernel')
Q=H/f"ISA-attempt{receipt['attempt']}"
Q.mkdir(exist_ok=False)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function,function_extent
isa_path=Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
spec=importlib.util.spec_from_file_location('isa',isa_path)
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
entries={};metadata={}
for role,obj in objects.items():
    source=R/obj['path'];assert sha(source)==obj['sha256']
    images=extract_codeobjects(source,Q/(role+'-images'));assert len(images)==1
    image=images[0];metadata[role]=isa.metadata(images)
    matches=[m for m in metadata[role] if needles[role] in m['.name'] and 'Li4ELb0' in m['.name']]
    assert len(matches)==1,(role,[m['.name'] for m in metadata[role]])
    meta=matches[0];symbol=meta['.name']
    asm=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-objdump','-d',
        '--disassemble-symbols='+symbol,str(image)],text=True)
    (Q/(role+'.asm')).write_text(asm)
    machine=count_function(image,symbol,asm)
    explicit=[a for a in meta['.args'] if not a.get('.value_kind','').startswith('hidden_')]
    assert len(explicit)==14 and meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==256
    assert all(meta.get(k,0)==0 for k in ('.group_segment_fixed_size','.private_segment_fixed_size',
                                       '.vgpr_spill_count','.sgpr_spill_count'))
    operations=collections.Counter();pairs=0
    for line in asm.splitlines():
        match=re.search(r'//\s*([0-9A-Fa-f]+):',line)
        if not match or not machine['address']<=int(match[1],16)<machine['address']+machine['byte_size']:continue
        slots=line.split('//',1)[0].strip().split(' :: ')
        if len(slots)==2:
            assert all(s.startswith('v_dual_') for s in slots),line
            pairs+=1
        else:assert len(slots)==1
        for slot in slots:
            opcode=re.sub(r'_(e32|e64)$','',slot.split()[0].replace('v_dual_','v_',1))
            operations[opcode]+=1
    assert sum(operations.values())==machine['instruction_packets']+pairs
    assert operations['s_barrier']==0
    assert not any(op.startswith(('v_wmma','v_mfma')) for op in operations)
    assert any(op.startswith('v_dot4_') for op in operations)
    assert any(op.startswith(('global_load_','flat_load_','buffer_load_')) for op in operations)
    entries[role]=dict(object=obj,image_path=str(image.relative_to(R)),image_sha256=sha(image),
        metadata=meta,ISA=machine,semantic_operations=dict(operations),VOPD_pairs=pairs,
        explicit_arguments=len(explicit),module_kernel_count=len(metadata[role]))
def arithmetic(entry):
    return {op:n for op,n in entry['semantic_operations'].items()
            if op.startswith(('v_dot','v_fma','v_add_f','v_mul_f','v_cvt_f','v_cvt_pk','v_sub_f','v_max_f','v_min_f'))}
for role in ('panel','candidate'):
    assert arithmetic(entries['native'])==arithmetic(entries[role]),(role,arithmetic(entries[role]))
    assert entries['native']['metadata']['.args']==entries[role]['metadata']['.args']
others={}
for role in objects:
    others[role]={m['.name']:m for m in metadata[role] if needles[role] not in m['.name']}
assert others['native']==others['panel']==others['candidate']
for symbol in others['native']:
    bodies=[function_extent(R/entries[r]['image_path'],symbol)[2] for r in objects]
    assert bodies[0]==bodies[1]==bodies[2],symbol
qualified=read(H.parent/'r561-q2-panel-native-decode/ISA-proof.json')['entries']
for role,prior_role in (('native','control'),('panel','candidate')):
    assert entries[role]['image_sha256']==qualified[prior_role]['image_sha256']
    assert entries[role]['ISA']['code_sha256']==qualified[prior_role]['ISA']['code_sha256']
resources={r:dict(VGPR=e['metadata']['.vgpr_count'],SGPR=e['metadata']['.sgpr_count'],
    LDS=e['metadata']['.group_segment_fixed_size'],scratch=e['metadata']['.private_segment_fixed_size'],
    kernarg=e['metadata']['.kernarg_segment_size'],packets=e['ISA']['instruction_packets'],
    operations=sum(e['semantic_operations'].values())) for r,e in entries.items()}
record=dict(passed=True,GPU_used=False,GPU_numerics_qualified=False,normal_default_changed=False,
    state='ROW_COORDINATE_HOST_ISA_ONLY_GPU_PENDING',resources=resources,
    actual_original_native_and_panel_images_exact=True,unchanged_other_functions=len(others['native']),
    scalar_math_opcode_counts_identical=True,original_fourteen_argument_ABI=True,
    no_LDS_scratch_spills_barriers=True,source_and_build_receipt_sha256=sha(H/'build-result.json'),
    audit_script_sha256=sha(Path(__file__)),isa_tool_sha256=sha(isa_path),entries=entries,
    dynamic_transactions_measured=False,achieved_bandwidth=None,model_memory_saving_bytes=0,
    throughput=None,runtime_loaded_image_verified=False,future_grant=False)
body=json.dumps(record,indent=2)+'\n'
(Q/'proof.json').write_text(body);(H/'ISA-proof.json').write_text(body)
print(json.dumps(dict(passed=True,resources=resources,GPU_numerics_qualified=False)),flush=True)
