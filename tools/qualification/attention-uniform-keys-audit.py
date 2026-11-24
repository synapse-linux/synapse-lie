# SPDX-License-Identifier: MIT
"""Inspect exact parent and integer-uniform attention functions; no GPU launch."""
import hashlib,importlib.util,json,subprocess
from pathlib import Path
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function
spec=importlib.util.spec_from_file_location('retained_metadata',Path(__file__).with_name('ssm-cu-mode-audit.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audit(w,destination):
    w,destination=Path(w),Path(destination);destination.mkdir(exist_ok=False)
    contract=json.loads((w/'contract.json').read_bytes());result={}
    assert sha(w/'control-tagged.o')==contract['selected_parent_object_sha256']
    for role,filename,stem in [('parent','control-tagged.o','WmmaQkTaggedAttentionKernel'),
        ('candidate','candidate.o','WmmaTaggedUniformKeysKernel')]:
        images=extract_codeobjects(w/filename,destination/role);assert len(images)==1
        image=images[0]
        if role=='parent':assert sha(image)==contract['selected_parent_image_sha256']
        rows=m.metadata(image,'/opt/rocm/llvm/bin/llvm-readelf');assert len(rows)==2
        functions={}
        for name,row in rows.items():
            assert stem in name and 'ILj4ELj16ELb1ELb'in name and 'ELj2048EEE'in name
            phase='late'if 'ELb1ELb1E'in name else'early';assert phase not in functions
            text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+name,'-d',str(image)],text=True)
            (destination/role/(phase+'-ISA.txt')).write_text(text)
            counted=count_function(image,name,text)
            assert row['.wavefront_size']==32 and row['.max_flat_workgroup_size']==256
            assert row['.workgroup_processor_mode']==1 and not row['.uses_dynamic_stack']
            explicit=[a for a in row['.args']if not a['.value_kind'].startswith('hidden_')]
            assert len(explicit)==10 and len(row['.args'])-len(explicit)==13
            assert [a['.offset']for a in explicit]==[0,8,16,24,32,40,48,56,60,64]
            assert counted['instructions']['v_wmma_f32_16x16x16_f16']==14
            assert counted['instructions']['s_barrier']==7
            if role=='parent':assert counted['code_sha256']==contract['parent_function_sha256'][phase]
            functions[phase]=dict(**counted,full_metadata=row,
                resources={k:row[k]for k in ('.vgpr_count','.sgpr_count','.vgpr_spill_count',
                    '.sgpr_spill_count','.private_segment_fixed_size','.group_segment_fixed_size')})
        result[role]=dict(image_sha256=sha(image),bytes=image.stat().st_size,functions=functions)
    for phase in ('early','late'):
        a,b=result['parent']['functions'][phase],result['candidate']['functions'][phase]
        assert a['code_sha256']!=b['code_sha256'],'No compiled change'
        for key in ('.args','.kernarg_segment_size','.kernarg_segment_align','.wavefront_size',
                    '.max_flat_workgroup_size','.uniform_work_group_size','.group_segment_fixed_size'):
            assert a['full_metadata'][key]==b['full_metadata'][key],key
    return dict(passed=True,GPU_used=False,selected_parent_image_exact=True,
        objects=result,full_ABI_exact=True,complete_function_bytes_checked=True,
        arithmetic_qualification=False,operator_timing=False,normal_default_changed=False,
        physical_bandwidth_or_occupancy_measured=False)
