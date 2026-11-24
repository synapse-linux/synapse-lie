# SPDX-License-Identifier: MIT
"""Audit existing selected bytes only; no build, module load, model or GPU API."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

H=Path(__file__).resolve().parent
E=H.parent
ROOT=H.parents[2]
sys.path.insert(0,str(ROOT/'tools/qualification'))
from amdgpu_function_isa import count_function
from hip_codeobjects import codeobject_spans

SYMBOL='_ZN3lie8qwen_hip6vectorL14mul_mat_vec_q8ILi1ELb0ELi1ELb0ELb0ELb1ELi1ELb0EEEvPKvS4_PKNS_11hip_formats10block_q8_1EPfjjjj'


def read(path):return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def parse_selected_notes(text,symbol):
    # Deliberately narrow reader of this actual llvm-readelf YAML representation.
    # Missing/changed fields fail, rather than producing plausible zero counts.
    assert text.count('amdhsa.kernels:')==1
    chunks=re.split(r'(?m)^  - \.args:[ \t]*$',text[text.index('amdhsa.kernels:'):])
    found=[x for x in chunks if re.search(r'^    \.name:[ \t]*'+re.escape(symbol)+r'[ \t]*$',x,re.M)]
    assert len(found)==1,'Missing or ambiguous selected kernel metadata'
    block=found[0]
    keys=('.group_segment_fixed_size','.kernarg_segment_align','.kernarg_segment_size',
        '.max_flat_workgroup_size','.private_segment_fixed_size','.sgpr_count',
        '.sgpr_spill_count','.uniform_work_group_size','.vgpr_count','.vgpr_spill_count',
        '.wavefront_size','.workgroup_processor_mode')
    fields={}
    for key in (*keys,'.uses_dynamic_stack','.symbol'):
        values=re.findall(r'^    '+re.escape(key)+r':[ \t]*(\S+)[ \t]*$',block,re.M)
        assert len(values)==1,('Missing/ambiguous field',key)
        value=values[0]
        if key in keys:
            assert value.isdecimal(),('Noninteger field',key,value)
            value=int(value)
        elif key=='.uses_dynamic_stack':
            assert value in ('true','false');value=value=='true'
        fields[key]=value
    offsets=list(map(int,re.findall(r'^\s+[- ]*\.offset:[ \t]*(\d+)[ \t]*$',block,re.M)))
    sizes=list(map(int,re.findall(r'^\s+[- ]*\.size:[ \t]*(\d+)[ \t]*$',block,re.M)))
    kinds=re.findall(r'^\s+[- ]*\.value_kind:[ \t]*(\S+)[ \t]*$',block,re.M)
    assert offsets==[0,8,16,24,32,36,40,44] and sizes==[8,8,8,8,4,4,4,4]
    assert kinds==['global_buffer']*4+['by_value']*4
    assert fields['.symbol']==symbol+'.kd'
    assert fields['.kernarg_segment_size']==48 and fields['.kernarg_segment_align']==8
    assert fields['.wavefront_size']==32 and fields['.max_flat_workgroup_size']==32
    assert fields['.uniform_work_group_size']==1 and fields['.workgroup_processor_mode']==1
    assert not fields['.uses_dynamic_stack']
    assert all(fields[k]==0 for k in ('.group_segment_fixed_size','.private_segment_fixed_size','.vgpr_spill_count','.sgpr_spill_count'))
    return dict(fields=fields,explicit_arguments=8,
        arguments=[dict(offset=a,size=b,value_kind=c)for a,b,c in zip(offsets,sizes,kinds)]),block


def main():
    selected=E/'r757-q8-cu-normal-build-r6'
    plan=read(selected/'masked-build-plan.json')
    workspace=selected/plan['label']/'workspace'
    verification=read(selected/'verification.json')
    strong=read(selected/plan['label']/'strong-closure.json')
    assert verification['passed']and verification['external_passed']and strong['passed']
    assert sha(selected/plan['label']/'strong-closure.json')==verification['strong_sha256']
    build=read(workspace/'build-receipt.json')
    assert strong['artifact_hashes']['workspace/build-receipt.json']==sha(workspace/'build-receipt.json')
    binary=workspace/build['binaries']['captured']['path']
    assert sha(binary)==build['binaries']['captured']['sha256']
    fatbin=workspace/'build/model/captured-fatbin.bin'
    assert sha(fatbin)==build['shared_fatbin_sha256']
    # Reuse an existing identical image, without extracting another 34MiB copy.
    image=E/'r784-attention-uniform-keys-normal-build-r3/local-audit-images-captured/co02.hsaco'
    data=fatbin.read_bytes();spans=codeobject_spans(data)
    assert len(spans)==39
    whole_image=image.read_bytes()
    matches=[dict(index=i,offset=a,size=b)for i,(a,b)in enumerate(spans)if data[a:a+b]==whole_image]
    assert len(matches)==1
    images=[hashlib.sha256(data[a:a+b]).hexdigest()for a,b in spans]
    expected=Counter(build['parent_image_sha256'])
    expected+=Counter([build['normal_CU_image_sha256']])
    assert Counter(images)==expected
    assert sum(SYMBOL.encode()+b'\0'in data[a:a+b]for a,b in spans)==1,'Ambiguous embedded symbol'
    archive=workspace/build['archives']['model']['path']
    assert sha(archive)==build['archives']['model']['sha256']
    members=subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()
    assert members.count('vector.hip.o')==1
    native_object=subprocess.check_output(['ar','p',str(archive),'vector.hip.o'])
    assert 0<len(native_object)<=128*1024**2
    contained=codeobject_spans(native_object)
    assert len(contained)==1 and native_object[contained[0][0]:sum(contained[0])]==whole_image
    for role in ('bench','server'):
        assert sha(workspace/build['binaries'][role]['path'])==build['binaries'][role]['sha256']
        assert sha(workspace/('build/model/'+role+'-fatbin.bin'))==build['shared_fatbin_sha256']
    assert hashlib.sha256(workspace.joinpath('kernels/hip/qwen_flash/vector.hip').read_bytes()).hexdigest()==sha(ROOT/'kernels/hip/qwen_flash/vector.hip')
    notes=subprocess.check_output(['llvm-readelf','--notes',str(image)],text=True)
    metadata,block=parse_selected_notes(notes,SYMBOL)
    assert len(re.findall(r'^    \.name:',notes,re.M))==96
    text=subprocess.check_output(['llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+SYMBOL,'-d',str(image)],text=True)
    isa=count_function(image,SYMBOL,text)
    assert isa['full_function_byte_coverage'] and isa['byte_size']==464
    assert not any(n.startswith(('s_barrier','ds_','scratch_'))for n in isa['instructions'])
    assert isa['instructions']['v_dot4_i32_i8']==2 and isa['instructions']['v_fma_mix_f32']==1
    demangled=subprocess.check_output(['c++filt',SYMBOL],text=True).strip()
    source=read(H/'closed-decode-source.json')
    assert all(profile['counts'][demangled]==122 for profile in source['profiles'])
    refused=[]
    for name,bad,symbol in [
        ('missing_metadata',notes.replace('amdhsa.kernels:','unrelated:'),SYMBOL),
        ('wrong_symbol',notes,SYMBOL+'not_selected'),
        ('missing_WGP',notes.replace(block,block.replace('    .workgroup_processor_mode: 1','')),SYMBOL),
        ('wrong_mode',notes.replace(block,block.replace('    .workgroup_processor_mode: 1','    .workgroup_processor_mode: 0')),SYMBOL),
        ('boolean_mode',notes.replace(block,block.replace('    .workgroup_processor_mode: 1','    .workgroup_processor_mode: true')),SYMBOL),
        ('wrong_argument',notes.replace(block,block.replace('.offset:         44','.offset:         48')),SYMBOL),
        ('wrong_size',notes.replace(block,block.replace('.kernarg_segment_size: 48','.kernarg_segment_size: 56')),SYMBOL),
    ]:
        try:parse_selected_notes(bad,symbol)
        except (AssertionError,ValueError):refused.append(name)
        else:raise AssertionError('Accepted metadata defect: '+name)
    for name,bad in [
        ('wrong_function',text.replace('<'+SYMBOL+'>:','<'+SYMBOL+'other>:')),
        ('changed_code_byte',text.replace('32020082','32020083',1)),
        ('missing_instruction',text.replace('v_lshrrev_b32_e32','UNPARSED_OPCODE',1)),
    ]:
        try:count_function(image,SYMBOL,bad)
        except ValueError:refused.append(name)
        else:raise AssertionError('Accepted ISA defect: '+name)
    assert sha(fatbin)==build['shared_fatbin_sha256']and sha(binary)==build['binaries']['captured']['sha256']
    (H/'selected-generic-ISA.txt').write_text(text)
    (H/'selected-generic-metadata.txt').write_text(block)
    result=dict(passed=True,selected='R757',selected_executable_sha256=sha(binary),
        selected_fatbin_sha256=sha(fatbin),selected_build_receipt_sha256=sha(workspace/'build-receipt.json'),
        native_control_archive_path=str(archive),native_control_archive_sha256=sha(archive),
        native_control_member='vector.hip.o',native_control_member_sha256=hashlib.sha256(native_object).hexdigest(),
        native_control_member_bytes=len(native_object),all_three_selected_frontends_same_image=True,
        module_kernel_count=96,only_inspected_existing_artifacts=True,
        complete_image_sha256=sha(image),image_inside_exact_selected_fatbin=matches,
        native_symbol=SYMBOL,demangled_symbol=demangled,native_metadata=metadata,ISA=isa,
        both_current_closed_profile_symbol_counts=122,source_matches_selected_native=True,
        actual_loaded_vector_module_capture_claimed=False,
        static_source_and_unique_embedded_image_link_to_trace=True,negative_controls=refused,
        GPU_used=False,new_build=False,model_read=False,new_performance_measured=False,
        physical_bandwidth_or_occupancy_measured=False,candidate_GPU_compile_verified=False,
        selected_artifact_changed=False,future_grant=False)
    (H/'selected-generic-ISA-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,byte_size=isa['byte_size'],fields=metadata['fields'],
        instructions=isa['instruction_packets'],negative_controls=len(refused),GPU_used=False)))


if __name__=='__main__':main()
