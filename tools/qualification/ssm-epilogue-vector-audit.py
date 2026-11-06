# SPDX-License-Identifier: MIT
"""Audit an unlinked extraction sentinel and one SSM epilogue-only candidate.

Used during a separately admitted GPU-masked HIP build, never to load a kernel.
The native object is imported from the selected model archive, not recompiled.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from amdgpu_function_isa import count_function, function_extent, kernel_descriptor
from hip_codeobjects import extract_codeobjects

Q=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ssm_metadata',Q/'ssm-cu-mode-audit.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_metadata(native, other, *, sentinel):
    """Preserve every explicit/implicit argument and numerical execution field."""
    if set(native)!=set(other) or set(native)!={'projection','boundary'}:
        raise ValueError('Incomplete SSM roles')
    normalized={}
    for role in ('projection','boundary'):
        a,b=copy.deepcopy(native[role]),copy.deepcopy(other[role])
        if (a['.name']==b['.name'] or a['.symbol']!=a['.name']+'.kd' or
                b['.symbol']!=b['.name']+'.kd'):
            raise ValueError('Missing distinct full kernel identity')
        for row in (a,b):
            integer_keys=('.wavefront_size','.workgroup_processor_mode',
                '.private_segment_fixed_size','.vgpr_spill_count','.sgpr_spill_count',
                '.vgpr_count','.sgpr_count','.group_segment_fixed_size',
                '.kernarg_segment_align','.kernarg_segment_size',
                '.max_flat_workgroup_size','.uniform_work_group_size')
            if (any(type(row[k]) is not int or row[k]<0 for k in integer_keys) or
                    type(row['.uses_dynamic_stack']) is not bool):
                raise ValueError('Invalid SSM metadata scalar type')
            if (row['.wavefront_size']!=32 or row['.workgroup_processor_mode']!=1 or
                    row['.private_segment_fixed_size']!=0 or row['.uses_dynamic_stack'] or
                    row['.vgpr_spill_count']!=0 or row['.sgpr_spill_count']!=0):
                raise ValueError('SSM execution mode, scratch or spills differ')
            if not (0<row['.vgpr_count']<=256 and 0<row['.sgpr_count']<=128):
                raise ValueError('Invalid SSM resource count')
            row['.name']='<kernel>';row['.symbol']='<kernel>.kd'
        if not sentinel and role=='projection':
            # Register allocation may change; the full ABI, static LDS, scratch,
            # wave/workgroup, language and all other fields must remain exact.
            for row in (a,b):
                row['.vgpr_count']=0;row['.sgpr_count']=0
        if a!=b:raise ValueError('SSM full metadata differs beyond permitted allocation')
        normalized[role]=a
    return normalized


def descriptor_controls(native, other):
    """Permit only compiler register allocations and validated entry relocation.

    AMDHSA descriptor RSRC1 bits0..5 and6..9 encode allocated VGPR/SGPR groups;
    every rounding, denormal, IEEE, clamp, WGP and argument control stays exact.
    Other resource/ABI values are independently checked against full metadata.
    """
    import struct
    if len(native)!=64 or len(other)!=64:raise ValueError('Invalid SSM descriptor extent')
    def normalized(raw):
        out=bytearray(raw);out[16:24]=b'\0'*8
        value=struct.unpack_from('<I',out,48)[0]
        struct.pack_into('<I',out,48,value&~0x3ff)
        return bytes(out)
    if normalized(native)!=normalized(other):
        raise ValueError('SSM candidate changes numerical/ABI descriptor controls')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for role in ('native','sentinel','candidate'):
        p.add_argument('--'+role+'-object',type=Path,required=True)
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--readelf',default='/opt/rocm/llvm/bin/llvm-readelf')
    p.add_argument('--objdump',default='/opt/rocm/llvm/bin/llvm-objdump')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    contract=json.loads(a.contract.read_bytes())
    if sha(a.native_object)!=contract['native_object_sha256']:
        raise ValueError('Wrong selected native object')
    results={};raw_functions={};descriptors={};metadata={}
    for role in ('native','sentinel','candidate'):
        obj=getattr(a,role+'_object')
        images=extract_codeobjects(obj,a.output/(role+'-images'))
        if len(images)!=1:raise ValueError('Expected one SSM module per object')
        image=images[0]
        rows=base.metadata(image,a.readelf)
        selected={}
        for part in ('projection','boundary'):
            key=(contract['native_symbols'][part] if role=='native' else
                'DenseF16SsmEpilogueVectorKernelI' if part=='projection' else
                'SsmEpilogueVectorBoundaryKernel')
            found=[r for n,r in rows.items() if (n==key if role=='native' else key in n)]
            if len(found)!=1:raise ValueError('Missing or ambiguous SSM role: '+role+'/'+part)
            selected[part]=found[0]
        if role!='native' and len(rows)!=2:raise ValueError('Unexpected private kernels')
        if role=='native' and sha(image)!=contract['native_image_sha256']:
            raise ValueError('Wrong selected complete SSM image')
        metadata[role]=selected;results[role]=dict(object_sha256=sha(obj),image_sha256=sha(image),kernels={})
        for part,row in selected.items():
            symbol=row['.name']
            text=subprocess.check_output([a.objdump,'--mcpu=gfx1151',
                '--disassemble-symbols='+symbol,'-d',str(image)],text=True,timeout=30)
            (a.output/(role+'-'+part+'-ISA.txt')).write_text(text)
            counted=count_function(image,symbol,text)
            if role=='native' and counted['code_sha256']!=contract['native_function_sha256'][part]:
                raise ValueError('Selected SSM function identity differs')
            _,_,raw_functions[role,part]=function_extent(image,symbol)
            _,descriptors[role,part]=kernel_descriptor(image,symbol)
            instructions=counted['instructions']
            wmma={k:v for k,v in instructions.items() if k.startswith('v_wmma')}
            if part=='projection':
                if wmma!={'v_wmma_f32_16x16x16_f16':64} or instructions.get('s_barrier')!=2:
                    raise ValueError('Matrix update or CTA barrier packet count changed')
            elif wmma:raise ValueError('Unexpected WMMA in convolution boundary')
            results[role]['kernels'][part]=dict(full_metadata=row,ISA=counted)
    for role in ('sentinel','candidate'):
        validate_metadata(metadata['native'],metadata[role],sentinel=role=='sentinel')
        for part in ('projection','boundary'):
            if role=='sentinel' or part=='boundary':
                if raw_functions['native',part]!=raw_functions[role,part]:
                    raise ValueError('Extraction sentinel or boundary instruction bytes changed')
                x,y=bytearray(descriptors['native',part]),bytearray(descriptors[role,part])
                x[16:24]=y[16:24]=b'\0'*8
                if x!=y:raise ValueError('Extraction sentinel descriptor differs')
            else:descriptor_controls(descriptors['native',part],descriptors[role,part])
    if raw_functions['native','projection']==raw_functions['candidate','projection']:
        raise ValueError('No actual candidate machine-code change; no timing run justified')
    out=dict(passed=True,GPU_used=False,model_inference=False,
        extraction_sentinel_function_and_metadata_exact=True,
        unchanged_boundary_function=True,candidate_full_ABI_and_numerical_controls_exact=True,
        roles=results,numerical_GPU_qualified=False,performance_measured=False,
        normal_default_changed=False,future_grant=False)
    (a.output/'ISA-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_used=False,numerical_GPU_qualified=False)))


if __name__=='__main__':main()
