# SPDX-License-Identifier: MIT
"""Audit the selected SSM image and run only source/host enqueue tests locally."""
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import yaml

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
E=H.parent
Q=ROOT/'tools/qualification'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sys.path.insert(0,str(Q))
from hip_codeobjects import extract_codeobjects,codeobject_spans
from amdgpu_function_isa import function_extent,count_function
commands=[]


def execute(argv,name):
    result=subprocess.run([str(x)for x in argv],capture_output=True,timeout=120)
    (H/(name+'.stdout')).write_bytes(result.stdout)
    (H/(name+'.stderr')).write_bytes(result.stderr)
    commands.append(dict(name=name,argv=[str(x)for x in argv],actual_exit_code=result.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    assert result.returncode==0,(name,result.stderr.decode())
    return result.stdout


build=E/'r744-q8-cu-mode-model-build'
bp=read(build/'masked-build-plan.json');w=build/bp['label']/'workspace'
contract=read(w/'contract.json')
archive=ROOT/'build/attention-tagged-normal-r718/libgufo_qwen38_flash_next.a'
pin=next(x for x in contract['retained_link_inputs']if x['path'].endswith('/libgufo_qwen38_flash_next.a'))
assert archive.stat().st_size==pin['bytes'] and sha(archive)==pin['sha256']
obj=H/'native-f16-projection.o'
member=execute(['ar','p',archive,'f16_projection.hip.o'],'extract-native-object')
if obj.exists():assert obj.read_bytes()==member
else:obj.write_bytes(member)
if (H/'native-images').exists():
    images=sorted((H/'native-images').glob('*.hsaco'))
    spans=codeobject_spans(member)
    assert len(spans)==len(images)==1
    start,size=spans[0];assert images[0].read_bytes()==member[start:start+size]
else:images=extract_codeobjects(obj,H/'native-images')
assert len(images)==1
image=images[0]
notes=execute(['/usr/bin/llvm-readelf','--notes',image],'native-notes').decode()
metadata=yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
names=[m['.name']for m in metadata]
demangled=execute(['c++filt',*names],'native-symbols').decode().splitlines()
target=[(m,n)for m,n in zip(metadata,demangled,strict=True)if 'DenseF16SsmGrid4FixedKernel<'in n]
assert len(target)==1
meta,name=target[0];symbol=meta['.name']
assert meta['.vgpr_count']==211 and meta['.group_segment_fixed_size']==49152
assert meta['.kernarg_segment_size']==160 and meta['.max_flat_workgroup_size']==256 and meta['.wavefront_size']==32
assert meta['.private_segment_fixed_size']==meta['.vgpr_spill_count']==meta['.sgpr_spill_count']==0
text=execute(['/usr/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+symbol,'-d',image],'native-ISA').decode()
isa=count_function(image,symbol,text)
assert isa['full_function_byte_coverage']
assert isa['instructions']['s_barrier']==2
assert sum(n for op,n in isa['instructions'].items()if op.startswith('v_wmma_f32_16x16x16_f16'))==64
source=(Q/'ssm-q8-tile128-audit.py').read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name=='object_symbol_bytes')
namespace=dict(struct=struct)
exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-ELF-descriptor-reader','exec'),namespace)
descriptor=namespace['object_symbol_bytes'](image,symbol+'.kd')
rsrc1=struct.unpack_from('<I',descriptor,48)[0]
reserved=((rsrc1&63)+1)*8
assert reserved==248
start,length,body=function_extent(image,symbol)
model=read(E/'r746-q8-cu-mode-model256k/window-plan.json')
binary=ROOT/model['local_inputs']['qwen-bench']
assert sha(binary)==model['control_binary_sha256']
assert binary.read_bytes().count(image.read_bytes())==1
cost_path=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-PHASE-COSTS-R727-KERNELS.csv'
rows=[x for x in csv.DictReader(cost_path.open())if x['arm']=='ON'and x['phase']=='prefill'and x['name']==name]
assert len(rows)==1 and float(rows[0]['calls_per_unit'])==36
source_inventory=read(E/'r718-attention-tagged-normal-preparation/workspace-inputs.json')
for path in ('kernels/hip/qwen_flash/f16_projection.hip','kernels/hip/qwen_flash/f16_projection_body.inc'):
    assert sha(ROOT/path)==source_inventory[path]['sha256'],path
    assert (ROOT/path).stat().st_size==source_inventory[path]['bytes'],path
generated=H/'generated'
execute([sys.executable,'-B',Q/'ssm-cu-mode-compose.py',generated],'compose')
execute([sys.executable,'-B',Q/'test-ssm-cu-mode-compose.py'],'source-invariants')
normal=[]
for mode in ('normal','sanitized'):
    flags=['-O2','-g','-Wall','-Wextra','-Werror','-UNDEBUG']
    link=[]
    if mode=='sanitized':
        flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
        link+=['-fsanitize=address,undefined','-no-pie']
    objects=[]
    for name in ('qwen_f16_projection','qwen_ssm_component'):
        out=H/(name+'-'+mode+'.o')
        execute(['cc','-std=c17',*flags,'-I'+str(ROOT/'include'),'-c',ROOT/'src/models'/(name+'.c'),'-o',out],name+'-'+mode+'-compile')
        objects.append(out)
    output=H/('entry-'+mode)
    execute(['c++','-std=c++20',*flags,'-I'+str(ROOT/'include'),'-I'+str(generated),
             generated/'test-entry.cpp',*objects,*link,'-o',output],mode+'-entry-compile')
    raw=execute([output],mode+'-entry-test')
    normal.append(json.loads(raw))
assert normal[0]==normal[1]
assert normal[0]['pre_enqueue_refusals']==456 and normal[0]['sticky_failure_checks']==16
result=dict(passed=True,GPU_used=False,model_inference=False,new_remote_work=False,
    actual_selected_native_image=dict(archive_sha256=pin['sha256'],member='f16_projection.hip.o',
      image_sha256=sha(image),image_bytes=image.stat().st_size,symbol=symbol,function_sha256=hashlib.sha256(body).hexdigest(),
      function_bytes=length,used_VGPR=211,reserved_VGPR=reserved,LDS_bytes=49152,kernarg_bytes=160,
      static_WMMA_packets=64,static_block_barriers=2,private_scratch=0,
      image_embedded_in_R746_binary=True,runtime_loaded_module_census_claimed=False),
    retained_phase_cost=rows[0],phase_cost_source_sha256=sha(cost_path),
    source_exactly_matches_selected_snapshot=True,source_composition=read(generated/'composition.json'),
    actual_C17_CXX20_host_tests=normal,ASan_UBSan_LSan=True,
    candidate_HIP_compiled=False,candidate_GPU_tested=False,candidate_performance_measured=False,
    new_precision_narrowing=False,new_quantization=False,normal_default_changed=False,
    current_R746_frozen_sources_changed=False,physical_bandwidth_or_occupancy_measured=False,
    next='After R746 retirement,compile only this isolated CU-mode TU and import the exact native object;prove actual mode/resources/ABI/ISA,then full-operator numerics/graphs/images/timings before model admission.',
    future_grant=False)
(H/'preparation-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,source_controls=10,host_modes=len(normal),
    used_VGPR=211,reserved_VGPR=248,LDS_bytes=49152,candidate_HIP_compiled=False)))
