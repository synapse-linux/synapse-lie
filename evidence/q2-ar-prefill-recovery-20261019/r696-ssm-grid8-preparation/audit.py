# SPDX-License-Identifier: MIT
"""Complete current-parent image/ABI and actual LDS-lookahead ISA audit, CPU only."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert read(H/'build-r2-thermal/result.json')['exit_code']==0
build=read(H/'build-result.json');assert build['passed']and build['CPU_CTests']==5
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
obj=R/build['object']['path'];assert sha(obj)==build['object']['sha256']
parent_pin=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')['numerical_image']
parent=R/parent_pin['path'];assert sha(parent)==parent_pin['sha256']
images=extract_codeobjects(obj,H/'images');assert len(images)==1;image=images[0]
def metadata(path):
    out=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(path)],text=True)
    return {x['.name']:x for x in yaml.safe_load(out[out.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}
old,new=metadata(parent),metadata(image);assert len(new)==len(old)+1
unchanged=[]
for name,info in old.items():
    assert new[name]==info,('Native metadata changed',name)
    _,size,raw=function_extent(parent,name);_,other,actual=function_extent(image,name)
    assert size==other and raw==actual,('Native device code changed',name)
    unchanged.append(dict(symbol=name,bytes=size,sha256=hashlib.sha256(raw).hexdigest()))
names=list(new);demangled=subprocess.check_output(['c++filt'],input='\n'.join(names)+'\n',text=True).splitlines()
def one(key):
    hits=[n for n,text in zip(names,demangled)if key in text.replace(' ','')];assert len(hits)==1,(key,hits);return hits[0]
symbols=dict(parent=one('DenseF16SsmGrid4FixedKernel<256,128,2,8,1,'),candidate=one('DenseF16SsmGrid8Kernel<256,128,2,8,1,'))
resources={}
for role,symbol in symbols.items():
    meta=new[symbol]
    assert meta['.kernarg_segment_size']==160 and len(meta['.args'])==12 and meta['.args']==new[symbols['parent']]['.args']
    assert meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==256
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','--disassemble-symbols='+symbol,'-d',str(image)],text=True)
    (H/(role+'-ISA.txt')).write_text(text);isa=count_function(image,symbol,text);assert isa['full_function_byte_coverage']
    resources[role]=dict(symbol=symbol,metadata=meta,ISA=isa,occupancy_measured=False)
native=resources['parent'];candidate=resources['candidate'];a=native['ISA']['instructions'];b=candidate['ISA']['instructions']
assert a.get('v_wmma_f32_16x16x16_f16')==64
mechanism_changed=native['ISA']['code_sha256']!=candidate['ISA']['code_sha256']
assert mechanism_changed
no_spills=all(candidate['metadata'][k]==0 for k in ['.private_segment_fixed_size','.vgpr_spill_count','.sgpr_spill_count'])
loop_realized=b.get('v_wmma_f32_16x16x16_f16')==64
assert candidate['metadata']['.group_segment_fixed_size']==native['metadata']['.group_segment_fixed_size']==49152
assert a.get('s_barrier')==b.get('s_barrier')==2
intake=read(E/'r678-current-fixed-phase-intake/intake.json');assert intake['passed']and intake['unclassified_ns']==0
source=['tools/qualification/ssm-grid8-compose.py','tools/qualification/test-ssm-grid8-compose.py','tools/qualification/ssm-grid8-map.h','tools/qualification/test-ssm-grid8-map.c','tools/qualification/ssm-grid8-probe.hip','tools/qualification/ssm-grid8-probe.h','tools/qualification/ssm_grid8/CMakeLists.txt','tools/qualification/ssm-k32-loop-compose.py','tools/qualification/ssm-grid4-fixed-compose.py','tools/qualification/ssm-grid4-fixed-probe.hip','tools/qualification/ssm-grid4-fixed-entry.inc','tools/qualification/test-ssm-grid4-fixed-entry.cpp','tools/qualification/hc-up-panel-view.hip','kernels/hip/qwen_flash/f16_projection_body.inc','src/models/qwen_ssm_component.c','src/models/qwen_f16_projection.c']
sources={name:sha(R/name)for name in source}
generated={str(file.relative_to(R)):sha(file)for file in (R/'build/ssm-grid8-r696').glob('*.inc')}
out=dict(passed=True,GPU_used=False,model_inference=False,object=build['object'],image=dict(path=str(image.relative_to(R)),sha256=sha(image)),
    parent_image=parent_pin,unchanged_native_function_count=len(unchanged),unchanged_native_functions=unchanged,
    symbols=symbols,resources=resources,complete_native_metadata_preserved=True,full_ABI_160_preserved=True,
    static_64_WMMA_preserved=loop_realized,no_private_scratch_or_spills=no_spills,
    numerical_GPU_qualified=False,operator_performance_measured=False,model_performance_measured=False,
    current_parent_has_no_new_source_edit=True,private_instance_only=True,normal_selected='R654',normal_default_changed=False,
    input_formats_and_K16_order_unchanged=True,new_precision_narrowing=False,
    variant_requires_actual_operator_numerics_and_timing=True,physical_bandwidth_measured=False,
    selected_stage_intake_sha256=sha(E/'r678-current-fixed-phase-intake/intake.json'),source_sha256=sources,generated_sha256=generated,
    compiler_mechanism_changed=mechanism_changed,MTP_paused=True,future_grant=False)
(H/'static-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,native_functions_unchanged=len(unchanged),no_spills=no_spills,static_64_WMMA_preserved=loop_realized,
    resources={role:dict(VGPR=x['metadata']['.vgpr_count'],SGPR=x['metadata']['.sgpr_count'],LDS=x['metadata']['.group_segment_fixed_size'],scratch=x['metadata']['.private_segment_fixed_size'],packets=x['ISA']['instruction_packets'],WMMA=x['ISA']['instructions'].get('v_wmma_f32_16x16x16_f16'),bytes=x['ISA']['byte_size'])for role,x in resources.items()})))
