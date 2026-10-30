# SPDX-License-Identifier: MIT
"""Bind the largest reached prefill functions to complete selected-binary ELF bodies."""
import hashlib,json,subprocess,sys
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path.insert(0,str(R/'tools/qualification'))
from amdgpu_function_isa import count_function
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
p=read(H/'window-plan.json');q=read(H/p['label']/'independent-review.json');b=read(H/'build-proof.json')
assert q['passed']and sha(R/b['binary']['path'])==b['binary']['sha256']
targets=sorted(q['profiles'][0]['prefill']['kernels'],key=lambda n:-q['profiles'][0]['prefill']['kernels'][n]['kernel_ns'])[:3]
found={name:[]for name in targets}
for image in sorted((H/'selected-static-images').glob('*.hsaco')):
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-nm','--defined-only',str(image)],text=True)
    if not any(key in text for key in('DenseF16SsmQ8AddressKernel','RoutedQ2HalfStorageKernel','RoutedIq2FeatureWideKernel')):continue
    raw=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
    body=raw[raw.index('amdhsa.kernels:'):]
    if '\n...'in body:body=body[:body.index('\n...')]
    metadata={r['.name']:r for r in yaml.safe_load(body)['amdhsa.kernels']}
    symbols=list(metadata);names=subprocess.check_output(['c++filt'],input='\n'.join(symbols)+'\n',text=True).splitlines()
    assert len(names)==len(symbols)
    for symbol,name in zip(symbols,names,strict=True):
        for target in targets:
            if name==target or name.removeprefix('void ')==target:found[target].append((image,symbol,metadata[symbol]))
result=[]
for index,target in enumerate(targets):
    assert len(found[target])==1,(target,len(found[target]))
    image,symbol,metadata=found[target][0]
    body=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+symbol,str(image)],text=True)
    path=H/('prefill-ISA-'+str(index)+'.txt');path.write_text(body);isa=count_function(image,symbol,body)
    assert isa['full_function_byte_coverage']and isa['instruction_packets']>0
    result.append(dict(reached_name=target,module=str(image.relative_to(R)),module_sha256=sha(image),metadata=metadata,ISA=isa,
        disassembly=path.name,disassembly_sha256=sha(path),same_profiled_binary=True,
        attribution=[dict(depth=v['depth'],kernel_ns=v['prefill']['kernels'][target]['kernel_ns'],calls=v['prefill']['kernels'][target]['calls'])for v in q['profiles']]))
out=dict(passed=True,GPU_used=False,new_numerical_build=False,selected_binary=b['binary'],full_function_audits=result,
    actual_loaded_image_claim='Only vector module was captured at runtime;these three prefill identities bind to the exact profiled executable static images',
    dynamic_instruction_count_measured=False,occupancy_measured=False,hardware_ceiling=None)
(H/'prefill-static-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,full_prefill_function_audits=3,resources=[dict(vgpr=x['metadata']['.vgpr_count'],LDS=x['metadata']['.group_segment_fixed_size'],scratch=x['metadata']['.private_segment_fixed_size'],packets=x['ISA']['instruction_packets'])for x in result])))
