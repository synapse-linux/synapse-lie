# SPDX-License-Identifier: MIT
"""Bind saved reached symbols to the exact executable and full static ELF bodies."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

H=Path(__file__).resolve().parent
R=H.parents[2]
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import codeobject_spans
from amdgpu_function_isa import count_function
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=read(H/'analysis.json')
assert a['passed'] and a['owned_symbols_bound']==35
b=read(H.parent/'r599-output-q8-address-model-preparation/result.json')
assert b['passed'] and b['other35_complete_GPU_images_exact']
pin=b['binaries']['captured']
assert pin['sha256']==a['source_binary_sha256']==sha(R/pin['path'])
with tempfile.TemporaryDirectory(prefix='lie-r602-fatbin-',dir='/tmp') as tmp:
    raw=Path(tmp)/'fatbin.bin'
    subprocess.run(['objcopy','-O','binary','--only-section=.hip_fatbin',str(R/pin['path']),str(raw)],check=True)
    data=raw.read_bytes()
    actual=collections.Counter(hashlib.sha256(data[start:start+size]).hexdigest()for start,size in codeobject_spans(data))
modules=sorted((H.parent/'r599-output-q8-address-model-preparation/diagnostic-complete-images').glob('*.hsaco'))
expected=collections.Counter(sha(p)for p in modules)
assert actual==expected and sum(actual.values())==36
rank=collections.Counter()
for item in a['priced_operators']:
    for cost in item['costs']:
        rank[item['operator']]+=cost['kernel_ns']
# Full bodies for the largest eight exact observed symbols, not fragments
# ending at the first early-return instruction.
symbol_times=collections.Counter()
for trace in a['traces']:
    import csv
    rows=list(csv.DictReader((R/trace['trace']).open()))
    started=False
    for row in sorted(rows,key=lambda x:(int(x['Start_Timestamp']),int(x['End_Timestamp']))):
        if '::EmbedKernel(' in row['Kernel_Name'] and int(row['Grid_Size_X'])==256:started=True
        if started and row['Kernel_Name'] in a['symbol_bindings']:
            symbol_times[row['Kernel_Name']]+=int(row['End_Timestamp'])-int(row['Start_Timestamp'])
isa=[]
for i,(name,duration)in enumerate(symbol_times.most_common(8)):
    bind=a['symbol_bindings'][name]
    image=R/bind['module']
    assert sha(image)==bind['module_sha256'] and actual[bind['module_sha256']]==1
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+bind['symbol'],str(image)],text=True)
    out=H/f'isa-{i:02d}.txt'
    out.write_text(text)
    full=count_function(image,bind['symbol'],text)
    md=bind['metadata']
    assert full['full_function_byte_coverage'] and md['.wavefront_size']==32
    isa.append(dict(observed_name=name,trace_kernel_ns_two_steps=duration,module=bind['module'],
        module_sha256=bind['module_sha256'],metadata=md,ISA=full,
        disassembly=str(out.relative_to(R)),disassembly_sha256=sha(out)))
assert len(isa)==8
q8=next(x for x in isa if 'k_cooperative' in x['observed_name'])
q2=next(x for x in isa if 'Q2DownRowsKernel' in x['observed_name'])
assert q8['ISA']['instruction_packets']==175 and q8['ISA']['instructions']['s_barrier']==1
assert q8['metadata']['.vgpr_count']==36 and q8['metadata']['.group_segment_fixed_size']==2560
assert q2['metadata']['.max_flat_workgroup_size']==256 and q2['metadata']['.group_segment_fixed_size']==0
assert not q2['ISA']['instructions'].get('s_barrier',0)
assert q2['metadata']['.private_segment_fixed_size']==q2['metadata']['.vgpr_spill_count']==q2['metadata']['.sgpr_spill_count']==0
sources=['src/models/qwen_vector.c','src/models/qwen_moe_vector.c','kernels/hip/qwen_flash/vector.hip',
    'kernels/hip/qwen_flash/q8_k_cooperative_body.inc','kernels/hip/qwen_flash/moe_vector.hpp',
    'kernels/hip/qwen_flash/moe_dot.hpp','kernels/hip/quantized_dot.hpp']
assert all((R/p).is_file()for p in sources)
result=dict(passed=True,GPU_used=False,model_payload_read=False,new_numerical_build=False,
    source_binary=pin,complete_embedded_images=36,all_static_image_hashes_match_actual_executable=True,
    bindings_scope='35 uniquely matching executable-embedded LIE symbols; external ROCm helper has no owned image; this is not an actual runtime loaded-image census',
    audited_top_symbols=isa,source_sha256={p:sha(R/p)for p in sources},
    occupancy_measured=False,dynamic_instruction_count_measured=False,bandwidth_verdict=None,
    source_priced_operator_order=[k for k,_ in rank.most_common()],
    parent_precision_scope='Exact compiled selected body; does not prove original F32 equivalence or task quality')
(H/'static-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,images=36,full_top_symbol_bodies=len(isa),
    Q8_packets=q8['ISA']['instruction_packets'],Q2_packets=q2['ISA']['instruction_packets'],new_GPU_work=False)))
