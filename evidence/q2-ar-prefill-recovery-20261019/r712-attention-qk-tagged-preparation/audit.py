# SPDX-License-Identifier: MIT
"""Current-parent binding and complete-function ISA audit; no GPU execution."""
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
import yaml

H=Path(__file__).resolve().parent; R=H.parents[2]; E=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert read(H/'build-thermal/result.json')['exit_code']==0
assert read(H/'tests-thermal/result.json')['exit_code']==0
archive=R/'build/ssm-grid4-normal-r654/libgufo_qwen38_flash_next.a'
assert sha(archive)=='88938a63b0cadfb6b41de1c598fea82ce40cbd468f568d40a6755103b46158d2'
parent=H/'selected-attention.hip.o'
if not parent.exists():parent.write_bytes(subprocess.check_output(['ar','p',str(archive),'attention.hip.o']))
objects={'selected':parent}
db=read(R/'build/attention-qk-tagged-r712/compile_commands.json')
for role,tail in [('original','/qwen_flash/attention.hip'),('prune','/attention-qk-tagged.hip')]:
    item=next(x for x in db if x['file'].endswith(tail)); args=shlex.split(item['command'])
    assert '--offload-arch=gfx1151' in args and '-std=c++20' in args
    objects[role]=Path(item['directory'])/args[args.index('-o')+1]
images={}; md={}
for role,obj in objects.items():
    d=H/(role+'-images-r2');found=sorted(d.glob('*.hsaco'))if d.exists()else extract_codeobjects(obj,d)
    assert len(found)==1;images[role]=found[0]
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(found[0])],text=True)
    md[role]={x['.name']:x for x in yaml.safe_load(text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}
assert sha(images['selected'])=='ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528'
assert md['original']==md['selected']
native=[]
for name,info in md['selected'].items():
    _,size,raw=function_extent(images['selected'],name)
    _,other,body=function_extent(images['original'],name)
    assert size==other and raw==body,name
    native.append(dict(symbol=name,bytes=size,sha256=hashlib.sha256(raw).hexdigest()))
assert len(md['prune'])==2
resources={};counts={};symbols={}
for late in (False,True):
    suffix='ILj4ELj16ELb1ELb'+str(int(late))+'ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj'
    n=next(x for x in md['selected']if 'WmmaCausalAttentionKernel' in x and x.endswith(suffix))
    c=next(x for x in md['prune']if 'WmmaQkTaggedAttentionKernel' in x and x.endswith(suffix))
    phase='late'if late else'early';symbols[phase]=dict(native=n,candidate=c)
    for role,symbol in [('native',n),('prune',c)]:
        key=phase+'-'+role; image=images['selected'if role=='native'else'prune']
        text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','-d','--disassemble-symbols='+symbol,str(image)],text=True)
        (H/(key+'-ISA.txt')).write_text(text);counts[key]=count_function(image,symbol,text)
        assert counts[key]['full_function_byte_coverage']
        info=md['selected'if role=='native'else'prune'][symbol];resources[key]=info
        assert info['.wavefront_size']==32 and info['.max_flat_workgroup_size']==256
        assert info['.private_segment_fixed_size']==info['.vgpr_spill_count']==info['.sgpr_spill_count']==0
        assert info['.kernarg_segment_size']==328
        assert [x['.size']for x in info['.args'][:10]]==[8,8,8,8,8,4,8,4,4,4]
        assert counts[key]['instructions'].get('s_barrier',0)==7
    assert resources[phase+'-prune']['.group_segment_fixed_size']==resources[phase+'-native']['.group_segment_fixed_size']+0
tests=(R/'build/attention-qk-tagged-r712/Testing/Temporary/LastTest.log').read_text()
assert tests.count('Test Passed.')==6
records=[json.loads(s)for s in tests.splitlines()if s.startswith('{')]
assert len(records)==4 and records[0]==records[2] and records[1]==records[3]
assert records[0]['physical_word_checks']>400000 and records[0]['ordered_list_and_tag_checks']>1000000 and records[0]['row_tile_checks']>0
assert records[1]['pre_enqueue_refusals']==27 and records[1]['actual_entry_launches']==120
sources=['kernels/hip/qwen_flash/attention_wmma.hpp','kernels/hip/qwen_flash/attention_qk_compact_tag.h',
 'tools/qualification/attention-qk-tagged.h','tools/qualification/attention-qk-tagged.hip',
 'tools/qualification/attention-qk-prune-entry.inc','tools/qualification/test-attention-qk-compact-tag.c',
 'tools/qualification/test-attention-qk-tagged-entry.cpp','tools/qualification/test-attention-qk-entry.cpp','tools/qualification/attention_qk_tagged/CMakeLists.txt',
 'tools/qualification/attention-query-group-plan.c','src/models/qwen_attention.c','src/models/qwen_attention_view.c']
record=dict(passed=True,CPU_only=True,GPU_used=False,CTests=6,CPU_records=records,
 selected_normal='R654',default_enabled=False,model_caller_connected=False,
 original_model_requests=0,GPU_numerics_verified=False,operator_time_measured=False,model_PP_TG_measured=False,
 source_sha256={n:sha(R/n)for n in sources},
 objects={k:dict(path=str(v.relative_to(R)),sha256=sha(v))for k,v in objects.items()},
 images={k:dict(path=str(v.relative_to(R)),sha256=sha(v),bytes=v.stat().st_size)for k,v in images.items()},
 symbols=symbols,resources=resources,ISA=counts,native_functions_exact=native,
 numerical_owner='kernels/hip/qwen_flash/attention_wmma.hpp',
 axis='Lossless compact-list query tags; skip only wholly masked QK row tiles. Native bitmap fallback,KV,softmax,PV,order and barriers remain. No per-key-tile mask producer or extra LDS.',
 extra_shared_bytes=0,new_precision=False,new_quantization=False,
 current_source='R702 current profile shows9late calls/chunk,166.589499ms/chunk;instrumented attribution,not unprofiled PP.',
 historical_mask_source='R432 all48R428mask records show2.597-6.846%fully masked row tiles;not a new current histogram or latency prediction.',
 historical_wave_staging='R637->R638->R639->R641 already complete;no unchanged retry and no claim it is missing.',
 next='Inspect the actual conditional WMMA region,then qualify full GPU outputs/graphs/images and complete operator times before a model gate.',
 MTP_optimization_paused=True,future_grant=False)
(H/'static-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CTests=6,native_functions_exact=len(native),
 resources={k:{x:y for x,y in v.items()if x in ('.vgpr_count','.sgpr_count','.group_segment_fixed_size','.private_segment_fixed_size')}for k,v in resources.items()})))
