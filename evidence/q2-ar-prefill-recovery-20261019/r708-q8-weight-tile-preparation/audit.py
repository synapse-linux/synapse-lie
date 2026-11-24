# SPDX-License-Identifier: MIT
"""Audit real objects and CPU tests; never a GPU launch or speed claim."""
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
import yaml

H=Path(__file__).resolve().parent; R=H.parents[2]
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert read(H/'build-r2-thermal/result.json')['exit_code']==0
assert read(H/'tests-thermal/result.json')['exit_code']==0
old=read(H.parent/'r667-q8-paired-transport-preparation/static-audit.json')['current_normal_vector_image']
selected=R/old['path']; assert sha(selected)==old['sha256']
db=read(R/'build/q8-weight-tile-r708/compile_commands.json')
objects={}; images={'selected':selected}; metas={}
for role,tail in [('original','/qwen_flash/vector.hip'),('tile','/q8-weight-tile-probe.hip')]:
    item=next(v for v in db if v['file'].endswith(tail)); args=shlex.split(item['command'])
    obj=Path(item['directory'])/args[args.index('-o')+1];objects[role]=obj
    directory=H/(role+'-images')
    found=sorted(directory.glob('*.hsaco')) if directory.exists() else extract_codeobjects(obj,directory)
    assert len(found)==1; images[role]=found[0]
for role,path in images.items():
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(path)],text=True)
    metas[role]={x['.name']:x for x in yaml.safe_load(text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}
assert metas['selected']==metas['original']
native=[]
for name,md in metas['selected'].items():
    _,size,raw=function_extent(selected,name)
    for role in ['original','tile']:
        assert metas[role][name]==md
        _,other,body=function_extent(images[role],name);assert other==size and body==raw,(role,name)
    native.append(dict(symbol=name,bytes=size,sha256=hashlib.sha256(raw).hexdigest()))
added=set(metas['tile'])-set(metas['selected']); assert len(added)==2
candidate=next(x for x in added if 'mul_mat_vec_q8_k_weight_tile' in x)
packer=next(x for x in added if 'PackQ8WeightTileKernel' in x)
original=next(x for x in metas['selected'] if 'mul_mat_vec_q8_k_cooperative' in x)
resources={};counts={}
for role,symbol in [('native',original),('tile',candidate),('packer',packer)]:
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','-d','--disassemble-symbols='+symbol,str(images['tile'])],text=True)
    (H/(role+'-ISA.txt')).write_text(text)
    counts[role]=count_function(images['tile'],symbol,text);assert counts[role]['full_function_byte_coverage']
    md=metas['tile'][symbol];resources[role]=md
    assert md['.wavefront_size']==32 and md['.private_segment_fixed_size']==0
    assert md['.vgpr_spill_count']==md['.sgpr_spill_count']==0
    if role=='packer':
        assert [x['.size'] for x in md['.args'][:3]]==[8,8,4]
        assert all(x['.value_kind'].startswith('hidden_') for x in md['.args'][3:])
        assert md['.kernarg_segment_size']==280 and md['.group_segment_fixed_size']==0
    else:
        assert len(md['.args'])==3 and md['.kernarg_segment_size']==24
        assert md['.group_segment_fixed_size']==2560
        assert counts[role]['instructions'].get('s_barrier',0)==1
tests=(R/'build/q8-weight-tile-r708/Testing/Temporary/LastTest.log').read_text()
assert tests.count('Test Passed.')==5
records=[json.loads(x) for x in tests.splitlines() if x.startswith('{')]
assert len(records)==5 and records[1]==records[3] and records[2]==records[4]
assert records[0]['negative_controls']==10 and records[2]['pre_enqueue_refusals']==98
assert records[1]['all_scale_bits_copied']==65536 and records[1]['mapped_bytes']==2255186
sources=['include/lie/qwen_q8_weight_tile.h','include/lie/qwen_q8_weight_tile_layout.h',
 'src/models/qwen_q8_weight_tile.c','src/models/qwen_vector.c',
 'kernels/hip/qwen_flash/q8_k_cooperative_body.inc','kernels/hip/qwen_flash/vector.hip',
 'kernels/hip/qwen_flash/q8_weight_tile_entry.inc','tools/qualification/q8-weight-tile-compose.py',
 'tools/qualification/q8-weight-tile-probe.hip','tools/qualification/q8_weight_tile/CMakeLists.txt',
 'tests/test_qwen_q8_weight_tile.c','tests/test_qwen_q8_weight_tile_entry.cpp',
 'tools/qualification/test-q8-weight-tile-compose.py']
record=dict(passed=True,GPU_used=False,actual_GPU_numerics=False,model_PP_TG_measured=False,
 selected_normal='R654',default_enabled=False,model_caller_connected=False,
 CTests=5,CPU_records=records,native_functions_exact=native,
 objects={r:dict(path=str(p.relative_to(R)),sha256=sha(p)) for r,p in objects.items()},
 images={r:dict(path=str(p.relative_to(R)),sha256=sha(p)) for r,p in images.items()},
 symbols=dict(native=original,candidate=candidate,packer=packer),resources=resources,ISA=counts,
 source_sha256={p:sha(R/p) for p in sources},
 composed_body_sha256=sha(R/'build/q8-weight-tile-r708/q8-weight-tile-body.inc'),
 composition=read(R/'build/q8-weight-tile-r708/q8-weight-tile-body.composition.json'),
 model_shapes=[dict(m=16384,k=2560,calls=36),dict(m=13312,k=2560,calls=12)],
 model_mirror_bytes=2038824960,original_weights_retained=True,
 hypothesis='Lossless eight-block272-byte tiles keep original scale bits near aligned eight-byte code packets; same input loads, product/FMA/reduction,64threads and2560LDS.',
 historical_scopes=dict(R366='Whole global code/scale planes, mixed M16384 and slower M13312; not this tiled layout.',
 R605='Original AoS buffer address axis, regression; no tile packing.',R106='Prefill SSM planar weights; not ordinary AR.'),
 next='Actual GPU byte-preserving packing, full numerical arrays, changed-input graphs and separate per-shape operator timings; no speedup from CPU/static checks.',
 future_grant=False)
(H/'static-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CTests=5,native_functions_exact=len(native),
 resources={r:{k:v for k,v in md.items() if k in ('.vgpr_count','.sgpr_count','.group_segment_fixed_size','.private_segment_fixed_size')} for r,md in resources.items()})))
