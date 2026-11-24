# SPDX-License-Identifier: MIT
"""Whole-function/native metadata checks; static evidence, never GPU timing."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metadata(p):
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(p)],text=True)
    raw=text[text.index('amdhsa.kernels:'):].split('\n...',1)[0]
    return {row['.name']:row for row in yaml.safe_load(raw)['amdhsa.kernels']}
def audit_function(path,symbol,label):
    dis=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151',
        '--disassemble-symbols='+symbol,str(path)],text=True)
    (H/(label+'.isa.txt')).write_text(dis)
    return count_function(path,symbol,dis)
b=json.loads((H/'build-receipt.json').read_bytes());assert b['passed'] and not b['GPU_used']
for p,want in b['source_sha256'].items():assert sha(R/p)==want,p
images={}
for role,item in b['objects'].items():
    p=R/item['path'];assert sha(p)==item['sha256'],role
    found=extract_codeobjects(p,H/(role+'-images'));assert len(found)==1,role
    images[role]=found[0]
results=[];preservation=[]
for role,old_name,new_name in [('deferred','HcMixDeferredNormKernel','HcMixDeferredPanelKernel'),
    ('view','HcQ8NormViewMix','HcQ8NormViewPanelMix')]:
    parent=images['retained-native-'+role];candidate=images[role]
    before=metadata(parent);after=metadata(candidate)
    private=[n for n in after if new_name in n]
    assert len(private)==1,(role,'missing/extra private kernel')
    assert set(after)-set(private)==set(before),(role,'native inventory changed',sorted(set(before)^set(after)))
    for name,meta in before.items():
        assert after[name]==meta,(role,name,'native metadata changed')
        old=function_extent(parent,name)[2];new=function_extent(candidate,name)[2]
        assert old==new,(role,name,'native function bytes changed')
        preservation.append(dict(role=role,symbol=name,bytes=len(old),function_sha256=hashlib.sha256(old).hexdigest()))
    control=next(n for n in before if old_name in n);symbol=private[0]
    c=audit_function(parent,control,role+'-native');v=audit_function(candidate,symbol,role+'-panel')
    assert before[control]['.wavefront_size']==after[symbol]['.wavefront_size']==32
    assert after[symbol]['.private_segment_fixed_size']==0,(role,'candidate spills')
    assert before[control]['.group_segment_fixed_size']==after[symbol]['.group_segment_fixed_size']
    for mnemonic in ('s_barrier','v_wmma_f32_16x16x16_f16'):
        assert c['instructions'].get(mnemonic,0)==v['instructions'].get(mnemonic,0),(role,mnemonic)
    assert before[control]['.kernarg_segment_size']==after[symbol]['.kernarg_segment_size']
    results.append(dict(role=role,parent_symbol=control,private_symbol=symbol,
        parent_metadata=before[control],private_metadata=after[symbol],
        parent_ISA=c,private_ISA=v,native_functions_exact=len(before),
        composition=json.loads((R/b['objects'][role]['path']).with_name('hc-up-panel-'+role+'-body.composition.json').read_bytes())))
pack=metadata(images['pack']);assert len(pack)==1
symbol=next(iter(pack));m=pack[symbol];isa=audit_function(images['pack'],symbol,'pack')
assert m['.wavefront_size']==32 and m['.private_segment_fixed_size']==m['.group_segment_fixed_size']==0
assert not any(any(x in op for x in ('_f16','_f32','_f64','_bf16','wmma','atomic','cvt')) for op in isa['instructions'])
assert any(op.startswith('global_load_b128') for op in isa['instructions'])
assert any(op.startswith('global_store_b128') for op in isa['instructions'])
record=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    complete_images={role:dict(path=str(p.relative_to(R)),sha256=sha(p)) for role,p in images.items()},
    native_function_bytes_and_metadata_exact=preservation,private_variants=results,
    pack=dict(symbol=symbol,metadata=m,ISA=isa,raw_integer_vector_copy=True),
    original_F16_bits_and_math_order_preserved_by_source=True,
    actual_GPU_launch_verified=False,GPU_numerical_parity_verified=False,
    model_caller_connected=False,normal_selected=False,
    source_sha256=b['source_sha256'],build_receipt_sha256=sha(H/'build-receipt.json'),
    audit_source_sha256=sha(__file__))
(H/'isa-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,native_functions_exact=len(preservation),
    variants=[dict(role=x['role'],VGPR=x['private_metadata']['.vgpr_count'],
        native_VGPR=x['parent_metadata']['.vgpr_count'],LDS=x['private_metadata']['.group_segment_fixed_size'],
        scratch=x['private_metadata']['.private_segment_fixed_size']) for x in results])),flush=True)
