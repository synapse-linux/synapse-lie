# SPDX-License-Identifier: MIT
"""Audit one private address-delivery axis against the actual selected Q8 image."""
import ast,collections,hashlib,json,re,subprocess,sys,tempfile
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/q2-q8-ar-weight-address-r603'
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
node=next(n for n in ast.parse((E/'r448-q2-fixed-surface-model-preparation/audit-ISA.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='md')
ns=dict(subprocess=subprocess,yaml=yaml)
exec(compile(ast.Module(body=[node],type_ignores=[]),'<retained metadata reader>','exec'),ns)
md=ns['md']
source=read(E/'r602-current-ar-fixed-path-intake/static-audit.json')
parent=next(x for x in source['audited_top_symbols']if 'k_cooperative' in x['observed_name'])
old=R/parent['module'];assert sha(old)==parent['module_sha256']
obj=next(B.glob('CMakeFiles/q8_ar_weight_address.dir/**/*.hip.o'))
with tempfile.TemporaryDirectory(prefix='lie-r603-code-',dir='/tmp') as tmp:
    images=extract_codeobjects(obj,Path(tmp)/'images');assert len(images)==1
    image=H/'candidate-images-audited/co00.hsaco'
    assert image.read_bytes()==images[0].read_bytes(),'Retained complete image differs from actual object'
oldmd=md(old);newmd=md(image)
assert len(oldmd)==96 and set(oldmd).issubset(newmd)
added=set(newmd)-set(oldmd);assert len(added)==1
newname=next(iter(added));assert 'mul_mat_vec_q8_k_weight_buffer' in newname
unchanged=[]
for name in sorted(oldmd):
    _,n,a=function_extent(old,name);_,m,b=function_extent(image,name)
    assert n==m and a==b,('native GPU instructions changed',name)
    assert oldmd[name]==newmd[name],('native GPU metadata changed',name)
    unchanged.append(dict(symbol=name,function_sha256=hashlib.sha256(a).hexdigest(),bytes=n))
isa={}
for role,path,symbol in [('native',old,parent['ISA']['symbol']),('buffer',image,newname)]:
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+symbol,str(path)],text=True)
    out=H/(role+'-ISA.txt');out.write_text(text)
    isa[role]=count_function(path,symbol,text)
a,b=oldmd[parent['ISA']['symbol']],newmd[newname]
assert a['.args']==b['.args'] and a['.kernarg_segment_size']==b['.kernarg_segment_size']==24
for field,want in [('.wavefront_size',32),('.max_flat_workgroup_size',64),('.group_segment_fixed_size',2560),('.private_segment_fixed_size',0),('.vgpr_spill_count',0),('.sgpr_spill_count',0)]:
    assert a[field]==b[field]==want,(field,a[field],b[field])
assert isa['native']['instruction_packets']==175
assert isa['native']['instructions']['s_barrier']==isa['buffer']['instructions']['s_barrier']==1
assert any(k.startswith('buffer_load')for k in isa['buffer']['instructions'])
def fp_ops(text):
    # VOPD is one static packet but contains two independently named slots.
    # Count both, then normalize only encoding/dual spelling, not DPP semantics.
    out=collections.Counter()
    for name in re.findall(r'(?:^\s*|::\s*)(v_(?:dual_)?(?:dot4\w*|fma\w*|mul_f32\w*|add_f32\w*))\b',text,re.M):
        out[name.replace('v_dual_','v_').removesuffix('_e32').removesuffix('_e64')]+=1
    return dict(out)
assert fp_ops('  v_dual_mul_f32 v0,v1,v2 :: v_dual_mul_f32 v3,v4,v5')=={'v_mul_f32':2}
assert fp_ops('  v_dual_mul_f32 v0,v1,v2 :: v_dual_lshlrev_b32 v3,2,v5')=={'v_mul_f32':1}
assert fp_ops('  v_add_f32_dpp v0,v1,v2')=={'v_add_f32_dpp':1}
operations={role:fp_ops((H/(role+'-ISA.txt')).read_text())for role in isa}
assert operations['native']==operations['buffer'],'Numerical operation counts changed'
assert operations['native']=={'v_dot4_i32_iu8':10,'v_mul_f32':6,'v_fmac_f32':9,'v_add_f32':2,'v_add_f32_dpp':3}
log=(B/'Testing/Temporary/LastTest.log').read_text()
assert log.count('Test Passed.')==6
lines=[json.loads(l)for l in log.splitlines()if l.startswith('{')]
assert len(lines)==4 and all(x.get('passed',True)and x['GPU_used']is False for x in lines)
assert log.count('Qwen vector policy passed')==2
assert len(re.findall(r'^\d/6 Testing: q8-ar-weight-(?:address|binding|original)-(?:normal|sanitized)$',log,re.M))==6
offsets=[x for x in lines if 'block_offsets'in x]
entries=[x for x in lines if 'actual_3arg_launches'in x]
assert len(offsets)==len(entries)==2
assert all(x['block_offsets']==9502720 and x['code_words']==19005440 for x in offsets)
assert all(x['actual_3arg_launches']==2 and x['pre_enqueue_refusals']==40 and x['sticky_error']for x in entries)
sources=['kernels/hip/qwen_flash/q8_k_cooperative_body.inc','tools/qualification/q8-ar-weight-address.h',
    'tools/qualification/q8-ar-weight-buffer.hpp','tools/qualification/q8-ar-weight-address-probe.hip',
    'tools/qualification/test-q8-ar-weight-address.c','tools/qualification/q8_ar_weight_address/CMakeLists.txt']
commands=read(H/'build-commands.json');assert all(x['actual_exit_code']==0 for x in commands)
result=dict(passed=True,GPU_used=False,model_inference=False,model_payload_accessed=False,performance_assessed=False,
    native_functions_exact=unchanged,native_GPU_functions_and_complete_metadata_exact=True,source_intake_commit='5bd69a848',
    parent_module=dict(path=str(old.relative_to(R)),sha256=sha(old)),candidate_module=dict(path=str(image.relative_to(R)),sha256=sha(image)),
    numerical_object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),native_symbol=parent['ISA']['symbol'],candidate_symbol=newname,
    native_metadata=a,candidate_metadata=b,ISA=isa,numerical_operation_counts_equal=True,numerical_operations=operations,VOPD_both_slots_counted=True,
    inherited_actual_C17_borrowed_span_entry=True,host_test_proofs=lines,host_CTests=6,original_policy_normal_and_sanitizer_passed=True,
    original_Q8_codes_scales_activation_bytes_and_ordered_FMA_preserved_in_source=True,
    actual_GPU_numerics_verified=False,actual_GPU_graphs_verified=False,actual_loaded_module_verified=False,
    new_precision_narrowing=False,additional_weight_bytes=0,normal_default_changed=False,
    source_sha256={p:sha(R/p)for p in sources},commands=commands,
    specialization_scope='Private original Q8_0 K2560/M16384-or13312,one-row64-thread consumer;normal/MTP/prefill selection unchanged',
    measured_gain=None,occupancy_measured=False,DRAM_bandwidth_verdict=None)
(H/'ISA-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,unchanged_native_functions=len(unchanged),host_CTests=6,
    native_packets=isa['native']['instruction_packets'],buffer_packets=isa['buffer']['instruction_packets'],
    native_VGPR=a['.vgpr_count'],buffer_VGPR=b['.vgpr_count'],actual_GPU_work=False)))
