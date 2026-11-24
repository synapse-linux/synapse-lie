# SPDX-License-Identifier: MIT
"""Complete-function and native-module audit, with both VOPD arithmetic slots."""
import collections,hashlib,json,os,re,statistics,subprocess,sys,tempfile
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metadata(path):
    out=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(path)],text=True)
    return {x['.name']:x for x in yaml.safe_load(out[out.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}
def retained_images(binary,destination):
    if not destination.exists():return extract_codeobjects(binary,destination)
    with tempfile.TemporaryDirectory(prefix='lie-r667-recheck-',dir='/tmp')as tmp:
        actual=extract_codeobjects(binary,Path(tmp)/'images')
        retained=sorted(destination.glob('*.hsaco'));assert len(actual)==len(retained)
        assert all(p.read_bytes()==q.read_bytes()for p,q in zip(actual,retained))
    return retained
build=read(H/'build-result.json');assert build['passed']and build['CPU_CTests']==5
images={}
for role,pin in build['objects'].items():
    obj=R/pin['path'];assert sha(obj)==pin['sha256']
    found=retained_images(obj,H/(role+'-images'));assert len(found)==1
    images[role]=found[0]
md={role:metadata(p)for role,p in images.items()}
old,new=md['original'],md['paired_transport'];assert len(old)==96 and len(new)==97
added=set(new)-set(old);assert len(added)==1
candidate=next(iter(added));assert 'mul_mat_vec_q8_k_paired_transport'in candidate
native=next(n for n in old if 'mul_mat_vec_q8_k_cooperative'in n)
# Bind the CURRENT selected normal executable's complete image, not just an old
# filename or a sibling experimental object's symbol. Extraction is CPU-only.
selected=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')['binaries']['bench']
selected_file=R/selected['path'];assert sha(selected_file)==selected['sha256']
current_images=retained_images(selected_file,H/'selected-normal-images')
current_hits=[p for p in current_images if native in metadata(p)];assert len(current_hits)==1
current=current_hits[0];current_md=metadata(current)
assert current_md==old,'The local control differs from the selected normal vector module'
unchanged=[]
for name,info in old.items():
    assert new[name]==current_md[name]==info,('Native metadata changed',name)
    _,size,raw=function_extent(images['original'],name)
    for path in [images['paired_transport'],current]:
        _,n,actual=function_extent(path,name)
        assert n==size and actual==raw,('Native function changed',name)
    unchanged.append(dict(symbol=name,bytes=size,sha256=hashlib.sha256(raw).hexdigest()))
isa={};metas={};texts={}
for role,symbol in [('native',native),('paired',candidate)]:
    image=images['paired_transport']
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','-d','--disassemble-symbols='+symbol,str(image)],text=True)
    (H/(role+'-ISA.txt')).write_text(text);texts[role]=text
    isa[role]=count_function(image,symbol,text);metas[role]=new[symbol]
    assert isa[role]['full_function_byte_coverage']
    for key,want in [('.wavefront_size',32),('.max_flat_workgroup_size',64),('.group_segment_fixed_size',2560),
                     ('.private_segment_fixed_size',0),('.vgpr_spill_count',0),('.sgpr_spill_count',0),('.kernarg_segment_size',24)]:
        assert metas[role][key]==want,(role,key,metas[role][key])
    assert len(metas[role]['.args'])==3 and isa[role]['instructions']['s_barrier']==1
assert metas['native']['.args']==metas['paired']['.args']
def operations(text):
    out=collections.Counter()
    for n in re.findall(r'(?:^\s*|::\s*)(v_(?:dual_)?(?:dot4\w*|fma\w*|mul_f32\w*|add_f32\w*))\b',text,re.M):
        out[n.replace('v_dual_','v_').removesuffix('_e32').removesuffix('_e64')]+=1
    return dict(out)
assert operations(' v_dual_mul_f32 v0,v1,v2 :: v_dual_mul_f32 v3,v4,v5')=={'v_mul_f32':2}
assert operations(' v_add_f32_dpp v0,v1,v2')=={'v_add_f32_dpp':1}
arithmetic={k:operations(t)for k,t in texts.items()}
assert arithmetic['native']==arithmetic['paired']
assert arithmetic['native']=={'v_dot4_i32_iu8':10,'v_mul_f32':6,'v_fmac_f32':9,'v_add_f32':2,'v_add_f32_dpp':3}
# LLVM22 prints ds_store/ds_load; older dialects print ds_write/ds_read.
# Inspect the actual packets, never treat a no-match spelling as absence.
def lds_counts(instructions):
    out={}
    for mode,aliases in [('write',('ds_write_','ds_store_')),('read',('ds_read_','ds_load_'))]:
        for bits in [32,64]:
            out[mode+str(bits)]=sum(instructions.get(prefix+'b'+str(bits),0)for prefix in aliases)
    assert sum(out.values())>0,'Unrecognized LDS instruction dialect'
    return out
assert lds_counts({'ds_store_b64':5,'ds_load_b64':10})=={'write32':0,'write64':5,'read32':0,'read64':10}
assert lds_counts({'ds_write_b32':10,'ds_read_b32':20})=={'write32':10,'write64':0,'read32':20,'read64':0}
transport={r:lds_counts(isa[r]['instructions'])for r in isa}
mechanism=transport['native']=={'write32':10,'write64':0,'read32':20,'read64':0}and transport['paired']=={'write32':0,'write64':5,'read32':0,'read64':10}
assert mechanism,'The intended exact 32-to64bit LDS transport was not realized'
log=(R/'build/q8-paired-transport-r667/Testing/Temporary/LastTest.log').read_text()
assert log.count('Test Passed.')==5 and log.count('Qwen vector policy passed')==2
records=[json.loads(x)for x in log.splitlines()if x.startswith('{')]
assert len(records)==2
assert all(x['actual_3arg_launches']==2 and x['pre_enqueue_refusals']==40 and x['sticky_error']for x in records)
demangled=subprocess.check_output(['c++filt'],input='\n'.join(old)+'\n',text=True).splitlines()
families=collections.Counter(re.split(r'[<(]',s)[0]for s in demangled)
surface=dict(kernel_metadata_count=len(old),families=len(families),variants_per_family=dict(families),
    median_args=statistics.median(len(v['.args'])for v in old.values()),
    median_kernarg_bytes=statistics.median(v['.kernarg_segment_size']for v in old.values()),
    static_LDS_kernels=sum(v['.group_segment_fixed_size']>0 for v in old.values()),
    scratch_kernels=sum(v['.private_segment_fixed_size']>0 for v in old.values()))
sources=['tools/qualification/q8-k-paired-transport-compose.py','tools/qualification/q8-k-paired-transport-probe.hip',
    'tools/qualification/q8-k-paired-transport-probe.h','tools/qualification/test-q8-k-paired-transport-compose.py',
    'tools/qualification/q8_k_paired_transport/CMakeLists.txt','kernels/hip/qwen_flash/q8_k_cooperative_body.inc',
    'kernels/hip/qwen_flash/vector.hip','kernels/hip/qwen_flash/q8_compact_scales_entry.inc',
    'tools/qualification/q8-compact-scales-binding.h','tools/qualification/q8-k-row-pairs-binding.h','src/models/qwen_vector.c']
out=dict(passed=True,GPU_used=False,model_inference=False,source_sha256={n:sha(R/n)for n in sources},objects=build['objects'],
    images={r:dict(path=str(p.relative_to(R)),sha256=sha(p))for r,p in images.items()},
    selected_normal_binary=selected,current_normal_vector_image=dict(path=str(current.relative_to(R)),sha256=sha(current)),
    complete_current_native_functions_unchanged=unchanged,complete_current_native_metadata_exact=True,
    current_specialization_surface=surface,symbols=dict(native=native,candidate=candidate),resources=metas,ISA=isa,
    numerical_operation_counts=arithmetic,all_VOPD_slots_counted=True,wide_LDS_pair_instructions_realized=mechanism,
    actual_LDS_operations=transport,LLVM22_store_load_dialect_checked=True,
    candidate_has_no_normal_selector=True,actual_entry_3_original_arguments_verified=True,CPU_CTests=5,
    actual_GPU_numerics_verified=False,actual_GPU_graphs_verified=False,actual_loaded_module_verified=False,
    operator_performance_measured=False,model_performance_measured=False,occupancy_measured=False,
    physical_DRAM_bandwidth_ceiling_measured=False,normal_default_changed=False,MTP_paused=True,future_grant=False)
(H/'static-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,native_functions_preserved=len(unchanged),CPU_CTests=5,wide_LDS_realized=mechanism,
    resources={r:dict(packets=isa[r]['instruction_packets'],VGPR=metas[r]['.vgpr_count'],SGPR=metas[r]['.sgpr_count'],
        LDS=metas[r]['.group_segment_fixed_size'],scratch=metas[r]['.private_segment_fixed_size'],
        LDS_instructions={k:v for k,v in isa[r]['instructions'].items()if k.startswith('ds_')})for r in isa})))
