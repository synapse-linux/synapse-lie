# SPDX-License-Identifier: MIT
"""Exact native reproduction and actual private address instruction/resource audit."""
import ast,collections,hashlib,importlib.util,json,os,re,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-iq2-weight-address-r582'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
build=read(H/'build-result.json');assert build['passed']and read(H/'build-thermal/result.json')['exit_code']==0
for p,d in build['source_sha256'].items():assert sha(R/p)==d,p
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import codeobject_spans
from amdgpu_function_isa import count_function
spec=importlib.util.spec_from_file_location('resource_reader','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
prior=read(H.parent/'r520-indexer-reuse8-normal256k/routed-static-isa.json')
expected=next(x for x in prior['reached_functions']if 'RoutedIq2FeatureWideKernel<128>'in x['demangled'])
# Reuse the unchanged table-byte oracle; no second reconstruction of the tables.
old=ast.parse((H.parent/'r521-iq2-feature-wave-output-preparation/audit.py').read_text())
node=next(n for n in old.body if isinstance(n,ast.FunctionDef)and n.name=='tables')
ns=dict(ELFFile=ELFFile,hashlib=hashlib);exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-IQ2-table-oracle','exec'),ns)
tables=ns['tables'];baseline_tables=tables(R/expected['module_path'])
roles={}
for role,needle in [('control','RoutedIq2FeatureWideKernel'),('global32','RoutedIq2WeightGlobal32Kernel'),('buffer32','RoutedIq2WeightBuffer32Kernel')]:
    obj=B/(role+'.o');assert sha(obj)==build['objects'][role]['sha256']
    directory=H/(role+'-images');directory.mkdir(exist_ok=False)
    with obj.open('rb')as f:fatbin=ELFFile(f).get_section_by_name('.hip_fatbin').data()
    matches=[]
    for index,(start,size)in enumerate(codeobject_spans(fatbin)):
        image=directory/('co%02d.hsaco'%index);image.write_bytes(fatbin[start:start+size])
        with image.open('rb')as f:
            symbol=ELFFile(f).get_section_by_name('.symtab')
            names=[s.name for s in symbol.iter_symbols()if s['st_info']['type']=='STT_FUNC'and s['st_size']and needle in s.name]
        for name in names:
            md={x['.name']:x for x in tool.metadata([image])};assert name in md
            call=subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+name,str(image)],capture_output=True,text=True,timeout=60,check=True)
            asm=H/(role+'.asm');asm.write_text(call.stdout)
            isa=count_function(image,name,call.stdout);memory=collections.Counter()
            for line in call.stdout.splitlines():
                instruction=line.split('//')[0].strip()
                if not instruction:continue
                op=instruction.split()[0]
                if op.startswith('buffer_load_'):memory['buffer-resource/offset32']+=1
                elif op.startswith('global_load_'):
                    if re.search(r', v\d+, s\[\d+:\d+\]',instruction):memory['scalar-base/offset32']+=1
                    elif re.search(r', v\[\d+:\d+\], off',instruction):memory['vector64']+=1
                    else:raise AssertionError('Unclassified global operands: '+instruction)
            matches.append(dict(symbol=name,metadata=md[name],ISA=isa,image=str(image.relative_to(R)),image_sha256=sha(image),assembly_sha256=sha(asm),tables=tables(image),static_load_address_kind_counts=dict(memory)))
    assert len(matches)==1,(role,'Missing or ambiguous actual function')
    roles[role]=matches[0]
control=roles['control']
assert control['symbol']==expected['symbol']and control['metadata']==expected['metadata']
assert control['ISA']['code_sha256']==expected['ISA']['code_sha256']
keys=['.args','.kernarg_segment_size','.wavefront_size','.max_flat_workgroup_size']
wmma=lambda x:{k:v for k,v in x['ISA']['instructions'].items()if k.startswith('v_wmma_')}
for role,q in roles.items():
    assert q['tables']==baseline_tables
    assert q['ISA']['full_function_byte_coverage']
    assert all(q['metadata'][key]==control['metadata'][key]for key in keys)
    assert len([a for a in q['metadata']['.args']if not a['.value_kind'].startswith('hidden_')])==12
    assert q['metadata']['.kernarg_segment_size']==96 and q['metadata']['.wavefront_size']==32
    assert q['metadata']['.group_segment_fixed_size']==34944
    assert 0<q['metadata']['.vgpr_count']<=256 and q['metadata']['.private_segment_fixed_size']==0
    assert wmma(q)==wmma(control)
    assert q['ISA']['instructions'].get('s_barrier',0)==control['ISA']['instructions'].get('s_barrier',0)
assert roles['buffer32']['static_load_address_kind_counts'].get('buffer-resource/offset32')==8
glob=roles['global32']['static_load_address_kind_counts'];native=control['static_load_address_kind_counts']
global_realized=glob.get('scalar-base/offset32',0)>native.get('scalar-base/offset32',0)
record=dict(passed=True,CPU_only=True,GPU_used=False,new_build=True,model_inference=False,
    original_native_full_instructions_and_metadata_exact=True,original_magnitude_sign_tables_exact=True,
    numerical_WMMA_count_barriers_LDS_and_ABI_preserved=True,global32_scalar_base_change_realized=global_realized,
    buffer32_actual_buffer_loads=8,roles=roles,retained_table_oracle_AST_sha256=hashlib.sha256(ast.dump(node).encode()).hexdigest(),
    original_formats_preserved=True,new_precision_narrowing=False,normal_default_changed=False,
    actual_GPU_raw_bytes_alignment_arrays_graphs_pending=True,actual_runtime_image_verification_pending=True,
    complete_mixed_route_timing_pending=True,occupancy_measured=False,DRAM_bandwidth_measured=False,
    source_sha256={str(p.relative_to(R)):sha(p)for p in [Path(__file__),R/'tools/qualification/amdgpu_function_isa.py']},future_grant=False)
(H/'ISA-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,native_exact=True,global32_realized=global_realized,resources={role:dict(VGPR=q['metadata']['.vgpr_count'],SGPR=q['metadata']['.sgpr_count'],LDS=q['metadata']['.group_segment_fixed_size'],scratch=q['metadata']['.private_segment_fixed_size'],packets=q['ISA']['instruction_packets'],loads=q['static_load_address_kind_counts'])for role,q in roles.items()})),flush=True)
