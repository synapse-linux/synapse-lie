# SPDX-License-Identifier: MIT
"""CPU-only intake of actual IQ2 weight addressing; no kernel or GPU change."""
import collections,hashlib,json,os,re
from pathlib import Path
import sys
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not(H/'result.json').exists()
old=E/'r520-indexer-reuse8-normal256k'
audit=read(old/'routed-static-isa.json');assert audit['passed']and audit['complete_instruction_bytes_verified']
row=next(x for x in audit['reached_functions']if 'RoutedIq2FeatureWideKernel<128>'in x['demangled'])
plan=read(E/'r580-ssm-q8-buffer-model256k/window-plan.json')
build=read(E/'r579-ssm-q8-buffer-model-preparation/build-receipt.json')
assert build['passed']and build['other35_complete_GPU_images_exact']
assert audit['binary_sha256']==plan['control_binary_sha256']
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import codeobject_spans
bindings=[]
for name,key in [('qwen-control','control_hip_fatbin_sha256'),('qwen-candidate','hip_fatbin_sha256')]:
    binary=R/plan['local_inputs'][name]
    with binary.open('rb')as f:fatbin=ELFFile(f).get_section_by_name('.hip_fatbin').data()
    assert hashlib.sha256(fatbin).hexdigest()==plan[key]
    spans=codeobject_spans(fatbin)
    matches=[dict(offset=start,bytes=size)for start,size in spans if hashlib.sha256(fatbin[start:start+size]).hexdigest()==row['module_sha256']]
    assert len(spans)==36 and len(matches)==1
    bindings.append(dict(binary=str(binary.relative_to(R)),binary_sha256=plan['staged_sha256'][name],fatbin_sha256=plan[key],module_sha256=row['module_sha256'],module=matches[0],function_full_bytes_reused_from_verified_R520=True))
assembly=R/row['assembly_path'];assert sha(assembly)==row['assembly_sha256']
sites=[];weight_candidates=[];carries=collections.Counter()
for line in assembly.read_text().splitlines():
    instruction=line.split('//')[0].strip()
    if not instruction:continue
    op=instruction.split()[0]
    if op in ['v_add_co_u32','v_add_co_ci_u32_e64']:carries[op]+=1
    if not op.startswith('global_load_'):continue
    if re.search(r', v\d+, s\[\d+:\d+\]',instruction):kind='scalar-base/vector32-offset'
    elif re.search(r', v\[\d+:\d+\], off',instruction):kind='vector64-address'
    else:raise AssertionError('Unclassified actual global-load operands: '+instruction)
    sites.append(dict(instruction=instruction,address_kind=kind,encoding_and_PC=line.split('//',1)[1].strip()))
    if op=='global_load_d16_b16' or(op=='global_load_b64'and'off offset:2'in instruction):weight_candidates.append(sites[-1])
assert len(sites)==68 and len(weight_candidates)==8
counts=collections.Counter(x['address_kind']for x in sites)
assert counts=={'vector64-address':60,'scalar-base/vector32-offset':8}
assert all(x['address_kind']=='vector64-address'for x in weight_candidates)
assert carries=={'v_add_co_u32':87,'v_add_co_ci_u32_e64':87}
# Independent byte coverage of the original 66-byte IQ2_XXS blocks. Values
# are not read, decoded or narrowed; only the original addresses are proved.
M,K,ROW_BYTES=640,2560,660
assert ROW_BYTES==K//256*66
expert_bytes=M*ROW_BYTES;covered=bytearray(expert_bytes);coordinates=0;max_end=0
for feature in range(0,M,128):
    for thread in range(256):
        group_k=thread%2;row_index=feature+thread//2
        for kb in range(0,K//32,2):
            group=kb+group_k
            scale=row_index*ROW_BYTES+(group//8)*66
            codes=scale+2+(group%8)*8
            offset=row_index*660+(kb+thread%2)//8*66
            assert offset==scale
            assert 0<=offset<2**32 and codes+8<=expert_bytes
            # Scale is consumed once for each of the eight code groups.
            for i in range(scale,scale+2):covered[i]+=1
            for i in range(codes,codes+8):covered[i]+=1
            coordinates+=1;max_end=max(max_end,codes+8)
assert coordinates==51200 and max_end==expert_bytes==422400
assert collections.Counter(covered)=={1:409600,8:12800}
relative_proofs=0
for expert in [0,1,2,255,65535]:
    for feature in range(0,M,128):
        for thread in range(256):
            for kb in range(0,K//32,2):
                native=((expert*M+feature+thread//2)*ROW_BYTES+(kb+thread%2)//8*66)
                uniform_base=expert*expert_bytes
                offset=(feature+thread//2)*ROW_BYTES+(kb+thread%2)//8*66
                assert native==uniform_base+offset
                assert native+66<=2**64
                relative_proofs+=1
assert relative_proofs==256000
source=R/'kernels/hip/qwen_flash/iq2_paired_owner.inc'
entry=R/'kernels/hip/qwen_flash/iq2_feature_wide.hip'
body=source.read_text();entry_text=entry.read_text()
for required in ['constexpr int M=640,K=2560,Rows=128,CombinedRows=256,Threads=256;', '#include "iq2_paired_owner.inc"']:assert required in entry_text
for required in ['weight[u]=base+(std::size_t(expert)*M+feature+(tid>>1))*RowBytes;', 'const auto* block=weight[u]+(k32/8)*66;', '__builtin_memcpy(&prefetched[u],block+2+(k32%8)*8,8);', '__builtin_memcpy(&prefetched_d[u],block,2);']:assert required in body
profile=read(E/'r570-hc-moe-balanced-model256k/profile-attribution.json')
assert profile['passed']and profile['unclassified_dispatches']==0
families=[x for x in profile['full_prefill_families']if not x['candidate']and x['family']=='routed experts and preparation'];assert len(families)==1
result=dict(schema='synapse-lie.iq2-original-weight-address-intake.v1',passed=True,CPU_only=True,GPU_used=False,
    kernel_implemented=False,new_build=False,normal_default_changed=False,active_R580_unchanged=True,
    original_formats_preserved=True,new_precision_narrowing=False,model_payload_read=False,
    exact_IQ2_module_in_both_actual_R580_binaries=bindings,
    reached_symbol=row['demangled'],native_resources=row['metadata'],
    full_assembly_path=row['assembly_path'],full_assembly_sha256=row['assembly_sha256'],
    global_load_sites=sites,global_load_address_kind_counts=dict(counts),
    original_weight_load_candidates=weight_candidates,weight_site_source_correspondence=True,
    compiler_SSA_provenance_of_each_site_established=False,whole_function_carry_instruction_sites=dict(carries),
    weight_site_dynamic_cost_measured=False,occupancy_measured=False,DRAM_bandwidth_measured=False,
    relative_expert_envelope=dict(M=M,K=K,row_bytes=ROW_BYTES,expert_bytes=expert_bytes,coordinates=coordinates,
       encoded_code_bytes_covered_once=409600,original_scale_bytes_covered_eight_times=12800,
       maximum_end=max_end,relative_offset_fits_u32=True,uniform_expert_base_requires_u64=True,
       separate_expert_base_checks=relative_proofs,expert_ids_checked=[0,1,2,255,65535],
       actual_expert_count_or_tensor_span_not_inferred=True),
    proposal='Private original-IQ2 paired-weight reader with one uniform64bit expert base/resource per gate/up and bounded32bit relative offsets. Preserve original66byte blocks, every scale/code bit, tables, activation gathers, WMMA/K order, LDS, masks, epilogue and native BN64 fallback. Do not rewrite already-scalar-base table reads.',
    counter_cost='Two buffer resources add scalar setup/registers; actual allocation, instruction schedule and complete mixed-route latency can regress. Static carry/site counts do not predict a speedup.',
    current_rank_evidence=dict(source='R570 closed selected-equivalent control profile; actual R580 results still pending',
      routed_full256K_milliseconds=families[0]['milliseconds'],routed_full256K_share_percent=families[0]['share_percent'],
      attribution_sha256=sha(E/'r570-hc-moe-balanced-model256k/profile-attribution.json')),
    excluded_unchanged_retries=['R523wave-owned epilogue:complete mixed latency +1.113/+1.118%','R536rounded-half operand staging:previous qualification retained','R390feature-wide BN64:previous six-pair regression retained'],
    next='Audit exact weight-address dataflow and add a separate private compiler/bounded-byte/actual-ABI gate before considering numerical GPU qualification. Never modify, restart or add GPU work to active R580; no future admission granted.',
    source_sha256={str(p.relative_to(R)):sha(p)for p in [Path(__file__),source,entry,old/'routed-static-isa.json']},future_grant=False)
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,new_build=False,global_load_sites=len(sites),address_kinds=dict(counts),possible_weight_sites=len(weight_candidates),relative_offsets_checked=relative_proofs,expert_span_bytes=expert_bytes,speedup_claim=False)),flush=True)
