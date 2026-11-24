# SPDX-License-Identifier: MIT
"""Price and inspect reached fixed operators from closed R842 evidence only."""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

H=Path(__file__).resolve().parent;ROOT=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def csv_write(name,rows):
    with(H/name).open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def command(argv,path):
    child=subprocess.run(argv,capture_output=True,timeout=90)
    path.write_bytes(child.stdout);path.with_suffix(path.suffix+'.stderr').write_bytes(child.stderr)
    record=dict(argv=argv,actual_exit_code=child.returncode,stdout_sha256=sha(path),stderr_sha256=sha(path.with_suffix(path.suffix+'.stderr')))
    assert child.returncode==0,record
    return child.stdout.decode(),record


def main():
    assert not(H/'analysis.json').exists(),'No implicit overwrite'
    assert all(__import__('os').environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
    closed=E/'r842-indexer-word-model-route';p=read(closed/'window-plan.json');r=closed/p['label']
    verified=read(closed/'verification.json');strong=read(r/'strong-closure.json');release=read(r/'release.json')
    assert verified['passed']and verified['external_passed']and strong['passed']and release['passed']
    assert sha(r/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(r/'release.json')==verified['release_sha256']
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==87
    for name,pin in strong['artifact_hashes'].items():assert sha(r/name)==pin,name
    oracle=load('qualified_model_trace',ROOT/'tools/qualification/indexer-word-model-trace.py')
    helpers=load('qualified_stage_rules',E/'r606-selected-sustained-profile/stage-helpers.py')
    prior=load('qualified_context_intervals',E/'r823-selected-prefill-context-costs/analyze.py')
    aliases=read(E/'r759-current-prefill-costs/analysis.json')['role_normalizations']
    saved=read(r/'independent-review.json');inputs={}
    profiles={};raw256=None
    for i,depth,tg in [(0,8192,4),(2,262144,1)]:
        s=p['case_specs'][i];paths=list((r/(str(i)+'-'+s['name']+'-profile')).rglob('*_kernel_trace.csv'));assert len(paths)==1
        path=paths[0];q=oracle.trace(path,depth,tg,False)
        assert q==saved['case_results'][i]['trace']
        profiles[depth]=q;inputs[str(path.relative_to(ROOT))]=sha(path)
        if depth==262144:raw256=oracle.load(path)
    startup,chunks,decode=prior.partition(raw256,128);q=profiles[262144]
    interval_keys=['kernel_ns','union_ns','span_ns','gap_ns','overlap_ns']
    assert prior.interval_oracle([x for c in chunks for x in c])=={k:q['prefill'][k]for k in interval_keys}
    families=[];kernels=[];intervals=[];points=[]
    for i,chunk in enumerate(chunks):
        n=(i+1)*2048;values=Counter();counts=Counter();family_values=Counter();family_counts=Counter()
        for a,b,row in chunk:
            name=row['Kernel_Name'];family=helpers.family(aliases.get(name,name))
            assert family!='Other'
            values[name]+=b-a;counts[name]+=1;family_values[family]+=b-a;family_counts[family]+=1
        t=prior.interval_oracle(chunk);assert helpers.totals(chunk)==t
        assert dict(values)==q['chunks'][i]['normalized']['durations_ns']
        assert dict(counts)==q['chunks'][i]['normalized']['counts']
        assert sum(values.values())==sum(family_values.values())==t['kernel_ns']
        intervals.append(dict(context=n,**t))
        points.append(dict(context=n,family_ns=dict(family_values),kernel_ns=dict(values),intervals=t))
        for family,ns in family_values.items():families.append(dict(context=n,family=family,kernel_ns=ns,calls=family_counts[family],share_percent=100*ns/t['kernel_ns']))
        for name,ns in values.items():kernels.append(dict(context=n,kernel=name,kernel_ns=ns,calls=counts[name]))
    ar=[];q8=profiles[8192];ar_totals=Counter();ar_calls=Counter()
    for name,ns in q8['decode']['durations_ns'].items():
        family=helpers.family(aliases.get(name,name));assert family!='Other'
        ar_totals[family]+=ns;ar_calls[family]+=q8['decode']['counts'][name]
    assert sum(ar_totals.values())==q8['decode']['kernel_ns']
    for family,ns in sorted(ar_totals.items(),key=lambda x:-x[1]):ar.append(dict(family=family,actual_forwards=4,total_kernel_ns=ns,ms_per_forward=ns/4e6,calls=ar_calls[family],share_percent=100*ns/q8['decode']['kernel_ns']))
    # Resolve actual module/symbols; source names alone are not compiled proof.
    workspace=E/'r840-indexer-word-model-build/lie-indexer-word-model-build-20261107-r840/workspace'
    build=read(workspace/'build/build-receipt.json');assert build['passed']and build['actual_CTests']==30
    images=sorted((workspace/'build/images-captured').glob('co*.hsaco'))
    assert Counter(sha(f)for f in images)==Counter(build['binaries']['captured']['images']['sha256_counts'])
    sys.path.insert(0,str(ROOT/'tools/qualification'))
    from amdgpu_function_isa import count_function,function_extent
    from amdgpu_metadata import read_kernel_notes
    static=[];commands=[];negative=[]
    def reject(label,call):
        try:call()
        except (AssertionError,ValueError,KeyError,TypeError):negative.append(label)
        else:raise AssertionError('Accepted '+label)
    for label,needle in [('HC-down','HcDownFixedSurfaceKernel'),('SSM-input','DenseF16SsmGrid4FixedKernel'),('HC-up-mix','HcQ8NormViewPanelMix')]:
        found=[f for f in images if needle.encode()in f.read_bytes()];assert len(found)==1
        image=found[0];text,record=command(['/usr/bin/llvm-readelf','--notes',str(image)],H/(label+'-metadata.txt'));commands.append(record)
        names=[n for n in re.findall(r'^    \.name:\s+(\S+)\s*$',text,re.M)if needle in n];assert len(names)==1
        symbol=names[0];notes=read_kernel_notes(text,symbol);fields=notes['fields']
        assert fields['.wavefront_size']==32 and fields['.vgpr_count']>0 and fields['.sgpr_count']>0
        assert fields['.private_segment_fixed_size']==fields['.sgpr_spill_count']==fields['.vgpr_spill_count']==0
        assert fields['.group_segment_fixed_size']>0 and not fields['.uses_dynamic_stack']
        name,record=command(['/usr/bin/c++filt',symbol],H/(label+'-demangled.txt'));commands.append(record);name=name.strip()
        assert name in q['prefill']['counts'],'Static symbol is not reached by the actual model'
        asm,record=command(['/usr/bin/llvm-objdump','-d','--disassemble-symbols='+symbol,str(image)],H/(label+'-function.isa.txt'));commands.append(record)
        body=count_function(image,symbol,asm);assert body['full_function_byte_coverage']
        packet=body['instructions'];assert sum(v for k,v in packet.items()if k.startswith('v_wmma'))>0
        resources={k:fields[k]for k in ['.vgpr_count','.sgpr_count','.group_segment_fixed_size','.private_segment_fixed_size','.kernarg_segment_size','.max_flat_workgroup_size','.wavefront_size']}
        observed=[g for g in q['chunks'][0]['normalized']['geometry']if g[0]==name]
        assert len(observed)==1 and observed[0][1]==fields['.max_flat_workgroup_size']
        static.append(dict(role=label,image=str(image.relative_to(ROOT)),image_sha256=sha(image),
            reached_kernel=name,symbol=symbol,resources=resources,full_function=body,
            first_chunk_geometry=observed[0][1:],runtime_launch_verified_by_R842=True,
            physical_occupancy_or_bandwidth_measured=False))
        reject(label+'-wrong-target',lambda:read_kernel_notes(text.replace('gfx1151','gfx1201'),symbol))
        reject(label+'-missing-symbol',lambda:read_kernel_notes(text,symbol+'wrong'))
        changed=re.sub(r'(?m)^(    \.vgpr_count:)[^\n]*$',r'\1 -1',text)
        reject(label+'-invalid-resource',lambda:read_kernel_notes(changed,symbol))
        start,size,raw=function_extent(image,symbol)
        encoded=__import__('struct').unpack_from('<I',raw)[0]
        marker=re.search(f'{encoded:08X}',asm,re.I);assert marker
        changed_asm=asm[:marker.start()]+f'{encoded^1:08X}'+asm[marker.end():]
        reject(label+'-changed-instruction-byte',lambda:count_function(image,symbol,changed_asm))
    reject('unknown-reached-family',lambda:helpers.family('unclassified GPU family'))
    # Source-constrained logical request price,not measured DRAM bandwidth.
    tensors=read(E/'r1-current-profile/ar-weight-inventory.json')['tensors']
    weights=[x for x in tensors if x['format']=='F16'and x['name'].startswith('blk.')and x['name'].endswith(('.hc_attn_down.weight','.hc_ffn_down.weight'))]
    assert len(weights)==96 and all(x['shape']==[10240,320]and x['logical_weight_bytes_per_matrix']==6553600 for x in weights)
    source=workspace/'kernels/hip/qwen_flash/hc_down_fixed_surface.hip';text=source.read_text()
    assert 'BM=64,BN=32' in text and 'BK=256,NBUF=1' in text and 'M=320,K=10240,T=2048' in text
    fixed=static[0];assert fixed['first_chunk_geometry']==[256,1,1,1280,64,1,96]
    price=dict(M=320,K=10240,T=2048,BM=64,BN=32,BK=256,
        native_feature_groups=5,paired_feature_groups=3,token_groups=64,
        calls_per_chunk=96,weight_element_bytes=2,input_element_bytes=2,
        output_element_bytes=6,unique_weight_bytes=320*10240*2,
        unique_input_bytes=2048*10240*2,unique_output_bytes=2048*320*6,
        native_weight_request_bytes=320*10240*2*64,
        native_input_request_bytes=2048*10240*2*5,
        paired_weight_request_bytes=320*10240*2*64,
        paired_input_request_bytes=2048*10240*2*3,
        tail_group_has_one_panel=True,extra_weight_mirror_bytes=0,
        physical_DRAM_bytes_measured=False,operator_timing_newly_measured=False)
    price['logical_read_bytes_saved']=price['native_input_request_bytes']-price['paired_input_request_bytes']
    price['logical_read_reduction_percent']=100*price['logical_read_bytes_saved']/(price['native_weight_request_bytes']+price['native_input_request_bytes'])
    assert sum(price[k]for k in ['unique_weight_bytes','unique_input_bytes','unique_output_bytes'])==52428800
    assert price['native_weight_request_bytes']+price['native_input_request_bytes']==629145600
    assert price['logical_read_bytes_saved']==83886080
    ssm=[x for x in tensors if x['format']=='Q8_0'and x['name'].endswith(('.attn_qkv.weight','.attn_gate.weight'))]
    assert len(ssm)==72 and sum(x['logical_weight_bytes_per_matrix']for x in ssm)==1604321280
    proposal=dict(state='HYPOTHESIS_NOT_IMPLEMENTED_OR_ADMITTED',axis='Reuse an X tile across two64-feature panels at fixed nativeBK256/BN32',
        reference='kernels/hip/qwen_flash/hc_down_fixed_surface.hip:HcDownFixedSurfaceKernel and hc_down_f16_body.inc',
        candidate='private HC-down paired-feature-panel body;no compiled function exists yet',
        actual_caller='Shared model HC-down calls lie_hip_qwen_hc_down_fixed_surface;that entry validates lie_qwen_hc_down_fixed_surface_plan_make before HcDownFixedSurfaceKernel',
        invariant='Original F16 W/X,ordered two K16/F32 chains,scale0.25,SiLU and both F32/RN-half outputs;no new quantization or precision narrowing',
        plan=dict(native_grid=[5,64],candidate_grid=[3,64],threads=256,wave=32,row_panels=[2,2,1],
            shared_B_retained_between_panels=True,same_BK256=True,same_BN32=True,same_per_panel_BM64=True),
        different_from_R497='R497 widened to160x64 and reducedBK128. This proposal retains64x32/BK256 and reuses B across sequential feature panels;register,barrier,parallelism risks remain unmeasured.',
        no_unchanged_retries=['R57 expanded-F16 SSM','R106 planar Q8','R616 token256 SSM','R497160x64/BK128','R769 next-coefficient b128'],
        required_next=['Implement exact private C17 tile mapping and HIP body','Demonstrate actual compiled reuse and complete resource/ABI bounds',
            'Full encoded arrays,FP64 witnesses,guards,tail group and changed-graph controls','Complete-operator balanced timing on current native',
            'Model integration only after a qualified operator improvement'],
        performance_gain_assumed=False,compiled=False,selected=False,launch_verified=False,admitted=False)
    csv_write('families.csv',families);csv_write('kernels.csv',kernels);csv_write('intervals.csv',intervals);csv_write('AR-families.csv',ar)
    inputs.update({str(path.relative_to(ROOT)):sha(path)for path in [closed/'window-plan.json',r/'strong-closure.json',r/'release.json',r/'independent-review.json',
        E/'r606-selected-sustained-profile/stage-helpers.py',E/'r759-current-prefill-costs/analysis.json',E/'r1-current-profile/ar-weight-inventory.json',source,
        workspace/'kernels/hip/qwen_flash/hc_down_f16_body.inc',workspace/'tools/qualification/ssm-grid4-fixed-probe.hip',
        ROOT/'tools/qualification/amdgpu_metadata.py',ROOT/'tools/qualification/amdgpu_function_isa.py',ROOT/'tools/qualification/hip_codeobjects.py',
        ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-PRIOR-INTAKE-R647.md',
        ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-REUSE-R497.md',
        ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-NEXT-WEIGHTS-COMPONENT-R769.md']})
    out=dict(schema='lie.current-fixed-stage-and-reuse-audit.v1',passed=True,CPU_only=True,GPU_started=False,
        source_sha256=sha(Path(__file__)),tool_sha256={n:sha(Path(n))for n in ['/usr/bin/llvm-objdump','/usr/bin/llvm-readelf','/usr/bin/c++filt']},input_sha256=inputs,source_profile='Closed R842 OFF original-model profiles;not current R843 timing',
        actual_prefill_chunks=128,actual_prefill_calls=sum(q['prefill']['counts'].values()),actual_prefill_names=len(q['prefill']['counts']),
        unknown_names=0,unknown_duration_ns=0,complete_interval_closure=True,points=points,AR4_profile_family_costs=ar,
        static_reached_operators=static,negative_controls=negative,logical_HC_down_price=price,
        SSM_original_Q8_matrices=72,SSM_original_Q8_bytes=1604321280,
        SSM_prepared_F16_bytes=3019898880,SSM_prepared_F16_is_already_R57_negative=True,
        next_distinct_proposal=proposal,physical_bandwidth_or_occupancy_measured=False,ceiling_claimed=False,
        R843_unchanged=True,normal_selected='R757',model_or_kernel_source_changed=False,performance_newly_measured=False,quality_assessed=False,future_grant=False)
    (H/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');(H/'static-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in ['points','input_sha256','static_reached_operators','AR4_profile_family_costs','next_distinct_proposal']}))


if __name__=='__main__':main()
