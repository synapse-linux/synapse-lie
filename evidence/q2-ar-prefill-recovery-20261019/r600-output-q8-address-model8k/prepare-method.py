# SPDX-License-Identifier: MIT
"""Prepare same-binary output-Q8 scope; preserve the qualified owner lifecycle."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r593-iq2-global32-composition8k'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replace_function(source, name, text):
    node = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == name)
    rows = source.splitlines(keepends=True)
    return ''.join(rows[:node.lineno-1]) + text.rstrip() + '\n' + ''.join(rows[node.end_lineno:])


p = read(O / 'window-plan.json')
b = read(E / 'r599-output-q8-address-model-preparation/build-receipt.json')
assert b['passed'] and b['exact_R598_complete_27_function_image']
specs = p['case_specs']
for spec in specs:
    spec['binary'] = 'qwen-control'
    if spec['profiled']:
        spec.update(name=spec['name'].replace('16384', '8192'), start=8192, maximum=8192)
case_source = (O / 'core-case.py').read_text().replace('same_binary=False', 'same_binary=True')
case_source = case_source.replace("env['LIE_DIAG_IQ2_WEIGHT_GLOBAL32']='0'", "env['LIE_DIAG_IQ2_WEIGHT_GLOBAL32']='0'\n env['LIE_DIAG_OUTPUT_Q8_BUFFER']='1'if spec['candidate']else'0'")
(H / 'core-case.py').write_text(case_source)
for name in ['walk-review.py', 'storage-inspect.py', 'window_progress.py', 'created-storage.json',
             'reference-frontiers.json', 'launch-window.py', 'drive-window.py', 'replay.py']:
    (H / name).write_bytes((O / name).read_bytes())
review = (O / 'review.py').read_text()
review = replace_function(review, 'expected_specs', 'def expected_specs():\n return ' + repr(specs))
review = review.replace("LIE_DIAG_IQ2_WEIGHT_GLOBAL32='0',", "LIE_DIAG_IQ2_WEIGHT_GLOBAL32='0',LIE_DIAG_OUTPUT_Q8_BUFFER='1'if s['candidate']else'0',")
review = review.replace("v['same_binary']is False", "v['same_binary']is True")
review = replace_function(review, 'check', '''def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.output-q8-address-model8k.v1'and p['case_specs']==expected_specs()
 assert p['cases']==[s['name']for s in expected_specs()]and p['candidate_is_normal_default']is False
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 for key in ['passed','shared_frontends','accepted_numerical_functions_and_metadata_exact',
  'other35_complete_GPU_images_exact','original_C17_owner_archives_preserved_with_one_added_selector',
  'actual_host_call_chain_verified','complete_model_overhead_included',
  'same_binary','same_executable_path','same_GPU_fatbin_both']:assert b[key]is True,key
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['shared_fatbin_sha256']==p['control_hip_fatbin_sha256']==p['hip_fatbin_sha256']
 assert b['control_binary_sha256']==b['candidate_binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
 assert p['same_binary']is True and p['same_executable_path']is True and p['normal_default_changed']is False
 assert p['variant_environment_by_arm']=={'OFF':'0','ON':'1'}and p['profile_depths']==[8192]
 assert not b['new_precision_narrowing']and not b['new_quantization']
 for k in ['native_kernel','candidate_kernel','expected_image']:assert p[k]==b[k]
 profiles=[profile_check(r,i,p)for i in [0,1]]
 runs=[check_case(r,i,p)for i in range(2,8)]
 assert profiles[0]['output_ids']==profiles[1]['output_ids']
 return dict(passed=True,runs=runs,profiles=profiles,points=rates(runs),profile_ledgers=[timing_ledger(*profiles,p)],
  actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8,diagnostic_frontiers=2,
  all_physical_prefixes_and_full_native_outputs_checked=True,actual_output_buffer_launches_verified=True,
  unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,MTP_optimization_paused=True,excluded_samples=0,ABBA=True)
''')
review = review.replace("j=jobs[0];assert j['prompt_tokens']==j['prefill_tokens']==depth and j['cached_tokens']==0", "j=jobs[0];assert j['prompt_tokens']==j['prefill_tokens']==depth and j['cached_tokens']==0\n assert points[0]['prompt_tokens']==points[0]['prefill_tokens']==depth and points[0]['cached_tokens']==0 and points[0]['output_tokens']==1")
(H / 'review.py').write_text(review)
profile = (O / 'profile-review.py').read_text()
profile = replace_function(profile, 'trace_check', '''def trace_check(path,candidate,plan,depth):
    assert type(candidate)is bool and type(depth)is int and depth==8192
    native,new=plan['native_kernel'],plan['candidate_kernel'];assert native!=new
    events=[];seen=set()
    with Path(path).open()as stream:
        for row in csv.DictReader(stream):
            key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
            start,end=int(row['Start_Timestamp']),int(row['End_Timestamp'])
            assert 0<=start<end and row['Kernel_Name'];events.append((start,end,row))
    chunks=[];decode=[];phase=None;decode_embeds=0
    for start,end,row in sorted(events,key=lambda x:(x[0],x[1])):
        if '::EmbedKernel('in row['Kernel_Name']:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            if grid//256==2048:
                assert phase!='decode';chunks.append([]);phase='prefill'
            else:
                assert grid//256==1 and len(chunks)==4;phase='decode';decode_embeds+=1
        if phase=='prefill':chunks[-1].append((start,end,row))
        elif phase=='decode':decode.append((start,end,row))
    assert len(chunks)==4 and decode_embeds==1 and decode
    assert not any(row['Kernel_Name']in(native,new)for _,_,row in decode)
    proofs=[];targets=[];normalized=collections.Counter()
    for index,rows in enumerate(chunks):
        counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
        assert counts[new]==(36 if candidate else 0)and counts[native]==(0 if candidate else 36)
        assert not any('DenseF16OutputQ8AddressKernel'in name and name!=new for name in counts)
        norm=counts.copy()
        if candidate:assert norm.pop(new)==36;norm[native]=36
        if index==0:assert dict(norm)==plan['expected_control_2k_counts']
        normalized.update(norm);geometries=collections.Counter();target_geometry=[];target=[]
        for start,end,row in rows:
            name=row['Kernel_Name'];shape=geometry(row)
            if name in(native,new):
                assert shape==[256,1,1,4096,10,1]
                target.append((start,end,row));target_geometry.append(shape)
            if name==new:name=native
            geometries[(name,tuple(shape))]+=1
        assert len(target)==36;targets.extend(target)
        proofs.append(dict(frontier=2048*(index+1),buffer32_selected=candidate,
            buffer32_calls=counts[new],native_calls=counts[native],target_calls=36,
            target_geometry=target_geometry,normalized_prefill_counts=dict(norm),
            normalized_all_kernel_geometry=[[name,*shape,count]for(name,shape),count in sorted(geometries.items())],
            target_ns=sum(end-start for start,end,_ in target)))
    prefill=[row for chunk in chunks for row in chunk]
    return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,
        actual_prefill_chunks=4,normalized_prefill_counts=dict(normalized),
        prefill_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in prefill)),
        decode_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in decode)),
        prefill_durations_ns=duration_map(prefill),target_durations_ns=duration_map(targets),
        target_ns=sum(end-start for start,end,_ in targets),target_calls=len(targets),
        actual_buffer32_calls=sum(x['buffer32_calls']for x in proofs),
        prefill=totals(prefill),decode=totals(decode),
        actual_buffer32_launch_verified=candidate,performance_assessed=False)
''')
profile = profile.replace("==16384", "==8192").replace('IQ2 original paired wide+tail+late fallback', 'Original Q8 recurrent output')
profile = profile.replace('dict(depth=16384,', 'dict(depth=8192,')
(H / 'profile-review.py').write_text(profile)
for key in ['iq2_max_compact_rows', 'native_tail_kernel', 'native_late_kernel',
            'ordinary_IQ2_wide_automatic_both', 'reference_is_R482_same_binary',
            'candidate_requires_no_global32_override', 'candidate_is_normal_equivalent_qualified_arm',
            'candidate_requires_no_base_hc_override', 'candidate_requires_no_indexer_override']:
    p.pop(key, None)
old = p['label']
p.update(label='lie-output-q8-address-model8k-20261030-r600', schema='synapse-lie.output-q8-address-model8k.v1',
    hypothesis='Exact original-Q8 recurrent-output weight address delivery only; native arithmetic/tile and ordinary AR stay unchanged. Retain small benefit if measured without guard regressions; no gain floor.',
    isolation='Same captured bench binary/path OFF/ON; canonical PP2048/chunk2048/TG128 C1AR 2/4/6/8K ABBA plus two8K/TG1profiles and two process warmups; no MTP or default promotion.',
    case_specs=specs,cases=[s['name']for s in specs],case_seconds={s['name']:180 if s['profiled'] else 300 for s in specs},
    profile_depths=[8192],same_binary=True,same_executable_path=True,variant_environment_by_arm={'OFF':'0','ON':'1'},
    candidate_is_normal_default=False,normal_default_changed=False,method_only_draft=True,
    base_acceptance_receipt='docs/development/validation/qwen-output-q8-address-component-2026-10-30.json',
    base_preparation_receipt='docs/development/validation/qwen-output-q8-address-model-preparation-2026-10-30.json',
    component_verification_sha256=sha(E/'r598-output-q8-address-component/verification.json'),
    build_receipt_sha256=sha(R/'docs/development/validation/qwen-output-q8-address-model-preparation-2026-10-30.json'),
    binary_source_sha256_at_build=b['source_sha256'],current_source_sha256=b['source_sha256'],
    control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
    hip_fatbin_sha256=b['shared_fatbin_sha256'],control_hip_fatbin_sha256=b['shared_fatbin_sha256'],
    control_is_composition_matched_native=True,reference_is_R584_numerically_equivalent_private_native=True,
    loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'parent'},'ON':{'parent':'parent','candidate':'parent'}},
    expected_image={role:dict(bytes=(R/b['numerical_image']['path']).stat().st_size,sha256=b['numerical_image']['sha256'])for role in ['parent','candidate']},
    selector='Private LIE_DIAG_OUTPUT_Q8_BUFFER; shared C17 exact2048-row/M2560/K6144 nonoverlap/alignment/span predicate; native fallback otherwise',
    qualification='R598 exact full numerical/FP64/raw/graph/image; R599 shared host/product evidence. Actual model selection/PP/TG unqualified until this scope.',
    predecessor_pending='lie-output-q8-address-20261030-r598',predecessor_pending_plan_sha256=sha(E/'r598-output-q8-address-component/window-plan.json'),
    loaded_module_audit_scope='Actual target complete27-function module bound to two identical capture roles; other35 images statically exact, not an actual complete runtime module census.',
    loaded_module_audit_sha256=b['numerical_image']['sha256'],no_feature_override=False,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
p.pop('predecessor',None)
p['native_kernel']=read(E/'r595-dominant-fixed-path-intake/analysis.json')['priced_operator']['target']['symbol']
p['candidate_kernel']=subprocess.check_output(['c++filt',b['graph_symbols']['candidate']],text=True).strip()
assert p['expected_control_2k_counts'][p['native_kernel']]==36
binding=dict(passed=True,shared_frontends=True,same_binary=True,same_executable_path=True,
    same_GPU_fatbin_both=True,accepted_numerical_functions_and_metadata_exact=True,
    other35_complete_GPU_images_exact=True,original_C17_owner_archives_preserved_with_one_added_selector=True,
    actual_host_call_chain_verified=True,complete_model_overhead_included=True,
    control_binary_sha256=p['control_binary_sha256'],candidate_binary_sha256=p['candidate_binary_sha256'],
    build_receipt_sha256=p['build_receipt_sha256'],shared_fatbin_sha256=b['shared_fatbin_sha256'],
    new_precision_narrowing=False,new_quantization=False,normal_default_changed=False,
    native_kernel=p['native_kernel'],candidate_kernel=p['candidate_kernel'],expected_image=p['expected_image'])
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={name:path for name,path in p['local_inputs'].items()if name=='tokens.json'}
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py',
             'window_progress.py','created-storage.json','reference-frontiers.json','binding.json']:
    inputs[name]=str((H/name).relative_to(R))
for name in ['qwen-control','qwen-candidate']:inputs[name]=b['binaries']['captured']['path']
for role in ['parent','candidate']:inputs['expected-'+role+'.hsaco']=b['numerical_image']['path']
p['local_inputs']=inputs
p['staged_sha256']={n:sha(R/path)for n,path in inputs.items()}
p['staged_sizes']={n:(R/path).stat().st_size for n,path in inputs.items()}
p['source_sha256']=b['source_sha256']
p['expected_build_info']={n:json.loads(b['masked_preflight_identities']['captured'])for n in ['qwen-control','qwen-candidate']}
runner=(O/'window-runner.py').read_text()
runner=replace_function(runner,'expected_specs','def expected_specs():\n return '+repr(specs))
fixed=next(ast.literal_eval(x.value)for x in next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope').body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in x.targets))
fixed={k:p[k]for k in fixed if k in p}
for k in ['same_binary','same_executable_path','variant_environment_by_arm','expected_image','loaded_image_sources_by_arm',
          'native_kernel','candidate_kernel','source_sha256','current_source_sha256','build_receipt_sha256']:
    fixed[k]=p[k]
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
text=''.join(runner.splitlines(keepends=True)[node.lineno-1:node.end_lineno]);lines=text.splitlines()
lines[next(i for i,s in enumerate(lines)if s.strip().startswith('fixed = '))]='    fixed = '+repr(fixed)
runner=replace_function(runner,'validate_scope','\n'.join(lines))
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(old,p['label']))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                 ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,admitted=False,model_started=False,same_binary=True,cases=p['cases'],staged_files=len(inputs))))
