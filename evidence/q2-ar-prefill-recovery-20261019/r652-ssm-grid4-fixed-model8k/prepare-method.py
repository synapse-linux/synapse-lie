# SPDX-License-Identifier: MIT
"""Bind the existing SSM comparison to the current HC-preserving model build."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r622-ssm-lds-colour-model8k'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name,new):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(True);return ''.join(lines[:n.lineno-1])+new.rstrip()+'\n'+''.join(lines[n.end_lineno:])
b=read(H/'build-receipt.json');assert b['passed'] and b['normal_HC_panel_preserved']
assert read(H/'build-thermal/result.json')['exit_code']==read(H/'capture-thermal/result.json')['exit_code']==0
p=read(O/'window-plan.json');oldlabel=p['label']
label='lie-ssm-grid4-fixed-model8k-20261031-r652';schema='synapse-lie.ssm-grid4-fixed-model8k.v1'
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','test-method.py',
             'storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json',
             'launch-window.py','drive-window.py','replay.py','collect.py','external-check.py','observe.py']:
    text=(O/name).read_text().replace(oldlabel,label).replace(p['schema'],schema)
    text=text.replace('LIE_DIAG_SSM_LDS_COLOUR','LIE_DIAG_SSM_GRID4_FIXED')
    text=text.replace('lds_colour','grid4_fixed')
    text=text.replace('other35_complete_GPU_images_exact','other36_complete_GPU_images_exact')
    text=text.replace('original_C17_owner_archives_preserved_with_one_added_selector','original_C17_owner_archives_exact')
    if name=='profile-review.py':
        text=text.replace("assert not any('DenseF16SsmLdsColourKernel'in name and name!=new for name in counts)",
            "assert not any('DenseF16SsmGrid4FixedKernel'in name and name!=new for name in counts)")
        text=text.replace("    assert len(chunks)==4 and decode_embeds==1 and decode\n",'''    preparation=[v for v in events if v[2]['Kernel_Name']==plan['pack_kernel']]
    assert len(preparation)==96
    first=min(v[0] for v in chunks[0])
    assert all(v[1]<=first and geometry(v[2])==[256,1,1,409600,1,1] for v in preparation)
    assert len(chunks)==4 and decode_embeds==1 and decode
''')
        text=text.replace("actual_grid4_fixed_calls=sum(x['grid4_fixed_calls']for x in proofs),",
            "actual_grid4_fixed_calls=sum(x['grid4_fixed_calls']for x in proofs),HC_preparation_calls=len(preparation),")
    if name=='review.py':
        text=text.replace(" return dict(direct_original=True,", " hc=hc_ready(r,stem,p)\n return dict(HC_preparation=hc,direct_original=True,")
        # The existing exact walk/output/image gates stay in place.
        text+='''
def hc_ready(r,stem,p):
 rows=[json.loads(x.removeprefix('LIE_HC_UP_PANEL_MODEL ')) for x in (r/(stem+'.log')).read_text().splitlines() if x.startswith('LIE_HC_UP_PANEL_MODEL ')]
 assert len(rows)==1
 q=rows[0]
 assert q['state']=='ready' and q['consumer']=='panel'
 assert q['slots']==q['pack_calls']==96 and q['mirror_bytes']==629145600
 assert q['preparation_time_valid'] is True and type(q['preparation_ns']) is int and q['preparation_ns']>0
 for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:assert type(q[k]) is int and q[k]>0
 assert type(q['deferred_scratch_bytes']) is int and q['deferred_scratch_bytes']>=0
 return q
'''
        # Define the additional ready gate before invoking the command-line reader.
        pos=text.index("if __name__=='__main__':")
        tail=text.index('\ndef hc_ready',pos)
        text=text[:pos]+text[tail:]+'\n'+text[pos:tail]
    if name=='test-method.py':
        text=text.replace("OLD=E/'r600-output-q8-address-model8k'","OLD=E/'r622-ssm-lds-colour-model8k'")
        text=text.replace("assert functions(H/'review.py')['storage_images']==functions(OLD/'review.py')['storage_images']",
            "assert 'hc_ready' in functions(H/'review.py')")
        text=text.replace(" for chunk in range(depth//2048):", " for _ in range(96):add(p['pack_kernel'],[256,1,1,409600,1,1])\n for chunk in range(depth//2048):")
        needle="(r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\\n')"
        ready=dict(state='ready',consumer='panel',slots=96,pack_calls=96,mirror_bytes=629145600,
            preparation_time_valid=True,preparation_ns=1,future_session_bytes=1,reserve_bytes=1,observed_available_bytes=1,deferred_scratch_bytes=0)
        assert text.count(needle)==1
        text=text.replace(needle,needle+"\n  with (r/(stem+'.log')).open('a') as f:f.write('LIE_HC_UP_PANEL_MODEL '+"+repr(json.dumps(ready))+"+'\\n')")
    (H/name).write_text(text)

current=read(E/'r649-hc-up-panel-normal8k/window-plan.json')
curroot=E/'r649-hc-up-panel-normal8k'/current['label']
proof=read(curroot/'independent-review.json')['profiles'][1]
counts=proof['chunks'][0]['normalized_prefill_counts']
for role,name in current['native_hc_kernels'].items():
    value=counts.pop(name);counts[current['candidate_hc_kernels'][role]]=value
native=subprocess.check_output(['c++filt',b['graph_symbols']['parent']],text=True).strip()
candidate=subprocess.check_output(['c++filt',b['graph_symbols']['candidate']],text=True).strip()
assert counts[native]==36 and native!=candidate
p.update(label=label,schema=schema,method_only_draft=True,
    hypothesis='Fixed four-way block traversal over the exact current SSM buffer/LDS-colour operator;selected normal HC panel remains enabled in both arms.',
    isolation='Same binary/path OFF/ON;two8K diagnostic profiles,two warmups,four canonical C1AR PP2048/chunk2048/TG128 corpus walks2/4/6/8K ABBA;MTPpaused.',
    base_acceptance_receipt='docs/development/validation/qwen-ssm-grid4-fixed-component-r651-2026-10-31.json',
    base_preparation_receipt=str((H/'build-receipt.json').relative_to(R)),
    component_verification_sha256=sha(E/'r651-ssm-grid4-fixed-component/publication-verification.json'),
    build_receipt_sha256=sha(H/'build-receipt.json'),binary_source_sha256_at_build=b['source_sha256'],
    current_source_sha256=b['source_sha256'],source_sha256=b['source_sha256'],
    control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
    hip_fatbin_sha256=b['shared_fatbin_sha256'],control_hip_fatbin_sha256=b['shared_fatbin_sha256'],
    expected_image={role:dict(bytes=(R/b['numerical_image']['path']).stat().st_size,sha256=b['numerical_image']['sha256']) for role in ['parent','candidate']},
    selector='Private LIE_DIAG_SSM_GRID4_FIXED;shared C17 exact2048row/M16384/K2560/channels10240/taps4 and checked disjoint spans;normal fallback for every other envelope.',
    qualification='R651 complete GPU arrays/FP64/graphs and exact instructions/metadata retained in combined HC module;model PP/TG still pending.',
    predecessor_pending=read(E/'r651-ssm-grid4-fixed-component/window-plan.json')['label'],
    predecessor_pending_plan_sha256=sha(E/'r651-ssm-grid4-fixed-component/window-plan.json'),
    loaded_module_audit_scope='Actual complete combined SSM/HC projection image in both roles;other36images statically exact,not a runtime census.',
    loaded_module_audit_sha256=b['numerical_image']['sha256'],
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=R).strip(),
    native_kernel=native,candidate_kernel=candidate,expected_control_2k_counts=counts,
    normal_HC_panel_preserved_both=True,HC_mirror_bytes_both=629145600,pack_kernel=current['pack_kernel'])
p.pop('predecessor',None)
binding=dict(passed=True,shared_frontends=True,same_binary=True,same_executable_path=True,
    same_GPU_fatbin_both=True,accepted_numerical_functions_and_metadata_exact=True,
    other36_complete_GPU_images_exact=True,original_C17_owner_archives_exact=True,
    actual_host_call_chain_verified=True,complete_model_overhead_included=True,
    control_binary_sha256=p['control_binary_sha256'],candidate_binary_sha256=p['candidate_binary_sha256'],
    build_receipt_sha256=p['build_receipt_sha256'],shared_fatbin_sha256=b['shared_fatbin_sha256'],
    new_precision_narrowing=False,new_quantization=False,normal_default_changed=False,
    native_kernel=native,candidate_kernel=candidate,expected_image=p['expected_image'])
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={'tokens.json':p['local_inputs']['tokens.json']}
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json']:
    inputs[name]=str((H/name).relative_to(R))
for name in ['qwen-control','qwen-candidate']:inputs[name]=b['binaries']['captured']['path']
for role in ['parent','candidate']:inputs['expected-'+role+'.hsaco']=b['numerical_image']['path']
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f)for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()},
    expected_build_info={n:json.loads(b['masked_preflight_identities']['captured'])for n in ['qwen-control','qwen-candidate']})
runner=(O/'window-runner.py').read_text()
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef) and n.name=='validate_scope')
fixednode=next(n for n in node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fixed' for t in n.targets))
fixed={k:p[k] for k in ast.literal_eval(fixednode.value)}
for k in ['normal_HC_panel_preserved_both','HC_mirror_bytes_both','pack_kernel']:fixed[k]=p[k]
lines=runner.splitlines(True);lines[fixednode.lineno-1]='    fixed = '+repr(fixed)+'\n';runner=''.join(lines)
(H/'window-runner.py').write_text(runner)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_work=False,normal_HC_panel_preserved=True,cases=p['cases'])))
