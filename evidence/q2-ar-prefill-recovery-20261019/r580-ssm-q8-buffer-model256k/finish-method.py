# SPDX-License-Identifier: MIT
"""Preserve the qualified walk/keeper lifecycle while binding the SSM axis."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(text,name,body):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[body.rstrip()+'\n'];return ''.join(lines)
assert not(H/'method-draft.json').exists()
p=read(H/'preparation-state.json')
text=(H/'profile-review.py').read_text().replace('Exact HC caller','Exact original-Q8 SSM caller')
text=text.replace('native_hc_moe_kernel','native_ssm_kernel').replace('candidate_hc_moe_kernel','candidate_ssm_kernel')
text=text.replace("native,private=plan['native_ssm_kernel'],plan['candidate_ssm_kernel'];assert native!=private", "native,private=plan['native_ssm_kernel'],plan['candidate_ssm_kernel'];boundary=plan['boundary_ssm_kernel'];assert native!=private")
text=text.replace("row['Kernel_Name']in(native,private)for _,_,row in decode),'Prefill HC matrix entered ordinary decode'", "row['Kernel_Name']in(native,private,boundary)for _,_,row in decode),'Prefill SSM matrix entered ordinary decode'")
text=text.replace("counts[selected]==46 and counts[other]==0,'Wrong/missing HC kernel selection'", "counts[selected]==36 and counts[other]==0 and counts[boundary]==36,'Wrong/missing SSM projection/boundary selection'")
text=text.replace("('HcMoeHalf'in n)and n not in(native,private)for n in counts),'Unexpected HC matrix variant'", "('DenseF16SsmQ8AddressKernel<'in n)and n not in(native,private)for n in counts),'Unexpected SSM address variant'")
text=text.replace('assert shape==[256,1,1,524288,1,1]', 'assert shape==[256,1,1,4096,64,1]')
text=text.replace("selected_geometry.append(shape);name=native;target.append((start,end,row))", "selected_geometry.append(shape);name=native;target.append((start,end,row))\n            elif name==boundary:\n                assert shape==[256,1,1,10240,64,3]\n                selected_geometry.append(shape);target.append((start,end,row))")
text=text.replace('assert norm.pop(private)==46;norm[native]=46','assert norm.pop(private)==36;norm[native]=36')
text=text.replace('balanced_selected','buffer_selected').replace('native_hc_moe_calls','native_ssm_calls').replace('balanced_calls','buffer_calls')
text=text.replace('target_calls=46,','target_calls=72,projection_calls=36,boundary_calls=36,')
text=text.replace("if row['Kernel_Name']==selected", "if row['Kernel_Name']in(selected,boundary)")
text=text.replace('actual_balanced_launch_verified','actual_buffer_ssm_launch_verified')
text=text.replace('HC complete MoE producer/F32+half','SSM original-Q8 projection+convolution')
(H/'profile-review.py').write_text(text)
text=(H/'review.py').read_text().replace('Frozen Q2 HC MoE issue-boundary model comparison','Frozen original-Q8 SSM shared-model comparison against saved R509')
(H/'review.py').write_text(text)
text=(H/'test-method.py').read_text().replace("OLD=E/'r508-hc-moe-matched-model256k'", "OLD=E/'r570-hc-moe-balanced-model256k'")
text=text.replace("p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']", "p['staged_sha256']['qwen-control']!=p['staged_sha256']['qwen-candidate']")
text=text.replace("p['local_inputs']['qwen-control']==p['local_inputs']['qwen-candidate']", "p['local_inputs']['qwen-control']!=p['local_inputs']['qwen-candidate']")
text=text.replace("p['same_binary']is True and p['same_executable_path']is True", "p['same_binary']is False and p['same_executable_path']is False")
text=text.replace("('wrong-distinct-binary',lambda q:q.__setitem__('same_binary',False))", "('wrong-same-binary',lambda q:q.__setitem__('same_binary',True))")
text=text.replace("('false-same-binary-record',lambda q:q.__setitem__('same_binary',False))", "('false-same-binary-record',lambda q:q.__setitem__('same_binary',True))")
text=text.replace('candidate_hc_moe_kernel','candidate_ssm_kernel').replace('native_hc_moe_kernel','native_ssm_kernel')
text=text.replace("for layer in range(46):add(p['candidate_ssm_kernel']if candidate else p['native_ssm_kernel'],[256,1,1,524288,1,1])", "for layer in range(36):\n   add(p['candidate_ssm_kernel']if candidate else p['native_ssm_kernel'],[256,1,1,4096,64,1]);add(p['boundary_ssm_kernel'],[256,1,1,10240,64,3])")
text=text.replace("f=dummy/'qwen-candidate'", "f=dummy/'qwen-control'")
(H/'test-method.py').write_text(text)
text=(H/'freeze-plan.py').read_text().replace('verified R501 component retirement','verified R578 component retirement')
text=text.replace("P = H.parent / 'r569-hc-moe-balanced-model8k'", "P = H.parent / 'r578-ssm-q8-address-component'")
text=text.replace('qwen-hc-moe-balanced-model-preparation-2026-10-29.json','qwen-ssm-q8-buffer-model-preparation-2026-10-29.json')
text=replace_function(text,'closed_predecessor','''def closed_predecessor(plan):
    prior, verified, external = read(P/'window-plan.json'), read(P/'verification.json'), read(P/'external-check.json')
    driver=read(P/'actual-window-driver-result.json')
    strong_path,release_path=(P/prior['label']/n for n in ('strong-closure.json','release.json'))
    strong,release=read(strong_path),read(release_path)
    assert not driver['timeout'] and driver['error']is None
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==0
    assert verified['passed']and verified['external_passed']and external['passed']
    assert not strong.get('retirement_errors')and not strong.get('closure_error')and not strong.get('model_error')
    assert len(external['scans'])==2
    assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(strong_path)==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(release_path)==verified['release_sha256']==external['release_sha256']
    assert release['future_grant']is False and release['lease_policy']=='owner-waived-five-fds'
    assert strong['passed']and release['passed']
    replay=read(P/'remote-full-array-replay.json')
    assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
    assert replay['artifact_hashes_verified']==strong['artifact_hashes']
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==71
    assert read(P/'remote-full-array-replay-exit.json')['actual_exit_code']==0
    assert read(P/prior['label']/'independent-review.json')['passed']
    remote_arrays=[]
    for name,want in strong['artifact_hashes'].items():
        if Path(name).name=='arrays.bin.gz':remote_arrays.append(name)
        else:assert sha(P/prior['label']/name)==want,name
    assert sorted(remote_arrays)==['buffer32/arrays.bin.gz','global32/arrays.bin.gz','raw/arrays.bin.gz']
    assert verified['raw_arrays_retained_remote']and verified['full_array_CPU_replay']
    assert plan['predecessor_pending']==prior['label']
    return prior,verified
''')
(H/'freeze-plan.py').write_text(text)
# The local draft is bound only after all executable method sources are final.
p['staged_sha256']={n:sha(R/v)for n,v in p['local_inputs'].items()}
p['staged_sizes']={n:(R/v).stat().st_size for n,v in p['local_inputs'].items()}
runner=(H/'window-runner.py').read_text()
scope=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=next(n for n in scope.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
excluded=['method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','local_inputs',
          'staged_sha256','staged_sizes','source_commit','source_has_frozen_uncommitted_qualification_updates',
          'source_sha256','current_source_sha256','runner_source_sha256','launcher_sha256',
          'local_driver_sha256','external_checker_sha256']
values={k:v for k,v in p.items()if k not in excluded}
lines=runner.splitlines(keepends=True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr(values)+'\n']
(H/'window-runner.py').write_text(''.join(lines))
for key,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
              ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/n)
(H/'method-draft.json').write_text(json.dumps(p,indent=2)+'\n')
for path in H.glob('*.py'):compile(path.read_text(),str(path),'exec')
print(json.dumps(dict(prepared=True,GPU_used=False,original_keeper_helpers=24,full_frontiers=128,SSM_projection_calls_per_profile=4608)))
