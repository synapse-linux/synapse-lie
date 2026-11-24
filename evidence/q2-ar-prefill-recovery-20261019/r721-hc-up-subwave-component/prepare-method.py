# SPDX-License-Identifier: MIT
"""Prepare the existing HC-up qualifier; no stage/admission while R720 runs."""
import ast,copy,hashlib,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r707-hc-down-rowpair-component';B=E/'r717-hc-up-subwave-qualifier'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(s,name,new):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name);lines=s.splitlines(True);lines[n.lineno-1:n.end_lineno]=[new+'\n'];return ''.join(lines)
assert not(H/'method-draft.json').exists()
audit=read(B/'binary-audit.json');build=read(B/'build.json');checks=read(B/'full-reviewer-entry-checks.json')
assert audit['passed']and build['passed']and checks['passed']and checks['complete_reviewer_entrypoint_tests']==7
assert not audit['actual_GPU_numerics']and not checks['GPU_used']
for n,want in audit['source_sha256'].items():assert sha(R/n)==want,n
assert sha(R/audit['binary']['path'])==audit['binary']['sha256']
for n,want in checks['source_sha256'].items():assert sha(R/n)==want,n
sdk=read(H/'SDK-lookup.json');assert sdk['passed']and not sdk['GPU_used']and not sdk['NumPy_imported']
source=(O/'core-case.py').read_text().replace("source=root/p['case_image_files'][name]","source=root/p['case_image_files'][name][role]")
(H/'core-case.py').write_text(source)
# Use the already tested bounded stdin bootstrap rather than shell-quoting
# executable source. Driver/helper bodies remain unchanged.
for name in ['launch-window.py','drive-window.py','bootstrap.json']:(H/name).write_bytes((E/'r720-attention-tagged-normal-model256k'/name).read_bytes())
label='lie-hc-up-subwave-20261105-r721'
images=audit['loaded_images'];local={'fixture-numerical':audit['binary']['path'],
 'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R)),
 'review-hc-up-subwave.py':'tools/qualification/review-hc-up-subwave.py','hc_up_subwave_arrays.py':'tools/qualification/hc_up_subwave_arrays.py'}
for role,row in audit['complete_embedded_images'].items():
 image=Path(row['embedded_image_paths'][0]);assert sha(image)==images[role]['sha256'];local['expected-'+role+'.hsaco']=str(image.relative_to(R))
child=dict(schema='synapse-lie.hc-up-subwave-component.v1',model_inference=False,normal_default_changed=False,graph_symbols=audit['graph_symbols'],loaded_images=images)
p=copy.deepcopy(read(O/'window-plan.json'))
for key in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope','predecessor_artifact_hashes']:p.pop(key,None)
p.update(schema='synapse-lie.hc-up-subwave-window.v1',label=label,method_only_draft=True,predecessor_pending=read(E/'r720-attention-tagged-normal-model256k/window-plan.json')['label'],
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 child_plans={'numerical':child},child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
 loaded_images={'numerical':images},case_image_files={'numerical':{'parent':'expected-parent.hsaco','candidate':'expected-candidate.hsaco'}},
 expected_image_sha256={'expected-'+role+'.hsaco':row['sha256']for role,row in images.items()},
 image_role_purpose={'numerical':'Exact selected native and already compiled subwave modules, both normal/witness functions; no numerical recompile.'},
 graph_symbols=audit['graph_symbols'],preflight_identities={'fixture-numerical':dict(synthetic=True,model_inference=False,target='gfx1151',operator='hc-up-subwave',hidden=2560,rank=320,streams=4,rows=1,banks=16,timing_rounds=14)},
 installed_files=sdk['files'],
 operation_contract=dict(full_output_pairs=263,encoded_operand_cases=39,FP64_rows_by_destination=[99840,1480,215040],timed_complete_arrays=1344,
 graph_replays=3,captured_graphs=3,captured_nodes=34,captured_edges=31,actual_graph_argument_values=238,numerical_cases=23,invalid_bindings_refused=54,
 timing_pairs=14,predeclared_warmup_pairs=2,measured_pairs=12,calls_per_timing_arm=192,conditioning_graph_replays_per_arm=128,distinct_timing_weight_banks=16,original_model_inference=False),
 numerical_contract=dict(operator='hc-up-subwave',target='gfx1151',hidden=2560,rank=320,streams=4,rows=1,native_threads=256,candidate_threads=256,native_blocks=320,candidate_blocks=160,
 original_F16_weights=True,original_F32_inputs=True,F32_outputs=True,new_quantization=False,exact_original_ordered_FMA_and_reduction=True,explicit_ordinary_non_MTP_gate=True,numerical_object_recompiled=False,borrowed_origins=[4,16,128]),
 comparison_contract=dict(hidden=2560,rank=320,streams=4,rows=1,rounds=14,predeclared_warmups=2,measured_pairs=12,calls_per_timing_arm=192,distinct_weight_banks=16,original_weight_bytes_per_bank=6553600,
 conditioning_graph_replays_per_arm=128,discard_slow_samples=False,minimum_gain_threshold=None,timing_scope='GPU events over12sixteen-bank graph replays/192complete HC-up plus mix and injection calls per arm;equal128graph conditioning. Original F16 weights and F32 low/norm/injection,full destinations consumed. Copies/archive/CPU oracle/graph construction excluded. Not modelPP/TG or physical bandwidth/clock cause.'),
 build_proof_sha256=sha(B/'binary-audit.json'),prior_CPU_static_preparation_sha256=sha(B/'build.json'),reader_verification_sha256=sha(B/'full-reviewer-entry-checks.json'),
 hypothesis='Two16-lane groups keep separate original low/high FMA chains and the exact original32-leaf reduction order. Two outputs/wave halve blocks while VGPR44->67 may hurt;measure complete operator without changing arithmetic, original F16/F32 data or adding a model route.',
 source_sha256=audit['source_sha256']|checks['source_sha256'])
# Derive the exact finite archive bound from the actual tested reader.
sys.path.insert(0,str(R/'tools/qualification'));import hc_up_subwave_arrays as arrays
p['array_archive_uncompressed_bytes']=8+sum(128+(sum(n*(2 if i==0 else 4)for i,n in enumerate(arrays.INPUT_COUNTS))if spec[0]!=2 else 0)+sum(arrays.COUNTS)*8 for spec in arrays.expected_headers())
assert p['array_archive_uncompressed_bytes']==292432200
runner=(O/'window-runner.py').read_text()
stage=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='stage_bundle');lines=runner.splitlines(True);test=next(n for n in stage.body if isinstance(n,ast.If));lines[test.lineno-1:test.end_lineno]=['    if set(expected) != '+repr(set(local))+':\n        raise RuntimeError("unexpected stage inventory")\n'];runner=''.join(lines)
runner=replace_function(runner,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or type(info)is not dict or json.dumps(info,sort_keys=True,allow_nan=False)!=json.dumps(expected[name],sort_keys=True,allow_nan=False):raise RuntimeError("fixture identity differs")')
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope');a=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets));keys=set(ast.literal_eval(a.value));lines=runner.splitlines(True);lines[a.lineno-1:a.end_lineno]=['    expected='+repr({k:p[k]for k in sorted(keys)})+'\n'];runner=''.join(lines).replace('frozen original-Q8 output scope differs','frozen HC-up subwave scope differs')
# Check installed oracle/runtime code identities before creating any scope files.
needle='    before = precheck(p)\n';assert runner.count(needle)==1
runner=runner.replace(needle,'    for item in p["installed_files"]:\n        if sha_file(item["path"]) != item["sha256"]:raise RuntimeError("installed oracle/runtime code changed")\n'+needle,1)
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(read(O/'window-plan.json')['label'],label))
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
for q in H.glob('*.py'):compile(q.read_bytes(),str(q),'exec')
print(json.dumps(dict(prepared_only=True,GPU_used=False,numerical_objects_recompiled=False,raw_array_bytes=p['array_archive_uncompressed_bytes'],staged_files=len(local),predecessor_pending=p['predecessor_pending'])))
