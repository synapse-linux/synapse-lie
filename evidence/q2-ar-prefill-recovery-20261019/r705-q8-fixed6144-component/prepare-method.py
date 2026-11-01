# SPDX-License-Identifier: MIT
"""Specialize the retained bounded keeper scope; its lifecycle helpers stay exact."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r668-q8-paired-transport-component';P=E/'r702-ssm-group8-model256k'
LABEL='lie-q8-fixed6144-20261101-r705'
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def function(s,name):
 n=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name==name)
 return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,new):return s.replace(function(s,name),new.rstrip()+'\n')
def put(n,s):
 with(H/n).open('x')as f:f.write(s)
assert not(H/'method-draft.json').exists()
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']and not b['numerical_object_recompiled']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for pin in [b['binary'],b['object'],b['image']]:assert sha(R/pin['path'])==pin['sha256']
for name in ['launch-window.py','drive-window.py','replay.py','core-case.py']:(H/name).write_bytes((O/name).read_bytes())
local={'fixture-numerical':b['binary']['path'],'expected-numerical.hsaco':b['image']['path'],
 'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))}
for name in ['review-q8-fixed6144.py','review-q8-k-row-pairs.py','review-q8-fixed-k.py']:local[name]='tools/qualification/'+name
images={role:{k:b['image'][k]for k in ['bytes','sha256']}for role in ['parent','candidate']}
child=dict(schema='synapse-lie.q8-fixed6144-component.v1',performance_assessed=False,staged_sha256={},graph_symbols=b['graph_symbols'],loaded_images=images)
old=read(O/'window-plan.json');prior=read(P/'window-plan.json');p=copy.deepcopy(old)
for key in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope']:p.pop(key,None)
p.update(schema='synapse-lie.q8-fixed6144-window.v1',label=LABEL,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),method_only_draft=True,
 predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 predecessor_artifact_hashes=read(P/prior['label']/'strong-closure.json')['artifact_hashes'],
 boot_id=prior['boot_id'],registry_path=prior['registry_path'],model_path=prior['model_path'],model_assets=prior['model_assets'],
 local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 preflight_identities={'fixture-numerical':b['binary']['build_info']},child_plans={'numerical':child},
 child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
 loaded_images={'numerical':images},image_role_purpose={'numerical':'Exact R704 complete97function module;96current selected native functions remain byte/metadata exact.'},
 graph_symbols=b['graph_symbols'],expected_image_sha256={'expected-numerical.hsaco':b['image']['sha256']},
 array_archive_uncompressed_bytes=352483400,
 operation_contract=dict(full_output_pairs=45,encoded_operand_cases=21,independent_full_rows_FP64=53760,
  fixture_FP64_witnesses=84,timed_complete_arrays=48,graph_replays=3,captured_graphs=3,captured_nodes=8,captured_edges=5,
  actual_graph_argument_values=44,numerical_cases=18,invalid_bindings_refused=22,
  timing_pairs=8,predeclared_warmup_pairs=2,measured_pairs=6,calls_per_timing_arm=96,
  conditioning_graph_replays_per_arm=8,distinct_timing_weight_banks=3,original_model_inference=False),
 numerical_contract=dict(operator='q8-fixed6144',target='gfx1151',m=2560,k=6144,rows=1,native_threads=32,candidate_threads=32,
  original_Q8_0_weights=True,original_Q8_1_input=True,F32_output=True,new_quantization=False,
  exact_original_ordered_dot_scale_FMA_butterfly=True,explicit_ordinary_non_MTP_gate=True,
  numerical_object_recompiled=False,borrowed_origins=[1,16,128]),
 comparison_contract=dict(m=2560,k=6144,rows=1,rounds=8,predeclared_warmups=2,measured_pairs=6,
  calls_per_timing_arm=96,distinct_weight_banks=3,original_weight_bytes_per_bank=16711680,
  conditioning_graph_replays_per_arm=8,discard_slow_samples=False,minimum_gain_threshold=None,
  timing_scope='GPU events over32three-bank graph replays/96complete encoded Q8matvecs per arm;equal8graph conditioning. Original input quantization stays outside BOTH unchanged encoded-consumer boundaries. All outputs/guards written;copies/archive/oracle/graph construction excluded. Not modelPP/TG or physical-cache diagnosis.'),
 source_sha256=b['source_sha256']|{str((R/f).relative_to(R)):sha(R/f)for f in local.values()if (R/f).suffix=='.py'},
 build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
 hypothesis='Replace per-lane K6144 bound/EXEC retirement with24uniform groups over the exact reached shape. Original 768lane/group indices, two dot4, scale multiply, F32 FMA and native butterfly remain;all96native functions exact,private13VGPR/10SGPR/zeroLDS/zeroScratch. Static counts do not establish speed;no precision conversion or normal admission.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i)
f=f[:i]+'    if set(expected) != '+repr(set(local))+f[z:];s=replace(s,'stage_bundle',f)
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};i=f.index('    expected=');z=f.index('\n',i)
f=f[:i]+'    expected='+repr(expected)+f[z:];s=replace(s,'validate_scope',f)
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL).replace(old['registry_path'],p['registry_path']))
put('test-method.py',(O/'test-method.py').read_text().replace("OLD=H.parent/'r665-ssm-k32-loop-component'","OLD=H.parent/'r668-q8-paired-transport-component'"))
put('test-freeze.py',(O/'test-freeze.py').read_text())
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r665-ssm-k32-loop-component'","P = H.parent / 'r702-ssm-group8-model256k'")
closed=function((P/'freeze-plan.py').read_text(),'closed_predecessor')
freeze=replace(freeze,'closed_predecessor',closed)
put('freeze-plan.py',freeze)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),raw_archive_bytes=p['array_archive_uncompressed_bytes'])))
