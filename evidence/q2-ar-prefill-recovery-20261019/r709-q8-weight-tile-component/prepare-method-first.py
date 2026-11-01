# SPDX-License-Identifier: MIT
"""Specialize the retained bounded keeper scope; its lifecycle helpers stay exact."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r707-hc-down-rowpair-component';P=O
LABEL='lie-q8-weight-tile-20261101-r709'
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
for name in ['launch-window.py','drive-window.py','replay.py']:(H/name).write_bytes((O/name).read_bytes())
core=(O/'core-case.py').read_text().replace('images=case\n','images=case/\"loaded-images\";images.mkdir()\n');(H/'core-case.py').write_text(core)
local={'fixture-numerical':b['binary']['path'],'expected-numerical.hsaco':b['image']['path'],
 'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))}
for name in ['review-q8-weight-tile.py']:local[name]='tools/qualification/'+name
images={role:{k:b['image'][k]for k in ['bytes','sha256']}for role in ['parent','candidate']}
RAW_BYTES=111*64+8
for blocks in [1,7,8,9,255,256,257,65536]: RAW_BYTES+=(blocks+32)*34+((blocks+7)//8)*272+128
for m in [16384]*5+[13312]*5+[16384]*3+[16384]*3+[13312]*3: RAW_BYTES+=(m*80+32)*34+112*36+m*80*34+128+2*16416*4
RAW_BYTES+=84*2*16416*4
child=dict(schema='synapse-lie.q8-weight-tile-component.v1',performance_assessed=False,staged_sha256={},graph_symbols=b['graph_symbols'],loaded_images=images)
old=read(O/'window-plan.json');prior=read(P/'window-plan.json');p=copy.deepcopy(old)
for key in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope']:p.pop(key,None)
p.update(schema='synapse-lie.q8-weight-tile-window.v1',label=LABEL,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),method_only_draft=True,
 predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 predecessor_artifact_hashes=read(P/prior['label']/'strong-closure.json')['artifact_hashes'],
 boot_id=prior['boot_id'],registry_path=prior['registry_path'],model_path=prior['model_path'],model_assets=prior['model_assets'],
 local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 preflight_identities={'fixture-numerical':b['binary']['build_info']},child_plans={'numerical':child},
 child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
 loaded_images={'numerical':images},image_role_purpose={'numerical':'Exact R706 complete33function module;32 selected native functions remain byte/metadata exact.'},
 graph_symbols=b['graph_symbols'],expected_image_sha256={'expected-numerical.hsaco':b['image']['sha256']},
 array_archive_uncompressed_bytes=RAW_BYTES,
 operation_contract=dict(full_output_pairs=103,encoded_operand_cases=19,independent_full_rows_FP64=286720,
  fixture_FP64_witnesses=76,timed_complete_arrays=168,graph_replays=3,captured_graphs=5,captured_nodes=14,captured_edges=9,
  actual_graph_argument_values=42,numerical_cases=13,packing_cases=8,invalid_bindings_refused=8,
  timing_pairs_per_shape=14,predeclared_warmup_pairs=2,measured_pairs_per_shape=12,calls_per_timing_arm=96,
  conditioning_graph_replays_per_arm=128,distinct_timing_weight_banks_per_shape=3,original_model_inference=False),
 numerical_contract=dict(operator='q8-weight-eight-block-tiles',target='gfx1151',m=[16384,13312],k=2560,rows=1,
  native_threads=64,candidate_threads=64,original_Q8_0_codes=True,original_half_scale_bits=True,
  new_quantization=False,new_precision_narrowing=False,exact_original_products_FMA_and_wave_reduction=True,
  explicit_ordinary_non_MTP_gate=True,numerical_object_recompiled=False),
 comparison_contract=dict(m=[16384,13312],k=2560,rows=1,rounds_per_shape=14,predeclared_warmups=2,measured_pairs=12,
  calls_per_timing_arm=96,distinct_weight_banks_per_shape=3,conditioning_graph_replays_per_arm=128,
  discard_slow_samples=False,minimum_gain_threshold=None,packing_cost_separate=True,
  timing_scope='GPU events over32three-bank graph replays/96complete Q8-weight Q8-input F32-output matvecs per arm;equal128graph conditioning. Separate reached shapes, all slow samples. Packing,copies,archive,oracle and graph construction excluded. Not modelPP/TG or physical-cache/clock cause.'),
 source_sha256=b['source_sha256']|{str((R/f).relative_to(R)):sha(R/f)for f in local.values()if (R/f).suffix=='.py'},
 build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
 image_role_purpose={'numerical':'Exact R708 complete98function module;96 selected native functions/metadata exact, plus lossless pack and consumer.'},
 hypothesis='Original-Q8 codes and scale bits are losslessly reordered into eight-block272-byte tiles. Same two-wave input/product/FMA/reduction/LDS/barrier and original storage width; no scale conversion, model mutation or prefill change. Packing is byte-verified and separately timed. Each reached shape judged separately; no expected speedup or automatic default claim.')

s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i)
f=f[:i]+'    if set(expected) != '+repr(set(local))+f[z:];s=replace(s,'stage_bundle',f)
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};i=f.index('    expected=');z=f.index('\n',i)
f=f[:i]+'    expected='+repr(expected)+f[z:];s=replace(s,'validate_scope',f)
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL).replace(old['registry_path'],p['registry_path']))
put('test-method.py',(O/'test-method.py').read_text().replace("OLD=H.parent/'r668-q8-paired-transport-component'","OLD=H.parent/'r707-hc-down-rowpair-component'"))
put('test-freeze.py',(O/'test-freeze.py').read_text())
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r705-q8-fixed6144-component'","P = H.parent / 'r707-hc-down-rowpair-component'")
closed=function((P/'freeze-plan.py').read_text(),'closed_predecessor')
freeze=replace(freeze,'closed_predecessor',closed)
freeze=freeze.replace("reader['negative_controls']==32","reader['negative_controls']>=100").replace("reader-tests-thermal/result.json","reader-tests-r2-thermal/result.json")
put('freeze-plan.py',freeze)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),raw_archive_bytes=p['array_archive_uncompressed_bytes'])))
