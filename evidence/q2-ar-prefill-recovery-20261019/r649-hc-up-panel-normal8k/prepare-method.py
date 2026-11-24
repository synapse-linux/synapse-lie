# SPDX-License-Identifier: MIT
"""Bind the exercised HC model protocol to two real normal product builds."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r646-hc-up-panel-model8k'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replace_function(text, name, body):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = text.splitlines(True)
    return ''.join(lines[:node.lineno - 1]) + body.rstrip() + '\n' + ''.join(lines[node.end_lineno:])


assert not (H / 'method-draft.json').exists()
capture = read(H / 'capture-build-receipt.json')
normal = read(E / 'r648-hc-up-panel-normal-preparation/build-receipt.json')
verified = read(E / 'r648-hc-up-panel-normal-preparation/preparation-verification.json')
assert capture['passed'] and normal['passed'] and verified['passed']
for name, digest in verified['source_sha256'].items():
    assert sha(R / name) == digest, name
for pin in [capture['control'], capture['candidate'], *normal['binaries'].values(), *normal['archives'].values()]:
    assert sha(R / pin['path']) == pin['sha256']
old = read(O / 'window-plan.json')
p = json.loads(json.dumps(old))
label = 'lie-hc-up-panel-normal8k-20261031-r649'
schema = 'synapse-lie.hc-up-panel-normal8k.v1'
specs = p['case_specs']
for spec in specs:
    spec['binary'] = 'qwen-candidate' if spec['candidate'] else 'qwen-control'
for name in ['core-case.py', 'walk-review.py', 'storage-inspect.py', 'window_progress.py',
             'created-storage.json', 'reference-frontiers.json', 'window-runner.py', 'review.py',
             'profile-review.py', 'launch-window.py', 'drive-window.py', 'collect.py', 'replay.py', 'external-check.py']:
    text = (O / name).read_text().replace(old['label'], label).replace(old['schema'], schema)
    if name == 'core-case.py':
        line = " env['LIE_DIAG_HC_UP_PANEL']='1'if spec['candidate']else'prepared-native'\n"
        assert text.count(line) == 1
        text = text.replace(line, '')
        text = text.replace('same_binary=True', 'same_binary=False')
    if name == 'review.py':
        text = replace_function(text, 'expected_specs', 'def expected_specs():\n return ' + repr(specs))
        line = "LIE_DIAG_HC_UP_PANEL='1'if s['candidate']else'prepared-native',"
        assert text.count(line) == 1
        text = text.replace(line, '').replace("v['same_binary']is True", "v['same_binary']is False")
        text = text.replace("'LIE_DIAG_HC_REGISTER_EVEN']", "'LIE_DIAG_HC_REGISTER_EVEN','LIE_DIAG_HC_UP_PANEL']")
        text = text.replace(" roles=['parent','candidate','carry']", " roles=p['loaded_image_scope_by_arm']['ON'if spec['candidate']else'OFF']")
        text = text.replace(" for role in ['parent','candidate','carry']:", " for role in roles:")
        text = text.replace(" hc=hc_preparation(r,stem,spec,p)", " if 'carry'not in roles:assert not(image/'expected-carry.hsaco').exists()and not(image/'loaded-carry-storage.hsaco').exists()\n hc=hc_preparation(r,stem,spec,p)")
        text = text.replace(" assert p['loaded_image_scope_by_arm']=={'OFF':['parent','candidate','carry'],'ON':['parent','candidate','carry']}",
                            " assert p['loaded_image_scope_by_arm']=={'OFF':['parent','candidate'],'ON':['parent','candidate','carry']}")
        text = replace_function(text, 'hc_preparation', '''def hc_preparation(r,stem,spec,p):
 rows=[json.loads(line.removeprefix('LIE_HC_UP_PANEL_MODEL '))for line in(r/(stem+'.log')).read_text().splitlines()if line.startswith('LIE_HC_UP_PANEL_MODEL ')]
 inventory=json.loads((r/(stem+'-hc-inventory.json')).read_text())
 assert inventory==json.loads((r/'expected-hc-inventory.json').read_text())==p['expected_hc_inventory']
 assert inventory['actual_source_slots']==96 and inventory['mirror_bytes']==629145600
 if not spec['candidate']:
  assert rows==[],'Normal R627 must not contain an HC mirror preparation hook'
  return dict(actual_source_inventory=inventory,model_preparation=None,HC_mirror_bytes=0,HC_pack_calls=0,
   model_load_latency_assessed=False)
 assert len(rows)==1 and rows[0]['state']=='ready','Automatic HC mirrors not prepared'
 q=rows[0];assert q['consumer']=='panel'
 assert q['slots']==q['pack_calls']==96 and q['mirror_bytes']==629145600
 assert q['preparation_time_valid']is True and type(q['preparation_ns'])is int and q['preparation_ns']>0
 for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:
  assert type(q[k])is int and q[k]>0
 assert type(q['deferred_scratch_bytes'])is int and q['deferred_scratch_bytes']>=0
 return dict(actual_source_inventory=inventory,model_preparation=q,HC_mirror_bytes=629145600,HC_pack_calls=96,
  model_load_latency_assessed=False)
''')
        text = text.replace("p['candidate_is_normal_default']is False", "p['candidate_is_normal_default']is True")
        start = text.index(" assert b['binary_sha256']==")
        end = text.index(" profiles=[", start)
        text = text[:start] + ''' assert b['binary_sha256_by_arm']=={'OFF':p['control_binary_sha256'],'ON':p['candidate_binary_sha256']}
 assert p['staged_sha256']['qwen-control']==p['control_binary_sha256']
 assert p['staged_sha256']['qwen-candidate']==p['candidate_binary_sha256']
 assert not b['new_precision_narrowing'] and not b['new_quantization']
 assert p['same_binary']is False and p['same_executable_path']is False and p['normal_default_changed']is False
 assert p['variant_environment_by_arm']=={'OFF':None,'ON':None} and p['profile_depths']==[8192]
 for k in ['native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_image']:assert p[k]==b[k]
''' + text[end:]
        text = text.replace("preparations=[x['policy']['hc_preparation']['model_preparation']for x in profiles+runs]",
                            "preparations=[x['policy']['hc_preparation']['model_preparation']for x in profiles+runs if x['candidate']]")
        text = text.replace('private_OFF_module_residency_proven=True', 'private_OFF_module_residency_proven=False')
    if name == 'profile-review.py':
        text = text.replace("assert len(preparation)==plan['expected_hc_dispatch_counts']['packs_per_model']==96",
                            "assert len(preparation)==(96 if candidate else 0)\n    assert plan['expected_hc_dispatch_counts']['packs_per_model']=={'OFF':0,'ON':96}")
    if name == 'collect.py':
        text = text.replace("'--exclude=qwen-bench','--exclude=qwen-rebuilt','--exclude=qwen-candidate'",
                            "'--exclude=qwen-bench','--exclude=qwen-rebuilt','--exclude=qwen-control','--exclude=qwen-candidate'")
        text = text.replace("name in ('qwen-bench',)", "name in ('qwen-control','qwen-candidate')")
    if name == 'replay.py':
        text = text.replace("for n in ['qwen-bench']", "for n in ['qwen-control','qwen-candidate']")
        text = text.replace("name in ('qwen-bench',)", "name in ('qwen-control','qwen-candidate')")
        text = text.replace("name=='qwen-bench'", "name in ('qwen-control','qwen-candidate')")
    (H / name).write_text(text)
(H / 'hc-inventory.py').write_bytes((O / 'hc-inventory.py').read_bytes())
native_images = {}
qualified = read(E / 'r645-hc-up-panel-model-integration/linked-model-receipt.json')
for role, source in [('native-deferred', 'retained-native-deferred'), ('native-view', 'retained-native-view'),
                     ('panel-deferred', 'deferred'), ('panel-view', 'view'), ('pack', 'pack')]:
    candidates = [p for p in (E / 'r645-hc-up-panel-model-integration' / (source + '-complete-images')).glob('*.hsaco')
                  if sha(p) == qualified['image_inputs'][source]]
    assert len(candidates) == 1, (role, source)
    native_images[role] = candidates[0]
image = {name: dict(bytes=file.stat().st_size, sha256=sha(file)) for name, file in native_images.items()}
for key in ['control_is_saved_selected_R584', 'prior_unstarted_method', 'predecessor',
            'previous_registry_event', 'previous_registry_sha256', 'method_checks_sha256', 'analysis_source_sha256']:
    p.pop(key, None)
p.update(label=label, schema=schema, method_only_draft=True,
    hypothesis='Deliver the qualified lossless original-F16 HC panel automatically through the shared normal C17 owner, compared with the saved normal R627 product; no diagnostic feature override.',
    isolation='Two normal product executables, R627 control and R648 automatic panel. Same original corpus, C1 AR/noMTP,PP2048/chunk2048/TG128,2K-8K,capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto. Two8K/TG1diagnostic profiles,two full8Kprocess warmups,four ABBAwalks. Control has0HCmirrors/packs;candidate600MiB/96packs before inference;one-time cost disclosed. All selected full images/outputs/other geometry checked.',
    same_binary=False, same_executable_path=False, candidate_is_normal_default=True,
    control_is_saved_selected_R627=True, normal_artifact_selection_pending=True,
    expected_image=image, image_role_meanings=dict(parent='complete deferred HC image selected by this arm',
       candidate='complete normalized-view image selected by this arm', carry='candidate-only raw integer packer image'),
    control_binary_sha256=capture['control']['sha256'], candidate_binary_sha256=capture['candidate']['sha256'],
    control_hip_fatbin_sha256=capture['control_hip_fatbin_sha256'], hip_fatbin_sha256=capture['candidate_hip_fatbin_sha256'],
    build_receipt_sha256=sha(E / 'r648-hc-up-panel-normal-preparation/build-receipt.json'),
    base_preparation_receipt=str((E / 'r648-hc-up-panel-normal-preparation/build-receipt.json').relative_to(R)),
    base_preparation_receipt_sha256=sha(E / 'r648-hc-up-panel-normal-preparation/build-receipt.json'),
    base_acceptance_receipt='docs/development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json',
    component_verification_sha256=sha(E / 'r644-hc-up-panel-component/result.json'),
    loaded_module_audit_sha256=sha(H / 'capture-build-receipt.json'),
    binary_source_sha256_at_build=verified['source_sha256'],
    source_sha256=dict(verified['source_sha256'], **capture['source_sha256']),
    current_source_sha256=verified['source_sha256'],
    variant_environment_by_arm={'OFF':None, 'ON':None},
    expected_hc_dispatch_counts=dict(deferred_per_chunk=46, view_per_chunk=48, chunks_per_profile=4,
        packs_per_model={'OFF':0,'ON':96}),
    loaded_image_sources_by_arm={'OFF':{'parent':'native-deferred','candidate':'native-view'},
       'ON':{'parent':'panel-deferred','candidate':'panel-view','carry':'pack'}},
    loaded_image_scope_by_arm={'OFF':['parent','candidate'],'ON':['parent','candidate','carry']},
    loaded_module_audit_scope='Exact normal36/37static image inventories;two complete native HC images required in control and three panel/packer images in candidate;not a complete live-module inventory claim.',
    selector='Automatic shared C17 normal model selection. Original F16/source/target/headroom and ordinary2048-row phase guards;no allocation/pack/query in forward. Generic/decode/MTP/vision fallback retained.',
    full256K_comparison_reused_from='R647 complete128contexts/768samples;exact same HC numerical bodies/owner. This fresh actual normal-delivery scope measures2K-8K only,not a new normal256Kcurve.',
    qualification=dict(preparation='R6487CPU/sanitizer tests,10CMakecases,5actual host compiles,three productlinks,full current source regeneration;37exactGPUimages;only post-measurementcapturewrapper relinked.',
       numerics='R644complete arrays/FP64/graphs and R646/R647original-model full outputs qualified;fresh normal full128IDstreams at each frontier and profile output checked,not task quality.',
       launch='Control0HCpacks and376native consumers/profile;candidate96GPU packs before firstembed then376panel consumers/profile. Zero target calls in ordinarydecode;all other geometry/counts equal.'),
    predecessor_pending='lie-hc-up-panel-model256k-20261031-r647',
    predecessor_pending_plan_sha256=sha(E / 'r647-hc-up-panel-model256k/window-plan.json'),
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    private_OFF_module_residency_proven=False, complete_loaded_module_inventory_proven=False,
    loaded_image_sources_unchanged_from_R646=False, normal_default_changed=False,
    expected_hc_inventory=read(O / 'expected-hc-inventory.json'),
    whole_seconds=2400, review_seconds=300)
(H / 'expected-hc-inventory.json').write_text(json.dumps(p['expected_hc_inventory'],indent=2)+'\n')
(H / 'binding.json').write_text(json.dumps(dict(passed=True, shared_frontends=True, C17_phase_owner=True,
    accepted_full_GPU_images_exact=True, actual_host_call_chain_built=True,
    build_receipt_sha256=p['build_receipt_sha256'],
    binary_sha256_by_arm={'OFF':p['control_binary_sha256'],'ON':p['candidate_binary_sha256']},
    new_precision_narrowing=False,new_quantization=False,
    **{k:p[k]for k in ['native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_image']}),indent=2)+'\n')
inputs = {name:str((H/name).relative_to(R))for name in ['core-case.py','walk-review.py','review.py','profile-review.py',
    'storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json',
    'hc-inventory.py','expected-hc-inventory.json']}
inputs.update({'qwen-control':capture['control']['path'], 'qwen-candidate':capture['candidate']['path'],
    'tokens.json':old['local_inputs']['tokens.json']})
for role, file in native_images.items():
    inputs['expected-' + role + '.hsaco'] = str(file.relative_to(R))
p.update(local_inputs=inputs, staged_sha256={n:sha(R/f)for n,f in inputs.items()},
    staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()})
p['expected_build_info'] = {name:old['expected_build_info'][name]for name in ['qwen-control','qwen-candidate']}
assert read(H / 'masked-capture.log') == p['expected_build_info']['qwen-candidate']
# Only the inventory, strict scope, exact case list and the preflight binary
# path change. Keep retirement/thermal/process-group and main ownership flow.
text = (H / 'window-runner.py').read_text()
text = replace_function(text, 'expected_specs', 'def expected_specs():\n return ' + repr(specs))
tree = ast.parse(text)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
assign = next(n for n in node.body if isinstance(n, ast.Assign) and any(getattr(t,'id','') == 'fixed' for t in n.targets))
keys = set(ast.literal_eval(assign.value)) | {'control_is_saved_selected_R627','normal_artifact_selection_pending','full256K_comparison_reused_from'}
keys -= {'control_is_saved_selected_R584'}
lines = text.splitlines(True)
lines[assign.lineno - 1:assign.end_lineno] = ['    fixed = ' + repr({k:p[k]for k in sorted(keys)if k in p}) + '\n']
text = ''.join(lines)
old_names = repr(ast.literal_eval(next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Assign) and any(getattr(t,'id','') == 'names' for t in n.targets)).value))
tree = ast.parse(text)
replacements = []
for func in [n for n in tree.body if isinstance(n,ast.FunctionDef)]:
    if func.name == 'validate_scope':
        n = next(n for n in func.body if isinstance(n,ast.Assign) and any(getattr(t,'id','') == 'names' for t in n.targets))
        replacements.append((n.lineno,n.end_lineno,'    names = ' + repr(set(inputs)) + '\n'))
    if func.name == 'stage_bundle':
        n = next(n for n in func.body if isinstance(n,ast.If))
        replacements.append((n.lineno,n.lineno,'    if set(expected) != ' + repr(set(inputs)) + ':\n'))
lines = text.splitlines(True)
for start, end, replacement in sorted(replacements,reverse=True):
    lines[start - 1:end] = [replacement]
text = ''.join(lines)
text = text.replace("[('qwen-bench','control_binary_sha256')]", "[('qwen-control','control_binary_sha256'),('qwen-candidate','candidate_binary_sha256')]")
text = text.replace("for role in ['parent','candidate','carry']:", "for role in p['expected_image']:")
text = text.replace("[str(root / 'qwen-bench'), '--suite'", "[str(root / name), '--suite'")
(H / 'window-runner.py').write_text(text)
for key, name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                  ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:
    p[key] = sha(H/name)
(H / 'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,same_binary=False,normal_builds=True,
    cases=p['cases'],candidate_no_environment_override=True)))
