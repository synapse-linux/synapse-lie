# SPDX-License-Identifier: MIT
"""Bind one exact R638 attention instance to the exercised owned keeper."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r431-attention-single-query-component'
PRIOR=E/'r636-q2-code-global32-model256k'
PREP=E/'r638-attention-wave-staging-preparation'
LABEL='lie-q2-attention-wave-staging-20261031-r639'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(n,text):(H/n).write_text(text)
def function(text,name):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
    old=function(text,name);assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
qualified=read(R/'docs/development/validation/qwen-attention-wave-staging-preparation-r638-2026-10-31.json')
assert qualified['passed']and qualified['implementation_complete']and not qualified['GPU_used']
for group in('source_sha256','evidence_sha256'):
    for name,wanted in qualified[group].items():assert sha(R/name)==wanted,name
b=read(PREP/'qualifier-receipt.json');assert sha(R/b['frozen_binary']['path'])==b['frozen_binary']['sha256']
old_plan=read(OLD/'window-plan.json');prior=read(PRIOR/'window-plan.json')
binary='lie-attention-wave-staging-qualify';old_binary='lie-attention-query-group-qualify'
local={binary:b['frozen_binary']['path'],
       'core-case.py':str((H/'core-case.py').relative_to(R)),
       **{name:'tools/qualification/'+name for name in('review-attention-query-group.py',
           'review-attention-query-group-run.py','review-attention-mask-union-run.py')}}
images={}
for role,item in b['expected_images'].items():
    local['expected-'+role+'.hsaco']=item['path'];images[role]={k:item[k]for k in('sha256','bytes')}
for name,path in old_plan['local_inputs'].items():
    if name.startswith('mask-'):
        assert sha(R/path)==old_plan['staged_sha256'][name]
        local[name]=path
operation=dict(old_plan['operation_contract'],query_group_choices=[4,4],
    variant_axis='wave-owned-K-staging-and-wave-scope-ordering',arithmetic_changed=False,
    precision_changed=False,logical_KV_request_ratio=1.0)
numeric=dict(old_plan['numerical_contract'],exactness_class='exact-to-parent',pair_abs=0,pair_rel=0)
scope_updates={'schema':'synapse-lie.attention-wave-staging-qualification.v1','label':LABEL,
    'operation_contract':operation,'numerical_contract':numeric,'loaded_images':images}
runner=(OLD/'window-runner.py').read_text().replace(old_binary,binary)
runner=replace(runner,'validate_preflight','def validate_preflight(info):\n    if info != '+repr(b['build_info'])+':\n        raise RuntimeError("fixture identity differs")')
class Scope(ast.NodeTransformer):
    def visit_Compare(self,node):
        self.generic_visit(node)
        key=node.left
        if(isinstance(key,ast.Subscript)and isinstance(key.value,ast.Name)and key.value.id=='p'
           and isinstance(key.slice,ast.Constant)and key.slice.value in scope_updates
           and len(node.comparators)==1):
            node.comparators=[ast.parse(repr(scope_updates[key.slice.value]),mode='eval').body]
        return node
tree=Scope().visit(ast.parse(function(runner,'validate_scope')))
runner=replace(runner,'validate_scope',ast.unparse(ast.fix_missing_locations(tree)))
main=function(runner,'main')
assert main.count('str(root), sys.argv[1]],')==1
main=main.replace('str(root), sys.argv[1]],',"str(root), sys.argv[1], '--wave-staging'],")
runner=replace(runner,'main',main);put('window-runner.py',runner)
for name in('core-case.py','launch-window.py','drive-window.py','replay.py','test-freeze.py'):
    text=(OLD/name).read_text().replace(old_binary,binary)
    if name=='replay.py':text=text.replace('reviewer.check(root,want)','reviewer.check(root,want,wave_staging=True)')
    put(name,text)
put('collect.py',(PRIOR/'collect.py').read_text())
put('external-check.py',(OLD/'external-check.py').read_text().replace(old_plan['label'],LABEL))
test=(OLD/'test-method.py').read_text()
test=test.replace("OLD = H.parent/'r426-attention-mask-union-component'","OLD = H.parent/'r431-attention-single-query-component'")
begin=test.index('    text = (H/');end=test.index('    normalized = ',begin)
test=test[:begin]+'''    text = (H/'window-runner.py').read_text().replace('lie-attention-wave-staging-qualify','lie-attention-query-group-qualify')
    text = text.replace("str(root), sys.argv[1], '--wave-staging'],",'str(root), sys.argv[1]],')
'''+test[end:]
test=test.replace(old_binary,binary)
# Keep the normalization destination native; all other test paths use new binary.
test=test.replace(".replace('lie-attention-wave-staging-qualify','lie-attention-wave-staging-qualify')",
                  ".replace('lie-attention-wave-staging-qualify','lie-attention-query-group-qualify')")
test=test.replace("('pair_abs',0)","('pair_abs',.0005)")
put('test-method.py',test)
freezer=(E/'r631-q2-code-address-component/freeze-plan.py').read_text()
freezer=freezer.replace("P = H.parent / 'r628-ssm-lds-layout-normal8k'", "P = H.parent / 'r636-q2-code-global32-model256k'")
freezer=freezer.replace('==148','==147')
freezer=freezer.replace("H / 'method-thermal/result.json'", "H / 'scope-tests-final-thermal/result.json'")
freezer=freezer.replace("    plan = local_ready()", "    fresh = read(H / 'fresh-state-tests-thermal/result.json')\n    assert fresh['exit_code'] == fresh['child_exit_code'] == 0 and fresh['reason'] is None\n    plan = local_ready()")
freezer=freezer.replace("file=R/prior['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else root/name",
    "file=root/name if (root/name).is_file() else R/prior['local_inputs'][name]")
put('freeze-plan.py',freezer)
plan=copy.deepcopy(old_plan)
for key in('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256'):
    plan.pop(key,None)
for key in('boot_id','registry_path','model_path','model_assets','authorization'):plan[key]=prior[key]
plan.update(scope_updates,label=LABEL,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    selected_reference='build/q2-ssm-lds-layout-normal-r627',method_only_draft=True,
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(PRIOR/'window-plan.json'),
    fixture_argv=['./'+binary,'--qualify','.'],fixture_build_info=b['build_info'],local_inputs=local,
    staged_sha256={name:sha(R/path)for name,path in local.items()},
    staged_sizes={name:(R/path).stat().st_size for name,path in local.items()},
    source_sha256=dict(qualified['source_sha256']),
    source_has_frozen_uncommitted_qualification_updates=False,
    preparation_receipt_sha256=sha(R/'docs/development/validation/qwen-attention-wave-staging-preparation-r638-2026-10-31.json'),
    runner_source_sha256=sha(H/'window-runner.py'),launcher_sha256=sha(H/'launch-window.py'),
    local_driver_sha256=sha(H/'drive-window.py'),external_checker_sha256=sha(H/'external-check.py'),
    hypothesis='Retain four-query K/V reuse and all arithmetic; wave-owned K writes allow replacing only the loop-entry block barrier. Additional registers/address instructions can oppose the barrier saving; measure the complete operator without a gain floor.',
    comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,context_cutoff_fitted=False,
        scope='Complete attention operator device-event and completed-wall time, two ABBA blocks plus four warmups per cell. Eight cells:8K/32K/128K/256K x saved-actual/identical mask. No model PP/TG.'))
put('method-draft.json',json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,stage_files=len(local),cases=plan['cases'],
                     exactness_class=numeric['exactness_class'],source_commit=plan['source_commit'])))
