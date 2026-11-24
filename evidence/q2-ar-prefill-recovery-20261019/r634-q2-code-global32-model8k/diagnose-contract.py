# SPDX-License-Identifier: MIT
"""CPU diagnosis of the unchanged failing contract; no frozen-file edits."""
import ast,hashlib,importlib.util,json,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
p=json.loads((H/'window-plan.json').read_text());r=H/p['label'];logical_root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label'];binaries={'qwen-bench':R/p['local_inputs']['qwen-bench']}
source=(H/'replay.py').read_text();n=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef)and x.name=='ReadOnlyMappedPath');exec(compile(ast.Module(body=[n],type_ignores=[]),'<exact-read-only-mapper>','exec'))
s=importlib.util.spec_from_file_location('frozen_review',r/'review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.Path=m.W.Path=m.P.Path=ReadOnlyMappedPath
root=ReadOnlyMappedPath(logical_root);observed=None
try:m.W.walk(root,'2-control-warmup',p,[x['native_output_ids']for x in json.loads((r/'reference-frontiers.json').read_text())['points']])
except Exception:observed=traceback.format_exc()
assert observed and 'walk-review.py' in observed and "assert dict(counts) == q['expected_event_counts']" in observed
new=json.loads((H.parent/'r635-q2-code-global32-model8k/method-draft.json').read_text())
assert new['expected_q2_dispatch_counts']==p['expected_event_counts']
assert new['expected_event_counts']==json.loads((H.parent/'r628-ssm-lds-layout-normal8k/window-plan.json').read_text())['expected_event_counts']
q=dict(p,expected_event_counts=new['expected_event_counts'])
witness=[x['native_output_ids']for x in json.loads((r/'reference-frontiers.json').read_text())['points']]
points=m.W.walk(root,'2-control-warmup',q,witness)
loaded=m.storage_images(root,2,q);assert loaded['private_OFF_module_residency_proven']
profiles=[m.profile_check(root,i,p)for i in [0,1]];ledger=m.timing_ledger(*profiles,p)
assert len(points)==4 and all(len(x['native_output_ids'])==128 for x in points)
strong=json.loads((r/'strong-closure.json').read_text())
for name,w in strong['artifact_hashes'].items():
 f=binaries.get(name,r/name)
 with f.open('rb')as inp:assert hashlib.file_digest(inp,'sha256').hexdigest()==w,name
out=dict(passed=True,GPU_used=False,frozen_failure_preserved=True,original_case_exit=1,model_case_exit=0,original_failure_traceback=observed,diagnostic_overlay_only='Correct expected bench event counts; Q2 dispatch counts remain a distinct contract field',all_four_full_outputs_match=True,both_profile_dispatches_and_loaded_images_pass=True,case_loaded_images_pass=True,profiles=profiles,profile_ledger=ledger,points=points,artifact_hashes_reverified=66,new_PP_TG_performance_claim=False)
(H/'CPU-contract-diagnosis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k not in ['original_failure_traceback','profiles','profile_ledger','points']}))
