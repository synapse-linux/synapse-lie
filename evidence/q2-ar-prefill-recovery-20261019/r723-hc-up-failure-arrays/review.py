# SPDX-License-Identifier: MIT
"""Strict CLI wrapper around the complete saved HC-up numerical reviewer."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path

def check(root,want):
 root=Path(root);raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==want
 p=json.loads(raw);assert p['schema']=='synapse-lie.hc-up-subwave-window.v1'and p['cases']==['numerical']and p['model_inference']is False
 for name,digest in p['staged_sha256'].items():
  with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
 raw=(root/'numerical/plan.json').read_bytes();assert raw==(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
 assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
 spec=importlib.util.spec_from_file_location('complete_hcu_reader',root/'review-hc-up-subwave.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
 q=reader.check(root/'numerical',p['child_plan_sha256']['numerical'])
 assert q['passed']and q['full_output_pairs']==263 and q['encoded_operand_cases']==39
 assert q['FP64_rows_by_destination']==[99840,1480,215040]and q['timed_complete_arrays']==1344
 assert q['graph_contract']==dict(graphs=3,nodes=34,edges=31,explicit_arguments=238)
 assert len(q['timing']['all_pairs'])==14 and q['timing']['measured_pairs']==12
 return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,full_output_pairs=263,
  FP64_rows_by_destination=q['FP64_rows_by_destination'],changed_input_graph_replays=3,case_results=dict(numerical=q),
  model_inference=False,model_performance_assessed=False,quality_assessed=False,operator_performance_assessed=True,normal_default_changed=False)

if __name__=='__main__':
 root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:out.update(check(root,want))
 except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
 raise SystemExit(0 if out['passed']else 1)
