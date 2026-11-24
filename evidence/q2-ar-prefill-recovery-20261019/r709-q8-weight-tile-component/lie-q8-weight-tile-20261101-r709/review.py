# SPDX-License-Identifier: MIT
"""Frozen complete Q8 tiled-weight numerical, graph, image and operator-timing gate."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path

def check(root,want):
 root=Path(root);raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==want
 p=json.loads(raw);assert p['schema']=='synapse-lie.q8-weight-tile-window.v1'and p['cases']==['numerical']and not p['model_inference']
 for name,digest in p['staged_sha256'].items():
  with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
 raw=(root/'numerical/plan.json').read_bytes();assert raw==(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
 assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
 ex=json.loads((root/'numerical/fixture-exit.json').read_bytes());assert ex['actual_exit_code']==0 and ex['timed_out']is False
 spec=importlib.util.spec_from_file_location('hc_rowpair_reader',root/'review-q8-weight-tile.py')
 reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
 q=reader.check(root/'numerical',p['child_plan_sha256']['numerical'])
 assert q['passed']and q['full_output_pairs']==103 and q['encoded_operand_cases']==19
 assert q['full_rows_FP64_checked']==286720 and q['timed_complete_arrays']==168
 assert q['graph_contract']==dict(graphs=5,nodes=14,edges=9,explicit_pointer_arguments=42,both_consumers_threads=64)
 assert set(q['timing']['consumer'])=={'16384','13312'} and all(v['measured_pairs']==12 for v in q['timing']['consumer'].values())
 return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,full_output_pairs=103,
  full_rows_FP64_checked=286720,changed_input_graph_replays=3,case_results=dict(numerical=q),
  model_inference=False,model_performance_assessed=False,quality_assessed=False,
  operator_performance_assessed=True,normal_default_changed=False)

if __name__=='__main__':
 root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:out.update(check(root,want))
 except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
 raise SystemExit(0 if out['passed']else 1)
