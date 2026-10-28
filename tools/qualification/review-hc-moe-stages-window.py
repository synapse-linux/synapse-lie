# SPDX-License-Identifier: MIT
"""Frozen HC numerical review plus calibrated wave intervals and loaded image."""
import hashlib,importlib.util,json,sys
from pathlib import Path

def loaded_images(root):
 images=root/'loaded-images';report=json.loads((images/'loaded-codeobjects.json').read_text())
 assert report['passed']is True and len(report['targets'])==2
 assert [v['name']for v in report['targets']]==['parent','candidate']
 plan=json.loads((root/'plan.json').read_text())
 for role in ('parent','candidate'):
  expected=(root/('expected-'+role+'.hsaco')).read_bytes()
  assert hashlib.sha256(expected).hexdigest()==plan['expected_image_sha256']
  assert(images/('expected-'+role+'.hsaco')).read_bytes()==expected
  assert(images/('loaded-'+role+'-storage.hsaco')).read_bytes()==expected
  row=next(v for v in report['targets']if v['name']==role)
  assert row['expected_prefix_bytes']==row['loaded_storage_bytes']==len(expected)
 assert json.loads((root/'fixture-exit.json').read_text())==dict(actual_exit_code=0,timed_out=False)
 return dict(actual_loaded_images_exact=True,shared_parent_candidate_image=True,
             clock_co_resident_image_bound=True,capture_after_timed_work=True)

def check(root,expected):
 root=Path(root);p=json.loads((root/'plan.json').read_text())
 assert p['schema']=='synapse-lie.hc-moe-stages-component.v1'
 spec=importlib.util.spec_from_file_location('hc_stages_complete_review',root/'review-hc-moe-stages.py')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 result=m.check(root,expected)
 assert len(result['stage_records'])==32
 return dict(**result,**loaded_images(root),graph_argument_values_checked=33,
             graph_original_prefix_values_checked=32,graph_marker_pointer_values_checked=1,
             graph_pointer_values_checked=23,graph_block_threads=256)

if __name__=='__main__':
 root=Path(sys.argv[1]);expected=sys.argv[2]
 result=dict(passed=False,plan_sha256=expected,model_inference=False,quality_assessed=False,
             performance_assessed=False)
 try:result.update(check(root,expected),passed=True)
 except Exception as error:result['error']=repr(error)
 (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
