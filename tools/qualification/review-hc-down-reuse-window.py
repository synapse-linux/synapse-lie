# SPDX-License-Identifier: MIT
"""Three sealed complete original-format comparisons and actual loaded images."""
import hashlib,importlib.util,json,sys
from pathlib import Path
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(root,expected):
 root=Path(root);assert sha(root/'plan.json')==expected
 p=json.loads((root/'plan.json').read_text());assert p['schema']=='synapse-lie.hc-down-reuse-window.v1'
 assert p['cases']==['selected-reuse','matched-reuse','selected-matched']
 spec=importlib.util.spec_from_file_location('hc_reuse_arrays',root/'review-hc-down-reuse.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 components={};archives={}
 for index,s in enumerate(p['component_specs'],1):
  assert s['comparison_id']==index and s['case']==p['cases'][index-1]
  r=root/s['directory'];assert sha(r/'plan.json')==s['plan_sha256']
  child=json.loads((r/'plan.json').read_text());assert child['comparison_id']==index
  assert child['variant_pair']==list(m.PAIRS[index])and child['function_symbols']==s['function_symbols']
  for name,want in child['staged_sha256'].items():assert sha(r/name)==want,name
  assert json.loads((r/'fixture-exit.json').read_text())['actual_exit_code']==0
  assert json.loads((r/'fixture-exit.json').read_text())['timed_out']is False
  result=m.check(r,s['plan_sha256'])
  images=r/'loaded-images';capture=json.loads((images/'loaded-codeobjects.json').read_text())
  assert capture['passed']and [x['name']for x in capture['targets']]==['parent','candidate']
  for role in ['parent','candidate']:
   expected_image=images/('expected-'+role+'.hsaco');loaded=images/('loaded-'+role+'-storage.hsaco')
   pin=child['loaded_images'][role]
   assert sha(expected_image)==sha(loaded)==pin['sha256']
   assert expected_image.stat().st_size==loaded.stat().st_size==pin['bytes']
   row=next(x for x in capture['targets']if x['name']==role)
   assert row['expected_prefix_bytes']==row['loaded_storage_bytes']==pin['bytes']
  components[s['case']]=dict(**result,actual_native_fallback_and_comparison_images_bound=True)
  archives[s['case']]=dict(path=str(r/'arrays.bin.gz'),sha256=sha(r/'arrays.bin.gz'),bytes=(r/'arrays.bin.gz').stat().st_size)
 assert len(components)==3
 return dict(all_three_comparisons_complete=True,components=components,
  complete_array_pairs=sum(x['full_array_pairs']for x in components.values()),
  explicit_selected_shape_array_pairs=sum(x['explicit_selected_shape_array_pairs']for x in components.values()),
  separately_labelled_native_fallback_array_pairs=sum(x['shared_native_fallback_array_pairs']for x in components.values()),
  fp64_witnesses=sum(x['fp64_witnesses']for x in components.values()),
  timed_complete_arrays=sum(x['timed_complete_arrays']for x in components.values()),
  same_retained_raw_archive_across_comparisons=len({x['sha256']for x in archives.values()})==1,
  raw_archives=archives,model_inference=False,quality_assessed=False,normal_default_changed=False)
if __name__=='__main__':
 r=Path(sys.argv[1]);want=sys.argv[2]
 result=dict(passed=False,plan_sha256=want,model_inference=False,quality_assessed=False,performance_assessed=False)
 try:result.update(check(r,want),passed=True,operator_performance_assessed=True)
 except Exception as error:result['error']=repr(error)
 (r/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
