# SPDX-License-Identifier: MIT
import copy,hashlib,importlib.util,json,tempfile
from pathlib import Path
def module(name,file):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
r=module('reuse_review','review-hc-down-reuse.py')
shared=module('fixed_tests','test-hc-down-fixed-surface-review.py')
NAMES=['_ZN3lie8qwen_hip7hc_downselected','_ZN3lie8qwen_hip7hc_downmatched','_ZN3lie8qwen_hip7hc_downreuse']
def fixture(pair):
 logs=shared.logs_fixture()
 for row in logs:
  if 'graph_node'in row:
   arm=row['arm'];row['symbol']=NAMES[pair[arm]]
   if arm==0:row['arguments']=row['arguments'][:3]+[row['arguments'][8]]
   row['grid']=[2,32,1]if pair[arm]==2 else[5,64,1]
 logs.insert(-1,dict(conditioning=True,idle_ms_per_arm=500,graph_replays_per_arm=64,complete_calls_per_arm=192,excluded_from_events=True))
 return logs
def run():
 refused=0
 def reject(fn):
  nonlocal refused
  try:fn()
  except(AssertionError,KeyError,ValueError,TypeError,OSError):refused+=1
  else:raise AssertionError('Invalid graph/protocol accepted')
 for mode,pair in r.PAIRS.items():
  logs=fixture(pair);names=tuple(NAMES[i]for i in pair)
  assert r.graph_check(logs,names,pair)['explicit_arguments']==32
  for i,row in enumerate(logs):
   if 'graph_node'in row:
    for at in range(4):
     bad=copy.deepcopy(logs);bad[i]['arguments'][at]^=1;reject(lambda:r.graph_check(bad,names,pair))
    for key,value in [('symbol','bad'),('grid',[1,1,1]),('block',[128,1,1]),('arguments',row['arguments']+[0]),('arm',2)]:
     bad=copy.deepcopy(logs);bad[i][key]=value;reject(lambda:r.graph_check(bad,names,pair))
  for key in ['graph_node','graph_bank','graph_edge']:
   bad=copy.deepcopy(logs);bad.pop(next(i for i,x in enumerate(bad)if key in x));reject(lambda:r.graph_check(bad,names,pair))
 # One complete encoded CPU reader fixture verifies all inherited array/oracle gates.
 with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'build',prefix='hc-reuse-reader-')as tmp:
  root=Path(tmp);shared.shared.write_full_fixture(root,shared.r.ROWS)
  mode=1;pair=r.PAIRS[mode];logs=fixture(pair)
  plan=dict(schema='synapse-lie.hc-down-reuse-component.v1',cases=['fixture'],performance_assessed=True,array_encoding='hc-chain-typed-v1',comparison_id=mode,variant_pair=list(pair),function_symbols=dict(parent=NAMES[pair[0]],candidate=NAMES[pair[1]]))
  raw=json.dumps(plan).encode();(root/'plan.json').write_bytes(raw);digest=hashlib.sha256(raw).hexdigest()
  (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
  def save(rows):(root/'fixture.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in rows))
  save(logs);result=r.check(root,digest)
  assert result['full_array_pairs']==120 and result['explicit_selected_shape_array_pairs']==104
  assert result['shared_native_fallback_array_pairs']==16 and result['fp64_witnesses']==216
  for key,value in [('idle_ms_per_arm',0),('graph_replays_per_arm',63),('complete_calls_per_arm',191),('excluded_from_events',False)]:
   bad=copy.deepcopy(logs);next(x for x in bad if 'conditioning'in x)[key]=value;save(bad);reject(lambda:r.check(root,digest))
  save([x for x in logs if 'conditioning'not in x]);reject(lambda:r.check(root,digest));save(logs)
  reject(lambda:r.check(root,'0'*64))
  (root/'fixture-exit.json').write_text('{"actual_exit_code":1}');reject(lambda:r.check(root,digest))
 return dict(passed=True,GPU_used=False,invalid_cases_rejected=refused,complete_array_pairs=120,explicit_selected_shape_pairs=104,fallback_pairs=16)
if __name__=='__main__':print(json.dumps(run()))
