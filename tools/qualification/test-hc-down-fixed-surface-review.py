#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject wrong HC ABI/scope and consume the complete typed CPU reader fixture."""
import copy
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

def module(name,file):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
 value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
 return value

r=module('fixed_review','review-hc-down-fixed-surface.py')
shared=module('tokens_tests','test-hc-down-tokens-review.py')

def logs_fixture():
 rows=shared.legacy.logs_fixture()
 for row in rows:
  if 'case'in row:
   row['rows']=r.ROWS[row['case']]
   row['private_candidate']=row['rows']==2048
  if 'complete'in row:row['refusals']=27
  if 'graph_node'in row:
   arm=row['arm'];row['symbol']=r.CANDIDATE if arm else r.NATIVE
   if arm:row['arguments']=row['arguments'][:3]+[row['arguments'][8]]
 return rows

def run():
 rejected=[]
 def reject(label,fn):
  try:fn()
  except (AssertionError,KeyError,ValueError,TypeError,OSError,EOFError):rejected.append(label)
  else:raise AssertionError('Accepted defect: '+label)
 logs=logs_fixture();graph=r.graph_check(logs)
 assert graph['explicit_arguments']==56
 plain=[v for v in logs if not any(k in v for k in ('graph_bank','graph_node','graph_edge'))]
 r.base.log_check(plain,1,fixed_surface=True)
 for i,v in enumerate(logs):
  if 'graph_node'in v:
   for j in range(len(v['arguments'])):
    bad=copy.deepcopy(logs);bad[i]['arguments'][j]^=1
    reject(f'node{i}/argument{j}',lambda:r.graph_check(bad))
   for key,value in [('symbol','wrong'),('arm',2),('grid',[5,63,1]),('block',[128,1,1]),('dynamic_lds',4),('bank',9),('arguments',v['arguments']+[0])]:
    bad=copy.deepcopy(logs);bad[i][key]=value
    reject(f'node{i}/{key}',lambda:r.graph_check(bad))
  if 'graph_bank'in v:
   for key in ['rows','weight_bytes','input_bytes','activated_bytes','half_bytes','weights','input','activated','half']:
    bad=copy.deepcopy(logs);bad[i][key]+=1
    reject(f'bank{i}/{key}',lambda:r.graph_check(bad))
  if 'graph_edge'in v:
   bad=copy.deepcopy(logs);bad[i]['to']=bad[i]['from']
   reject(f'edge{i}',lambda:r.graph_check(bad))
 for key in ['graph_node','graph_bank','graph_edge']:
  i=next(i for i,v in enumerate(logs)if key in v)
  reject('missing '+key,lambda:r.graph_check(logs[:i]+logs[i+1:]))
 for i,v in enumerate(plain):
  if 'case'in v:
   bad=copy.deepcopy(plain);bad[i]['private_candidate']=not v['private_candidate']
   reject(f'case{i}/wrong dispatch',lambda:r.base.log_check(bad,1,fixed_surface=True))
 bad=copy.deepcopy(plain);bad[-1]['refusals']=18
 reject('missing shape refusals',lambda:r.base.log_check(bad,1,fixed_surface=True))
 reject('legacy mode accepts new records',lambda:r.base.log_check(plain,1))
 with tempfile.TemporaryDirectory(prefix='lie-hc-fixed-reader-',dir=Path(__file__).resolve().parents[2]/'build')as tmp:
  root=Path(tmp)
  shared.write_full_fixture(root,r.ROWS)
  plan=json.dumps(dict(schema='synapse-lie.hc-down-fixed-surface-component.v1',cases=['fixture'],performance_assessed=True,array_encoding='hc-chain-typed-v1')).encode()
  (root/'plan.json').write_bytes(plan);digest=hashlib.sha256(plan).hexdigest()
  (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
  (root/'fixture.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in logs))
  result=r.check(root,digest)
  assert result['full_array_pairs']==120 and result['private_candidate_array_pairs']==104
  assert result['native_fallback_array_pairs']==16 and result['private_candidate_FP64_witnesses']==120
  assert result['fp64_witnesses']==216 and result['changed_graph_inputs_checked']
  reject('missing graph validator',lambda:r.base.check(root,digest,schema='synapse-lie.hc-down-fixed-surface-component.v1',parent_kernels=1))
  reject('wrong plan hash',lambda:r.check(root,'0'*64))
  (root/'fixture-exit.json').write_text('{"actual_exit_code":1}')
  reject('failed fixture',lambda:r.check(root,digest))
  (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
  with(root/'arrays.bin.gz').open('ab')as out:out.write(b'invalid-tail')
  reject('trailing archive',lambda:r.check(root,digest))
 return dict(passed=True,CPU_reader_only=True,GPU_used=False,invalid_cases_rejected=len(rejected),records=60,private_candidate_array_pairs=104,native_fallback_array_pairs=16,graph=graph)

if __name__=='__main__':print(json.dumps(run()))
