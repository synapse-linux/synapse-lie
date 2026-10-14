# SPDX-License-Identifier: MIT
import hashlib,json,math,statistics,tarfile
from pathlib import Path
p=Path(__file__).resolve().parent;r=p/'remote'/p.name
(p/'remote').mkdir(exist_ok=True)
with tarfile.open(p/'collected.tar.gz') as tf:tf.extractall(p/'remote',filter='data')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
hashes={str(f.relative_to(r)):sha(f) for f in sorted(r.rglob('*')) if f.is_file()}
(p/'collected-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
assert sha(r/'plan.json')==sha(p/'plan.json')
w=json.loads((r/'window-result.json').read_text())
assert all(w[k]==0 for k in ('exit_code','build_exit','numeric_exit','model_exit'))
for name,meta in w['outputs'].items():assert sha(r/name)==meta['sha256']
closure=json.loads((r/'postflight.json').read_text())
assert closure['release_confirmed'] and len(closure['scans'])==2
for x in closure['scans']:
 assert not(x['owned_live'] or x['containers_remaining'] or x['compute_clients'])
 assert x['model_stat']==w['model_after']
records={};trials={}
for arm in ('control','candidate'):
 data=[json.loads(s) for s in (r/(arm+'-all-features-2k.jsonl')).read_text().splitlines()]
 t=[x for x in data if x['event']=='trial'];assert len(t)==3;trials[arm]=t
 for x in t:
  assert x['prompt_tokens']==2048 and x['output_tokens']==256 and x['chunk']==2048
  assert math.isclose(x['prefill_tps'],2048/x['prefill_s'],abs_tol=0.000002)
  assert math.isclose(x['decode_tps'],255/x['decode_s'],abs_tol=0.000002)
 records[arm]={'trials':[{k:x[k] for k in ('index','prefill_tps','decode_tps','prefill_s','decode_s')} for x in t], 'median_prefill_tps':statistics.median(x['prefill_tps'] for x in t),'median_decode_tps':statistics.median(x['decode_tps'] for x in t),'within_arm_token_deterministic':all(x['tokens']==t[0]['tokens'] for x in t),'plan':data[0]}
numeric=[json.loads(x) for x in (r/'dense-numeric.jsonl').read_text().splitlines()]
assert len(numeric)==1 and numeric[0]['packed_profile_checks']==21
packed_numeric=[json.loads(x) for x in (r/'ds4-packed-numeric.jsonl').read_text().splitlines()]
assert len(packed_numeric)==18
assert all(x['packed_source'] and x['graph_guard'] and x['timed_calls']==0 and x['oracle_outputs']>0 for x in packed_numeric)
for x in trials['candidate']:
 assert x['q8_packed_code_layout']=='source_tile_n64_k32'
for x,y in zip(trials['control'],trials['candidate']):
 assert x['tokens']==y['tokens'], 'Address-only candidate changed generated tokens'
 assert x['execution_profile']==y['execution_profile'], 'Dispatch changed beyond layout'
a=records['control'];b=records['candidate']
result={'schema':'synapse-lie.spark-source-tile-q8-fixed2048-review.v1','plan_sha256':sha(p/'plan.json'),'candidate_commit':'6a4438e2 source-tile layout ON','control_commit':'57e82285 corrected GDN/shared-vector ON, group-major Q8','candidate_binary_sha256':w['binaries']['synapse-lie-bench'],'control_binary_sha256':json.loads((p/'plan.json').read_text())['control_binary_sha256'],'model_stat':w['model_after'],'records':records,'numeric_records':numeric,'ds4_packed_numeric_records':packed_numeric,'prefill_change_percent':100*(b['median_prefill_tps']/a['median_prefill_tps']-1),'decode_change_percent':100*(b['median_decode_tps']/a['median_decode_tps']-1),'paired_token_diagnostic':[],'model_quality_qualified':False,'independent_closure_sha256':sha(r/'postflight.json'),'files_collected':len(hashes),'interpretation':'Complete fixed2048/chunk2048 comparison; identical arithmetic, scale plane and dispatch. Only lossless Q8 code-plane ordering differs. Timing corpus does not establish broader language quality.'}
for a,b in zip(trials['control'],trials['candidate']):
 pairs=list(zip(a['tokens'],b['tokens']));result['paired_token_diagnostic'].append({'index':a['index'],'identical_tokens':sum(x==y for x,y in pairs),'first_difference':next((i for i,(x,y) in enumerate(pairs) if x!=y),None),'same_execution_profile':a['execution_profile']==b['execution_profile']})

obs=[json.loads(s) for s in (r/'model-window/observations.jsonl').read_text().splitlines()]
result['thermal']={'maximum_gpu_c':max(x['gpu_c'] for x in obs),'maximum_fan_step':max(x['fan']['level'] for x in obs),'violations':sum(len(x['violations']) for x in obs)}
result['resolved_ds4']=[b for b in trials['candidate'][0]['execution_profile']['dense'] if 'q8_ds4' in b['path']]
assert any(b['phase']=='decode' and b['n']==16384 and b['k']==2560 and b['path']=='q8_packed_k32' for b in trials['candidate'][0]['execution_profile']['dense']), 'Accepted GDN dense path unexpectedly changed'
(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('records','numeric_records','ds4_packed_numeric_records')},indent=2))
for arm,rec in records.items():print(arm,json.dumps({k:v for k,v in rec.items() if k!='plan'}))
