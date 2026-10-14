# SPDX-License-Identifier: MIT
"""Hash/closure checks and bounded response extraction; no automatic broad quality claim."""
import hashlib,json,tarfile
from pathlib import Path
from tokenizers import Tokenizer
p=Path(__file__).resolve().parent;r=p/'remote'/p.name
(p/'remote').mkdir(exist_ok=True)
with tarfile.open(p/'collected.tar.gz') as t:t.extractall(p/'remote',filter='data')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
w=json.loads((r/'window-result.json').read_text());assert all(w[k]==0 for k in ('exit_code','build_exit','numeric_exit','model_exit'))
for n,v in w['outputs'].items():assert sha(r/n)==v['sha256']
c=json.loads((r/'postflight.json').read_text());assert c['release_confirmed'] and len(c['scans'])==2
for s in c['scans']:
 assert not(s['owned_live'] or s['containers_remaining'] or s['compute_clients'])
 assert s['model_stat']==w['model_after']
m=json.loads((p/'prompt-manifest.json').read_text());t=Tokenizer.from_file(str(p.parent/'qwen38-ds4-shared-quality2048-20261013-r1/tokenizer/tokenizer.json'))
numeric={}
for name in ('gguf-numeric.jsonl','tensorfold-numeric.jsonl'):
 lines=(r/name).read_text().splitlines()
 assert lines[-1]=='DeltaNet synthetic GPU checks: PASS'
 cases=[json.loads(line) for line in lines if line.startswith('{')]
 assert len(cases)==20
 for case in cases:
  assert case['chunk_exact'] and case['graph_exact'] and case['input_immutable'] and case['guard_zero_exact_and_fault_preserved']
  assert case['state_tolerance_ratio']<=1 and case['output_tolerance_ratio']<=1
 numeric[name]={'cases':len(cases),'maximum_state_tolerance_ratio':max(x['state_tolerance_ratio'] for x in cases),'maximum_output_tolerance_ratio':max(x['output_tolerance_ratio'] for x in cases)}
(p/'numeric-review.json').write_text(json.dumps(numeric,indent=2)+'\n')
(p/'collected-sha256.json').write_text(json.dumps({str(f.relative_to(r)):sha(f) for f in sorted(r.rglob('*')) if f.is_file()},indent=2)+'\n')
evaluation=[];texts=[]
for case in m['cases']:
 name=case['name'];entry={'name':name,'question':case['question'],'arms':{}}
 for arm in ('candidate',):
  data=[json.loads(x) for x in (r/f'{arm}-{name}.jsonl').read_text().splitlines()]
  rows=[x for x in data if x['event']=='trial'];assert len(rows)==1
  x=rows[0];assert x['prompt_tokens']==x['chunk']==2048 and x['output_tokens']==512
  ids=x['tokens'];stop=ids.index(m['eos_token_id']) if m['eos_token_id'] in ids else len(ids)
  answer=t.decode(ids[:stop],skip_special_tokens=False)
  entry['arms'][arm]={'eos_seen':stop<len(ids),'answer_tokens':stop,'unknown_ids':[i for i in ids[:stop] if t.id_to_token(i) is None], 'answer':answer,'copy_quote_present':('The spare key is taped under the third drawer.' in answer) if name=='case-3' else None}
  texts.append(f'{name} / {arm}\nQuestion: {case["question"]}\nEOS: {stop<len(ids)}; tokens: {stop}\n{answer}\n')
 evaluation.append(entry)
result={'scope':'Four bounded fixed2048 text-quality smoke cases adapted from pinned recipe. Requires semantic review; not a general quality certificate or a throughput comparison.','plan_sha256':sha(p/'plan.json'),'closure_sha256':sha(r/'postflight.json'),'cases':evaluation}
(p/'decoded-review.json').write_text(json.dumps(result,indent=2)+'\n');(p/'responses.txt').write_text('\n'.join(texts))
print('closure',result['closure_sha256'])
for x in evaluation:print(x['name'],{a:{k:v for k,v in y.items() if k!='answer'} for a,y in x['arms'].items()})
