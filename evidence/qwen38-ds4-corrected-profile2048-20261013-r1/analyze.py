# SPDX-License-Identifier: MIT
import collections,hashlib,json,sqlite3,tarfile
from pathlib import Path
p=Path(__file__).resolve().parent;r=p/'remote'/p.name
(p/'remote').mkdir(exist_ok=True)
with tarfile.open(p/'collected.tar.gz') as tf:tf.extractall(p/'remote',filter='data')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
w=json.loads((r/'window-result.json').read_text());assert w['exit_code']==w['model_exit']==0
for name,item in w['outputs'].items():assert sha(r/name)==item['sha256']
closure=json.loads((r/'postflight.json').read_text());assert closure['release_confirmed'] and len(closure['scans'])==2
for s in closure['scans']:
 assert not(s['owned_live'] or s['containers_remaining'] or s['compute_clients'])
 assert s['model_stat']==w['model_after']
trial=next(x for line in (r/'candidate-all-features-2k.jsonl').read_text().splitlines() if (x:=json.loads(line))['event']=='trial')
assert trial['prompt_tokens']==2048 and trial['chunk']==2048 and trial['output_tokens']==256
with sqlite3.connect((r/'candidate.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
 db.row_factory=sqlite3.Row
 rows=[dict(x) for x in db.execute('select k.start,k.end,k.gridX,k.gridY,k.gridZ,s.value as name,t.value as short from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName join StringIds t on t.id=k.shortName order by k.start')]
 apis=[dict(x) for x in db.execute('select r.start,r.end,s.value as name from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId order by r.start')]
 tables={x[0] for x in db.execute("select name from sqlite_master where type='table'")}
 other=[]
 for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
  if table in tables:other.extend((x[0],x[1]) for x in db.execute('select start,end from '+table))
look=[x for x in rows if x['short']=='lookup']
assert len(look)==256 and [x['gridX'] for x in look]==[2048]+[1]*255

def union(intervals,start,end):
 front=start;total=0
 for a,b in sorted(intervals):
  a=max(a,start);b=min(b,end)
  if b<=a:continue
  total+=max(0,b-max(a,front));front=max(front,b)
 return total
phases={}
for phase,start,end,div in [('prefill',look[0]['start'],look[1]['start'],1),('steady_decode',look[3]['start'],look[-1]['start'],252)]:
 calls=[x for x in rows if start<=x['start']<end]
 totals=collections.Counter();counts=collections.Counter();gaps=collections.defaultdict(lambda:[0,0,0]);front=start;prev='boundary'
 for x in calls:
  key=(x['name'],x['gridX'],x['gridY'],x['gridZ']);totals[key]+=min(x['end'],end)-x['start'];counts[key]+=1
  gap=max(0,x['start']-front);g=gaps[(prev,x['short'])];g[0]+=gap;g[1]+=1;g[2]=max(g[2],gap)
  if x['end']>=front:prev=x['short'];front=x['end']
 intervals=[(x['start'],x['end']) for x in rows]
 ku=union(intervals,start,end);gu=union(intervals+other,start,end)
 at=collections.Counter();ac=collections.Counter()
 for x in apis:
  if start<=x['start']<end:at[x['name']]+=min(x['end'],end)-x['start'];ac[x['name']]+=1
 phases[phase]={'unit':'ms/2048 prompt' if phase=='prefill' else 'ms/token','intervals':div,
 'wall_ms':(end-start)/1e6/div,'kernel_union_ms':ku/1e6/div,'gpu_event_union_ms':gu/1e6/div,'outside_gpu_events_ms':(end-start-gu)/1e6/div,
 'kernels':[{'name':k[0],'grid':list(k[1:]),'calls':counts[k],'ms':v/1e6/div} for k,v in totals.most_common(40)],
 'gaps':[{'from':k[0],'to':k[1],'ms':v[0]/1e6/div,'calls':v[1],'maximum_ms':v[2]/1e6} for k,v in sorted(gaps.items(),key=lambda x:-x[1][0])[:20]],
 'host_cuda_api':[{'name':k,'calls':ac[k],'ms':v/1e6/div} for k,v in at.most_common(20)]}
result={'scope':'Current full fixed2048/chunk2048/TG256 instrumented trace; not a throughput measurement. Steady decode excludes its first two graph-capture windows and last incomplete interval. GPU event gaps cannot be assigned wholly to CPU or SSD. Host API times overlap GPU and must not be added to it.',
 'plan_sha256':sha(p/'plan.json'),'binary_sha256':w['admission']['binary_sha256'],'trace_sha256':sha(r/'candidate.sqlite'),'closure_sha256':sha(r/'postflight.json'),'execution_profile':trial['execution_profile'],'phases':phases}
(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
for name,v in phases.items():
 print(name,{k:v[k] for k in ('wall_ms','kernel_union_ms','gpu_event_union_ms','outside_gpu_events_ms')})
 print('Largest kernels',json.dumps(v['kernels'][:10],indent=2));print('Largest gaps',json.dumps(v['gaps'][:3]))
print('closure',result['closure_sha256'])
