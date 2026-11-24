# SPDX-License-Identifier: MIT
"""Specialize the retained rejecting method fixture for this one Q8 axis."""
import ast
from pathlib import Path

H = Path(__file__).resolve().parent
OLD = H.parent / 'r758-q8-cu-normal-model256k'
text = (OLD / 'test-method.py').read_text()


def function(name):
    n = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(True)[n.lineno - 1:n.end_lineno])


fixture = '''def trace_fixture(depth,candidate):
 out=[]
 def add(name,shape):
  i=len(out)+1;out.append(dict(zip(fields,['1',str(i),name,str(i*10000),str(i*10000+1000),*[str(x)for x in shape]])))
 embed=next(n for n in p['expected_control_2k_counts']if '::EmbedKernel('in n)
 for _ in range(96):add(p['pack_kernel'],[256,1,1,409600,1,1])
 for chunk in range(depth//2048):
  add(embed,[256,1,1,2048*256,1,1])
  for name,count in p['expected_control_2k_counts'].items():
   if name==embed:continue
   for _ in range(count):add(name,[256,1,1,256,1,1])
 for step in range(4):
  add(embed,[256,1,1,256,1,1]);add('CPU-only ordinary AR',[256,1,1,256,1,1])
  for m,count in [(128,12),(512,12),(2560,97),(10240,1)]:
   cu=(12 if m==128 else 12 if m==512 and step>0 else 48 if m==2560 and step>0 else 0)if candidate else 0
   for _ in range(cu):add(p['candidate_kernel'],[32,1,1,m*32,1,1])
   for _ in range(count-cu):add(p['native_kernel'],[32,1,1,m*32,1,1])
 return out
'''
text = text.replace(function('trace_fixture'), fixture)
changes = [
    ("p['candidate_is_normal_default']is True", "p['candidate_is_normal_default']is False"),
    ("ctx_start=262144,ctx_max=262144,frontier_count=1,output_limit=1", "ctx_start=8192,ctx_max=8192,frontier_count=1,output_limit=4"),
    ("tokens[:262144]", "tokens[:8192]"),
    ("prompt_tokens=262144,prefill_tokens=262144,cached_tokens=0,output_ids=reference['points'][-1]['native_output_ids'][:1]", "prompt_tokens=8192,prefill_tokens=8192,cached_tokens=0,output_tokens=4,decode_calls=4,output_ids=reference['points'][3]['native_output_ids'][:4]"),
    ("prompt_tokens=262144,prefill_tokens=262144,cached_tokens=0,output_tokens=1", "prompt_tokens=8192,prefill_tokens=8192,cached_tokens=0,output_tokens=4"),
]
for old, new in changes:
    assert old in text, old
    text = text.replace(old, new)
needle = "  else:rows=walk_rows()\n"
assert needle in text
text = text.replace(needle, needle + '''  for x in rows:
   if x['event']=='kernel_dispatch':
    catalog=copy.deepcopy(load(H/'binding.json')['selected_parent_catalog'])
    if spec['candidate']:catalog['fingerprint']='f0'*8
    for row in catalog['entries']:
     if row['phase']=='decode'and row['name']in ['indexer.q','indexer.k','shared.down']:
      row['dispatch_count']=96 if row['name']=='shared.down'else 24
      row['observed_route_mask']=format((0x1000 if row['name']=='indexer.k'else 0x1004)if spec['candidate']else 4,'016x')
      if spec['candidate']:row['selected_variant']=13
    x['kernel_plan']=catalog
''')
needle = " image=r/'3-candidate-warmup-images/loaded-candidate-storage.hsaco';"
assert needle in text
extra = ''' # Host admission is distinct from GPU execution; both are required.
 for index in [0,1,2,3]:
  stem=str(index)+'-'+p['cases'][index];f=r/(stem+'.jsonl');raw=f.read_bytes();rows=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [
   ('missing-catalog',lambda q:q.__setitem__(slice(None),[x for x in q if x['event']!='kernel_dispatch'])),
   ('wrong-storage',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['name']=='indexer.k').__setitem__('storage_type',1)),
   ('CU-in-prefill',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='prefill'and e['name']=='indexer.q').__setitem__('observed_route_mask','0000000000001000')),
   ('no-graph-route',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['name']=='indexer.q').__setitem__('observed_route_mask','0000000000000000')),
   ('no-host-body',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['name']=='shared.down').__setitem__('dispatch_count',0)),
   ('unqualified-large-K',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['k']==6144).__setitem__('observed_route_mask','0000000000001000'))]:
   q=copy.deepcopy(rows);edit(q);f.write_text('\\n'.join(json.dumps(x)for x in q)+'\\n');reject(stem+' '+label,lambda:m.storage_images(r,index,p))
  f.write_bytes(raw)
 # Missing later replays and an eager graph-only switch cannot be laundered
 # into the same aggregate count or a successful host plan.
 f=r/('1-'+p['cases'][1]+'-profile/CPU_fixture_kernel_trace.csv');raw=f.read_bytes()
 good=trace_fixture(8192,True)
 for label,edit in [
  ('missing-last-replay',lambda q:q.__delitem__(-1)),
  ('unqualified-M10240-CU',lambda q:next(x for x in q if x['Kernel_Name']==p['native_kernel']and x['Grid_Size_X']==str(10240*32)).__setitem__('Kernel_Name',p['candidate_kernel'])),
  ('missing-eager-key-CU',lambda q:next(x for x in q if x['Kernel_Name']==p['candidate_kernel']and x['Grid_Size_X']==str(128*32)).__setitem__('Kernel_Name',p['native_kernel']))]:
  q=copy.deepcopy(good);edit(q)
  with f.open('w')as stream:wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
  reject(label,lambda:m.profile_check(r,1,p))
 f.write_bytes(raw)
'''
text = text.replace(needle, extra + needle)
(H / 'test-method.py').write_text(text)
ast.parse(text)
print('Prepared rejecting original-walk, generic-Q8 route, catalog and image fixtures.')
