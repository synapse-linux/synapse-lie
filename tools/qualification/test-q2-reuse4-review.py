# SPDX-License-Identifier: MIT
"""Synthetic reader refusals, separate from real device execution evidence."""
import contextlib,copy,importlib.util,io,json
from pathlib import Path
P=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
with contextlib.redirect_stdout(io.StringIO()):old=load('reuse4_inherited_controls',P/'test-q2-grid4-review.py')
r=load('reuse4_reader_controls',P/'review-q2-reuse4.py');refused=[]
def reject(name,fn):
    try:fn()
    except(AssertionError,KeyError,ValueError,TypeError,OSError):refused.append(name)
    else:raise AssertionError('Invalid CPU evidence accepted: '+name)
p=copy.deepcopy(old.p);p['schema']=r.SCHEMA;p['operator']='q2-reuse4'
p['numerical_contract']['operator']='q2-reuse4'
for k in ['symbol','display_name']:
    p['numerical_contract']['images']['candidate'][k]=p['numerical_contract']['images']['candidate'][k].replace('RoutedQ2Grid4Kernel','RoutedQ2Reuse4Kernel')
p['staged_sha256']['review-q2-reuse4.py']='a'*64;p['staged_sizes']['review-q2-reuse4.py']=128
assert r.check_contract(p)
for key,value in [('schema','wrong'),('operator','q2-grid4'),('future_grant',True),('model_inference',True),('quality_assessed',True)]:
    bad=copy.deepcopy(p);bad[key]=value;reject(key,lambda:r.check_contract(bad))
bad=copy.deepcopy(p);bad['numerical_contract']['images']['candidate']['display_name']='RoutedQ2Grid4Kernel'
reject('old_candidate_role',lambda:r.check_contract(bad))
events=copy.deepcopy(old.events);contract=copy.deepcopy(old.contract)
bands=[0,1,15,17,33,49,97]
tiles=[e|(t<<16)for e in range(512)for t in range(((bands[e%7]+15)//16*16+47)//48)]
orders=[tiles,sorted(tiles,key=lambda x:(x>>16,x&65535)),list(reversed(tiles))]
for n,want in enumerate(orders):
    at=next(i for i,x in enumerate(events)if x.get('case')==17+n and x.get('graph'))
    events.insert(at,{'routing_binding':True,'pass':n,'case':17+n,'tiles':want})
assert r.check_events(events,contract)['changed_descriptor_graph_replays']==3
for key,value in [('routing_binding',False),('pass',True),('pass',1),('case',18),('tiles',[]),('tiles',orders[1])]:
    bad=copy.deepcopy(events);next(x for x in bad if 'routing_binding'in x)[key]=value
    reject('route_'+key+str(value)[:16],lambda:r.check_events(bad,contract))
for n in range(3):
    bad=copy.deepcopy(events);row=[x for x in bad if 'routing_binding'in x][n]
    row['tiles'][0]^=1<<16
    reject('changed_token_tile_'+str(n),lambda:r.check_events(bad,contract))
reject('missing_route',lambda:r.check_events([x for x in events if 'routing_binding'not in x],contract))
reject('duplicate_route',lambda:r.check_events(events+[next(x for x in events if 'routing_binding'in x)],contract))
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,new_refusals=len(refused),
    inherited_typed_grid_refusals=len(old.refused),inherited_full_oracle_refusals=len(old.old.refused),
    dynamic_descriptor_orders=3,refusals=refused)))
