# SPDX-License-Identifier: MIT
"""CPU protocol controls; mock durations are not measured GPU or model costs."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
spec=importlib.util.spec_from_file_location('host_review',Path(__file__).with_name('review-hip-launch-host.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
binding={'host_kernel_registration_addresses':{k:dict(offset=v)for k,v in [('candidate',100),('native',200),('embedding',300)]}}
def fixture(candidate):
    api=[];clock=10
    for i in range(50):
        dim=2048 if i==0 else 1 if i==49 else 10
        fn=300 if i in(0,49)else 100 if candidate else 200
        api.append(dict(event='api',slot=i,kind=1,thread=3,function=4096+fn,
                        begin_ns=clock,end_ns=clock+5,actual_result=0,grid=[dim,1,1],block=[256,1,1]))
        clock+=10
    return [dict(event='identity',schema='synapse-lie.hip-host-launch.v1',pid=3,image_base=4096,
                 main_begin_ns=1,main_end_ns=clock+1,actual_main_exit=0,records=50,overflow=0,
                 performance_assessed=False),*api,dict(event='complete',passed=True,errors=0)]
a=m.host(fixture(False),binding,False);b=m.host(fixture(True),binding,True)
assert a['normalized_host_call_counts']==b['normalized_host_call_counts']
rejected=[]
def reject(name,mutate):
    rows=fixture(True);mutate(rows)
    try:m.host(rows,binding,True)
    except(AssertionError,KeyError,TypeError,IndexError):rejected.append(name)
    else:raise AssertionError('Accepted '+name)
reject('overflow',lambda x:x[0].update(overflow=1))
reject('model failure',lambda x:x[0].update(actual_main_exit=1))
reject('false timing claim',lambda x:x[0].update(performance_assessed=True))
reject('lost record',lambda x:x[0].update(records=49))
reject('wrong image base',lambda x:x[0].update(image_base=8192))
reject('bad result',lambda x:x[2].update(actual_result=1))
reject('wrong target',lambda x:x[2].update(function=4096+200))
reject('wrong block',lambda x:x[2].update(block=[128,1,1]))
reject('wrong grid',lambda x:x[2].update(grid=[11,1,1]))
reject('wrong ordinal',lambda x:x[2].update(slot=99))
reject('negative span',lambda x:x[2].update(end_ns=0))
reject('overlap',lambda x:x[2].update(end_ns=1000))
reject('different boundary thread',lambda x:x[-2].update(thread=4))
reject('bad prefix count',lambda x:x[1].update(grid=[1,1,1]))
reject('unfinished',lambda x:x[-1].update(passed=False))
Path(sys.argv[1]).write_text(json.dumps(dict(passed=True,positive_both_arms=True,
    negative_controls=rejected,CPU_only=True,GPU_used=False),indent=2)+'\n')
print('Both CPU protocols and',len(rejected),'negative controls passed; no GPU')
