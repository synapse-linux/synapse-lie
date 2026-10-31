# SPDX-License-Identifier: MIT
"""Explicit wave-output protocol; reuse unchanged complete numerical oracles."""
import importlib.util
import csv
import hashlib
import json
from pathlib import Path
import sys
import traceback

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('feature_output_numerical_reader',
    HERE/'review-iq2-feature-wide.py')
feature=importlib.util.module_from_spec(spec);spec.loader.exec_module(feature)

def gather_scope(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    feature.require(hashlib.sha256(raw).hexdigest()==want,'Frozen plan digest differs')
    plan=json.loads(raw)
    feature.require(plan['case_gather_modes']=={'gather0':0,'gather1':1} and
        all(type(v)is int for v in plan['case_gather_modes'].values()),'Unknown gather cases')
    feature.require(root.parent.name==plan['label'] and
        root.name in plan['case_gather_modes'],'Unknown frozen numerical case')
    mode=plan['case_gather_modes'][root.name]
    feature.require(type(mode)is int and mode in(0,1),'Invalid frozen gather mode')
    logs=[json.loads(x)for x in(root/'fixture.jsonl').read_text().splitlines()]
    workloads=[x for x in logs if 'workload'in x]
    feature.require(len(workloads)==1 and type(workloads[0].get('gather_mode'))is int and
        workloads[0]['gather_mode']==mode,
        'Numerical gather differs from frozen case')
    return mode

def check(root,want):
    gather=gather_scope(root,want)
    return feature.check(root,want,control_features=128,gather=gather)

def kernel_key(name):
    at=name.find('>(')
    return ''.join((name[:at+1]if at>=0 else name.split('(')[0]).split()).removeprefix('void')

def profile(path,routes,kernel_names):
    """Price both wide arms and unchanged tails; no throughput normalization."""
    require=feature.require
    require(set(kernel_names)=={'parent','carry','candidate'},'Wrong profile roles')
    keys={kernel_key(name):role for role,name in kernel_names.items()}
    require(len(keys)==3 and len(routes)==48,'Ambiguous profile functions')
    with Path(path).open(newline='')as stream:
        raw=list(csv.DictReader(stream))
    for row in raw:
        require(int(row['End_Timestamp'])>int(row['Start_Timestamp'])>=0,
            'Invalid profile timestamp')
        if 'RoutedIq2'in row['Kernel_Name']:
            require(kernel_key(row['Kernel_Name'])in keys,'Unclassified routed IQ2 function')
    observed=sorted([x for x in raw if kernel_key(x['Kernel_Name'])in keys],
        key=lambda x:int(x['Start_Timestamp']))
    require(len(observed)==192,'Incomplete wave-output profile')
    totals=[dict(wide=0,tail=0)for _ in range(2)];times=[]
    for i,row in enumerate(observed):
        arm=i//96;ordinal=(i%96)//2;wide=i%2==0
        role=('candidate'if arm else'carry')if wide else'parent'
        require(keys[kernel_key(row['Kernel_Name'])]==role,'Profile arm/order differs')
        geometry=[int(row[k])for k in ['Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z',
            'Grid_Size_X','Grid_Size_Y','Grid_Size_Z']]
        n=routes[ordinal]['state']['pair_tiles'if wide else'tail_tiles']
        require(geometry==[256,1,1,256*(5 if wide else 10),n,1],'Wrong reached profile geometry')
        start,end=int(row['Start_Timestamp']),int(row['End_Timestamp'])
        require(end>start and(not times or start>=times[-1][1]),'Invalid/overlapping profile interval')
        times.append((start,end));totals[arm]['wide'if wide else'tail']+=end-start
    for arm in range(2):
        total=sum(totals[arm].values());span=times[arm*96+95][1]-times[arm*96][0]
        totals[arm].update(total=total,span=span,gap=span-total)
    delta={k:totals[1][k]-totals[0][k]for k in totals[0]}
    require(delta['total']==delta['wide']+delta['tail']and
        delta['span']==delta['total']+delta['gap'],'Wave-output profile ledger does not close')
    others=[x for x in raw if kernel_key(x['Kernel_Name'])not in keys]
    return dict(passed=True,performance_assessed=False,calls_per_arm=96,ordinals=48,
        all_reached_grids_and_order_verified=True,parent_ns=totals[0],candidate_ns=totals[1],
        delta_ns=delta,closure_residual_ns=0,nonoperator_dispatches=len(others),
        nonoperator_ns=sum(int(x['End_Timestamp'])-int(x['Start_Timestamp'])for x in others),
        source='One profiled pass per arm;diagnostic only,not unprofiled throughput')

if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in('numerics','timing')}))
    raise SystemExit(0 if out['passed']else 1)
