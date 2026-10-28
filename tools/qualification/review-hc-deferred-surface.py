# SPDX-License-Identifier: MIT
"""Strict saved full-output HC comparison; imports the retained FP64 oracle."""
from pathlib import Path
import gzip,hashlib,importlib.util,json,math,statistics,struct,sys,traceback

def module(name,file):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=module('retained_HC_oracle','review-hc-mix-parallel.py')
strict=module('strict_HC_input','review-attention-mask-union-run.py')
def need(condition,message):
    if not condition:raise ValueError(message)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def graph_record(row,*,tile128=False):
    need(set(row)=={'graph','node','arm','symbol','grid','block','dynamic_lds','spans','arguments'},'Graph fields differ')
    g,i,arm=row['graph'],row['node'],row['arm']
    need(type(g)is int and type(i)is int and type(arm)is int,'Graph index types')
    need(g in (0,1,2) and 0<=i<(2 if g==0 else 3),'Graph index scope')
    need(arm==([0,1][i] if g==0 else g-1),'Graph arm differs')
    need(row['grid']==[16,80 if tile128 and arm else 40,1] and row['block']==[512,1,1] and row['dynamic_lds']==0,'Graph geometry differs')
    need(all(type(v)is int for a in [row['grid'],row['block']] for v in a) and type(row['dynamic_lds'])is int,'Graph geometry types differ')
    sizes=[6553600,1310720,83886080,32768,40960,20971520,10485760]
    p=row['spans'];need(type(p)is list and len(p)==7,'Graph spans missing')
    for j,value in enumerate(p):
        need(type(value)is int and 0<value<=2**64-1-sizes[j] and value%16==0,'Invalid graph address')
        for k in range(j):need(value+sizes[j]<=p[k] or p[k]+sizes[k]<=value,'Graph spans alias')
    expected=[p[0],p[1],p[5]]+([p[2],p[6],p[3],p[4]] if arm and not tile128 else [2048,10240,320,p[2],p[6],0,p[3],p[4]])
    need(type(row['arguments'])is list and row['arguments']==expected and all(type(x)is int for x in row['arguments']),'Graph arguments differ')
    return g,i,arm

def timing_stats(samples):
    need(len(samples)==8,'Timing inventory')
    for r,x in enumerate(samples):
        need(set(x)=={'timing_round','mode','first','warmup','calls','conditioning_calls','parent_ms','candidate_ms','complete_arrays_equal'},'Timing fields differ')
        need(x['timing_round']==r and x['mode']==1 and x['first']==r%2 and x['warmup'] is (r<2) and
             x['calls']==96 and x['conditioning_calls']==24 and x['complete_arrays_equal'] is True,'Timing policy differs')
        need(all(type(x[k])is int for k in ['timing_round','mode','first','calls','conditioning_calls']),'Timing scalar types differ')
        need(all(type(x[k]) in (int,float) and math.isfinite(x[k]) and x[k]>0 for k in ['parent_ms','candidate_ms']),'Invalid timing value')
    def stats(used):
        p=statistics.mean(x['parent_ms']/96 for x in used);c=statistics.mean(x['candidate_ms']/96 for x in used)
        return dict(parent_ms=p,candidate_ms=c,latency_delta_pct=(c/p-1)*100,
                    favorable_pairs=sum(x['candidate_ms']<x['parent_ms'] for x in used),pairs=len(used))
    used=samples[2:]
    return dict(all=stats(used),AB=stats([x for x in used if x['first']==0]),
                BA=stats([x for x in used if x['first']==1]),samples=samples)

def graph_join(graph,*,tile128=False):
    keys=[graph_record(x,tile128=tile128) for x in graph]
    need(keys==[(0,0,0),(0,1,1),(1,0,0),(1,1,0),(1,2,0),(2,0,1),(2,1,1),(2,2,1)],'Missing/extra graph nodes')
    for native,candidate in [(graph[0],graph[1]),*zip(graph[2:5],graph[5:8],strict=True)]:
        a,b=native['spans'],candidate['spans']
        need(a[:5]==b[:5],'Native/candidate immutable graph inputs differ')
        for i,n in [(5,20971520),(6,10485760)]:
            for j,m in [(5,20971520),(6,10485760)]:
                need(a[i]+n<=b[j] or b[j]+m<=a[i],'Native/candidate graph output ranges alias')
    need(len({tuple(x['spans'][:5]) for x in graph[2:5]})==3,'Timing graph banks share inputs')

def check(root,expected_plan_sha,*,tile128=False):
    root=Path(root)
    need(sha(root/'plan.json')==expected_plan_sha,'Plan digest differs')
    plan=strict.json_file(root,'plan.json')
    operator='hc-deferred-tile128' if tile128 else 'hc-deferred-surface'
    need(plan['schema']=='synapse-lie.'+operator+'-component.v1','Wrong component schema')
    need(plan['numerical_contract']['operator']==operator,'Wrong operator contract')
    need(plan['numerical_contract']['fixture_binary_sha256']==sha(root/'fixture'),'Wrong numerical client')
    need(sys.byteorder=='little','Little-endian archive host required')
    rows=[];refs={};max_error=0.
    with gzip.open(strict.plain(root,'arrays.bin.gz',8*1024**3),'rb') as stream:
        need(old.read_exact(stream,8)==(b'LIEHDT01' if tile128 else b'LIEHDS01'),'Wrong full-array schema')
        for case in range(34):
            header=struct.unpack('<8Q',old.read_exact(stream,64))
            pattern=case if case<4 else 0;n=2048
            need(header==(case,n,1,pattern,n*2560+32,n*2560+32,128*80*576+32,16),'Missing/reordered numerical case')
            f=old.checked_array(stream,header[4],4,'f32',n*2560)
            h=old.checked_array(stream,header[5],2,'f16',n*2560)
            old.checked_array(stream,header[6],1,'q8',header[6]-32,unused=True)
            fingerprints=(hashlib.sha256(f).hexdigest(),hashlib.sha256(h).hexdigest())
            if case in (1,6):need(all(x==0. for x in f[16:-16]),'Full zero-input case differs')
            if 7<=case<=9:refs[case-7]=fingerprints
            if case>=10:need(fingerprints==refs[(case-10)%3],'Saved timed arrays differ from retained baseline')
            for witness in range(16):
                index,=struct.unpack('<Q',old.read_exact(stream,8))
                need(index==(witness*104729+case*193)%(n*2560),'Wrong witness address')
                low=struct.unpack('<320e',old.read_exact(stream,640))
                up=[struct.unpack('<320e',old.read_exact(stream,640)) for _ in range(4)]
                norm=[struct.unpack('<3f',old.read_exact(stream,12)) for _ in range(4)]
                actual=f[16+index]
                max_error=max(max_error,old.numerical(actual,low,up,norm,1))
                try:old.numerical(actual+.125,low,up,norm,1)
                except ValueError:pass
                else:raise ValueError('Wrong common-mode numerical output accepted')
            rows.append(dict(case=case,rows=n,mode=1,pattern=pattern,full_arrays=3,exact_bits=True))
        need(not stream.read(1),'Trailing/duplicated numerical records')
    need(len(set(refs.values()))==3,'Timing banks are not distinct')
    raw=strict.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes()
    need(raw.endswith(b'\n'),'Incomplete fixture transcript')
    events=[strict.decode(x) for x in raw.splitlines()]
    actual=[x for x in events if 'case' in x]
    need(len(actual)==len(rows),'Full-array transcript inventory differs')
    for a,b in zip(actual,rows,strict=True):strict.exact_record(a,b)
    graph=[x for x in events if 'node' in x];graph_join(graph,tile128=tile128)
    for row in graph:
        need(row['symbol']==plan['graph_symbols']['candidate' if row['arm'] else 'parent'],'Loaded graph symbol differs')
    edges=[x for x in events if 'graph_edge' in x]
    need(edges==[dict(graph_edge=g,**{'from':i,'to':i+1}) for g in range(3) for i in range(1 if g==0 else 2)],'Graph edges differ')
    final=dict(complete=True,cases=34,graph_replays=3,graph_kernel_bindings=8,timed_complete_arrays=48,
               refusals=18,retired=True,archive_closed=True,model_inference=False)
    strict.exact_record(events[-1],final)
    timing=timing_stats([x for x in events if 'timing_round' in x])
    need(len(events)==34+8+5+8+1,'Unexpected/missing fixture events')
    need(strict.json_file(root,'fixture-exit.json')['actual_exit_code']==0 and
         strict.json_file(root,'fixture-exit.json')['timed_out'] is False,'Workload failed')
    images=strict.json_file(root,'loaded-codeobjects.json')
    need(images.get('passed')is True and images['memory_objects_observed']>0 and len(images['targets'])==2,'Loaded images missing')
    image_pins=plan['loaded_images'];need(set(image_pins)=={'parent','candidate'},'Image roles differ')
    unique=set()
    for role,target in zip(('parent','candidate'),images['targets'],strict=True):
        expected=strict.plain(root,'expected-'+role+'.hsaco',16*1024**2).read_bytes()
        pin=image_pins[role];need(len(expected)==pin['bytes'] and hashlib.sha256(expected).hexdigest()==pin['sha256'],'Expected image identity differs')
        storage=strict.plain(root,'loaded-'+role+'-storage.hsaco',64*1024**2).read_bytes()
        need(storage[:len(expected)]==expected and not any(storage[len(expected):]),'Loaded complete image or padding differs')
        strict.exact_record(target,dict(name=role,expected_prefix_bytes=len(expected),loaded_storage_bytes=len(storage)))
        unique.add(pin['sha256'])
    need(len(unique)==1,'Both numerical functions must reside in the exact combined image')
    return dict(passed=True,plan_sha256=expected_plan_sha,full_array_pairs=102,FP64_witnesses=544,
        corrupt_array_controls=102,corrupt_numerical_controls=544,FP64_max_absolute_error=max_error,
        required_stores_with_distinct_active_poison=True,full_zero_cases=[1,6],
        saved_timed_array_pairs=72,graph_nodes=8,graph_edges=5,actual_arguments=88 if tile128 else 72,
        unique_loaded_combined_images=1,full_loaded_storage_exact=True,
        timing=timing,full_array_archive_sha256=sha(root/'arrays.bin.gz'),
        model_inference=False,model_performance_claim=False,quality_assessed=False)

if __name__=='__main__':
    need(len(sys.argv)==3,'Expected run directory and exact plan SHA')
    try:result=check(sys.argv[1],sys.argv[2])
    except BaseException as error:result=dict(passed=False,error=repr(error),traceback=traceback.format_exc())
    Path(sys.argv[1],'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    raise SystemExit(0 if result['passed'] else 1)
