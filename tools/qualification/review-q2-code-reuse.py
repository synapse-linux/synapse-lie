# SPDX-License-Identifier: MIT
"""Complete Q2 raw-code reuse component review; never model throughput/quality."""
import gzip, hashlib, importlib.util, json, math, re, struct, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
io=module('q2_component_io',HERE/'review-attention-mask-union-run.py')
oracle=module('q2_original_encoded_oracle',HERE/'q2-array-oracle.py')
SCHEMA='synapse-lie.q2-code-reuse.v1'
ARGV=['./fixture','--qualify','arrays.bin.gz']
STAGE={'fixture','core-case.py','review-q2-code-reuse.py','q2-array-oracle.py',
       'review-attention-mask-union-run.py','expected-parent.hsaco','expected-candidate.hsaco'}
IMAGE_HASHES={'parent':'3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0',
              'candidate':'7fbb062f29fd623fb971c0ba6d0feb438993e9027b900eae50e7e535fa3ce931'}
M,K,G=2560,640,16
SLOTS=[1,48,96,144,192,288,197]+[20480]*9+[15476]*12+[67,67,51,96,46]
EXPERTS=[2,3,3,3,3,3,5]+[512]*21+[3,3,3,2,2]
TILES=[1,3,3,4,6,7,7]+[512]*9+[657]*12+[4,4,3,3,2]
assert len(SLOTS)==33

def number(value,low=0):
    assert type(value)in(int,float)and math.isfinite(value)and value>=low
    return value

def timing_check(rows):
    assert len(rows)==16,'Timing pair count'
    result={}
    for pattern,first in [(7,8),(8,20)]:
        samples=[r for r in rows if r.get('pattern')==pattern];assert len(samples)==8
        for i,r in enumerate(samples):
            io.exact_record({k:r[k]for k in ['timing','pattern','sample','warmup','order','repeats','case','route','conditioning_calls']},
              dict(timing=True,pattern=pattern,sample=i,warmup=i<2,order='BA'if i&1 else'AB',
                   repeats=8,case=first+i,route='eager_stream_sync_wall_conditioned2',conditioning_calls=2))
            assert set(r)=={'timing','pattern','sample','warmup','order','repeats','case','route',
                            'conditioning_calls','native_ms','candidate_ms'}
            assert number(r['native_ms'])>0 and number(r['candidate_ms'])>0
        native=sum(r['native_ms']for r in samples[2:])/6
        candidate=sum(r['candidate_ms']for r in samples[2:])/6
        result[str(pattern)]=dict(native_ms=native,candidate_ms=candidate,
          latency_delta_percent=100*(candidate/native-1),
          favorable_pairs=sum(r['candidate_ms']<r['native_ms']for r in samples[2:]),
          samples=samples,order_strata={order:dict(
            native_ms=sum(r['native_ms']for r in samples[2:]if r['order']==order)/3,
            candidate_ms=sum(r['candidate_ms']for r in samples[2:]if r['order']==order)/3)
            for order in ['AB','BA']})
    return result

def argument_check(rows):
    assert len(rows)==2 and {r['arm']for r in rows}=={0,1}
    ordered=[]
    for arm in (0,1):
        r=next(r for r in rows if r['arm']==arm)
        assert set(r)=={'argument_binding','arm','actual','expected'} and r['argument_binding']is True
        assert type(r['arm'])is int and type(r['actual'])is list and type(r['expected'])is list
        assert len(r['actual'])==len(r['expected'])==12
        for a,b in zip(r['actual'],r['expected'],strict=True):
            io.integer(a,0,2**64-1);io.integer(b,0,2**64-1);assert a==b
        a=r['actual'];assert a[6]==a[8]==0 and a[9:11]==[M,K] and a[4]==a[5]
        assert all(a[i]>0 for i in [0,1,2,3,4,5,7,11])
        assert len({a[i]for i in [0,1,2,3,4,7,11]})==7
        ordered.append(a)
    assert ordered[0][7]!=ordered[1][7]
    assert all(a==b for i,(a,b)in enumerate(zip(*ordered,strict=True))if i!=7)
    return dict(arguments_per_function=12,exact_borrowed_values=True,distinct_outputs=True)

def fixed_argument_check(rows):
    assert len(rows)==2 and {r['arm']for r in rows}=={0,1}
    ordered=[]
    for arm,count in [(0,12),(1,7)]:
        r=next(r for r in rows if r['arm']==arm)
        assert set(r)=={'argument_binding','arm','actual','expected'} and r['argument_binding']is True
        assert type(r['arm'])is int and type(r['actual'])is list and type(r['expected'])is list
        assert len(r['actual'])==len(r['expected'])==count
        for a,b in zip(r['actual'],r['expected'],strict=True):
            io.integer(a,0,2**64-1);io.integer(b,0,2**64-1);assert a==b
        ordered.append(r['actual'])
    a,b=ordered
    assert a[6]==a[8]==0 and a[9:11]==[M,K]and a[4]==a[5]
    assert all(a[i]>0 for i in [0,1,2,3,4,7,11])
    assert len({a[i]for i in [0,1,2,3,4,7,11]})==7
    assert b[:5]==a[:5]and b[6]==a[11]and b[5]!=a[7]
    assert all(v>0 for v in b)and len(set(b))==7
    return dict(parent_arguments=12,candidate_arguments=7,exact_borrowed_values=True,
                distinct_outputs=True,aliases_and_constants_checked=True)

def kernel_binding_check(bindings,contract,geometries=None):
    # The caller supplies its source-owned legal geometry, never a value inferred
    # from the observed log. Existing readers retain the exact native default.
    geometries=((20,657,1,256),(20,657,1,256))if geometries is None else geometries
    assert type(geometries)is tuple and len(geometries)==2
    assert len(bindings)==2 and {r['arm']for r in bindings}=={0,1}
    for arm,role in enumerate(['parent','candidate']):
        r=next(r for r in bindings if r['arm']==arm);pin=contract['images'][role]
        expected=geometries[arm]
        assert type(expected)is tuple and len(expected)==4
        for value in expected:io.integer(value,1,2**32-1)
        assert set(r)=={'kernel_binding','arm','name','grid','threads'}
        assert r['kernel_binding']is True and type(r['arm'])is int
        assert r['name']in(pin['symbol'],pin['display_name'])
        assert type(r['grid'])is list and len(r['grid'])==3
        for value in r['grid']:io.integer(value,1,2**32-1)
        io.integer(r['threads'],1,1024)
        assert r['grid']==list(expected[:3])and r['threads']==expected[3]

def log_check(events,contract,*,fixed_surface=False,argument_checker=None,kernel_geometries=None):
    assert len(events)==57
    io.exact_record(events[-1],dict(complete=True,cases=33,graph_replays=3,refusals=112,
      closed=True,archive_closed=True,performance_assessed=True))
    cases=[r for r in events if 'case'in r and not r.get('timing')]
    assert len(cases)==33
    for i,r in enumerate(cases):
        assert set(r)=={'case','slots','experts','tiles','graph','values','exact_bits','guards',
                       'required_stores','fp64_samples','fp64_relative_rms','fp64_relative_peak'}
        io.exact_record({k:r[k]for k in ['case','slots','graph','values','exact_bits','guards','required_stores','fp64_samples']},
          dict(case=i,slots=SLOTS[i],graph=17<=i<=19,values=(SLOTS[i]+13)*M+2*G+1,
               exact_bits=True,guards=True,required_stores=True,fp64_samples=32))
        io.exact_record({k:r[k]for k in ['experts','tiles']},dict(experts=EXPERTS[i],tiles=TILES[i]))
        assert number(r['fp64_relative_rms'])<=.002 and number(r['fp64_relative_peak'])<=.002
    descriptors=[r for r in events if r.get('descriptors')]
    assert descriptors==[
      dict(descriptors=True,pattern=11,first_case=30,counts=[1,17,33],bounds=[0,1,18,51],tiles=[0,1,2]),
      dict(descriptors=True,pattern=12,first_case=31,counts=[47,49],bounds=[0,47,96],tiles=[0,1,65537]),
      dict(descriptors=True,pattern=13,first_case=32,counts=[15,31],bounds=[0,15,46],tiles=[0,1])]
    bindings=[r for r in events if r.get('kernel_binding')]
    kernel_binding_check(bindings,contract,kernel_geometries)
    args=(argument_checker if argument_checker is not None else fixed_argument_check if fixed_surface else argument_check)([r for r in events if r.get('argument_binding')])
    timing=timing_check([r for r in events if r.get('timing')])
    assert sum(len([r for r in events if flag in r])for flag in
               ['case','descriptors','kernel_binding','argument_binding','complete'])==57
    return dict(timing=timing,captured_numerical_functions=bindings,argument_binding=args)

def loaded_check(root,contract,*,image_hashes=None):
    image_hashes=IMAGE_HASHES if image_hashes is None else image_hashes
    report=io.json_file(root,'loaded-codeobjects.json')
    assert set(report)=={'passed','memory_objects_observed','targets'} and report['passed']is True
    io.integer(report['memory_objects_observed'],2,100000)
    assert len(report['targets'])==2 and {r['name']for r in report['targets']}==set(image_hashes)
    result={}
    for role,want in image_hashes.items():
        pin=contract['images'][role];assert pin['sha256']==want
        expected=io.plain(root,'expected-'+role+'.hsaco',16*1024**2).read_bytes()
        assert expected[:4]==b'\x7fELF' and len(expected)==pin['bytes']
        assert hashlib.sha256(expected).hexdigest()==want
        storage=io.plain(root,'loaded-'+role+'-storage.hsaco',64*1024**2).read_bytes()
        assert storage==expected,'Complete loaded code storage differs'
        row=next(r for r in report['targets']if r['name']==role)
        io.exact_record(row,dict(name=role,expected_prefix_bytes=len(expected),loaded_storage_bytes=len(expected)))
        result[role]=dict(sha256=want,complete_storage_bytes=len(storage),full_storage_exact=True)
    return result

def archive_check(root):
    witness=[io.decode(r)for r in io.plain(root,'arrays.bin.gz.witness.jsonl',16*1024**2).read_bytes().splitlines()]
    assert len(witness)==1056
    by_case={i:[]for i in range(33)}
    for i,w in enumerate(witness):
        case,sample=i//32,i%32
        assert w['case']==case and w['slot']==(sample*9973)%SLOTS[case]and w['row']==(sample*67+13)%M
        assert w['offset']==(17 if case==31 else 16)
        oracle.witness_check(w);by_case[case].append(w)
    for i in [17,18,19]:assert by_case[i][0]['input_bits']!=by_case[i-1][0]['input_bits']
    path=io.plain(root,'arrays.bin.gz',8*1024**3)
    arrays=[];compared=0
    with gzip.open(path,'rb')as f:
        for i,slots in enumerate(SLOTS):
            header=f.read(32);assert len(header)==32
            t,n,slot,count=struct.unpack('<4Q',header)
            assert(t,n,slot,count)==(i,slots,0,(slots+13)*M+2*G+1)
            a_hash=hashlib.sha256();b_hash=hashlib.sha256();start=17 if i==31 else 16
            for off in range(0,count*2,16384):
                length=min(16384,count*2-off);a=f.read(length);b=f.read(length)
                oracle.chunk_check(a,b,off,slots,count,start,zero=i==32)
                for w in by_case[i]:
                    at=(start+w['slot']*M+w['row'])*2-off
                    if 0<=at<len(a):assert struct.unpack_from('<H',a,at)[0]==w['output_bits']
                a_hash.update(a);b_hash.update(b)
            compared+=count*2;arrays.append(dict(case=i,sha256=a_hash.hexdigest(),candidate_sha256=b_hash.hexdigest()))
        assert f.read(1)==b'','Trailing full-array bytes'
    return dict(full_array_pairs=33,compared_bytes_per_arm=compared,fp64_witnesses=1056,
                graph_replays=3,arrays=arrays,archive_sha256=io.digest(path),
                full_zero_input_checked=True,full_guards_and_finite_outputs_checked=True)

def check(root,expected_sha,*,schema=SCHEMA,operator="q2-code-reuse",image_hashes=None):
    palette=schema=="synapse-lie.q2-palette-stage.v1"
    fixed=schema=="synapse-lie.q2-fixed-surface.v1"
    compact=schema=="synapse-lie.q2-compact-code-stage.v1"
    assert (schema,operator)in((SCHEMA,"q2-code-reuse"),("synapse-lie.q2-palette-stage.v1","q2-palette-stage"),("synapse-lie.q2-fixed-surface.v1","q2-fixed-surface"),("synapse-lie.q2-compact-code-stage.v1","q2-compact-code-stage"))
    stage=STAGE|({"review-q2-compact-code-stage.py"}if compact else {"review-q2-palette-stage.py"}if palette else {"review-q2-fixed-surface.py"}if fixed else set())
    root=Path(root);assert re.fullmatch('[0-9a-f]{64}',expected_sha)
    plan=io.json_file(root,'plan.json');assert io.digest(root/'plan.json')==expected_sha
    assert plan['schema']==schema and plan['cases']==['fixture']and plan['fixture_argv']==ARGV
    assert set(plan['staged_sha256'])==set(plan['staged_sizes'])==stage
    for name,digest in plan['staged_sha256'].items():
        path=io.plain(root,name,64*1024**2);assert io.digest(path)==digest
        assert path.stat().st_size==plan['staged_sizes'][name]
    contract=plan['numerical_contract']
    assert contract['operator']==operator and contract['target']=='gfx1151'
    assert contract['m']==M and contract['logical_k']==K and contract['physical_k']==768
    assert contract['tile_rows']==48 and contract['threads']==256 and contract['graph_grid']==[20,657,1]
    assert contract['fixture_binary_sha256']==plan['staged_sha256']['fixture']
    io.exact_record(io.json_file(root,'fixture-exit.json'),dict(actual_exit_code=0,timed_out=False,argv=ARGV))
    assert io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[io.decode(r)for r in io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    if palette or fixed or compact:
        assert len(events)==58
        edges=[x for x in events if 'dependency_binding'in x]
        assert len(edges)==1
        io.exact_record(edges[0],dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1))
        events=[x for x in events if 'dependency_binding'not in x]
    log=log_check(events,contract,fixed_surface=True)if fixed else log_check(events,contract)
    images=loaded_check(root,contract,image_hashes=image_hashes);arrays=archive_check(root)
    result=dict(passed=True,plan_sha256=expected_sha,**log,**arrays,images=images,
      actual_GPU_launch_proven=True,full_loaded_storage_exact=True,exact_bits=True,
      model_inference=False,quality_assessed=False,production_default_changed=False,
      model_performance_assessed=False,performance_assessed=False,operator_performance_assessed=True)
    if palette or fixed or compact:result['graph_dependency_edges']=1
    return result

if __name__=='__main__':
    root=Path(sys.argv[1]);result=dict(passed=False,actual_GPU_launch_proven=False,
      model_inference=False,quality_assessed=False,performance_assessed=False,operator_performance_assessed=False)
    try:result.update(check(root,sys.argv[2]))
    except Exception as error:result['error']=repr(error)
    with(root/'independent-review.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'),
                         operator_performance_assessed=result['operator_performance_assessed'])))
    raise SystemExit(0 if result['passed']else 1)
