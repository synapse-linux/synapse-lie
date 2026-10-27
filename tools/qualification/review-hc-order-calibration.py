# SPDX-License-Identifier: MIT
"""Review full saved calibration outputs and every A/A/A-B observation; CPU only."""
import gzip,hashlib,json,math,struct
from pathlib import Path

G=16;M=320;K=10240;N=2048;COUNT=2049*M+2*G
NATIVE='_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff'
PRIVATE='_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownFixedSurfaceKernelEPKtS4_PfP6__half'
LABELS=['calibration-A','calibration-B-native','calibration-B-private']
sha=lambda data:hashlib.sha256(data).hexdigest()

def graph_check(logs):
    banks=[x for x in logs if 'graph_bank'in x]
    nodes=[x for x in logs if 'graph_node'in x]
    edges=[x for x in logs if 'graph_edge'in x]
    assert len(banks)==len(nodes)==9 and len(edges)==6
    by={}
    for x in banks:
        key=x['graph_bank'],x['bank'];assert key not in by
        assert x['graph_bank']in LABELS and type(x['bank'])is int and 0<=x['bank']<3
        assert x['rows']==N
        for name,size in [('weight',M*K*2),('input',N*K*2),('activated',N*M*4),('half',N*M*2)]:
            assert type(x[name+'_bytes'])is int and x[name+'_bytes']==size
        for name,alignment in [('weights',16),('input',16),('activated',4),('half',2)]:
            assert type(x[name])is int and x[name]>4096 and x[name]%alignment==0
        by[key]=x
    for bank in range(3):
        a,b,c=(by[label,bank]for label in LABELS)
        assert all(a[k]==b[k]==c[k]for k in ['weights','input','weight_bytes','input_bytes'])
        assert b['activated']==c['activated']and b['half']==c['half']
        assert a['activated']!=b['activated']and a['half']!=b['half']
    spans=[]
    for bank in range(3):
        a,b=(by[label,bank]for label in LABELS[:2])
        spans.extend([(a['weights'],M*K*2),(a['input'],N*K*2),
            (a['activated'],N*M*4),(a['half'],N*M*2),
            (b['activated'],N*M*4),(b['half'],N*M*2)])
    spans=sorted(spans);assert all(a+n<=b for (a,n),(b,_)in zip(spans,spans[1:])),'Aliased calibration bank'
    seen=set();argument_count=0
    for x in nodes:
        key=x['graph_node'],x['bank'];assert key in by and key not in seen;seen.add(key)
        label,bank=key;b=by[key];private=label==LABELS[2]
        assert x['arm']==(0 if label==LABELS[0]else 1)
        assert x['symbol']==(PRIVATE if private else NATIVE)
        assert x['grid']==[5,64,1]and x['block']==[256,1,1]and x['dynamic_lds']==0
        expected=[b['weights'],b['input'],b['activated'],b['half']]if private else[
            b['weights'],b['input'],b['activated'],M,K,N,K,K,b['half'],0x3e800000]
        assert x['arguments']==expected;argument_count+=len(expected)
    assert len(seen)==9 and argument_count==72
    assert {(x['graph_edge'],x['from'],x['to'])for x in edges}=={(label,i,i+1)for label in LABELS for i in [0,1]}
    return dict(graphs=3,kernel_nodes=9,explicit_arguments=72,dependency_edges=6,
                native_nodes=6,private_nodes=3,identical_control_is_explicit=True)

def check(root,expected_sha):
    root=Path(root);raw=(root/'plan.json').read_bytes();assert sha(raw)==expected_sha
    p=json.loads(raw)
    assert p['schema']=='synapse-lie.hc-order-calibration-component.v1'
    assert p['cases']==['fixture']and p['performance_assessed']is True and p['model_inference']is False
    refbytes=(root/'reference.json').read_bytes();assert sha(refbytes)==p['reference_sha256']
    ref=json.loads(refbytes)
    assert ref['schema']=='synapse-lie.hc-calibration-reference.v1'and ref['passed']is True and len(ref['banks'])==3
    assert ref['source_records']==60 and ref['model_inference']is False and ref['new_GPU_work']is False
    assert ref['source_archive_sha256']==p['reference_archive_sha256']
    assert ref['source_strong_sha256']==p['reference_strong_sha256']
    expected={}
    for i,b in enumerate(ref['banks']):
        assert b['bank']==i and b['rows']==N and b['output_words']==COUNT
        assert b['weight_words']==M*K+2*G and b['input_words']==N*K+2*G
        for key in ['weights_sha256','input_sha256','reference_f32_sha256','reference_half_sha256']:
            assert isinstance(b[key],str)and len(b[key])==64 and all(c in'0123456789abcdef'for c in b[key])
        expected[i]=b
    assert len({x['weights_sha256']+x['input_sha256']for x in expected.values()})==3
    exit= json.loads((root/'fixture-exit.json').read_text())
    assert exit['actual_exit_code']==0 and exit['timed_out']is False
    logs=[json.loads(x)for x in(root/'fixture.jsonl').read_text().splitlines()]
    assert logs[-1]==dict(passed=True,synthetic=True,model_inference=False,cleanup_ok=True)
    graph=graph_check(logs)
    banks=[x for x in logs if 'calibration_bank'in x];assert len(banks)==3
    for i,x in enumerate(banks):
        assert x==dict(calibration_bank=i,**{k:v for k,v in expected[i].items()if k!='bank'})
    rounds=[x for x in logs if 'calibration_round'in x];assert len(rounds)==56
    outputs=[x for x in logs if 'calibration_output'in x];assert len(outputs)==168
    assert len(logs)==3+9+9+6+168+56+3+1
    seen=set()
    for row in outputs:
        assert row['calibration_output']is True
        e,c,b=row['epoch'],row['cell'],row['bank'];assert all(type(x)is int for x in [e,c,b])
        assert 0<=e<14 and 0<=c<4 and 0<=b<3 and(e,c,b)not in seen;seen.add((e,c,b))
        assert row==dict(calibration_output=True,epoch=e,cell=c,bank=b,
            a_f32_sha256=expected[b]['reference_f32_sha256'],b_f32_sha256=expected[b]['reference_f32_sha256'],
            a_half_sha256=expected[b]['reference_half_sha256'],b_half_sha256=expected[b]['reference_half_sha256'])
    for ident,row in enumerate(rounds):
        e,s=divmod(ident,4);c=(e+s)%4
        assert row['calibration_round']is True
        assert all(type(row[k])is int for k in ['epoch','slot','cell','first','idle_ns','timed_graph_replays','calls','prewarm_a','prewarm_b'])
        assert [row[k]for k in ['epoch','slot','cell','first']]==[e,s,c,e%2]
        assert row['warmup']is(e<2)and row['private_candidate']is bool(c&1)
        assert row['idle_ns']>=500_000_000 and row['timed_graph_replays']==16 and row['calls']==48
        assert row['prewarm_a']==row['prewarm_b']==(64 if c&2 else 0)
        assert all(type(row[k])in [float,int]and math.isfinite(row[k])and row[k]>0 for k in ['a_ms','b_ms'])
    immutable=[x for x in logs if 'calibration_inputs_unchanged'in x]
    assert immutable==[dict(calibration_inputs_unchanged=i,checked_bytes=(M*K+N*K+4*G)*2)for i in range(3)]
    saved=0
    with gzip.open(root/'arrays.bin.gz','rb')as f:
        def take(n):
            v=f.read(n);assert len(v)==n,'Short literal calibration array';return v
        assert take(8)==b'LIEHCT01'
        for bank in range(3):
            assert struct.unpack('<8Q',take(64))==(bank,N,COUNT,COUNT,G,6,0,1)
            r32,r16,a32,a16,b32,b16=(take(n)for n in [COUNT*4,COUNT*2]*3)
            assert sha(r32)==expected[bank]['reference_f32_sha256']and sha(r16)==expected[bank]['reference_half_sha256']
            assert r32==a32==b32 and r16==a16==b16
            canary=struct.pack('<f',-83.125);half=b'\x55\x7e'
            for raw,guard,width in [(r32,canary,4),(r16,half,2)]:
                assert raw[:G*width]==guard*G and raw[(G+N*M)*width:]==guard*(COUNT-G-N*M)
            saved+=6
        assert not f.read(1),'Trailing calibration bytes'
    cells=[]
    for c in range(4):
        rows=[x for x in rounds if x['cell']==c and not x['warmup']];assert len(rows)==12
        def stats(xs):
            assert xs
            a=sum(x['a_ms']for x in xs)/(len(xs)*48);b=sum(x['b_ms']for x in xs)/(len(xs)*48)
            return dict(a_ms_per_call=a,b_ms_per_call=b,latency_delta_percent=(b/a-1)*100,
                a_range_ms=[min(x['a_ms']/48 for x in xs),max(x['a_ms']/48 for x in xs)],
                b_range_ms=[min(x['b_ms']/48 for x in xs),max(x['b_ms']/48 for x in xs)],
                b_faster_pairs=sum(x['b_ms']<x['a_ms']for x in xs),pairs=len(xs))
        strata={str(first):stats([x for x in rows if x['first']==first])for first in [0,1]}
        assert all(x['pairs']==6 for x in strata.values())
        cells.append(dict(cell=c,comparison='AB'if c&1 else'AA',per_arm_prewarm=bool(c&2),
                          **stats(rows),order_strata=strata))
    return dict(passed=True,model_inference=False,quality_assessed=False,numerical_kernel_changed=False,
        reused_qualified_reference_archive_sha256=p['reference_archive_sha256'],
        raw_rounds=rounds,cells=cells,graph=graph,full_saved_arrays=saved,
        full_timed_array_fingerprints=672,original_reference_banks_verified=3,
        source_numerical_qualification_replaced=False,model_PP_TG_assessed=False,
        automatic_promotion=False,no_threshold_or_sample_filter=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=check(args.root,args.plan_sha256)
    if args.output:
        with args.output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
