# SPDX-License-Identifier: MIT
"""Full CPU-only synthetic archives and malformed controls; never GPU evidence."""
import copy,gzip,hashlib,importlib.util,json,struct,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('calibration_reader',H/'review-hc-order-calibration.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
sha=lambda b:hashlib.sha256(b).hexdigest()

def fixture():
    reference=dict(schema='synapse-lie.hc-calibration-reference.v1',passed=True,
        source_records=60,model_inference=False,new_GPU_work=False,
        source_archive_sha256='1'*64,source_strong_sha256='2'*64,banks=[])
    logs=[];raw=bytearray(b'LIEHCT01');vectors=[]
    for i in range(3):
        f32=struct.pack('<f',-83.125)*m.G+struct.pack('<f',i+0.5)*(m.N*m.M)+struct.pack('<f',-83.125)*(m.COUNT-m.G-m.N*m.M)
        half=b'\x55\x7e'*m.G+struct.pack('<e',i+0.5)*(m.N*m.M)+b'\x55\x7e'*(m.COUNT-m.G-m.N*m.M)
        b=dict(bank=i,rows=m.N,weight_words=m.M*m.K+32,input_words=m.N*m.K+32,output_words=m.COUNT,
            weights_sha256=sha(('w'+str(i)).encode()),input_sha256=sha(('x'+str(i)).encode()),
            reference_f32_sha256=sha(f32),reference_half_sha256=sha(half))
        reference['banks'].append(b);logs.append(dict(calibration_bank=i,**{k:v for k,v in b.items()if k!='bank'}))
        raw+=struct.pack('<8Q',i,m.N,m.COUNT,m.COUNT,m.G,6,0,1)+(f32+half)*3;vectors.append((f32,half))
    for label in m.LABELS:
        for bank in range(3):
            base=0x10000000+bank*0x20000000;role=label!=m.LABELS[0]
            b=dict(graph_bank=label,bank=bank,rows=m.N,weights=base,input=base+0x01000000,
                activated=base+(0x07000000 if role else 0x05000000),half=base+(0x08000000 if role else 0x06000000),
                weight_bytes=m.M*m.K*2,input_bytes=m.N*m.K*2,activated_bytes=m.N*m.M*4,half_bytes=m.N*m.M*2)
            logs.append(b)
            private=label==m.LABELS[2]
            args=[b['weights'],b['input'],b['activated'],b['half']]if private else[b['weights'],b['input'],b['activated'],m.M,m.K,m.N,m.K,m.K,b['half'],0x3e800000]
            logs.append(dict(graph_node=label,bank=bank,arm=int(role),symbol=m.PRIVATE if private else m.NATIVE,
                grid=[5,64,1],block=[256,1,1],dynamic_lds=0,arguments=args))
        logs.extend(dict(graph_edge=label,**{'from':i,'to':i+1})for i in [0,1])
    for epoch in range(14):
        for slot in range(4):
            cell=(epoch+slot)%4
            for i,b in enumerate(reference['banks']):
                logs.append(dict(calibration_output=True,epoch=epoch,cell=cell,bank=i,
                    a_f32_sha256=b['reference_f32_sha256'],b_f32_sha256=b['reference_f32_sha256'],
                    a_half_sha256=b['reference_half_sha256'],b_half_sha256=b['reference_half_sha256']))
            logs.append(dict(calibration_round=True,epoch=epoch,slot=slot,cell=cell,first=epoch%2,
                warmup=epoch<2,private_candidate=bool(cell&1),idle_ns=500_000_000,
                timed_graph_replays=16,calls=48,prewarm_a=64 if cell&2 else 0,prewarm_b=64 if cell&2 else 0,
                a_ms=36.0+epoch/100,b_ms=36.0+epoch/100-(0.1 if cell&1 else 0)))
    logs.extend(dict(calibration_inputs_unchanged=i,checked_bytes=(m.M*m.K+m.N*m.K+64)*2)for i in range(3))
    logs.append(dict(passed=True,synthetic=True,model_inference=False,cleanup_ok=True))
    return reference,logs,bytes(raw)

with tempfile.TemporaryDirectory()as d:
    root=Path(d);reference,logs,raw=fixture();rejected=[]
    def run(ref,events,blob,plan_edit=None):
        data=(json.dumps(ref)+'\n').encode();(root/'reference.json').write_bytes(data)
        p=dict(schema='synapse-lie.hc-order-calibration-component.v1',cases=['fixture'],performance_assessed=True,model_inference=False,
            reference_sha256=sha(data),reference_archive_sha256='1'*64,reference_strong_sha256='2'*64)
        if plan_edit:plan_edit(p)
        plan=(json.dumps(p)+'\n').encode();(root/'plan.json').write_bytes(plan)
        (root/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=0,timed_out=False)))
        (root/'fixture.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in events))
        with gzip.open(root/'arrays.bin.gz','wb',compresslevel=1)as f:f.write(blob)
        return m.check(root,sha(plan))
    result=run(reference,logs,raw);assert result['passed']and len(result['cells'])==4
    assert result['full_saved_arrays']==18 and result['full_timed_array_fingerprints']==672
    def bad(label,edit_logs=None,blob=None,edit_ref=None,edit_plan=None):
        events=copy.deepcopy(logs);ref=copy.deepcopy(reference)
        if edit_logs:edit_logs(events)
        if edit_ref:edit_ref(ref)
        try:run(ref,events,raw if blob is None else blob,edit_plan)
        except(AssertionError,ValueError,KeyError,TypeError,EOFError,struct.error):rejected.append(label)
        else:raise AssertionError('Accepted malformed '+label)
    def row(events,key):return next(x for x in events if key in x)
    for field,value in [('first',1),('warmup',False),('private_candidate',True),('idle_ns',499999999),
        ('timed_graph_replays',15),('calls',47),('prewarm_a',1),('prewarm_b',1),('a_ms',0),('b_ms',float('nan'))]:
        bad('round-'+field,lambda xs,k=field,v=value:row(xs,'calibration_round').__setitem__(k,v))
    bad('missing-round',lambda xs:xs.remove(row(xs,'calibration_round')))
    bad('duplicate-round',lambda xs:xs.append(copy.deepcopy(row(xs,'calibration_round'))))
    bad('missing-bank-zero',lambda xs:xs.remove(row(xs,'calibration_bank')))
    bad('output-bit-hash',lambda xs:row(xs,'calibration_output').__setitem__('b_f32_sha256','0'*64))
    bad('input-hash',lambda xs:row(xs,'calibration_bank').__setitem__('weights_sha256','0'*64))
    bad('unchanged-count',lambda xs:row(xs,'calibration_inputs_unchanged').__setitem__('checked_bytes',1))
    bad('wrong-symbol',lambda xs:row(xs,'graph_node').__setitem__('symbol',m.PRIVATE))
    bad('wrong-grid',lambda xs:row(xs,'graph_node').__setitem__('grid',[5,63,1]))
    bad('short-arguments',lambda xs:row(xs,'graph_node')['arguments'].pop())
    bad('wrong-scalar',lambda xs:row(xs,'graph_node')['arguments'].__setitem__(5,2047))
    bad('missing-edge',lambda xs:xs.remove(row(xs,'graph_edge')))
    bad('bad-cleanup',lambda xs:xs[-1].__setitem__('cleanup_ok',False))
    bad('reference-source',edit_ref=lambda r:r.__setitem__('source_strong_sha256','0'*64))
    bad('reference-schema',edit_ref=lambda r:r.__setitem__('schema','other'))
    bad('reference-records',edit_ref=lambda r:r.__setitem__('source_records',59))
    bad('model-claim',edit_plan=lambda p:p.__setitem__('model_inference',True))
    bad('schema',edit_plan=lambda p:p.__setitem__('schema','other'))
    bad('trailing-bytes',blob=raw+b'x');bad('short-array',blob=raw[:-1])
    bad('bad-magic',blob=b'X'+raw[1:])
    for offset,label in [(8+8,'rows'),(8+16,'float-size'),(8+24,'half-size'),(8+40,'array-count')]:
        b=bytearray(raw);b[offset]^=1;bad('header-'+label,blob=b)
    for offset,label in [(72,'reference-f32'),(72+m.COUNT*4,'reference-half'),
        (72+m.COUNT*6,'candidate-f32'),(len(raw)-1,'last-guard')]:
        b=bytearray(raw);b[offset]^=1;bad(label,blob=b)
    print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,full_mock_arrays=18,
                         rejecting_controls=len(rejected),controls=rejected)))
