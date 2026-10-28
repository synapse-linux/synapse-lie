#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rejecting complete selected HC chain review; no model or GPU execution."""
from pathlib import Path
import gzip,hashlib,importlib.util,json,math,statistics,struct,sys,traceback
import numpy as np

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

mix=module('retained_mix_oracle','review-hc-mix-parallel.py')
producer=module('retained_producer_oracle','review-hc-q8-register-even.py')
strict=module('strict_json_inputs','review-attention-mask-union-run.py')
G,N,H,D,K=16,2048,2560,10240,320
COUNTS=[N*D,N*4,N*D,N*12,N*K,N*K,N*H]
WIDTHS=[4,4,2,4,4,2,4]
SPAN_BYTES=[N*D*4,N*10*H*2,N*10*4,N*H*4,N*513*4,N*12*4,
            D*4,N*4*4,N*D*2,4*D*4,N*12*4,K*D*2,D*K*2,N*K*4,N*K*2,N*H*4]

def need(value,message):
    if not value:raise ValueError(message)

def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(stream,n):return mix.read_exact(stream,n)

def pair(stream,count,width):
    need(type(count)is int and count>0 and type(width)is int and width in [1,2,4],
         'Invalid publication extent/type')
    a,b=read(stream,(count+2*G)*width),read(stream,(count+2*G)*width)
    mix.exact_pair(a,b)
    guard=b'\xa5'*(G*width)
    need(a[:G*width]==guard and a[-G*width:]==guard,'Physical allocation guard changed')
    if width>1:
        dtype='<f4'if width==4 else'<f2'
        need(bool(np.isfinite(np.frombuffer(a,dtype=dtype)[G:-G]).all()),'Nonfinite publication')
    bad=bytearray(b);bad[(G+count//2)*width]^=1
    try:mix.exact_pair(a,bad)
    except ValueError:pass
    else:raise ValueError('Corrupt complete array accepted')
    return a

def normalized_proof(arrays,gamma):
    """CPU reconstruction, separately labelled from the actual GPU pairs."""
    r=np.frombuffer(arrays[0],dtype='<f4')[G:-G].reshape(N,4,H)
    s=np.frombuffer(arrays[1],dtype='<f4')[G:-G].reshape(N,4,1)
    g=np.frombuffer(gamma,dtype='<f4')[G:-G].reshape(1,4,H)
    need(bool(np.isfinite(g).all())and bool((s>0).all()),'Invalid norm factors')
    norm=np.multiply(r,np.multiply(s,g,dtype=np.float32),dtype=np.float32).reshape(-1)
    expected_half=norm.astype('<f2').tobytes()
    arena=arrays[2][G*2:-G*2]
    prefix=N*H*2
    need(arena[prefix:]==expected_half[prefix:],'Normalized half arena tail differs')
    mix_half=np.frombuffer(arrays[6],dtype='<f4')[G:-G].astype('<f2').tobytes()
    need(arena[:prefix]==mix_half,'Mixed prefix half rounding differs')
    low_half=np.frombuffer(arrays[4],dtype='<f4')[G:-G].astype('<f2').tobytes()
    need(arrays[5][G*2:-G*2]==low_half,'Low rank half rounding differs')
    normal=b'\xa5'*(G*4)+norm.tobytes()+b'\xa5'*(G*4)
    return normal,expected_half

def down_witness(actual,half,weights):
    maximum=0.
    for token in [0,N//2,N-1]:
        x=struct.unpack_from('<10240e',half,token*D*2)
        for i,row in enumerate([0,1,K//2,K-1]):
            w=struct.unpack_from('<10240e',weights,i*D*2)
            terms=[a*b for a,b in zip(w,x)]
            raw=math.fsum(terms);absolute=math.fsum(map(abs,terms));z=raw*.25
            expected=z/(1+math.exp(-z))if z>-700 else 0.
            value=struct.unpack_from('<f',actual,(G+token*K+row)*4)[0]
            error=abs(value-expected)
            bound=1.1*.25*(absolute*1e-5+1e-7)+abs(expected)*2e-6
            need(math.isfinite(error)and error<=bound,'FP64 down witness differs')
            maximum=max(maximum,error)
    return maximum

def graph_record(row,symbols):
    need(set(row)=={'graph','node','stage','arm','bank','symbol','grid','block','dynamic_lds','spans','arguments'},'Graph fields differ')
    graph,node,stage,arm,bank=(row[k]for k in ['graph','node','stage','arm','bank'])
    need(all(type(v)is int for v in [graph,node,stage,arm,bank]),'Graph index types differ')
    need(graph in [0,1,2]and 0<=node<(6 if graph==0 else 9),'Graph index scope')
    need(stage==node%3 and arm==(node//3 if graph==0 else graph-1)and
         bank==(0 if graph==0 else node//3),'Graph stage/arm/bank differs')
    need(type(row['dynamic_lds'])is int and row['dynamic_lds']==0,'Graph dynamic LDS')
    grid=[[N,1,1],[5,64,1],[16,40,1]][stage];block=[256 if stage<2 else 512,1,1]
    need(row['grid']==grid and row['block']==block and
         all(type(v)is int for values in [row['grid'],row['block']]for v in values),'Graph geometry differs')
    role='producer'if stage==0 else'down'if stage==1 else'candidate'if arm else'native'
    need(row['symbol']==symbols[role],'Captured function differs')
    spans=row['spans'];need(type(spans)is list and len(spans)==16,'Span inventory differs')
    for i,span in enumerate(spans):
        need(type(span)is list and len(span)==2,'Span shape differs')
        at,size=span
        need(type(at)is int and type(size)is int and at>0 and at%16==0 and
             size==SPAN_BYTES[i]and at<=2**64-1-size,'Span extent/address differs')
        for j,(other,count)in enumerate(spans[:i]):
            if i==10 and j==5 and at==other:continue
            need(at+size<=other or other+count<=at,'Unexpected borrowed span alias')
    need(spans[10]==spans[5],'Injection must reuse its input allocation')
    need(spans[7][0]==spans[14][0]+N*K*4,'HC-gate scale offset differs')
    gate_begin=spans[14][0];gate_end=spans[7][0]+spans[7][1]
    for i,(at,size)in enumerate(spans):
        if i not in [7,14]:need(at+size<=gate_begin or gate_end<=at,'Unexpected loan in HC-gate inactive gap')
    p=lambda i:spans[i][0]
    expected=[[p(0),p(1),p(2),p(3),p(4),513,10,p(5),3,p(6),p(7),H,
               struct.unpack('<I',struct.pack('<f',1e-6))[0],p(8),p(9),p(10)],
              [p(11),p(8),p(13),K,D,N,D,D,p(14),0x3e800000],
              [p(12),p(14),p(15),N,D,K,p(0),p(8),0,p(7),p(6)]][stage]
    need(type(row['arguments'])is list and row['arguments']==expected and
         all(type(v)is int for v in row['arguments']),'Actual argument values differ')
    return graph,node,arm,bank

def graphs(rows,symbols):
    keys=[graph_record(r,symbols)for r in rows]
    need(keys==[(g,i,i//3 if g==0 else g-1,0 if g==0 else i//3)
                for g in [0,1,2]for i in range(6 if g==0 else 9)],'Graph inventory/order differs')
    for g in [0,1,2]:
        nodes=[r for r in rows if r['graph']==g]
        for i in range(0,len(nodes),3):
            need(nodes[i]['spans']==nodes[i+1]['spans']==nodes[i+2]['spans'],'Chain span identities differ')
    for a,b in [(rows[0],rows[3]),*zip(rows[6:15:3],rows[15:24:3],strict=True)]:
        for i in [1,2,3,4,6,9,11,12]:need(a['spans'][i]==b['spans'][i],'Comparison immutable inputs differ')
        for i in [0,5,7,8,13,14,15]:
            at,size=a['spans'][i]
            for j in [0,5,7,8,13,14,15]:
                other,count=b['spans'][j]
                need(at+size<=other or other+count<=at,'Comparison arms share writable storage')
    banks=[r['spans']for r in rows[6:15:3]]
    for i,spans in enumerate(banks):
        for prior in banks[:i]:
            for at,size in spans:
                need(all(at+size<=other or other+count<=at for other,count in prior),'Timing banks share storage')

def timings(samples):
    need(len(samples)==8,'Timing inventory differs')
    for i,row in enumerate(samples):
        expected=dict(timing_round=i,first=i%2,warmup=i<2,calls=96,
          conditioning_calls=24,complete_arrays_equal=True)
        need(set(row)==set(expected)|{'parent_ms','candidate_ms'},'Timing fields differ')
        for k,v in expected.items():need(type(row[k])is type(v)and row[k]==v,'Timing policy differs')
        need(all(type(row[k])in(int,float)and math.isfinite(row[k])and row[k]>0
                 for k in ['parent_ms','candidate_ms']),'Invalid time')
    def summarize(used):
        a=statistics.mean(x['parent_ms']/96 for x in used)
        b=statistics.mean(x['candidate_ms']/96 for x in used)
        return dict(parent_ms=a,candidate_ms=b,latency_delta_pct=(b/a-1)*100,
          favorable_pairs=sum(x['candidate_ms']<x['parent_ms']for x in used),pairs=len(used))
    used=samples[2:]
    return dict(all=summarize(used),AB=summarize([r for r in used if r['first']==0]),
      BA=summarize([r for r in used if r['first']==1]),samples=samples)

def check(root,expected_sha,*,graph_checker=None,
          component_schema='synapse-lie.hc-register-chain-component.v1',
          operator_name='hc-register-chain',client_name=None):
    root=Path(root);need(sys.byteorder=='little','Explicit little endian host required')
    need(sha(root/'plan.json')==expected_sha,'Plan SHA differs')
    plan=strict.json_file(root,'plan.json')
    need(plan['schema']==component_schema,'Component schema differs')
    contract=plan['numerical_contract']
    need(contract['operator']==operator_name,'Numerical operator differs')
    if client_name is not None:
        contract=contract['clients'][client_name]
        need(contract['comparison']==client_name,'Numerical comparison differs')
    need(contract['fixture_binary_sha256']==sha(root/'fixture'),'Numerical client differs')
    hashes=[];golden={};fp64=0;max_mix=max_down=0.
    with gzip.open(strict.plain(root,'arrays.bin.gz',16*1024**3),'rb')as stream:
        need(read(stream,8)==b'LIEHCR03','Archive schema differs')
        for serial in range(34):
            if serial<4:kind,bank,pattern,seed,iterations=0,0,serial,139+serial*617,1
            elif serial<7:
                replay=serial-4;kind,bank,pattern,seed,iterations=1,0,1 if replay==2 else 0,5101+replay*617,1
            else:
                bank=(serial-7)if serial<10 else(serial-10)%3
                kind,pattern,seed,iterations=2 if serial<10 else 3,0,8101+bank*617,1 if serial<10 else 40
            header=struct.unpack('<9Q',read(stream,72))
            need(header==(serial,N,kind,bank,pattern,seed,iterations,8,16),'Numerical record order/shape differs')
            arrays=[];record_hashes=[]
            for slot,(count,width)in enumerate(zip(COUNTS,WIDTHS,strict=True)):
                need(struct.unpack('<3Q',read(stream,24))==(slot,width,count+2*G),'Publication shape differs')
                data=pair(stream,count,width);arrays.append(data);record_hashes.append(hashlib.sha256(data).hexdigest())
                hashes.append(dict(record=serial,slot=slot,sha256=record_hashes[-1]))
                if serial in [1,6]and slot!=1:
                    dtype='<f4'if width==4 else'<f2'
                    need(bool((np.frombuffer(data,dtype=dtype)[G:-G]==0).all()),'Zero-input publication differs')
            arena_bytes=(N*K+N*4+2*G)*4
            need(struct.unpack('<3Q',read(stream,24))==(7,1,arena_bytes),'Physical HC-gate shape differs')
            arena=pair(stream,arena_bytes-2*G,1)
            need(arena[:G*4]==arena[-G*4:]==b'\xa5'*(G*4),'Physical HC-gate outer guards differ')
            need(arena[G*4+N*K*2:G*4+N*K*4]==b'\xa5'*(N*K*2),'Physical HC-gate gap changed')
            need(arrays[1]==arena[N*K*4:N*K*4+(N*4+2*G)*4],'Scale view differs from physical arena')
            need(arrays[5]==arena[G*4-G*2:G*4+(N*K+G)*2],'Low-half view differs from physical arena')
            record_hashes.append(hashlib.sha256(arena).hexdigest())
            hashes.append(dict(record=serial,slot=7,sha256=record_hashes[-1]))
            if kind==3:
                if bank not in golden:golden[bank]=record_hashes
                else:need(record_hashes==golden[bank],'Timed outputs differ from retained continuation')
            gamma=read(stream,(D+2*G)*4);next_w=read(stream,(4*D+2*G)*4)
            for data in [gamma,next_w]:
                need(data[:G*4]==data[-G*4:]==b'\xa5'*(G*4),'Immutable factor guard differs')
                need(bool(np.isfinite(np.frombuffer(data,dtype='<f4')[G:-G]).all()),'Nonfinite immutable factor')
            normal,half=normalized_proof(arrays,gamma)
            witnesses=producer.fp64(arrays[0],normal,arrays[1],next_w,arrays[3],N)
            need(len(witnesses)==64,'Producer FP64 inventory');fp64+=len(witnesses)
            bad=bytearray(arrays[3]);struct.pack_into('<f',bad,G*4,
              struct.unpack_from('<f',bad,G*4)[0]+.25)
            try:producer.fp64(arrays[0],normal,arrays[1],next_w,bad,N)
            except ValueError:pass
            else:raise ValueError('Common-mode injection corruption accepted')
            weights=read(stream,4*D*2)
            need(bool(np.isfinite(np.frombuffer(weights,dtype='<f2')).all()),'Nonfinite down weight')
            max_down=max(max_down,down_witness(arrays[4],half,weights));fp64+=12
            bad=bytearray(arrays[4]);struct.pack_into('<f',bad,G*4,
              struct.unpack_from('<f',bad,G*4)[0]+1.)
            try:down_witness(bad,half,weights)
            except ValueError:pass
            else:raise ValueError('Common-mode down corruption accepted')
            for j in range(16):
                index,=struct.unpack('<Q',read(stream,8))
                need(index==(j*104729+serial*193)%(N*H),'Wrong mixed witness address')
                token,h=divmod(index,H)
                low=struct.unpack_from('<320e',arrays[5],(G+token*K)*2)
                up=[struct.unpack('<320e',read(stream,K*2))for _ in range(4)]
                norm=[(struct.unpack_from('<f',arrays[0],(G+token*D+s*H+h)*4)[0],
                       struct.unpack_from('<f',arrays[1],(G+token*4+s)*4)[0],
                       struct.unpack_from('<f',gamma,(G+s*H+h)*4)[0])for s in range(4)]
                actual=struct.unpack_from('<f',arrays[6],(G+index)*4)[0]
                max_mix=max(max_mix,mix.numerical(actual,low,up,norm,1));fp64+=1
                try:mix.numerical(actual+.125,low,up,norm,1)
                except ValueError:pass
                else:raise ValueError('Common-mode mix corruption accepted')
        need(not stream.read(1),'Trailing or duplicate array records')
    need(fp64==3128,'FP64 summary inventory differs')
    raw=strict.plain(root,'fixture.stdout.jsonl',2*1024**2).read_bytes()
    need(raw.endswith(b'\n'),'Incomplete fixture transcript')
    logs=[strict.decode(line)for line in raw.splitlines()]
    records=[r for r in logs if 'record'in r];need(len(records)==34,'Transcript numerical inventory')
    for i,r in enumerate(records):
        bank=0 if i<7 else i-7 if i<10 else(i-10)%3
        kind=0 if i<4 else 1 if i<7 else 2 if i<10 else 3
        pattern=i if i<4 else(1 if i==6 else 0)
        seed=139+i*617 if i<4 else 5101+(i-4)*617 if i<7 else 8101+bank*617
        strict.exact_record(r,dict(record=i,kind=kind,bank=bank,pattern=pattern,seed=seed,
          iterations=40 if i>=10 else 1,GPU_full_array_pairs=8,shared_half_arena=True,
          shared_gate_arena=True,inplace_inject=True))
    symbols=plan['graph_symbols']if client_name is None else plan['graph_symbols'][client_name]
    (graphs if graph_checker is None else graph_checker)([r for r in logs if 'node'in r],symbols)
    need([r for r in logs if 'graph_edge'in r]==[dict(graph_edge=g,**{'from':i,'to':i+1})
         for g in [0,1,2]for i in range(5 if g==0 else 8)],'Graph edges differ')
    timing=timings([r for r in logs if 'timing_round'in r])
    strict.exact_record(logs[-1],dict(complete=True,records=34,graph_replays=3,refusals=12,
      retired=True,archive_closed=True,model_inference=False))
    need(len(logs)==34+24+21+8+1,'Unexpected transcript events')
    exit_record=strict.json_file(root,'fixture-exit.json')
    need(exit_record['actual_exit_code']==0 and exit_record['timed_out']is False,'Fixture failed')
    loaded=strict.json_file(root,'loaded-codeobjects.json')
    need(loaded.get('passed')is True and loaded['memory_objects_observed']>0 and len(loaded['targets'])==2,'Loaded modules missing')
    need(set(plan['loaded_images'])=={'parent','candidate'},'Module role inventory')
    pins=[]
    for role,target in zip(['parent','candidate'],loaded['targets'],strict=True):
        expected=strict.plain(root,'expected-'+role+'.hsaco',16*1024**2).read_bytes()
        pin=plan['loaded_images'][role];need(len(expected)==pin['bytes']and hashlib.sha256(expected).hexdigest()==pin['sha256'],'Expected whole module differs')
        storage=strict.plain(root,'loaded-'+role+'-storage.hsaco',64*1024**2).read_bytes()
        need(storage[:len(expected)]==expected and not any(storage[len(expected):]),'Loaded whole module/padding differs')
        strict.exact_record(target,dict(name=role,expected_prefix_bytes=len(expected),loaded_storage_bytes=len(storage)))
        pins.append(pin['sha256'])
    need(len(set(pins))==2,'HC and down modules must be distinct')
    need(plan['image_role_purpose']=={'parent':'selected producer and native/private mixer','candidate':'unchanged selected down'},'Code-image role mapping differs')
    return dict(passed=True,plan_sha256=expected_sha,GPU_full_array_pairs=272,
      CPU_normalized_reconstruction_records=34,FP64_summaries=fp64,
      FP64_max_mix_error=max_mix,FP64_max_down_error=max_down,corrupt_array_controls=272,
      common_mode_corrupt_controls=34*18,graph_nodes=24,actual_arguments=296,graph_edges=21,
      shared_half_arena=True,shared_gate_arena=True,inplace_inject=True,
      full_loaded_modules=2,timing=timing,
      array_sha256=hashes,full_array_archive_sha256=sha(root/'arrays.bin.gz'),
      model_inference=False,model_throughput_assessed=False,quality_assessed=False)

if __name__=='__main__':
    need(len(sys.argv)==3,'Expected run directory and plan SHA')
    try:result=check(sys.argv[1],sys.argv[2])
    except BaseException as error:result=dict(passed=False,error=repr(error),traceback=traceback.format_exc())
    Path(sys.argv[1],'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='array_sha256'}),flush=True)
    raise SystemExit(0 if result['passed']else 1)
