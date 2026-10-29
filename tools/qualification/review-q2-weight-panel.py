# SPDX-License-Identifier: MIT
"""Original complete Q2 oracle plus full lossless pack and charged cold path."""
import gzip,hashlib,importlib.util,json,math,struct,sys,traceback
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('original_q2',HERE/'review-q2-code-reuse.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
io=base.io
PAYLOAD=330301440;GUARD=16;EXTENT=PAYLOAD+2*GUARD
STAGE=base.STAGE|{'review-q2-weight-panel.py'}
SCHEMA='synapse-lie.q2-weight-panel.v1'
IMAGE_HASHES={'parent': '15bb7e573cf13ae44c944ee26291f0e323e9fa1ccfd4bab2601564b489fa9046', 'candidate': 'f903e46bbdcc5cd8535c22a88757100cb164e462850250eb056f45fe24921f44'}

def read_exact(f,n):
    data=f.read(n);assert len(data)==n,'Truncated pack/cold archive';return data

def packed_equal(source,panel,*,blocks):
    assert type(blocks)is int and blocks>0
    assert len(source)==len(panel)==blocks*32256
    s=np.frombuffer(source,dtype=np.uint8).reshape(blocks,128,3,84)
    p=np.frombuffer(panel,dtype=np.uint8).reshape(blocks,3,10752)
    assert np.array_equal(p[:,:,:8192].reshape(blocks,3,4,128,16),s[:,:,:,16:80].reshape(blocks,128,3,4,16).transpose(0,2,3,1,4)),'Packed code bytes differ'
    assert np.array_equal(p[:,:,8192:10240].reshape(blocks,3,128,16),s[:,:,:,:16].transpose(0,2,1,3)),'Packed scale bytes differ'
    assert np.array_equal(p[:,:,10240:].reshape(blocks,3,128,4),s[:,:,:,80:84].transpose(0,2,1,3)),'Packed d/min bytes differ'

def arguments(rows,view):
    assert len(rows)==2 and {r['arm']for r in rows}=={0,1}
    values=[]
    for arm in [0,1]:
        r=next(r for r in rows if r['arm']==arm)
        assert set(r)=={'argument_binding','arm','actual','expected'}and r['argument_binding']is True
        io.integer(r['arm'],0,1);a=r['actual'];assert type(a)is list and len(a)==12 and a==r['expected']
        for x in a:io.integer(x,0,2**64-1)
        assert a[0]==view['mirror'if arm else'source']
        assert a[6]==a[8]==0 and a[9:11]==[2560,640]and a[4]==a[5]
        assert len({a[i]for i in [0,1,2,3,4,7,11]})==7 and all(a[i]>0 for i in [0,1,2,3,4,7,11])
        values.append(a)
    assert values[0][7]!=values[1][7]
    assert all(a==b for i,(a,b)in enumerate(zip(*values,strict=True))if i not in [0,7])
    return dict(arguments_per_function=12,exact_borrowed_values=True,distinct_outputs=True,explicit_distinct_weight_view=True)

def metadata(rows,contract):
    assert len(rows)==40
    views=[r for r in rows if r.get('weight_view')];assert len(views)==1;v=views[0]
    assert set(v)=={'weight_view','source','mirror','payload_bytes','guard_bytes','source_base','mirror_base'}
    io.exact_record({k:v[k]for k in ['weight_view','payload_bytes','guard_bytes']},dict(weight_view=True,payload_bytes=PAYLOAD,guard_bytes=GUARD))
    for k in ['source','mirror','source_base','mirror_base']:io.integer(v[k],1,2**64-EXTENT)
    assert v['source']==v['source_base']+GUARD and v['mirror']==v['mirror_base']+GUARD
    assert v['source_base']+EXTENT<=v['mirror_base']or v['mirror_base']+EXTENT<=v['source_base']
    bindings=[r for r in rows if 'pack_binding'in r];assert len(bindings)==2 and {r['pack_binding']for r in bindings}=={'setup','matrix'}
    for scope in ['setup','matrix']:
        r=next(r for r in bindings if r['pack_binding']==scope)
        assert set(r)=={'pack_binding','symbol','grid','block','dynamic_lds','actual','expected'}
        assert r['symbol']in[contract['pack_symbol'],contract['pack_display_name']]
        io.exact_record({k:r[k]for k in ['grid','block','dynamic_lds']},dict(grid=[10240,1,1],block=[256,1,1],dynamic_lds=0))
        for key in ['grid','block']:
            for x in r[key]:io.integer(x,1,2**32-1)
        assert r['actual']==r['expected']==[v['source'],v['mirror']]
        for x in r['actual']:io.integer(x,1,2**64-1)
    for i,r in enumerate([r for r in rows if 'pack_replay'in r]):
        io.exact_record(r,dict(pack_replay=i,source_unchanged=True,full_integer_equal=True,guards=True,payload_bytes=PAYLOAD))
    assert len([r for r in rows if 'pack_replay'in r])==3
    refused=[r for r in rows if 'pack_refusals'in r];assert len(refused)==1
    io.exact_record(refused[0],dict(pack_refusals=6,source_and_mirror_unchanged=True))
    edges=[r for r in rows if 'matrix_dependencies'in r];assert len(edges)==1
    io.exact_record(edges[0],dict(matrix_dependencies=True,nodes=3,edges=[['native','pack'],['pack','candidate']]))
    cases=[r for r in rows if 'cold_case'in r];timings=[r for r in rows if r.get('cold_timing')]
    assert len(cases)==len(timings)==16
    for i,(c,t)in enumerate(zip(cases,timings,strict=True)):
        pattern,slots=(7,20480)if i<8 else(8,15476);sample=i%8
        assert set(c)=={'cold_case','pattern','slots','values','offset','fp64_relative_rms','fp64_relative_peak'}
        io.exact_record({k:c[k]for k in ['cold_case','pattern','slots','values','offset']},dict(cold_case=i,pattern=pattern,slots=slots,values=(slots+13)*2560+33,offset=16))
        assert base.number(c['fp64_relative_rms'])<=.002 and base.number(c['fp64_relative_peak'])<=.002
        assert set(t)=={'cold_timing','pattern','sample','warmup','order','case','native_ms','cold_ms','pack_ms','repeats','conditioning_calls'}
        io.exact_record({k:t[k]for k in ['cold_timing','pattern','sample','warmup','order','case','repeats','conditioning_calls']},dict(cold_timing=True,pattern=pattern,sample=sample,warmup=sample<2,order='BA'if sample&1 else'AB',case=i,repeats=8,conditioning_calls=2))
        for k in ['native_ms','cold_ms','pack_ms']:assert base.number(t[k])>0
    assert sum(len([r for r in rows if k in r])for k in ['weight_view','pack_binding','pack_replay','pack_refusals','matrix_dependencies','cold_case','cold_timing'])==40
    return v,timings

def pack_archive(root):
    guard=b'\x5a'*GUARD;hashes=[];original=None
    with gzip.open(io.plain(root,'packed-weights.bin.gz',4*1024**3),'rb')as f:
        assert read_exact(f,8)==b'LIEQ2WP1'and struct.unpack('<Q',read_exact(f,8))==(3,)
        for bank in range(3):
            assert struct.unpack('<3Q',read_exact(f,24))==(bank,EXTENT,EXTENT)
            raw=read_exact(f,EXTENT);panel=read_exact(f,EXTENT)
            assert raw[:GUARD]==raw[-GUARD:]==panel[:GUARD]==panel[-GUARD:]==guard
            packed_equal(memoryview(raw)[GUARD:-GUARD],memoryview(panel)[GUARD:-GUARD],blocks=512*20)
            if bank==0:original=raw
            elif bank==1:
                positions=[GUARD+7*252+16,GUARD+(2560-1)*252+2*84+48]
                low=0
                for pos in positions:
                    assert raw[low:pos]==original[low:pos]and raw[pos]==original[pos]^1;low=pos+1
                assert raw[low:]==original[low:]
            else:assert raw==original
            hashes.append(dict(bank=bank,source_sha256=hashlib.sha256(raw).hexdigest(),panel_sha256=hashlib.sha256(panel).hexdigest()))
        assert f.read(1)==b''
    assert hashes[0]['panel_sha256']==hashes[2]['panel_sha256']!=hashes[1]['panel_sha256']
    return dict(full_pack_pairs=3,payload_bytes_each=PAYLOAD,all_original_padding_preserved=True,source_mutation_and_restore_verified=True,pack_arrays=hashes)

def cold_archive(root):
    witness=[io.decode(x)for x in io.plain(root,'cold-arrays.bin.gz.witness.jsonl',16*1024**2).read_bytes().splitlines()];assert len(witness)==512
    native=[io.decode(x)for x in io.plain(root,'arrays.bin.gz.witness.jsonl',16*1024**2).read_bytes().splitlines()];assert len(native)==1056
    grouped={i:[]for i in range(16)}
    for i,w in enumerate(witness):
        case,sample=i//32,i%32;slots=20480 if case<8 else 15476
        assert w['case']==case and w['slot']==sample*9973%slots and w['row']==(sample*67+13)%2560 and w['offset']==16
        base.oracle.witness_check(w)
        parent=native[(15 if case<8 else 27)*32+sample]
        assert all(w[k]==v for k,v in parent.items()if k!='case'),'Cold inputs/encoded weights differ from resident'
        grouped[case].append(w)
    arrays=[]
    with gzip.open(io.plain(root,'cold-arrays.bin.gz',8*1024**3),'rb')as f:
        for case in range(16):
            slots=20480 if case<8 else 15476;count=(slots+13)*2560+33
            assert struct.unpack('<4Q',read_exact(f,32))==(case,slots,0,count)
            h=hashlib.sha256()
            for offset in range(0,count*2,16384):
                n=min(16384,count*2-offset);a=read_exact(f,n);b=read_exact(f,n)
                base.oracle.chunk_check(a,b,offset,slots,count,16)
                for w in grouped[case]:
                    at=(16+w['slot']*2560+w['row'])*2-offset
                    if 0<=at<len(a):assert struct.unpack_from('<H',a,at)[0]==w['output_bits']
                h.update(a)
            arrays.append(dict(case=case,sha256=h.hexdigest()))
        assert f.read(1)==b''
    return dict(cold_full_array_pairs=16,cold_FP64_witnesses=512,cold_arrays=arrays)

def check(root,want):
    root=Path(root);assert len(want)==64 and all(c in'0123456789abcdef'for c in want)
    p=io.json_file(root,'plan.json');assert io.digest(root/'plan.json')==want
    assert p['schema']==SCHEMA and p['cases']==['fixture']and p['fixture_argv']==base.ARGV
    assert set(p['staged_sha256'])==set(p['staged_sizes'])==STAGE
    for n,h in p['staged_sha256'].items():
        f=io.plain(root,n,64*1024**2);assert io.digest(f)==h and f.stat().st_size==p['staged_sizes'][n]
    c=p['numerical_contract'];assert c['operator']=='q2-weight-panel'and c['target']=='gfx1151'
    assert c['m']==2560 and c['logical_k']==640 and c['physical_k']==768 and c['tile_rows']==48 and c['threads']==256 and c['graph_grid']==[20,657,1]
    assert c['fixture_binary_sha256']==p['staged_sha256']['fixture']
    io.exact_record(io.json_file(root,'fixture-exit.json'),dict(actual_exit_code=0,timed_out=False,argv=base.ARGV))
    assert io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[io.decode(x)for x in io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    extra=[io.decode(x)for x in io.plain(root,'panel-proof.jsonl',1024**2).read_bytes().splitlines()]
    view,timing=metadata(extra,c)
    log=base.log_check(events,c,argument_checker=lambda rows:arguments(rows,view))
    images=base.loaded_check(root,c,image_hashes=IMAGE_HASHES)
    arrays=base.archive_check(root);packing=pack_archive(root);cold=cold_archive(root)
    return dict(passed=True,plan_sha256=want,**log,**arrays,**packing,**cold,images=images,cold_and_pack_timing_samples=timing,actual_GPU_launch_proven=True,full_loaded_storage_exact=True,exact_bits=True,model_inference=False,quality_assessed=False,production_default_changed=False,model_performance_assessed=False,performance_assessed=False,operator_performance_assessed=True)
if __name__=='__main__':
    root=Path(sys.argv[1])
    try:r=check(root,sys.argv[2])
    except BaseException as e:r=dict(passed=False,error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items()if k not in ['arrays','cold_arrays','pack_arrays']}));raise SystemExit(0 if r['passed']else 1)
