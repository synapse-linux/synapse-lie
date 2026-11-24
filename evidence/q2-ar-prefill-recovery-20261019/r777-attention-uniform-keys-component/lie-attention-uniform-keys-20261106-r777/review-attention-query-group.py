# SPDX-License-Identifier: MIT
"""Independent full-array and FP64 component oracle; never a model-speed gate."""
import argparse
import json
import math
from pathlib import Path
import struct
import numpy as np

WIDTH, KV_WIDTH, PITCH, GUARD = 6144, 512, 2050, 128
PAIR_ABS, PAIR_REL, ORACLE_ABS, ORACLE_REL = 5e-4, 5e-4, 1e-3, 1e-3


def specs():
    out = []
    def add(n, start, pattern, selected, gate=True, graph=False, timed=False):
        out.append(dict(index=len(out), n=n, start=start, pattern=pattern,
                        selected=selected, seed=0x9e3779b9 ^ len(out), gate=gate,
                        graph=graph, timed=timed))
    for args in [(1,0,0,0,False),(4,0,0,0),(7,125,2,13),(5,65529,2,512),
                 (3,65536,2,512),(5,131067,2,512),(1,262143,2,513),
                 (1,262143,2,514),(3,16384,1,0),(3,32768,3,17),
                 (17,508,2,13),(3,0,1,0,False)]:
        add(*args)
    for _ in range(3):
        add(7,131065,2,512,True,True)
    for depth in (8192,32768,131072,262144):
        add(2048,depth-2048,4,512,True,False,True)
        add(2048,depth-2048,5,512,True,False,True)
    return out


def mix(x):
    x = np.asarray(x, dtype=np.uint32)
    with np.errstate(over='ignore'):
        x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
        x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def values(indices, seed, salt, amplitude=1):
    return ((mix(np.asarray(indices,dtype=np.uint32) ^ np.uint32(seed ^ salt)) & 1023)
            .astype(np.int32) - 512).astype(np.float64) * (amplitude/512)


def masks(s, root):
    if s['pattern'] == 4:
        p = root / ('mask-' + str(s['start']+s['n']) + '.bin')
        assert p.is_file() and not p.is_symlink() and p.stat().st_size == s['n']*PITCH*4
        return np.frombuffer(p.read_bytes(),dtype='<u4').reshape(s['n'],PITCH)
    out = np.full((s['n'],PITCH),0xffffffff,dtype=np.uint32)
    words = (s['start']+s['n']+127)//128
    out[:,:words] = 0
    for r in range(s['n']):
        if s['pattern'] == 1:
            out[r,:words] = 0xffffffff
        elif s['pattern']:
            available = s['start']//4 if s['pattern']==5 else (s['start']+r+1)//4
            selected = min(s['selected'],available)
            base = int(mix(s['seed'] ^ (0 if s['pattern']==5 else r))) % available if available else 0
            for j in range(selected):
                b = (base+j) % available
                out[r,b//32] |= np.uint32(1 << (b%32))
    return out


def oracle_rows(s):
    bounded = s.get('bounded_FP64',False)
    assert type(bounded) is bool
    assert not bounded or (s['n']==2048 and s['graph'] and not s['timed'])
    return [0,s['n']//2,s['n']-1] if s['timed'] or bounded else list(range(s['n']))


def fp64(s, mask, rows):
    """Independent vector dot/softmax/value reduction over visible key positions."""
    result = np.zeros((len(rows),24,256),dtype=np.float64)
    dims = np.arange(256,dtype=np.uint32)
    for ri,r in enumerate(rows):
        pos = s['start']+r
        keys = np.arange(pos+1,dtype=np.uint32)
        blocks = keys//4
        selected = ((mask[r,blocks//32] >> (blocks%32)) & 1) != 0
        keys = keys[selected | (blocks >= (pos+1)//4)]
        if len(keys)==0:
            continue
        for kh in range(2):
            indices = keys[:,None]*KV_WIDTH + kh*256 + dims[None,:]
            # Values are dyadic in [-1,1], exactly representable in F16.
            k = values(indices,s['seed'],0x33333333)
            v = np.zeros_like(k) if s['pattern']==3 else values(indices,s['seed'],0x44444444)
            for h in range(kh*12,(kh+1)*12):
                qi = np.uint32(r*WIDTH+h*256)+dims
                q = values(qi,s['seed'],0x11111111,4)
                scores = (k @ q)/16
                probabilities = np.exp(scores-np.max(scores))
                probabilities /= np.sum(probabilities)
                result[ri,h] = probabilities @ v
                if s['gate']:
                    g = values(qi,s['seed'],0x22222222,4)
                    result[ri,h] /= 1+np.exp(-g)
    assert np.isfinite(result).all()
    return result.reshape(len(rows),WIDTH)


def check_archive(path, expected=None, *, exact_pair=False, candidate_queries=1):
    assert __debug__, 'Assertions must remain enabled'
    assert candidate_queries in (1,4)
    path = Path(path)
    expected = specs() if expected is None else expected
    assert path.is_file() and not path.is_symlink() and 12 <= path.stat().st_size < 2**31
    records = []
    with path.open('rb') as stream:
        def take(n):
            assert 0 <= n <= 2048*WIDTH*4
            data = stream.read(n)
            assert len(data)==n, 'Truncated full-array archive'
            return data
        assert take(8)==b'LIEAQG1\0'
        assert struct.unpack('<I',take(4))[0]==len(expected)
        for s in expected:
            n = s['n']
            first = (n-1)//4*4
            rows = oracle_rows(s)
            wanted = (s['index'],n,s['start'],PITCH,s['pattern'],s['selected'],s['seed'],
                      int(s['gate']),int(s['graph']),int(s['timed']),len(rows),first,
                      n*WIDTH,n,(n+3)//4,0)
            assert struct.unpack('<16I',take(64))==wanted, 'Record identity/geometry differs'
            before = np.frombuffer(take(n*PITCH*4),dtype='<u4').reshape(n,PITCH)
            after = np.frombuffer(take(n*PITCH*4),dtype='<u4').reshape(n,PITCH)
            assert np.array_equal(before,after), 'Input mask changed'
            assert np.array_equal(before,masks(s,path.parent)), 'Frozen mask recipe differs'
            parent = np.frombuffer(take(n*WIDTH*4),dtype='<f4').reshape(n,WIDTH)
            candidate = np.frombuffer(take(n*WIDTH*4),dtype='<f4').reshape(n,WIDTH)
            for a in (parent,candidate):
                assert np.isfinite(a).all() and np.all(a != -12345), 'Nonfinite/unwritten result'
            delta = np.abs(parent.astype(np.float64)-candidate)
            if exact_pair:
                assert parent.tobytes()==candidate.tobytes(), 'Full-output exact-to-parent bits differ'
            assert np.all(delta <= PAIR_ABS+PAIR_REL*np.abs(parent.astype(np.float64))), 'Full-output paired bound'
            for a in (parent,candidate):
                tail = np.frombuffer(take((n-first)*WIDTH*4),dtype='<f4').reshape(n-first,WIDTH)
                assert tail.tobytes()==a[first:].tobytes(), 'Final-group result differs'
            assert list(struct.unpack('<'+'I'*len(rows),take(len(rows)*4)))==rows
            recorded = np.frombuffer(take(len(rows)*WIDTH*8),dtype='<f8').reshape(len(rows),WIDTH)
            truth = fp64(s,before,rows)
            assert np.isfinite(recorded).all() and np.allclose(recorded,truth,rtol=1e-11,atol=1e-11), 'Independent FP64 oracle differs'
            errors = []
            for a in (parent,candidate):
                error = np.abs(a[rows].astype(np.float64)-truth)
                assert np.all(error <= ORACLE_ABS+ORACLE_REL*np.abs(truth)), 'FP64 numerical bound'
                errors.append(float(np.max(error)))
            assert take(4*GUARD)==b'\xa5'*(4*GUARD), 'Output guard changed'
            by_query = np.max(delta,axis=1)
            by_dim = np.max(delta.reshape(n,24,256),axis=(0,1))
            per_head = np.max(delta.reshape(n,24,256),axis=2)
            native_row = ((np.arange(n)[:,None]%4)*12 + np.arange(24)[None,:]%12)%16
            candidate_row = ((np.arange(n)[:,None]%candidate_queries)*12 + np.arange(24)[None,:]%12)%16
            native_mod = [float(np.max(per_head[native_row==i])) if np.any(native_row==i) else 0 for i in range(16)]
            candidate_mod = [float(np.max(per_head[candidate_row==i])) if np.any(candidate_row==i) else 0 for i in range(16)]
            records.append(dict(index=s['index'],rows=n,start=s['start'],complete_elements=n*WIDTH,
                FP64_rows=rows,pair_max_abs=float(np.max(delta)),parent_FP64_max_abs=errors[0],
                candidate_FP64_max_abs=errors[1],
                pair_error_by_native_packed_row_mod16=native_mod,
                pair_error_by_candidate_packed_row_mod16=candidate_mod,
                pair_error_by_query_mod16=[float(np.max(by_query[i::16])) if i<n else 0 for i in range(16)],
                pair_error_by_dim_mod16=[float(np.max(by_dim[i::16])) for i in range(16)]))
        assert take(8)==b'END1'+struct.pack('<I',len(expected))
        assert not stream.read(1), 'Trailing archive bytes'
    return dict(passed=True,complete_array_records=len(records),records=records,
                complete_elements_checked=sum(r['complete_elements'] for r in records),
                actual_GPU_launch_proven=False,model_performance_assessed=False)


def check_log(path, expected=None, *, wave_staging=False,
              candidate_stem='WmmaWaveOwnedKAttentionKernel', complete_chunk=False):
    assert candidate_stem in ('WmmaWaveOwnedKAttentionKernel','WmmaQkPrunedAttentionKernel','WmmaQkTaggedAttentionKernel','WmmaTaggedUniformKeysKernel')
    assert type(complete_chunk) is bool
    assert complete_chunk == (candidate_stem=='WmmaTaggedUniformKeysKernel')
    assert not complete_chunk or wave_staging
    assert wave_staging or candidate_stem=='WmmaWaveOwnedKAttentionKernel'
    expected = specs() if expected is None else expected
    arm_field = 'arm' if wave_staging else 'width'
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert events and all(isinstance(e,dict) and e.get('event') in ('graph','numeric','timing','final') for e in events)
    numeric = [e for e in events if e['event']=='numeric']
    assert [e['index'] for e in numeric]==[s['index'] for s in expected]
    for e,s in zip(numeric,expected):
        assert e['rows']==s['n'] and e['start']==s['start'] and e['FP64_rows']==len(oracle_rows(s))
        for k in ('passed','immutable','guards','replay','last_group'):
            assert e[k] is True
        assert e['refusals']==8
        for k in ('pair_max_abs','parent_FP64_max_abs','candidate_FP64_max_abs'):
            assert type(e[k]) in (float,int) and math.isfinite(e[k]) and e[k]>=0
        if wave_staging:
            assert e['pair_max_abs']==0, 'Exact-to-parent numerical log differs'
    timings = [e for e in events if e['event']=='timing']
    assert len(timings)==12*sum(s['timed'] for s in expected)
    for s in expected:
        rows = [e for e in timings if e['index']==s['index']]
        assert len(rows)==(12 if s['timed'] else 0)
        for j,e in enumerate(rows):
            width = (1 if j%2 else 4) if j<4 else (4 if (j-4)%4 in (0,3) else 1)
            assert e['sample']==j and e[arm_field]==width and e['warmup'] is (j<4)
            assert all(type(e[k]) in (float,int) and math.isfinite(e[k]) and e[k]>0 for k in ('hip_ms','wall_ms'))
            assert events.index(next(n for n in numeric if n['index']==s['index'])) < events.index(e)
    graphs = [e for e in events if e['event']=='graph']
    graph_cases = [s for s in expected if s['graph']]
    graph_groups = []
    for s in graph_cases:
        if not graph_groups or (s['n'],s['start']) != (graph_groups[-1][0]['n'],graph_groups[-1][0]['start']):
            graph_groups.append([])
        graph_groups[-1].append(s)
    assert len(graphs)==2*len(graph_groups)
    expected_graphs = [(group[0],width) for group in graph_groups for width in (4,1)]
    for e,(s,width) in zip(graphs,expected_graphs,strict=True):
        parent = 'WmmaQkTaggedAttentionKernel' if complete_chunk else 'WmmaCausalAttentionKernel'
        specialized = width==1 and (not complete_chunk or s['n']==2048)
        stem = candidate_stem if wave_staging and specialized else parent
        query_rows = 4 if wave_staging else width
        symbol = ('_ZN3lie8qwen_hip9attention'+str(len(stem))+stem+'ILj'+str(query_rows)+
                  'ELj16ELb1ELb'+str(int(s['start']>=65536))+'ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj')
        assert e[arm_field]==width and e['symbol']==symbol and e['nodes']==1 and e['edges']==0
        assert e['grid']==[(s['n']+query_rows-1)//query_rows,2,1]
        assert e['block']==[256,1,1] and e['arguments_exact'] is True
        assert events.index(e) < events.index(next(n for n in numeric if n['index']==s['index']))
    final = [e for e in events if e['event']=='final']
    assert len(final)==1 and events[-1] is final[0]
    f=final[0]
    assert f['records']==len(expected)
    for k in ('complete','cleanup','archive_closed','loaded_images'):
        assert f[k] is True
    assert f['model_inference'] is False and f['model_performance_assessed'] is False
    return dict(passed=True,numeric_records=len(numeric),timing_samples=len(timings),
                changed_input_graph_replays=len(graph_cases),timings=timings)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--log',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--wave-staging',action='store_true',help='Require exact bits and native four-query geometry in both arms')
    a=p.parse_args()
    result=check_archive(a.root/'arrays.bin',exact_pair=a.wave_staging,
                         candidate_queries=4 if a.wave_staging else 1)
    result['log']=check_log(a.log,wave_staging=a.wave_staging)
    result['exactness_class']='exact-to-parent' if a.wave_staging else 'tolerance'
    numeric = [e for e in map(json.loads,a.log.read_text().splitlines()) if e.get('event')=='numeric']
    for actual,logged in zip(result['records'],numeric):
        assert actual['index']==logged['index']
        for k in ('pair_max_abs','parent_FP64_max_abs','candidate_FP64_max_abs'):
            assert math.isclose(actual[k],logged[k],rel_tol=1e-7,abs_tol=1e-11), 'Logged numerical summary differs'
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,complete_array_records=result['complete_array_records'],
                         complete_elements_checked=result['complete_elements_checked'],
                         model_performance_assessed=False)))


if __name__=='__main__':
    main()
