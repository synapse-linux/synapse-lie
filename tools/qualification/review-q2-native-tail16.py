# SPDX-License-Identifier: MIT
"""Independent native16 metadata, actual graph, complete-array and cost gate."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

oracle = module('q2_array_oracle', Path(__file__).with_name('q2-array-oracle.py'))
images = module('original_loaded_image_gate', Path(__file__).with_name('review-q8-k-row-pairs.py'))
M, K, SLOTS, G = 2560, 640, 20480, 16
CORNERS = [[1], [17], [33], [49], [16,32,48,64,0],
           [0,1,15,16,17,31,32,33,47,48,49,63,64,65,96,97,127,128,129], [1,17,49]]

def expected_cases():
    cases = []
    def append(kind, ordinal, mode, slots=20480, offset=16, zero=False, ref=None):
        row = dict(case=len(cases), kind=kind, ordinal=ordinal, mode=mode, exact_bits=True)
        if ref is not None:
            row['reference'] = ref
        else:
            row.update(slots=slots, offset=offset, values=(slots+13)*M+2*G+1,
                       guards=True, zero=zero, fp64_samples=32)
        cases.append(row)
    for i, counts in enumerate(CORNERS):
        append('corner', 0, 0, sum(counts), 17 if i == 5 else 16, i == 6)
    for mode in range(2):
        first = len(cases)
        for ordinal in range(1, 49):
            append('real_graph', ordinal, mode)
        if mode == 0:
            for _ in range(3): append('changed_graph', 24, mode)
        for route in range(2):
            for sample in range(8):
                for ordinal in range(1, 49): append('reference', ordinal, mode, ref=first+ordinal-1)
    assert len(cases) == 1642
    return cases

def numeric_metadata(logs):
    actual = [x for x in logs if 'case' in x]
    expected = expected_cases()
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert all(type(a[k]) is type(v) and a[k] == v for k, v in e.items()), 'Numerical case identity'
        extra = set() if e['kind'] == 'reference' else {'fp64_relative_rms', 'fp64_relative_peak'}
        assert set(a) == set(e) | extra, 'Unexpected case fields'
        for k in extra:
            assert type(a[k]) in (int, float) and math.isfinite(a[k]) and 0 <= a[k] <= .002
    return actual

def metadata_hash(values):
    return hashlib.sha256(struct.pack('<' + str(len(values)) + 'i', *values)).hexdigest()

def route_facts(route, mode):
    counts = route['counts']; native, tail, bounds, rows = [], [], [0], []
    down = route['state']['down_tiles']; source = route['map']
    cursor = 0
    for e, count in enumerate(counts):
        padded = (count + 15) // 16 * 16
        for row in range(padded):
            slot = -1
            if row < count:
                slot = SLOTS - 1 - cursor; cursor += 1
                if mode: slot = (slot * 37 + 17) % SLOTS
            rows.append(slot)
        bounds.append(len(rows))
    assert cursor == SLOTS
    for d in source[:down]:
        expert, tile = d & 65535, d >> 16
        padded = (counts[expert] + 15) // 16 * 16
        if padded - tile * 48 == 16 and tile * 3 <= 32767:
            tail.append(expert | ((tile * 3) << 16))
        else: native.append(d)
    partition = native + tail + source[down:]
    return dict(down_tiles=down, native_tiles=len(native), tail_tiles=len(tail),
        map_tiles=len(source), padded_rows=len(rows), bounds_sha256=metadata_hash(bounds),
        rows_sha256=metadata_hash(rows), map_native_sha256=metadata_hash(source),
        map_partition_sha256=metadata_hash(partition))

def graph_contract(logs, routes, symbols):
    assert set(symbols) == {'native48', 'native16'} and len(set(symbols.values())) == 2
    addresses = ['weights','input','inverse','bounds','rows','tiles_native',
                 'tiles_partition','output_native','output_candidate']
    bank_rows = [x for x in logs if 'bank' in x]
    assert len(bank_rows) == 96
    banks = {}
    for i, b in enumerate(bank_rows):
        mode, ordinal = i // 48, i % 48 + 1
        expected = route_facts(routes[ordinal-1], mode)
        assert set(b) == {'bank','mode'} | set(expected) | set(addresses)
        assert type(b['bank']) is int and b['bank'] == ordinal and type(b['mode']) is int and b['mode'] == mode
        assert all(type(b[k]) is type(v) and b[k] == v for k,v in expected.items()), 'Actual route metadata digest differs'
        sizes = [512*M*252, SLOTS*K*2, SLOTS*4, 513*4, b['padded_rows']*4,
                 b['map_tiles']*4, b['map_tiles']*4, SLOTS*M*2, SLOTS*M*2]
        spans = []
        for key, size in zip(addresses, sizes):
            p = b[key]; alignment = 16 if key == 'weights' else 2 if key in ('input','output_native','output_candidate') else 4
            assert type(p) is int and p > 0 and p < 2**64-size and p % alignment == 0
            assert all(p+size <= q or q+n <= p for q,n in spans), 'Aliased numerical/metadata spans'
            spans.append((p, size))
        if mode:
            assert all(b[k] == banks[0,ordinal][k] for k in addresses), 'Unexpected reallocation between modes'
        banks[mode,ordinal] = b
    for mode in range(2):
        unique = []
        for ordinal in range(1,49):
            b = banks[mode,ordinal]
            assert b['input'] == banks[mode,1]['input'] and b['inverse'] == banks[mode,1]['inverse']
            for key,size in [('weights',512*M*252),('output_native',SLOTS*M*2),('output_candidate',SLOTS*M*2)]:
                p=b[key]; assert all(p+size<=q or q+n<=p for q,n in unique), 'Distinct banks overlap';unique.append((p,size))
    groups = {f'all-{mode}-{arm}':[(mode,o,arm,part) for o in range(1,49)
        for part in range(2 if arm else 1)] for mode in range(2) for arm in range(2)}
    groups['changed'] = [(0,24,0,0),(0,24,1,0),(0,24,1,1)]
    for field in ('graph_node','graph_edge','graph_binding'):
        assert {x[field] for x in logs if field in x} == set(groups), 'Missing actual graph role'
    nodes_total = edges_total = 0
    for label, sequence in groups.items():
        nodes = [x for x in logs if x.get('graph_node') == label]
        edges = [x for x in logs if x.get('graph_edge') == label]
        summaries = [x for x in logs if x.get('graph_binding') == label]
        assert len(nodes) == len(sequence) and len(edges) == len(sequence)-1
        assert summaries == [dict(graph_binding=label,nodes=len(sequence),edges=len(sequence)-1,explicit_arguments=len(sequence)*12)]
        assert all(type(summaries[0][k]) is int for k in ('nodes','edges','explicit_arguments'))
        assert all(type(e[k]) is int for e in edges for k in ('from','to'))
        assert edges == [dict(graph_edge=label,**{'from':i,'to':i+1}) for i in range(len(sequence)-1)]
        for index,(node,(mode,o,arm,part)) in enumerate(zip(nodes,sequence)):
            assert all(type(node[k]) is int for k in ('index','ordinal','arm','part','dynamic_lds'))
            assert all(type(v) is int for k in ('grid','block','arguments') for v in node[k])
            b=banks[mode,o]; width=16 if arm and part else 48
            tiles=b['down_tiles'] if not arm else b['tail_tiles'] if part else b['native_tiles']
            pointer=b['tiles_native'] if not arm else b['tiles_partition']+(b['native_tiles']*4 if part else 0)
            args=[b['weights'],b['input'],pointer,b['bounds'],b['rows'],b['rows'],0,
                  b['output_candidate' if arm else 'output_native'],0,M,K,b['inverse']]
            assert node == dict(graph_node=label,index=index,ordinal=o,arm=arm,part=part,
                symbol=symbols['native16' if width==16 else 'native48'],grid=[20,tiles,1],
                block=[256,1,1],dynamic_lds=0,arguments=args), 'Actual full graph binding differs'
        nodes_total += len(nodes); edges_total += len(edges)
    assert nodes_total == 291 and edges_total == 286
    return dict(graphs=5,nodes=nodes_total,edges=edges_total,explicit_arguments=nodes_total*12,
                actual_slot_maps_independently_reconstructed=96)

def array_records(archive, witness_path, cases):
    witnesses = [json.loads(x) for x in Path(witness_path).read_text().splitlines()]
    numeric = [c for c in cases if c['kind'] != 'reference']
    assert len(witnesses) == len(numeric)*32, 'Encoded witness count'
    by_case = {}; original_inputs = {}; changed_inputs = {}
    for i,c in enumerate(numeric):
        pairs=[]
        for j,w in enumerate(witnesses[i*32:i*32+32]):
            slot,row=(j*9973)%c['slots'],(j*67+13)%M
            assert (w['case'],w['slot'],w['row'],w['offset']) == (c['case'],slot,row,c['offset'])
            expected_inv=(-1 if slot%7==0 else 1)*(.5 if slot%3==0 else 1 if slot%3==1 else 2)
            assert w['inverse'] == expected_inv
            actual,expected=oracle.witness_check(w)
            if c['kind']=='real_graph':
                key=(slot,row)
                if key in original_inputs: assert w['input_bits']==original_inputs[key], 'Ordinary shared input differs'
                original_inputs[key]=w['input_bits']
            if c['kind']=='changed_graph':
                pass_index=c['case']-55; key=(slot,row)
                previous=changed_inputs.get(key,original_inputs[key])
                expected_input=[struct.unpack('<H',struct.pack('<e',oracle.bits16(v)*-.5+(pass_index+1)/16))[0] for v in previous]
                assert w['input_bits']==expected_input, 'Changed graph activation ignored'
                changed_inputs[key]=w['input_bits']
            pairs.append((w,actual,expected))
        by_case[c['case']]=pairs
    saved={}; unique=logical=0
    with gzip.open(archive,'rb') as stream:
        for c in cases:
            header=stream.read(32); assert len(header)==32, 'Short numerical header'
            trial,slots,start,count=struct.unpack('<4Q',header)
            assert (trial,slots,start)==(c['case'],c.get('slots',SLOTS),0), 'Array identity'
            if c['kind']=='reference':
                assert count==0
                raw=stream.read(8); assert len(raw)==8
                ref=struct.unpack('<Q',raw)[0]
                assert ref==c['reference'] and ref in saved and saved[ref]['ordinal']==c['ordinal'] and saved[ref]['mode']==c['mode'], 'Wrong full-array reference'
                assert slots == saved[ref]['slots'], 'Reference slot extent differs'
                entry={**saved[ref], 'case':c['case'],'reference':ref}
            else:
                assert count==c['values'], 'Full array extent'
                ha=hashlib.sha256();hb=hashlib.sha256();peak=0;cells=set()
                for off in range(0,count*2,16384):
                    size=min(16384,count*2-off);a=stream.read(size);b=stream.read(size)
                    peak=max(peak,oracle.chunk_check(a,b,off,slots,count,c['offset'],zero=c['zero']))
                    for w,_,_ in by_case[c['case']]:
                        at=(c['offset']+w['slot']*M+w['row'])*2-off
                        if 0<=at<len(a):
                            assert struct.unpack_from('<H',a,at)[0]==w['output_bits'], 'Witness not bound to complete array'
                            cells.add((w['slot'],w['row']))
                    ha.update(a);hb.update(b)
                assert len(cells)==32, 'Incomplete witness binding'
                pairs=by_case[c['case']]
                err=math.fsum((a-e)**2 for _,a,e in pairs);norm=math.fsum(e*e for _,_,e in pairs)
                rms=math.sqrt(err/max(norm,1e-30));rel=max(abs(a-e)for _,a,e in pairs)/max(oracle.bits16(peak),1e-30)
                assert c['zero'] or norm>1e-12
                assert rms<=.002 and rel<=.002
                for actual,key in [(rms,'fp64_relative_rms'),(rel,'fp64_relative_peak')]:
                    assert math.isclose(actual,c[key],rel_tol=2e-8,abs_tol=1e-12), 'Reported FP64 error differs'
                entry=dict(case=c['case'],ordinal=c['ordinal'],mode=c['mode'],slots=slots,sha256=ha.hexdigest(),candidate_sha256=hb.hexdigest(),reference=-1,bytes=count*2)
                if c['kind']=='changed_graph':
                    assert entry['sha256']!=saved[c['case']-1 if c['case']>55 else 30]['sha256'], 'Changed input produced stale graph output'
                unique+=count*2
            saved[c['case']]=entry;logical+=entry['bytes']
        assert not stream.read(1), 'Trailing numerical bytes'
    return dict(full_array_pairs=len(numeric),timed_complete_array_references=len(cases)-len(numeric),
        fp64_witnesses=len(witnesses),exact_bits=True,guards=True,arrays=list(saved.values()),
        unique_parent_bytes=unique,logical_parent_bytes=logical,changed_graph_inputs_verified=True)

def timing(logs):
    result={}
    rows=[x for x in logs if x.get('timing') is True]
    assert len(rows)==32
    for mode in range(2):
        for route in ('prepare_upload_eager_wall','prepared_graph_wall'):
            selected=[x for x in rows if x['mode']==mode and x['route']==route]
            assert len(selected)==8
            for sample,x in enumerate(selected):
                assert all(type(x[k]) is int for k in ('mode','sample','first_arm','passes','operators_per_pass','verified_operators','reference_first_case'))
                first=(58 if not mode else 874)+(384 if route=='prepared_graph_wall' else 0)+sample*48
                assert x['sample']==sample and x['warmup'] is (sample<2) and x['first_arm']==sample%2
                assert x['passes']==3 and x['operators_per_pass']==48 and x['verified_operators']==48 and x['reference_first_case']==first
                assert all(type(x[k])in(int,float)and math.isfinite(x[k])and x[k]>0 for k in('native_ms','candidate_ms'))
            measured=selected[2:];a=sum(x['native_ms']for x in measured)/6;b=sum(x['candidate_ms']for x in measured)/6
            result[f'{mode}:{route}']=dict(native_ms_per_48=a,candidate_ms_per_48=b,
                native_ms_per_operator=a/48,candidate_ms_per_operator=b/48,
                latency_delta_percent=(b/a-1)*100,favorable_pairs=sum(x['candidate_ms']<x['native_ms']for x in measured),
                measured_pairs=6,samples=selected,preparation_and_upload_included=route=='prepare_upload_eager_wall',
                order_strata=[dict(first_arm=arm,latency_delta_percent=(sum(x['candidate_ms']for x in measured if x['first_arm']==arm)/sum(x['native_ms']for x in measured if x['first_arm']==arm)-1)*100)for arm in range(2)])
    return result

def check(root, expected_sha):
    root=Path(root);raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
    p=json.loads(raw);assert p['schema']=='synapse-lie.q2-native-tail16-component.v1' and p['cases']==['fixture']
    for name,want in p['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==want,name
    assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
    capture=(root/'route-envelope.json').read_bytes();assert hashlib.sha256(capture).hexdigest()==p['capture_sha256']
    routes=json.loads(capture)['routes'];assert len(routes)==48
    logs=[json.loads(x)for x in(root/'fixture.jsonl').read_text().splitlines()]
    assert logs[0]==dict(workload='q2-native-tail16',capture_sha256=p['capture_sha256'],weight_banks=48,slot_modes=2,new_quantization=False,model_inference=False)
    assert len(logs)==2354 and all(sum(k in x for k in('workload','bank','graph_node','graph_edge','graph_binding','case','timing','complete'))==1 for x in logs)
    assert logs[-1]==dict(complete=True,cases=1642,full_array_pairs=106,timed_references=1536,graphs=5,timings=32,refusals=11,closed=True,archive_closed=True,model_inference=False)
    cases=numeric_metadata(logs);graph=graph_contract(logs,routes,p['graph_symbols'])
    result=array_records(root/'arrays.bin.gz',root/'arrays.bin.gz.witness.jsonl',cases)
    result.update(graph_contract=graph,timing=timing(logs),loaded_codeobjects=images.loaded(root,p),
                  model_inference=False,quality_assessed=False,new_quantization=False)
    return result

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
