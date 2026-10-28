# SPDX-License-Identifier: MIT
"""Independent retained-count Q2 component review; never model throughput."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


base = module('original_q2_component', HERE/'review-q2-code-reuse.py')
io, oracle = base.io, base.oracle
SCHEMA = 'synapse-lie.q2-compact-real-counts.v1'
ARGV = ['./fixture', '--qualify', 'arrays.bin.gz']
STAGE = base.STAGE | {'review-q2-compact-real-counts.py', 'real-routes.json'}
DATA_SHA = 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee'
IMAGES = {'parent':'3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0',
          'candidate':'35816dc1e0ae43aa69b03dfef26e0e73e5ba89cc48b2337201aec40db4f26d76'}
M, K, SLOTS, START = 2560, 640, 20480, 16
VALUES = (SLOTS+13)*M+33


def routes_check(data):
    assert data['schema'] == 'synapse-lie.real-iq2-route-envelope.v1'
    assert data['encoder'] == 'src/models/qwen_route.c:lie_qwen_route_prepare'
    routes = data['routes']; assert len(routes) == 48
    for i, row in enumerate(routes):
        assert type(row['sequence']) is int and row['sequence'] == i+1
        assert (row['tokens'], row['experts'], row['used']) == (2048, 512, 10)
        assert row['performance_valid'] is False
        counts = row['counts']
        assert len(counts) == 512 and all(type(v) is int and 0 <= v <= 2048 for v in counts)
        assert sum(counts) == SLOTS and row['state']['tile_rows'] == 48
        expected = [e | (tile << 16) for e, n in enumerate(counts)
                    for tile in range(((n+15)//16*16+47)//48)]
        assert row['state']['down_tiles'] == len(expected)
        assert row['map'][:len(expected)] == expected
    return routes


def graph_check(logs, routes, images):
    banks = [r for r in logs if 'graph_bank' in r]
    nodes = [r for r in logs if 'graph_node' in r]
    edges = [r for r in logs if 'graph_edge' in r]
    assert len(banks) == 48 and len(nodes) == 96
    assert edges == [dict(graph_edge=i, to=i+1) for i in range(95)]
    fields = {'graph_bank','weights','input','inverse','tiles','bounds','rows',
              'native_output','candidate_output'}
    allocations = set()
    for i, bank in enumerate(banks):
        assert set(bank) == fields and type(bank['graph_bank']) is int and bank['graph_bank'] == i+1
        for key in fields-{'graph_bank'}: io.integer(bank[key],1,2**64-1)
        assert bank['input'] == banks[0]['input'] and bank['inverse'] == banks[0]['inverse']
        assert bank['input'] != bank['inverse']
        for key in fields-{'graph_bank','input','inverse'}:
            assert bank[key] not in allocations and bank[key] not in (bank['input'],bank['inverse'])
            allocations.add(bank[key])
    for i, row in enumerate(nodes):
        arm, ordinal = divmod(i, 48); bank = banks[ordinal]
        role = 'candidate' if arm else 'parent'
        assert set(row) == {'graph_node','ordinal','arm','symbol','grid','block','dynamic_lds','arguments'}
        assert row['graph_node'] == i and row['ordinal'] == ordinal+1 and row['arm'] == arm
        assert all(type(row[k]) is int for k in ('graph_node','ordinal','arm','dynamic_lds'))
        assert row['symbol'] in (images[role]['symbol'], images[role]['display_name'])
        assert row['grid'] == [20, routes[ordinal]['state']['down_tiles'], 1]
        assert row['block'] == [256,1,1] and row['dynamic_lds'] == 0
        assert all(type(v) is int for v in row['grid']+row['block'])
        values = row['arguments']; assert len(values) == 12
        for value in values: io.integer(value,0,2**64-1)
        expected = [bank['weights'],bank['input'],bank['tiles'],bank['bounds'],bank['rows'],bank['rows'],
                    0,bank['candidate_output' if arm else 'native_output'],0,M,K,bank['inverse']]
        assert values == expected, 'Actual borrowed graph arguments differ'
    return dict(nodes=96,edges=95,arguments_per_function=12,actual_arguments=1152,
                distinct_weight_banks=48,shared_input_and_inverse=True,all_borrowed_arguments_checked=True)


def metadata(logs, routes, images):
    assert len(logs) == 733
    selectors = ['workload','graph_bank','graph_node','graph_edge','case',
                 'timing','device_binding_refusals','complete']
    assert all(int(r.get('route') is True)+sum(k in r for k in selectors) == 1 for r in logs)
    recorded_routes = [r for r in logs if r.get('route') is True]
    assert recorded_routes == [dict(route=True,ordinal=i+1,down_tiles=r['state']['down_tiles'],
        padded_rows=sum((n+15)//16*16 for n in r['counts']),slots=SLOTS) for i,r in enumerate(routes)]
    assert [r for r in logs if 'workload' in r] == [dict(workload='real48counts-synthetic-Q2-operands',
        data_sha256=DATA_SHA,distinct_weight_banks=48,row_permutation='synthetic-reverse-slots',model_inference=False)]
    graph = graph_check(logs,routes,images)
    cases = [r for r in logs if 'case' in r]
    assert len(cases) == 435
    for i, row in enumerate(cases):
        ordinal = i+1 if i < 48 else [1,24,48][i-48] if i < 51 else (i-51)%48+1
        if i >= 51:
            io.exact_record(row,dict(case=i,ordinal=ordinal,kind='timed_reference',
                                     reference=ordinal-1,exact_bits=True))
        else:
            expected = dict(case=i,ordinal=ordinal,kind='numeric' if i<48 else 'changed_graph',
                slots=SLOTS,offset=START,values=VALUES,fp64_samples=32,exact_bits=True,
                guards=True,required_stores=True,zero_input=i==50)
            assert set(row) == set(expected)|{'fp64_relative_rms','fp64_relative_peak'}
            io.exact_record({k:row[k] for k in expected},expected)
            assert base.number(row['fp64_relative_rms']) <= .002
            assert base.number(row['fp64_relative_peak']) <= .002
    assert [r for r in logs if 'device_binding_refusals' in r] == [dict(device_binding_refusals=18,output_unchanged=True)]
    io.exact_record(logs[-1],dict(complete=True,cases=435,graph_replays=3,timings=8,refusals=18,
        closed=True,archive_closed=True,borrowed_synthetic_bytes_verified=True,model_inference=False))
    return cases, graph


def timing_check(logs):
    rows = [r for r in logs if r.get('timing') is True]
    assert len(rows) == 8
    for i, row in enumerate(rows):
        expected = dict(timing=True,sample=i,warmup=i<2,order='BA' if i&1 else 'AB',
            repeats=3,conditioning_passes=2,route='eager48-Q2-distinct-banks',
            reference_first_case=51+i*48,verified_ordinals=48)
        assert set(row) == set(expected)|{'native_ms','candidate_ms'}
        io.exact_record({k:row[k] for k in expected},expected)
        assert base.number(row['native_ms']) > 0 and base.number(row['candidate_ms']) > 0
    strata = {}
    for order in ('all','AB','BA'):
        cells = [r for r in rows[2:] if order == 'all' or r['order'] == order]
        a = sum(r['native_ms'] for r in cells)/len(cells)
        b = sum(r['candidate_ms'] for r in cells)/len(cells)
        strata[order] = dict(native_ms=a,candidate_ms=b,latency_delta_percent=100*(b/a-1),
            favorable_pairs=sum(r['candidate_ms']<r['native_ms'] for r in cells),pairs=len(cells))
    return dict(scope='Complete48Q2-down operators,distinct encoded banks;eager stream-sync wall;synthetic operands',
                samples=rows,order_strata=strata,**strata['all'])


def archive_header(stream, case, row):
    header = stream.read(32); assert len(header) == 32, 'Truncated array header'
    trial, slots, zero, count = struct.unpack('<4Q',header)
    assert (trial,slots,zero) == (case,SLOTS,0), 'Archive case identity differs'
    if case >= 51:
        assert count == 0, 'Expected an explicit exact-array reference'
        reference = stream.read(8); assert len(reference) == 8, 'Truncated exact-array reference'
        ref = struct.unpack('<Q',reference)[0]
        assert ref == row['reference'] == (case-51)%48 and ref < 48, 'Wrong exact-array reference'
        return ref
    assert count == row['values'] == VALUES, 'Full array extent differs'
    return None


def arrays_check(root, cases):
    witness = [io.decode(line) for line in io.plain(root,'arrays.bin.gz.witness.jsonl',32*1024**2).read_bytes().splitlines()]
    assert len(witness) == 1632
    by_case = {i:[] for i in range(51)}; errors = {i:[] for i in range(51)}
    for i, row in enumerate(witness):
        case, sample = divmod(i,32)
        assert (row['case'],row['slot'],row['row'],row['offset']) == (case,(sample*9973)%SLOTS,(sample*67+13)%M,START)
        actual, expected = oracle.witness_check(row)
        by_case[case].append(row); errors[case].append((actual-expected,expected))
    for case, ref in ((48,0),(49,23),(50,47)):
        assert by_case[case][0]['input_bits'] != by_case[ref][0]['input_bits']
    assert all(not(x & 0x7fff) for w in by_case[50] for x in w['input_bits'])
    saved = []; unique_bytes = logical_bytes = 0
    path = io.plain(root,'arrays.bin.gz',16*1024**3)
    with gzip.open(path,'rb') as stream:
        for i, row in enumerate(cases):
            ref = archive_header(stream,i,row)
            if ref is not None:
                entry = dict(saved[ref],case=i,ordinal=row['ordinal'],archive_reference=ref)
            else:
                ha = hashlib.sha256(); hb = hashlib.sha256(); peak_bits = 0; cells = set()
                for offset in range(0,VALUES*2,16384):
                    size = min(16384,VALUES*2-offset); a = stream.read(size); b = stream.read(size)
                    peak_bits = max(peak_bits,oracle.chunk_check(a,b,offset,SLOTS,VALUES,START,zero=i==50))
                    for w in by_case[i]:
                        at = (START+w['slot']*M+w['row'])*2-offset
                        if 0 <= at < len(a):
                            assert struct.unpack_from('<H',a,at)[0] == w['output_bits']
                            cells.add((w['slot'],w['row']))
                    ha.update(a); hb.update(b)
                assert len(cells) == 32, 'Incomplete FP64/full-array binding'
                peak = oracle.bits16(peak_bits)
                err = math.fsum(e*e for e,_ in errors[i]); norm = math.fsum(v*v for _,v in errors[i])
                rms = math.sqrt(err/max(norm,1e-30)); relative = max(abs(e) for e,_ in errors[i])/max(peak,1e-30)
                assert rms <= .002 and relative <= .002
                if i == 50:
                    assert norm == err == peak_bits == 0
                else:
                    assert norm > 1e-12
                for actual, key in ((rms,'fp64_relative_rms'),(relative,'fp64_relative_peak')):
                    assert math.isclose(actual,row[key],rel_tol=2e-8,abs_tol=1e-12), 'Reported FP64 bound differs'
                entry = dict(case=i,ordinal=row['ordinal'],values=VALUES,sha256=ha.hexdigest(),
                    candidate_sha256=hb.hexdigest(),archive_reference=-1,
                    fp64_relative_rms=rms,fp64_relative_peak=relative)
                unique_bytes += VALUES*2
            logical_bytes += VALUES*2; saved.append(entry)
        assert stream.read(1) == b'', 'Trailing full-array data'
    return dict(full_array_or_exact_reference_pairs=435,unique_full_array_pairs=51,
        explicit_exact_references=384,unique_compared_bytes_per_arm=unique_bytes,
        logical_compared_bytes_per_arm=logical_bytes,encoded_FP64_witnesses=1632,
        arrays=saved,archive_sha256=io.digest(path),full_zero_input_checked=True,
        full_guards_and_required_stores_checked=True)


def check(root, expected_sha):
    root = Path(root); assert re.fullmatch('[0-9a-f]{64}',expected_sha)
    p = io.json_file(root,'plan.json'); assert io.digest(root/'plan.json') == expected_sha
    assert p['schema'] == SCHEMA and p['cases'] == ['fixture'] and p['fixture_argv'] == ARGV
    assert set(p['staged_sha256']) == set(p['staged_sizes']) == STAGE
    for name, want in p['staged_sha256'].items():
        path = io.plain(root,name,64*1024**2)
        assert io.digest(path) == want and path.stat().st_size == p['staged_sizes'][name]
    assert io.digest(root/'real-routes.json') == DATA_SHA
    data = io.json_file(root,'real-routes.json'); routes = routes_check(data)
    c = p['numerical_contract']
    assert c['operator'] == 'q2-compact-real-counts' and c['target'] == 'gfx1151'
    assert c['m'] == M and c['logical_k'] == K and c['physical_k'] == 768
    assert c['tile_rows'] == 48 and c['threads'] == 256
    assert c['graph_grids'] == [[20,r['state']['down_tiles'],1] for r in routes]
    assert c['graph_nodes'] == 96 and c['graph_edges'] == 95 and c['actual_arguments_per_function'] == 12
    assert c['real_route_source_sha256'] == DATA_SHA
    assert c['fixture_binary_sha256'] == p['staged_sha256']['fixture']
    io.exact_record(io.json_file(root,'fixture-exit.json'),dict(actual_exit_code=0,timed_out=False,argv=ARGV))
    assert not io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()
    logs = [io.decode(line) for line in io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    cases, graph = metadata(logs,routes,c['images'])
    timing = timing_check(logs)
    images = base.loaded_check(root,c,image_hashes=IMAGES)
    arrays = arrays_check(root,cases)
    return dict(passed=True,plan_sha256=expected_sha,actual_GPU_launch_proven=True,
        full_loaded_storage_exact=True,images=images,graph=graph,timing=timing,**arrays,
        real_route_source_sha256=DATA_SHA,captured_source_commit=data['source_commit'],
        captured_source_scope=data['scope'],current_model_route_distribution_claim=False,
        synthetic_weights_activations_and_row_permutations=True,exact_bits=True,
        model_inference=False,model_throughput_assessed=False,quality_assessed=False,
        normal_default_changed=False,component_performance_assessed=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = dict(passed=False,actual_GPU_launch_proven=False,component_performance_assessed=False,
                  model_inference=False,model_throughput_assessed=False,quality_assessed=False)
    try:
        result.update(check(root,sys.argv[2]))
    except Exception as error:
        result['error'] = repr(error)
    with (root/'independent-review.json').open('x') as stream:
        json.dump(result,stream,indent=2); stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
