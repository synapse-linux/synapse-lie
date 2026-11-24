# SPDX-License-Identifier: MIT
"""Exact-to-parent full outputs; independent raw/FP64 errors are diagnostics."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

CASES = [(1024,0,0,0),(1025,1,1,1),(2048,0,2,2),(2049,262144,0,1),
         (4096,4096,1,0),(6144,131072,2,2),(8192,262144,0,2)]
G = 32
Q_SENTINEL = np.float32(-83.125).view(np.uint32).item()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def mix(x):
    x &= 0xffffffff
    x = ((x ^ (x >> 16))*0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15))*0x846ca68b) & 0xffffffff
    return x ^ (x >> 16)


def gamma(bank, key):
    values = []
    for col in range(256):
        x = mix(bank*97+col*19+(31 if key else 7))
        value = (64 if key else 96) + x%63-31
        values.append(0 if col%37 == 0 else (-1 if x&128 else 1)*value/64)
    return np.array(values, dtype=np.float64)


def literal_reference(path):
    data = Path(path).read_bytes()
    need(len(data) == 8+3*3*3*13312*4 and data[:8] == b'LIEAQI01', 'Literal-reference size/magic')
    values = np.frombuffer(data[8:], dtype='<i4').reshape(3,3,3,52,256)
    need(np.all(np.abs(values.astype(np.int64)) <= 13107200), 'Literal-reference bound')
    return values


def normalized(reference, case, epoch, key):
    rows, position, bank, rope = case
    classes = np.arange(rows)%3
    raw = reference[bank,(bank+epoch)%3][classes]
    heads = raw[:,48:50,:] if key else raw[:,0:48:2,:]
    values = np.ldexp(heads.astype(np.float64), -19).transpose(1,0,2)
    denominator = np.sqrt(np.sum(values*values, axis=2, keepdims=True)/256 + float(np.float32(0.00001)))
    values = values/denominator*gamma(bank,key)
    physical = position+np.arange(rows, dtype=np.int64)
    pair = np.arange(32)
    positions = np.broadcast_to(physical[:,None], (rows,32))
    if rope:
        axis = np.where((pair%3 == 1)&(pair<33),1,np.where((pair%3 == 2)&(pair<30),2,0))
        prefix_positions = np.where(axis[None,:] == 1, -physical[:,None]-7,
            np.where(axis[None,:] == 2, physical[:,None]//2+23, physical[:,None]))
        positions = np.where(physical[:,None] < position+rows//2, prefix_positions, physical[:,None]-17)
    frequencies = ((pair+13*bank)%32+1)/2048 if rope == 2 else np.power(10000.0,-pair/32.0)
    angle = positions*frequencies
    sine, cosine = np.sin(angle), np.cos(angle)
    if rope == 2:
        sine *= 1.125
        cosine *= 1.125
    lo, hi = values[:,:,:32].copy(), values[:,:,32:64].copy()
    values[:,:,:32] = lo*cosine-hi*sine
    values[:,:,32:64] = lo*sine+hi*cosine
    return values


def shape(case):
    rows, position, _, _ = case
    padded = (rows+127)//128*128+1
    return padded, padded*6144+2*G, (position+rows+3)*512+2*G


def read_exact(stream, count):
    data = stream.read(count)
    need(len(data) == count, 'Short attention archive')
    return data


def read_arrays(stream, case):
    _, qcount, kcount = shape(case)
    return [np.frombuffer(read_exact(stream,qcount*4),dtype='<u4') for _ in range(2)] + [
        np.frombuffer(read_exact(stream,kcount*2),dtype='<u2') for _ in range(2)]


def native_hash(words, padded):
    digest = hashlib.sha256()
    digest.update(words[:G].tobytes())
    body = words[G:-G].reshape(24,padded,256)
    for row in range(padded):
        digest.update(body[:,row,:].tobytes())
    digest.update(words[-G:].tobytes())
    return digest.hexdigest()


def check_arrays(a, b, reference, case, epoch):
    rows, position, bank, _ = case
    padded, qcount, kcount = shape(case)
    need([x.size for x in a] == [qcount,qcount,kcount,kcount], 'Output extent')
    need(len(a) == len(b) == 4 and all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)), 'Whole native/candidate output mismatch')
    q, gate = [x[G:-G].view('<f4').reshape(24,padded,256) for x in a[:2]]
    for data in a[:2]:
        need(np.all(data[:G] == Q_SENTINEL) and np.all(data[-G:] == Q_SENTINEL), 'Q/gate outer guard')
        need(np.all(data[G:-G].reshape(24,padded,256)[:,rows:,:] == Q_SENTINEL), 'Q/gate row tail')
    begin, end = G+position*512, G+(position+rows)*512
    for data in a[2:]:
        need(np.all(data[:begin] == 0x7e55) and np.all(data[end:] == 0x7e55), 'Untouched KV guard/prefix/tail')
    need(np.isfinite(q[:,:rows,:]).all() and np.all(q[:,:rows,:] != -83.125), 'Unwritten/nonfinite query')
    need(np.isfinite(gate[:,:rows,:]).all() and np.all(gate[:,:rows,:] != -83.125), 'Unwritten/nonfinite gate')
    classes = np.arange(rows)%3
    raw = reference[bank,(bank+epoch)%3][classes]
    expected_gate = np.ldexp(raw[:,1:48:2,:].astype('<f4'),-19).transpose(1,0,2)
    expected_v = np.ldexp(raw[:,50:52,:].astype('<f4'),-19).reshape(rows,512).astype('<f2').view('<u2')
    values = a[3][begin:end].view('<f2').reshape(rows,512)
    need(np.isfinite(values).all(), 'Unwritten/nonfinite V')
    keys = a[2][begin:end].view('<f2').reshape(rows,2,256).transpose(1,0,2).astype(np.float64)
    need(np.isfinite(keys).all(), 'Unwritten/nonfinite keys')
    qerror = float(np.max(np.abs(q[:,:rows,:].astype(np.float64)-normalized(reference,case,epoch,False))))
    kerror = float(np.max(np.abs(keys-normalized(reference,case,epoch,True))))
    return dict(all_values_checked=rows*13312, native_gate_V_values_checked=rows*(6144+512),
        untouched_values=2*(qcount-rows*6144)+2*(kcount-rows*512),
        q_max_FP64_error=qerror,k_max_FP64_error=kerror,
        gate_max_FP64_error=float(np.max(np.abs(gate[:,:rows,:].astype(np.float64)-expected_gate.astype(np.float64)))),
        v_max_literal_half_error=float(np.max(np.abs(values.astype(np.float64)-expected_v.view('<f2').astype(np.float64)))),
        gate_literal_different_values=int(np.count_nonzero(gate[:,:rows,:].view('<u4')!=expected_gate.view('<u4'))),
        v_literal_half_different_values=int(np.count_nonzero(values.view('<u2')!=expected_v)),
        gate_sha256=native_hash(a[1],padded),query_sha256=native_hash(a[0],padded))


def changed_input(previous_gate, current_gate, previous_input, current_input, epoch):
    if epoch:
        need(previous_gate != current_gate, 'Changed-input graph replay stale')
        need(previous_input != current_input, 'Changed-input payload stale')


def numerical_contract(row):
    need(row.get('exactness_class') == 'exact-to-parent' and
         row.get('independent_raw_FP64_diagnostic_only') is True, 'Numerical contract declaration')


def timing(records):
    values = [x for x in records if x.get('timing')]
    need(len(values) == 84, 'Timing inventory')
    result = []
    for case in CASES:
        rows = case[0]
        found = [x for x in values if x['rows'] == rows]
        need(len(found) == 12, 'Per-shape timing inventory')
        for rnd in range(6):
            pair = [x for x in found if x['round'] == rnd]
            need([x['order'] for x in pair] == [0,1] and [x['arm'] for x in pair] == [rnd%2,1-rnd%2], 'Timing order')
            for value in pair:
                need(value['warmup_round'] is (rnd<2) and value['replays'] == value['prewarm_replays'] == 8, 'Timing policy')
                need(type(value['complete_operator_ms']) in (float,int) and math.isfinite(value['complete_operator_ms']) and value['complete_operator_ms']>0, 'Timing duration')
        measured = [[x['complete_operator_ms']/8 for x in found if x['arm'] == arm and not x['warmup_round']] for arm in range(2)]
        mean = [sum(v)/len(v) for v in measured]
        result.append(dict(rows=rows, native_operator_ms=mean[0],candidate_operator_ms=mean[1],
            latency_delta_percent=(mean[1]/mean[0]-1)*100,
            paired_latency_delta_percent=[(b/a-1)*100 for a,b in zip(*measured,strict=True)],
            native_samples_ms=measured[0],candidate_samples_ms=measured[1],all_warm_samples_retained=True))
    return result


def review(archive, log, reference_file, bindings, code_directory):
    records = [json.loads(line) for line in Path(log).read_text().splitlines() if line.startswith('{')]
    need(records and records[-1] == dict(passed=True,synthetic=True,model_inference=False,cases=7), 'Qualifier completion')
    numeric = [x for x in records if x.get('numerics')]
    graphs = [x for x in records if x.get('graph')]
    need(len(numeric) == 14 and len(graphs) == 14, 'Numeric/graph inventory')
    reference = literal_reference(reference_file)
    symbols = json.loads(Path(bindings).read_text())['exact_audited_symbols']
    code_directory = Path(code_directory)
    images = json.loads((code_directory/'loaded-codeobjects.json').read_text())
    need(images['passed'] and images['memory_objects_observed']>=1 and
         [x['name'] for x in images['targets']] == ['parent','candidate'], 'Loaded-image inventory')
    expected = []
    for target in images['targets']:
        wanted = (code_directory/('expected-'+target['name']+'.hsaco')).read_bytes()
        actual = (code_directory/('loaded-'+target['name']+'-storage.hsaco')).read_bytes()
        need(wanted.startswith(b'\x7fELF') and len(wanted) == target['expected_prefix_bytes'] and
             len(actual) == target['loaded_storage_bytes'] and actual[:len(wanted)] == wanted, 'Actual selected full-image prefix')
        expected.append(wanted)
    need(expected[0] == expected[1], 'Single native/private module alias contract')
    results = []
    with gzip.open(archive,'rb') as stream:
        need(read_exact(stream,8) == b'LIEAQF02', 'Archive magic')
        for index,case in enumerate(CASES):
            old = None
            old_input = None
            for epoch in range(2):
                padded,qcount,kcount = shape(case)
                expected = (*case,epoch,qcount,kcount,G)
                need(struct.unpack('<8Q',read_exact(stream,64)) == expected, 'Archive case/order/header')
                a,b = read_arrays(stream,case),read_arrays(stream,case)
                checked = check_arrays(a,b,reference,case,epoch)
                row = numeric[index*2+epoch]
                need(all(row[k] == v for k,v in zip(['rows','position','bank','rope','epoch'],[*case,epoch],strict=True)), 'Numeric record identity')
                need(row['native_candidate_bits_equal'] and row['immutable_inputs_checked'], 'Native parity/input ownership')
                numerical_contract(row)
                for key in ['input_sha256','weights_sha256']:
                    need(len(row[key]) == 64 and all(c in '0123456789abcdef' for c in row[key]), 'Input digest')
                for key,value in checked.items():
                    if key.endswith('_error'):
                        need(math.isclose(value,row[key],rel_tol=1e-8,abs_tol=1e-10), 'Independent FP64 calibration ledger')
                    else:
                        need(value == row[key], 'Independent whole-output ledger: '+key)
                changed_input(old,checked['gate_sha256'],old_input,row['input_sha256'],epoch)
                old,old_input = checked['gate_sha256'],row['input_sha256']
                results.append(dict(rows=case[0],epoch=epoch,**checked))
                del a,b
            for arm in range(2):
                g = graphs[index*2+arm]
                need(g['rows'] == case[0] and g['arm'] == arm and g['arguments'] == 12 and g['argument_bytes'] == 160 and g['descriptor_bytes'] == 72, 'Graph argument surface')
                need(g['grid'] == [(case[0]+127)//128,52,1] and g['block'] == [256,1,1], 'Graph launch geometry')
                need(g['symbol'] == symbols['candidate' if arm else 'native'], 'Exact actual graph symbol')
        need(stream.read(1) == b'', 'Extra archive bytes')
    return dict(passed=True,synthetic=True,model_inference=False,
        full_native_candidate_output_pairs=14,all_arrays_compared_in_full=True,
        complete_untouched_KV_prefixes_and_tails_checked=True,
        exactness_class='exact-to-parent',literal_gate_V_gate=False,
        independent_raw_FP64_diagnostic_only=True,FP64_Q_K_diagnostic_only=True,
        native_candidate_bit_gate=True,numerics=results,timings=timing(records),
        actual_selected_image_prefix_verified=True,both_roles_alias_one_complete_24_function_image=True,
        all_samples_retained=True,normal_default_changed=False,future_grant=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--log',required=True,type=Path)
    parser.add_argument('--reference',required=True,type=Path)
    parser.add_argument('--bindings',required=True,type=Path)
    parser.add_argument('--code-directory',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    result = review(args.archive,args.log,args.reference,args.bindings,args.code_directory)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
