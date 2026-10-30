# SPDX-License-Identifier: MIT
"""Price saved actual AR dispatches; no new GPU/model operation or hardware ceiling."""
import ast
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
S = E / 'r600-output-q8-address-model8k'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def functions(path, names, namespace):
    nodes = [x for x in ast.parse(path.read_text()).body if isinstance(x, ast.FunctionDef) and x.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


helpers = functions(E / 'r595-dominant-fixed-path-intake/analyze.py', ['family', 'totals'],
                    dict(re=re, math=math))


def family(name):
    if '::moe_vector::' in name:
        return 'routed experts and preparation'
    if 'Q8PlanarVocabularyKernel(' in name:
        return 'Q8 and small dense projection'
    if '::MoeEpilogueKernel(' in name:
        return 'expert counts and combine'
    return helpers['family'](name)


plan = read(S / 'window-plan.json')
root = S / plan['label']
review = read(root / 'independent-review.json')
strong = read(root / 'strong-closure.json')
verified = read(S / 'verification.json')
replay = read(S / 'independent-exact-CPU-replay.json')
assert all(x['passed'] for x in [review, strong, verified, replay])
assert sha(root / 'strong-closure.json') == verified['strong_sha256']
assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified'] == verified['artifact_hashes_verified'] == 148
assert sha(S / 'window-plan.json') == review['plan_sha256']
catalog_path = E / 'r1-current-profile/ar-weight-inventory.json'
catalog = read(catalog_path)
proof = read(catalog_path.with_name('analysis-verification.json'))
assert proof['passed'] and sha(catalog_path) == proof['sha256'][catalog_path.name]
assert catalog['source_sha256'] == 'd536904a508ba32bab46c137e02e4e8312f50ccb1955150c91c3a8ebe76a0579'
tensors = catalog['tensors']
layers = {int(x['name'].split('.')[1]) for x in tensors if x['name'].startswith('blk.')}
assert layers == set(range(48))
profiles = []
for index, profile in enumerate(review['profiles']):
    path = root / profile['path']
    assert sha(path) == profile['sha256'] == strong['artifact_hashes'][profile['path']]
    events = list(csv.DictReader(path.open()))
    seen = set()
    for row in events:
        key = row['Agent_Id'], row['Dispatch_Id']
        assert key not in seen
        seen.add(key)
        assert int(row['End_Timestamp']) > int(row['Start_Timestamp']) >= 0
    decode = []
    started = False
    for row in sorted(events, key=lambda x: (int(x['Start_Timestamp']), int(x['End_Timestamp']))):
        if '::EmbedKernel(' in row['Kernel_Name'] and int(row['Grid_Size_X']) == 256:
            assert not started
            started = True
        if started:
            decode.append(row)
    counts = collections.Counter(x['Kernel_Name'] for x in decode)
    assert dict(counts) == profile['decode_counts']
    assert sum(n for name, n in counts.items() if '::EmbedKernel(' in name) == 1
    assert sum(n for name, n in counts.items() if '::RouterTopKKernel<' in name) == len(layers)
    assert sum(n for name, n in counts.items() if '::GdnKernel<' in name) == 36
    phase = helpers['totals'](decode)
    for key in ['kernel_ns', 'union_ns', 'span_ns', 'gap_ns', 'overlap_ns']:
        assert phase[key] == profile['decode'][key]
    by_family = collections.defaultdict(list)
    for row in decode:
        by_family[family(row['Kernel_Name'])].append(row)
    families = [dict(family=name, **helpers['totals'](rows)) for name, rows in by_family.items()]
    assert sum(x['kernel_ns'] for x in families) == phase['kernel_ns']
    profiles.append(dict(case=profile['case'], candidate=profile['candidate'], rows=decode, counts=counts,
        trace=str(path.relative_to(R)), trace_sha256=sha(path), phase=phase,
        families=sorted(families, key=lambda x: x['kernel_ns'], reverse=True),
        executed_decode_steps=1, divisor_proof='One n1 Embed;48router calls/48catalog layers,36GDN calls/36linear layers'))
assert profiles[0]['counts'] == profiles[1]['counts']

# Retain the earlier descriptor/format/geometry contracts, evaluating only their
# constant AST expression (it includes arithmetic, so literal_eval must refuse).
old = next(E.glob('r458*/analyze.py'))
node = next(n for n in next(n for n in ast.parse(old.read_text()).body
    if isinstance(n, ast.FunctionDef) and n.name == 'main').body
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'specs' for t in n.targets))
ns = {}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained constant specs>', 'exec'), ns)
specs = ns['specs']
pattern = 'mul_mat_vec_q8<1, false, 1, false, false, true, 1, false>'
specs += [
    ('PLE Q8 key', ('ple_key.weight',), 'Q8_0', 8, {(2560,10240)}, 1, 1, pattern, 10240*32, 32),
    ('Indexer Q8 query', ('indexer.q_proj.weight',), 'Q8_0', 8, {(2560,512)}, 12, 12, pattern, 512*32, 32),
    ('Indexer Q8 key', ('indexer.k_proj.weight',), 'Q8_0', 8, {(2560,128)}, 12, 12, pattern, 128*32, 32),
]
priced = []
used = [set(), set()]


def costs(label, pattern, gx, wg, calls, weight_bytes):
    result = []
    for index, profile in enumerate(profiles):
        matches = [(i, row) for i, row in enumerate(profile['rows'])
            if pattern in row['Kernel_Name'] and
            tuple(int(row[k]) for k in ['Grid_Size_X','Grid_Size_Y','Grid_Size_Z','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z'])
                == (gx, 1, 1, wg, 1, 1)]
        assert len(matches) == calls, (label, index, len(matches), calls)
        assert not used[index].intersection(i for i, _ in matches)
        used[index].update(i for i, _ in matches)
        ns = sum(int(x['End_Timestamp'])-int(x['Start_Timestamp']) for _, x in matches)
        result.append(dict(case=profile['case'], calls=calls, kernel_ns=ns,
            logical_stored_weight_GB_per_kernel_second=weight_bytes/ns))
    return result


for label, suffixes, fmt, code, shapes, ntensors, ncalls, pattern, gx, wg in specs:
    selected = [t for t in tensors if any(t['name'] == s or t['name'].endswith('.'+s) for s in suffixes)]
    assert len(selected) == ntensors, label
    for tensor in selected:
        assert tensor['format'] == fmt and tensor['type_code'] == code and tuple(tensor['shape']) in shapes
        expected = math.prod(tensor['shape']) // 32 * 34 if fmt == 'Q8_0' else math.prod(tensor['shape']) * 2
        assert tensor['logical_weight_bytes_per_matrix'] == tensor['span_bytes_including_padding'] == expected
    nbytes = sum(t['logical_weight_bytes_per_matrix'] for t in selected)
    priced.append(dict(operator=label, source_format=fmt, runtime_weight_format=fmt,
        tensors=[t['name'] for t in selected], logical_unique_stored_weight_bytes=nbytes,
        costs=costs(label, pattern, gx, wg, ncalls, nbytes)))
assert sum(len(x['tensors']) for x in priced if x['source_format'] == 'Q8_0') == 327

# Existing F32->F16 stacks are explicitly priced as their actual prepared F16,
# never silently described as original-F32-equivalent. R187 records their loss.
for label, suffixes, count, rows, calls in [
    ('Router/shared-gate existing prepared stack', ('ffn_gate_inp.weight','ffn_gate_inp_shexp.weight'),96,513,48),
    ('SSM alpha/beta existing prepared stack', ('ssm_alpha.weight','ssm_beta.weight'),72,96,36),
]:
    selected=[t for t in tensors if any(t['name'].endswith('.'+s) for s in suffixes)]
    assert len(selected)==count and all(t['format']=='F32' and t['type_code']==0 for t in selected)
    original=sum(t['logical_weight_bytes_per_matrix'] for t in selected)
    prepared=original//2
    assert original==calls*rows*2560*4 and prepared==calls*rows*2560*2
    priced.append(dict(operator=label,source_format='F32',runtime_weight_format='existing F16 mirror',
        tensors=[t['name']for t in selected],logical_original_weight_bytes=original,
        logical_unique_stored_weight_bytes=prepared,original_F32_equivalence_proven=False,
        precision_audit='R187/R188:existing narrowing differs on24873values;not a new change',
        costs=costs(label,'SmallGemmKernel<(lie::qwen_hip::small::WeightType)1, 1u, false>',
            ((rows+3)//4)*128,128,calls,prepared)))

for fmt,code,suffixes,calls,pattern,shape in [
    ('IQ2_XXS',16,('ffn_gate_exps.weight','ffn_up_exps.weight'),48,'::moe_vector::mul_mat_vec_q_moe<', (10240,20,1,32,2,1)),
    ('Q2_K',10,('ffn_down_exps.weight',),48,'::moe_vector::Q2DownRowsKernel<', (20480,8,2,32,8,1)),
]:
    selected=[t for t in tensors if any(t['name'].endswith('.'+s)for s in suffixes)]
    assert len(selected)==len(suffixes)*48
    assert all(t['format']==fmt and t['type_code']==code and t['selected_experts_per_token']==10 for t in selected)
    nbytes=sum(t['logical_weight_bytes_per_selected_expert']*10 for t in selected)
    case_costs=[]
    for index,profile in enumerate(profiles):
        matches=[(i,row)for i,row in enumerate(profile['rows'])if pattern in row['Kernel_Name']]
        assert len(matches)==calls
        assert all(tuple(int(row[k])for k in ['Grid_Size_X','Grid_Size_Y','Grid_Size_Z','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z'])==shape for _,row in matches)
        assert not used[index].intersection(i for i,_ in matches)
        used[index].update(i for i,_ in matches)
        ns=sum(int(row['End_Timestamp'])-int(row['Start_Timestamp'])for _,row in matches)
        case_costs.append(dict(case=profile['case'],calls=calls,kernel_ns=ns,logical_stored_weight_GB_per_kernel_second=nbytes/ns))
    priced.append(dict(operator=fmt+'routed selected experts',source_format=fmt,runtime_weight_format=fmt,
        tensors=[t['name']for t in selected],selected_experts_per_token=10,
        logical_unique_stored_weight_bytes=nbytes,costs=case_costs,device_expert_IDs_captured=False,
        padding_included=True,actual_selected_weight_reads_is_source_inference=True))

reader=functions(E/'r448-q2-fixed-surface-model-preparation/audit-ISA.py',['md'],dict(subprocess=subprocess,yaml=yaml))['md']
bindings=collections.defaultdict(dict)
modules=sorted((E/'r599-output-q8-address-model-preparation/diagnostic-complete-images').glob('*.hsaco'))
assert len(modules)==36
for image in modules:
    metadata=reader(image)
    names=subprocess.check_output(['c++filt'],input='\n'.join(metadata)+'\n',text=True).splitlines()
    assert len(names)==len(metadata)
    for symbol,name in zip(metadata,names,strict=True):
        for key in [name,name.removeprefix('void ')]:
            bindings[key][(sha(image),symbol)]=dict(module=str(image.relative_to(R)),module_sha256=sha(image),symbol=symbol,metadata=metadata[symbol])
symbols=sorted({x['Kernel_Name']for p in profiles for x in p['rows']})
assert len(symbols)==36
runtime_symbols = {'__amd_rocclr_copyBuffer'}
assert runtime_symbols.issubset(symbols)
owned_symbols = [name for name in symbols if name not in runtime_symbols]
assert len(owned_symbols)==35 and all(len(bindings[name])==1 for name in owned_symbols)
assert all(not bindings[name] for name in runtime_symbols)
runtime_dispatches = [{
    'case': p['case'], 'symbol': name,
    'calls': sum(row['Kernel_Name']==name for row in p['rows']),
    'kernel_ns': sum(int(row['End_Timestamp'])-int(row['Start_Timestamp'])
        for row in p['rows'] if row['Kernel_Name']==name),
    'module_identity_verified': False,
    'scope': 'External ROCm copy helper; duration/count included, no LIE ISA claim'
} for p in profiles for name in sorted(runtime_symbols)]
assert all(row['calls']>0 and row['kernel_ns']>0 for row in runtime_dispatches)
ledger=[]
for profile,index in zip(profiles,range(2),strict=True):
    priced_ns=sum(int(profile['rows'][i]['End_Timestamp'])-int(profile['rows'][i]['Start_Timestamp'])for i in used[index])
    ledger.append(dict(case=profile['case'],phase=profile['phase'],families=profile['families'],
        priced_kernel_ns=priced_ns,priced_kernel_share_percent=100*priced_ns/profile['phase']['kernel_ns'],
        unpriced_kernel_ns=profile['phase']['kernel_ns']-priced_ns,
        executed_decode_steps=profile['executed_decode_steps'],divisor_proof=profile['divisor_proof']))
for source_name,needle in [('kernels/hip/quantized_dot.hpp','const uint32_t signs = sign7 | ((__popc(sign7) & 1u) << 7u);'),
    ('kernels/hip/qwen_flash/moe_vector.hpp','blockIdx.z * blockDim.y + threadIdx.y'),
    ('src/models/qwen_moe_vector.c','LIE_QWEN_MOE_FIXED_Q2_DOWN, 640, 1, (s->tokens + 7) / 8, 32, 8')]:
    assert needle in (R/source_name).read_text()
cohorts={}
for waves in [8,5]:
    assigned=[(group,wave,group*waves+wave)for group in range((10+waves-1)//waves)for wave in range(waves)]
    active=[x[2]for x in assigned if x[2]<10]
    assert active==list(range(10))
    cohorts[str(waves)]=dict(groups=(10+waves-1)//waves,allocated_waves=len(assigned),active_waves=len(active),idle_waves=len(assigned)-len(active))
result=dict(schema='lie.qwen.current-ar-fixed-path-intake.v1',passed=True,CPU_only=True,new_GPU_work=False,
    new_profile=False,new_model_read=False,new_model_hash=False,new_throughput=False,normal_default_changed=False,
    source_run=plan['label'],source_plan_sha256=sha(S/'window-plan.json'),source_strong_sha256=sha(root/'strong-closure.json'),
    source_review_sha256=sha(root/'independent-review.json'),source_binary_sha256=plan['control_binary_sha256'],
    catalog_sha256=sha(catalog_path),source_header_sha256=catalog['source_sha256'],
    traces=[{k:p[k]for k in ['case','trace','trace_sha256','executed_decode_steps','divisor_proof']}for p in profiles],
    phase_ledgers=ledger,classified_names=36,unclassified_duration_ns=0,priced_operators=priced,
    symbol_bindings={name:next(iter(bindings[name].values()))for name in owned_symbols},
    owned_symbols_bound=35, external_runtime_dispatches=runtime_dispatches,
    all_observed_symbols_bound_to_owned_modules=False,
    initial_reader_exit_code=1,initial_reader_failure='Expected every observed symbol in LIE modules; ROCm copyBuffer is externally supplied. Original source/exit retained.',
    all327original_Q8_descriptors_priced=True,source_F32_runtime_F16_boundary_kept_explicit=True,
    actual_DRAM_bytes=None,actual_physical_bandwidth_ceiling=None,occupancy_measured=False,
    bandwidth_bound_verdict=None,tensor_pointer_identity_captured=False,
    known_existing_optimizations=['IQ2 AR already uses arithmetic parity signs','Q8 vocabulary already uses a lossless planar mirror','Q8 K2560 uses two-wave cooperation'],
    next_priority=dict(operator='Q8 K-cooperative dense input, C1 AR',
        reason='Largest reached exact decode kernel and fixed-path Q8 family; review existing specializations and prior qualified decisions before another variant',
        new_variant_admitted=False),
    secondary_hypothesis=dict(operator='Q2_K routed down, C1 AR only',source='src/models/qwen_moe_vector.c fixed_q2_down branch',
        kernel='kernels/hip/qwen_flash/moe_vector.hpp::Q2DownRowsKernel<10,4,false>',
        axis='Expert-slot cohort:two groups of5waves instead of8; same existing per-wave numerical body',
        cohorts=cohorts,active_weight_bytes_changed=False,numerical_order_change_intended=False,
        measured_gain=None,admitted=False,performance_hypothesis_only=True,
        required='Separate checked C17 plan, exact existing kernel/ABI/row+expert mapping, full output/FP64/tail/invalid expert/graph checks and complete latency before shared-model gate;no new GPU scope whileR601active'),
    limitations=['Two saved diagnostic one-step AR traces at8K,not sustainedTG128 throughput.',
        'Logical weight-byte/time ratios are not physical DRAM bandwidth,cache-miss measurements or a hardware ceiling.',
        'External ROCm copy helper remains in timing but has no captured owned-module identity.',
        'Prepared F16 stacks inherit the open original-F32 precision debt;no new narrowing is introduced.',
        'Removing six allocated inactive waves does not remove37.5%of useful arithmetic or memory;no speedup is measured.'],
    selected='R584',MTP_optimization_paused=True,R601_GPU_window_unchanged=True,goal_complete=False,future_grant=False)
(H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
with(H/'AR-OPERATORS.csv').open('w',newline='')as stream:
    writer=csv.writer(stream,lineterminator='\n');writer.writerow(['operator','source_format','runtime_format','logical_weight_bytes','case','calls','kernel_ms','logical_GB_s_proxy'])
    for op in priced:
        for cost in op['costs']:writer.writerow([op['operator'],op['source_format'],op['runtime_weight_format'],op['logical_unique_stored_weight_bytes'],cost['case'],cost['calls'],cost['kernel_ns']/1e6,cost['logical_stored_weight_GB_per_kernel_second']])
print(json.dumps(dict(passed=True,new_GPU_work=False,classified_names=36,operators=len(priced),ledgers=ledger,cohorts=cohorts)))
