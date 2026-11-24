# SPDX-License-Identifier: MIT
"""Reattribute saved R593 control data and price the reached Q8 output path."""
import ast
import collections
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def family(name):
    if name.startswith('__amd_rocclr_'):
        return 'runtime buffer operations'
    if '::routed::' in name:
        return 'routed experts and preparation'
    if any(x in name for x in ('::hc::', '::hc_down::', 'HcScalarUpMixKernel',
                               'HcDownF16VecKernel', '::hc_mix::', 'HcQ8NormViewMix<')):
        return 'HC projection and mixing'
    if 'DenseF16GEMMKernel<' in name:
        args = re.search(r'DenseF16GEMMKernel<([^>]+)>', name)[1].split(', ')
        assert len(args) == 14
        if args[6] == 'true':
            return 'HC projection and mixing'
        return 'dense Q8/F16 matrix projection'
    if 'DenseF16SsmQ8AddressKernel<' in name or 'AttentionFixedShapeKernel<' in name:
        return 'dense Q8/F16 matrix projection'
    if any(x in name for x in ('::q8_gemm::', '::q8_wave64::',
                               '::vector::mul_mat_vec_q8', '::small::SmallGemmKernel',
                               '::(anonymous namespace)::SmallGemmKernel')):
        return 'Q8 and small dense projection'
    if '::f16_projection::' in name and 'SsmConvBoundaryKernel(' in name:
        return 'GDN and PLE recurrent state'
    if '::recurrent::' in name:
        return 'GDN and PLE recurrent state'
    if '::attention::' in name or 'IndexerQueryFloatCarry4Score(' in name:
        return 'attention and indexer'
    if '::RmsNormKernel(' in name:
        return 'normalization'
    if '::q8_stage::' in name or '::vector::quantize_q8_1<' in name:
        return 'Q8 activation quantization'
    if '::activations::' in name:
        return 'activation and casts'
    if '::RouterTopKKernel<' in name:
        return 'expert router'
    if '::ExpertCountsKernel(' in name or '::MoeEpilogueVec4Kernel<' in name:
        return 'expert counts and combine'
    if '::EmbedKernel(' in name:
        return 'embedding'
    raise ValueError('Unclassified reached kernel: ' + name)


def totals(rows):
    assert rows
    intervals = sorted((int(r['Start_Timestamp']), int(r['End_Timestamp'])) for r in rows)
    assert all(0 <= a < b for a, b in intervals)
    union, last = 0, None
    for a, b in intervals:
        union += b - a if last is None or a > last else max(0, b - last)
        last = max(b, last or b)
    durations = sorted(b - a for a, b in intervals)
    span = intervals[-1][1] - intervals[0][0]
    kernel = sum(durations)
    return dict(calls=len(rows), kernel_ns=kernel, union_ns=union, span_ns=span,
                gap_ns=span - union, overlap_ns=kernel - union,
                mean_ns=kernel / len(rows), p95_ns=durations[math.ceil(len(rows) * .95) - 1])


def main():
    assert not (H / 'analysis.json').exists()
    source = E / 'r593-iq2-global32-composition8k'
    run = source / 'lie-iq2-global32-composition8k-20261030-r593'
    review = load(run / 'independent-review.json')
    verification = load(source / 'verification.json')
    assert review['passed'] and verification['passed'] and verification['artifact_hashes_verified'] == 148
    plan = load(source / 'window-plan.json')
    assert sha(source / 'window-plan.json') == review['plan_sha256']
    profile = review['profiles'][0]
    assert not profile['candidate'] and profile['actual_prefill_chunks'] == 8 and profile['depth'] == 16384
    retained = load(source / 'retained-inventory.json')['collected_archive']
    archive = R / retained['path']
    assert sha(archive) == retained['sha256']
    member = run.name + '/' + profile['path']
    csv_bytes = subprocess.check_output(['tar', '--zstd', '-xOf', str(archive), member])
    assert hashlib.sha256(csv_bytes).hexdigest() == profile['sha256']
    trace = H / 'saved-control-kernel-trace.csv'
    trace.write_bytes(csv_bytes)
    with trace.open() as stream:
        all_rows = list(csv.DictReader(stream))
    all_rows.sort(key=lambda r: (int(r['Start_Timestamp']), int(r['End_Timestamp'])))
    rows, chunks, decode_started, identities = [], 0, False, set()
    for row in all_rows:
        identity = row['Agent_Id'], row['Dispatch_Id']
        assert identity not in identities
        identities.add(identity)
        if '::EmbedKernel(' in row['Kernel_Name']:
            width = int(row['Grid_Size_X']) // 256
            if width == 2048:
                assert not decode_started
                chunks += 1
            else:
                assert width == 1 and chunks == 8
                decode_started = True
        if chunks and not decode_started:
            rows.append(row)
    assert chunks == 8 and decode_started
    phase = totals(rows)
    assert all(phase[k] == profile['prefill'][k] for k in profile['prefill'])
    counts = collections.Counter(r['Kernel_Name'] for r in rows)
    durations = collections.Counter()
    by_family, by_symbol = collections.defaultdict(list), collections.defaultdict(list)
    for row in rows:
        name = row['Kernel_Name']
        durations[name] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
        by_family[family(name)].append(row)
        by_symbol[name].append(row)
    assert dict(counts) == profile['prefill_counts'] and dict(durations) == profile['prefill_durations_ns']
    families = [dict(family=f, **totals(v), share_percent=totals(v)['kernel_ns'] / phase['kernel_ns'] * 100)
                for f, v in by_family.items()]
    families.sort(key=lambda x: x['kernel_ns'], reverse=True)
    assert sum(x['kernel_ns'] for x in families) == phase['kernel_ns']
    kernels = [dict(symbol=s, family=family(s), **totals(v),
                    share_percent=totals(v)['kernel_ns'] / phase['kernel_ns'] * 100)
               for s, v in by_symbol.items()]
    kernels.sort(key=lambda x: x['kernel_ns'], reverse=True)
    # Price actual original tensor descriptors, never model-name/config estimates.
    catalog_path = E / 'r1-current-profile/ar-weight-inventory.json'
    catalog = load(catalog_path)
    proof = load(E / 'r1-current-profile/analysis-verification.json')
    assert proof['passed'] and sha(catalog_path) == proof['sha256']['ar-weight-inventory.json']
    tensors = [t for t in catalog['tensors'] if t['name'].endswith('.ssm_out.weight')]
    assert len(tensors) == 36
    weight_bytes = 2560 * (6144 // 32) * 34
    for t in tensors:
        assert t['shape'] == [6144, 2560] and t['format'] == 'Q8_0' and t['type_code'] == 8
        assert t['logical_weight_bytes_per_matrix'] == t['span_bytes_including_padding'] == weight_bytes
    pattern = 'DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, false, false, false, false, false, false, false>'
    target = [x for x in kernels if pattern in x['symbol']]
    assert len(target) == 1 and target[0]['calls'] == 8 * 36
    target = target[0]
    for row in by_symbol[target['symbol']]:
        assert [int(row[k]) for k in ('Workgroup_Size_X', 'Workgroup_Size_Y', 'Workgroup_Size_Z',
                                      'Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z')] == [256, 1, 1, 4096, 10, 1]
    # R584 normal image contains this same source family's native output entry.
    native = E / 'r584-ssm-q8-buffer-normal-preparation/normal-images/co00.hsaco'
    binding = load(E / 'r584-ssm-q8-buffer-normal-preparation/build-receipt.json')
    assert sha(native) == binding['normal_image']['sha256']
    md_source = E / 'r448-q2-fixed-surface-model-preparation/audit-ISA.py'
    node = next(n for n in ast.parse(md_source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'md')
    ns = dict(subprocess=subprocess, yaml=yaml)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained-md>', 'exec'), ns)
    md = ns['md'](native)
    symbols = list(md)
    names = subprocess.check_output(['c++filt'], input='\n'.join(symbols) + '\n', text=True).splitlines()
    match = [s for s, n in zip(symbols, names, strict=True) if n == target['symbol']]
    assert len(match) == 1
    symbol = match[0]
    isa_text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '-d',
                                        '--disassemble-symbols=' + symbol, str(native)], text=True)
    (H / 'native-output-ISA.txt').write_text(isa_text)
    isa = count_function(native, symbol, isa_text)
    metadata = md[symbol]
    assert metadata['.wavefront_size'] == 32 and metadata['.private_segment_fixed_size'] == 0
    assert isa['instructions'].get('v_wmma_f32_16x16x16_f16', 0) > 0
    # Exact function in the trace's real host executable, not a same-named sibling.
    binary = R / 'build/q2-iq2-global32-composition-r592/control/synapse-lie-bench-captured'
    assert sha(binary) == plan['control_binary_sha256']
    embedded = extract_codeobjects(binary, H / 'control-images')
    exact_images = [p for p in embedded if sha(p) == sha(native)]
    assert len(exact_images) == 1
    assert function_extent(exact_images[0], symbol) == function_extent(native, symbol)
    priced = dict(operator='recurrent output Q8 projection', M=2560, K=6144, N=2048,
                  storage='original Q8_0, unchanged codes and F16 scales', tensors=36,
                  stored_bytes_per_tensor=weight_bytes,
                  unique_stored_bytes_per_chunk=36 * weight_bytes,
                  source_requested_weight_bytes_per_chunk=36 * weight_bytes * 16,
                  source_requested_input_bytes_per_chunk=36 * 2048 * 6144 * 2 * 10,
                  output_bytes_per_chunk=36 * 2048 * 2560 * 4,
                  token_cohorts_per_matrix=16, feature_tiles_per_matrix=10,
                  physical_DRAM_bytes=None, physical_bandwidth_ceiling=None,
                  bandwidth_bound_verdict='UNMEASURED', measured_occupancy=None,
                  tensor_names=[t['name'] for t in tensors], target=target,
                  metadata=metadata, ISA=isa, image_sha256=sha(native))
    for name, records in (('FAMILIES.csv', families), ('KERNELS.csv', kernels)):
        with (H / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(records)
    result = dict(schema='synapse-lie.dominant-fixed-path-intake.v1', passed=True,
                  GPU_used=False, new_model_read=False, new_profile=False, performance_assessed=False,
                  previous_goal_turn_classification='no progress: status-only recap; safe CPU intake resumed',
                  source_scope='R593 private normal-equivalent native control, not a new R584 selected-binary profile',
                  trace_sha256=sha(trace), archive_sha256=sha(archive), source_plan_sha256=sha(source / 'window-plan.json'),
                  source_review_sha256=sha(run / 'independent-review.json'),
                  source_verification_sha256=sha(source / 'verification.json'),
                  source_catalog_sha256=sha(catalog_path), source_binary_sha256=sha(binary),
                  phase=dict(**phase, physical_input_tokens=16384, chunks=8, chunk_tokens=2048,
                             token_divisor=16384, busy_percent=phase['union_ns'] / phase['span_ns'] * 100),
                  families=families, kernels=kernels, unclassified_ns=0,
                  signed_phase_residual_ns=phase['kernel_ns'] - phase['overlap_ns'] + phase['gap_ns'] - phase['span_ns'],
                  priced_operator=priced, selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',
                  default_changed=False, MTP_optimization_paused=True, future_grant=False,
                  hypothesis=dict(roadmap='P01', axis='original-Q8 bounded 32-bit buffer address delivery',
                                  excludes=['new quantization', 'F32-to-F16 narrowing', 'tile change', 'K16 order change',
                                            'LDS ownership change', 'weight mirror', 'decode change'],
                                  status='source/ISA intake only; matched private build and numerical gate pending',
                                  rationale='SSM already uses packed-half reconstruction; plain recurrent output still uses native pointer64.'))
    assert result['signed_phase_residual_ns'] == 0
    (H / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, kernels=len(kernels), families=len(families),
                          kernel_ms=phase['kernel_ns'] / 1e6, unclassified_ns=0,
                          output_projection_ms=target['kernel_ns'] / 1e6,
                          output_projection_share=target['share_percent'])))


if __name__ == '__main__':
    main()
