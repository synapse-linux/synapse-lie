# SPDX-License-Identifier: MIT
"""Price selected sparse-attention grouping; CPU source work is not speed."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_binding():
    build = load(R / 'build/q2-hc-recovery-r372b/BUILD-RECEIPT.json')
    names = ['kernels/hip/qwen_flash/attention.hpp',
             'kernels/hip/qwen_flash/attention.hip', 'src/models/qwen_attention.c']
    for name in names:
        assert sha(R / name) == build['owned_dispatch_files'][name], name
    old = load(E / 'r406-indexer-carry-normal-preparation/build-receipt.json')
    expected = old['archive_members']['attention.hip.o']['candidate_sha256']
    archives = ['build/q2-indexer-carry-normal-r406/libgufo_qwen38_flash_next.a',
                'build/q2-indexer-query-reuse4-model-r420/libgufo_qwen38_flash_next.a']
    for name in archives:
        raw = subprocess.check_output(['ar', 'p', str(R / name), 'attention.hip.o'])
        assert hashlib.sha256(raw).hexdigest() == expected, name
    source = (R / names[0]).read_text()
    for needle in ['kWmmaGqa = kWmmaQueryHeads / kWmmaKvHeads',
                   'kQueryRows * kWmmaGqa == 48', 'constexpr unsigned kListCapacity = 4 * 512 + 4',
                   'kWmmaHeadDim = 256', 'kWmmaQueryHeads = 24', 'kWmmaKvHeads = 2',
                   'const unsigned live_rows = min(kQueryRows, n_tokens - query_start)',
                   'bits |= mask[size_t(query_start + r) * mask_words + w]',
                   's_acc = Wmma(q_frag[ks], k_frag, s_acc)',
                   'v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t])']:
        assert needle in source, needle
    caller = (R / names[2]).read_text()
    assert 'uint32_t query_rows=sparse?4:16;' in caller
    assert 'p.late_v=sparse&&start>=65536;' in caller
    return dict(passed=True, source_sha256={n: sha(R / n) for n in names},
        selected_and_candidate_attention_object_sha256=expected,
        exact_attention_archive_members=archives,
        compiled_sparse_queries_per_group=4, original_arithmetic_changed=False)


def layout(width, tokens):
    """Independent ownership enumeration for the existing row-layout formulas."""
    assert width in (1, 2, 4) and tokens > 0
    row_blocks = (width * 12 + 15) // 16
    seen = set()
    for first in range(0, tokens, width):
        for kv in range(2):
            for rb in range(row_blocks):
                for row in range(16):
                    q = first + (rb * 16 + row) // 12
                    head = kv * 12 + (rb * 16 + row) % 12
                    live = q < tokens and rb * 16 + row < width * 12
                    if not live:
                        continue
                    for wave in range(8):
                        for dim_tile in (wave, wave + 8):
                            for dim in range(dim_tile * 16, (dim_tile + 1) * 16):
                                value = (q, head, dim)
                                assert value not in seen
                                seen.add(value)
    assert seen == {(q, h, d) for q in range(tokens) for h in range(24) for d in range(256)}
    return len(seen)


def masks(depth, common, tokens=4):
    start = depth - tokens
    limit = (start + 1) // 4
    assert 0 <= common <= 512 and limit >= 512
    shared = set(range(common))
    result = []
    for row in range(tokens):
        rest = {common + ((row * (512 - common) + j) % (limit - common))
                for j in range(512 - common)}
        values = shared | rest
        assert len(values) == 512 and max(values) < (start + row + 1) // 4
        result.append(values)
    return result


def work(depth, selected, width):
    """Exact logical block/tile work, without timing or physical-traffic claims."""
    tokens = len(selected)
    start = depth - tokens
    row_blocks = (width * 12 + 15) // 16
    row_tiles, blocks, tile_count = 0, 0, 0
    observed = {}
    for first in range(0, tokens, width):
        live = min(width, tokens - first)
        end = min(depth, start + first + width)
        n_blocks = (end + 3) // 4
        tail = (start + first + 1) // 4
        union = set().union(*selected[first:first + live]) | set(range(tail, n_blocks))
        assert union and max(union) < n_blocks
        count = (len(union) + 3) // 4
        row_tiles += row_blocks * count
        blocks += len(union)
        tile_count += count
        for q in range(first, first + live):
            tail_start = ((start + q + 1) // 4) * 4
            keys = [4 * b + k for b in sorted(union) for k in range(4)
                    if 4 * b + k <= start + q and
                    (4 * b + k >= tail_start or b in selected[q])]
            expected = sorted([4 * b + k for b in selected[q] for k in range(4)] +
                              list(range(tail_start, start + q + 1)))
            assert keys == expected and len(keys) == len(set(keys))
            observed[q] = keys
    # Per KV head: QK has 2*row_blocks waves *8 steps; PV has8 waves*2 tiles*row_blocks.
    # Two KV heads duplicate mask preparation. Padding is predicated, not a load.
    return dict(width=width, row_blocks_per_CTA=row_blocks,
        live_row_utilization=12 * width / (16 * row_blocks),
        CTA_count=((tokens + width - 1) // width) * 2,
        gathered_blocks_per_KV_head=blocks, key_tiles_per_KV_head=tile_count,
        tile_row_work_per_KV_head=row_tiles,
        source_WMMA_wave_invocations=2 * 32 * row_tiles,
        logical_KV_load_bytes=2 * blocks * 4 * 256 * 2 * 2,
        ordered_visible_keys=observed)


def main():
    assert not (H / 'audit.json').exists()
    bound = source_binding()
    receipt_path = R / 'docs/development/validation/qwen-selected-context-costs-2026-10-26.json'
    receipt = load(receipt_path)
    assert receipt['passed'] and not receipt['new_GPU_work']
    table = E / 'r417-selected-context-costs/KERNELS.csv'
    assert sha(table) == receipt['analysis_artifacts'][str(table.relative_to(R))]
    rows = list(csv.DictReader(table.open()))
    target = [x for x in rows if x['profile_depth'] == '262144' and
              x['phase'] == 'prefill_chunk' and x['frontier'] == '262144' and
              x['family'] == 'Attention WMMA']
    assert len(target) == 1 and target[0]['calls'] == '12'
    assert 'WmmaCausalAttentionKernel<4u, 16u, true, true, 2048u>' in target[0]['symbol']
    ownership = {(width, tokens): layout(width, tokens)
                 for width in (1, 2, 4) for tokens in (1, 2, 3, 4, 5, 7, 16, 33)}
    cases = []
    for depth in (8192, 16384, 32768, 131072, 262144):
        for common in (0, 128, 256, 384, 512):
            selected = masks(depth, common)
            variants = [work(depth, selected, w) for w in (1, 2, 4)]
            native = variants[-1]
            assert all(v['ordered_visible_keys'] == native['ordered_visible_keys'] for v in variants)
            for v in variants:
                v.pop('ordered_visible_keys')
                v.update(context=depth, nominal_common_blocks=common,
                    source_WMMA_delta_percent=(v['source_WMMA_wave_invocations'] / native['source_WMMA_wave_invocations'] - 1) * 100,
                    logical_KV_load_ratio=v['logical_KV_load_bytes'] / native['logical_KV_load_bytes'])
                cases.append(v)
    # Independent closed forms for equal masks and disjoint masks at the largest context.
    equal = {v['width']:v for v in cases if v['context']==262144 and v['nominal_common_blocks']==512}
    disjoint = {v['width']:v for v in cases if v['context']==262144 and v['nominal_common_blocks']==0}
    assert equal[1]['source_WMMA_delta_percent'] > 0 and equal[1]['logical_KV_load_ratio'] > 3.9
    assert disjoint[1]['source_WMMA_delta_percent'] < -66 and disjoint[1]['logical_KV_load_ratio'] < 1.01
    assert equal[4]['source_WMMA_delta_percent'] == disjoint[4]['source_WMMA_delta_percent'] == 0
    current = load(E / 'r421-indexer-query-reuse4-model256k/window-plan.json')
    for name, expected in current['scope_source_sha256'].items():
        assert sha(R / name) == expected, name
    result = dict(passed=True, GPU_used=False, model_inference=False,
        new_performance_result=False, candidate_implemented=False, candidate_compiled=False,
        current_source_and_object_binding=bound,
        saved_selected_last_256K_attention=dict(kernel_ns=int(target[0]['kernel_ns']),
            share_percent=float(target[0]['share_percent']), calls=12,
            source=str(table.relative_to(R)), source_sha256=sha(table)),
        synthetic_overlap_cases=25, source_work_rows=cases,
        ownership_cases=len(ownership), output_cells_enumerated=sum(ownership.values()),
        complete_query_head_dimension_ownership=True, ordered_visible_keys_exact=True,
        independent_extreme_overlap_checks=True, frozen_R421_sources_unchanged=21,
        actual_current_model_union_cardinality_measured=False,
        numerical_bitwise_equivalence_proven=False,
        limitation='Different union tiles can change online-softmax grouping and final bits. Full numerical/model qualification is required; no new precision reduction is proposed.',
        next='After the current R421 decision, consider one-query sparse WMMA as a separate measured grouping hypothesis. Preserve one shared body, native fallback and prefill-only eligibility; qualify original semantics, full arrays, true launch, complete operator timings and model behavior before selection.',
        MTP_optimization_paused=True, normal_default_changed=False, future_grant=False,
        source_sha256=sha(__file__))
    (H / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:result[k] for k in ['passed','GPU_used','candidate_implemented','synthetic_overlap_cases','ownership_cases','output_cells_enumerated']}))


if __name__ == '__main__':
    main()
