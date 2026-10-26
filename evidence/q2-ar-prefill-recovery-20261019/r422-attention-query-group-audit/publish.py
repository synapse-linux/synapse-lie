# SPDX-License-Identifier: MIT
"""Publish conditional source work separately from measured GPU costs."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    value = load(H / 'audit.json')
    thermal = load(H / 'audit-thermal/result.json')
    assert value['passed'] and not value['GPU_used'] and not value['candidate_implemented']
    assert value['synthetic_overlap_cases'] == 25 and value['ownership_cases'] == 24
    assert value['output_cells_enumerated'] == 1308672 and thermal['exit_code'] == 0
    assert sha(H / 'audit.py') == value['source_sha256']
    for name, want in value['current_source_and_object_binding']['source_sha256'].items():
        assert sha(R / name) == want, name
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = directory / 'ATTENTION-QUERY-GROUP-AUDIT.md'
    table = directory / 'ATTENTION-QUERY-GROUP-SOURCE-WORK.csv'
    assert not report.exists() and not table.exists()
    with table.open('x') as output:
        rows = value['source_work_rows']
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Sparse attention query-group audit — R422', '',
        'CPU-only source/ownership analysis. No candidate kernel is implemented,',
        'compiled, timed or selected. The active R421 comparison is unchanged.', '',
        'The selected R406 last-256K diagnostic chunk spends 232.814135 ms in',
        '12 sparse WMMA attention calls (13.712% of kernel time). This is saved',
        'R407/R417 attribution, not new throughput or an estimate of speedup.',
        'Current attention headers, launcher and C17 planner match the recovered',
        'provider source receipt; the actual attention archive member is identical',
        'in selected R406 and candidate R420. The observed symbol is the four-query,',
        '16-key, packed-head, late-V instance. This audits the reached path.', '',
        'The selected CTA packs four queries times twelve query heads for one KV',
        'head into three 16-row tiles. It gathers the union of their masks, then',
        'applies each query mask before softmax. Mask compaction already occurs',
        'once per CTA and is shared across its twelve heads; the second KV-head',
        'CTA repeats it. The scalar-decode split scanner is a different path.',
        'Repeated per-head/per-split compaction must not be proposed as a missing',
        'prefill feature. A smaller query group trades fewer masked matrix terms',
        'against more CTAs and repeated K/V requests.', '',
        'One query would occupy twelve live rows of a 16-row tile; two queries',
        'would occupy twenty-four rows of two tiles. Both are 75% row utilization,',
        'versus 100% for the current four-query group. The current static asserts',
        'and C17 planner admit four-query packing only: changing a launch argument',
        'does not implement either proposed variant.', '',
        'For one KV head and a group containing U selected-or-tail blocks:', '',
        '    tiles = ceil(U / 4)',
        '    row_blocks = ceil(12 * queries_in_group / 16)',
        '    QK WMMA wave calls = 16 * row_blocks * tiles',
        '    PV WMMA wave calls = 16 * row_blocks * tiles', '',
        'The following fixed-256K cases are synthetic masks, each with exactly',
        '512 causal selections per query. They include the actual incomplete-tail',
        'rules and tile rounding. Percentages count source WMMA wave invocations;',
        'they are not kernel latency or model PP predictions. Logical K/V bytes',
        'count predicate-live requests, not DRAM traffic, misses or a bandwidth limit.', '',
        '| Common selected blocks across four queries | Proposed queries/CTA | Source WMMA-call delta | Logical K/V request ratio |',
        '|---:|---:|---:|---:|']
    for row in value['source_work_rows']:
        if row['context'] == 262144 and row['width'] != 4:
            lines.append(f"| {row['nominal_common_blocks']} | {row['width']} | {row['source_WMMA_delta_percent']:+.3f}% | {row['logical_KV_load_ratio']:.4f} |")
    lines.extend(['', 'With almost disjoint masks, one-query packing cuts source matrix work',
        'by about two thirds with nearly unchanged logical K/V requests. With',
        'identical masks, it increases matrix work by about one third and requests',
        'almost four times as much K/V. This is a conditional grouping hypothesis,',
        'not a universal improvement or a selected context cutoff. Actual current',
        'model union cardinalities are not captured in these profiles; a historical',
        'source comment is not substituted for that missing observation.', '',
        'All 25 synthetic overlap cases preserve the complete ordered visible-key',
        'sequence across one/two/four-query layouts. Twenty-four ownership cases',
        'enumerate 1,308,672 query/head/dimension output cells, including short',
        'tails and incomplete query groups. Independent identical/disjoint-mask',
        'closed forms agree. These are integer/layout checks, not floating-point',
        'attention equivalence. Compaction changes which keys share a 16-key tile:',
        'online-softmax rescaling and WMMA accumulation boundaries can change bits.',
        'The selected source already converts scaled Q/probabilities to F16; this',
        'audit adds no conversion and does not certify the parent as full F32.', '',
        'After the R421 decision, a separate shared-body grouping experiment would',
        'need complete numerical oracles against the native route and FP64, sparse/',
        'dense/empty/tail/tie cases, true loaded-module/launch identity and complete',
        'operator timings across overlap patterns. Actual model output/quality and',
        'matched PP2048/TG128 must be checked before any selector change. Preserve',
        'native fallback and existing precision, and keep ordinary decode/MTP out',
        'of this prefill-only proposal. No extra GPU window or future grant follows.', '',
        f"CPU peak {max(thermal['peak_c'].values()):.3f} C under the 98 C local guard.",
        'All 21 frozen R421 method sources remain exact; no measured execution was changed.', '',
        '[All 75 source-work rows](ATTENTION-QUERY-GROUP-SOURCE-WORK.csv).',
        '[Source, archive and validation receipt](../../../../../development/validation/qwen-attention-query-group-audit-2026-10-26.json).'])
    report.write_text('\n'.join(lines) + '\n')
    receipt = dict(schema='synapse-lie.qwen-attention-query-group-audit.v1', passed=True,
        new_GPU_work=False, candidate_implemented=False, candidate_compiled=False,
        new_performance_result=False, source_and_object_binding=value['current_source_and_object_binding'],
        saved_selected_attention=value['saved_selected_last_256K_attention'],
        synthetic_overlap_cases=25, ownership_cases=24, output_cells_enumerated=1308672,
        ordered_visible_keys_exact=True, numerical_equivalence_proven=False,
        actual_model_union_cardinality_measured=False, no_new_precision_reduction=True,
        original_precision_gate_open=True, frozen_R421_sources_unchanged=21,
        MTP_optimization_paused=True, normal_default_changed=False, future_grant=False,
        CPU_peak_C=max(thermal['peak_c'].values()),
        evidence=str(H.relative_to(R)), audit_sha256=sha(H / 'audit.json'),
        source_sha256={'audit.py':sha(H/'audit.py'),'publish.py':sha(__file__)},
        report=str(report.relative_to(R)), published_sha256={str(f.relative_to(R)):sha(f)for f in [report,table]},
        next=value['next'], limitation=value['limitation'])
    path = R / 'docs/development/validation/qwen-attention-query-group-audit-2026-10-26.json'
    assert not path.exists()
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(passed=True, new_GPU_work=False, source_work_rows=75,
                         candidate_implemented=False, numerical_equivalence_proven=False)))


if __name__ == '__main__':
    main()
