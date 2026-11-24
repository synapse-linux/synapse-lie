# SPDX-License-Identifier: MIT
"""Publish a separately corrected CPU analysis; keep original failure visible."""
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
RECOVERY = H / 'review-recovery'
DOCS = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
PREFIX = 'ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def table(path, rows, fields):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    read = lambda path: json.loads(path.read_bytes())
    proof = read(RECOVERY / 'recovery-proof.json')
    review = read(RECOVERY / 'corrected-independent-review.json')
    rates = read(RECOVERY / 'rates.json')
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    assert proof['passed'] and proof['original_receipts_unchanged']
    assert proof['original_driver_exit_code'] == proof['original_review_exit_code'] == 1
    assert sha(RECOVERY / 'corrected-independent-review.json') == proof['corrected_review_sha256']
    assert sha(RECOVERY / 'rates.json') == proof['rates_sha256']
    assert read(root / 'independent-review.json')['passed'] is False
    assert not proof['decision']['retain_for_normal_delivery']
    samples = []
    fields = ['case', 'candidate', 'performance_assessed', 'predeclared_process_warmup',
              'context', 'prefill_ns', 'decode_ns', 'pp_tps', 'tg_tps', 'total_ns',
              'checkpoint_capture_ns', 'checkpoint_restore_ns', 'snapshot_payload_bytes']
    for run in review['runs']:
        for point in run['points']:
            samples.append(dict(**{key: run[key] for key in fields[:4]},
                                **{key: point[key] for key in fields[4:]}))
    assert len(samples) == 768
    table(RECOVERY / 'samples.csv', samples, fields)
    contexts = [dict(context=row['context'], control_PP=row['control']['PP'],
        candidate_PP=row['candidate']['PP'], PP_delta_percent=row['PP_delta_percent'],
        control_AR=row['control']['AR'], candidate_AR=row['candidate']['AR'],
        AR_delta_percent=row['AR_delta_percent']) for row in rates['per_context']]
    table(RECOVERY / 'contexts.csv', contexts, list(contexts[0]))
    orders = [dict(context=row['context'], order=order, **row[order])
              for row in rates['context_orders'] for order in ('AB', 'BA')]
    assert len(contexts) == 128 and len(orders) == 256
    table(RECOVERY / 'orders.csv', orders, list(orders[0]))
    # Independently reconstruct every aggregate/order from the exported integer
    # samples, excluding only the declared process warmups.
    for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        measured = [row for row in samples if row['performance_assessed']]
        totals = {arm: sum(row[key] for row in measured if row['candidate'] is arm)
                  for arm in (False, True)}
        for arm, label in [(False, 'control'), (True, 'candidate')]:
            value = float(Fraction(256 * tokens * 10**9, totals[arm]))
            assert value == rates['aggregate'][phase][label + '_tps']
        for suffix in ('a', 'b'):
            old = sum(row[key] for row in measured if row['case'] == 'control-' + suffix)
            new = sum(row[key] for row in measured if row['case'] == 'candidate-' + suffix)
            assert float(100 * (Fraction(old, new) - 1)) == rates['order_pair_delta_percent'][phase][suffix]
    # Export the complete signed profile ledger; instrumented time is never
    # substituted for unprofiled throughput or physical bandwidth evidence.
    ledger = review['profile_ledgers'][0]
    assert ledger['closure_residual_ns'] == 0
    kernel_rows = [dict(kernel=name, delta_ns=value)
                   for name, value in ledger['kernel_delta_ns'].items()]
    assert sum(row['delta_ns'] for row in kernel_rows) == ledger['interval_deltas_ns']['kernel_ns']
    table(RECOVERY / 'profile-kernels.csv', kernel_rows, ['kernel', 'delta_ns'])
    # Envelopes are the existing kernel-dispatch boundaries, not fitted cutoffs.
    envelopes = []
    for low, high in [(2048, 2048), (4096, 65536), (67584, 262144)]:
        selected = [row for row in samples if row['performance_assessed'] and low <= row['context'] <= high]
        values = {}
        for phase, key, _ in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
            old = sum(row[key] for row in selected if not row['candidate'])
            new = sum(row[key] for row in selected if row['candidate'])
            orders_in = {}
            for suffix in ('a', 'b'):
                before = sum(row[key] for row in selected if row['case'] == 'control-' + suffix)
                after = sum(row[key] for row in selected if row['case'] == 'candidate-' + suffix)
                orders_in[suffix] = float(100 * (Fraction(before, after) - 1))
            values[phase] = dict(delta_percent=float(100 * (Fraction(old, new) - 1)), orders=orders_in)
        envelopes.append(dict(first_frontier=low, last_frontier=high, phases=values))
    pp, ar = rates['aggregate']['PP'], rates['aggregate']['AR']
    pairs = rates['order_pair_delta_percent']
    lines = ['<!-- SPDX-License-Identifier: MIT -->',
        '# R785: separate recovered CPU analysis of the completed normal-artifact run', '',
        '**Keep selected normal R757.** Full-curve prefill has mixed order signs:',
        f"{pp['control_tps']:.3f} to {pp['candidate_tps']:.3f} tok/s ({pp['delta_percent']:+.6f}%).",
        f"AB/BA: {pairs['PP']['a']:+.6f}% / {pairs['PP']['b']:+.6f}%.",
        f"Unchanged-dispatch AR guard: {ar['control_tps']:.4f} to {ar['candidate_tps']:.4f}",
        f"tok/s ({ar['delta_percent']:+.6f}%), AB/BA {pairs['AR']['a']:+.6f}% / {pairs['AR']['b']:+.6f}%.", '',
        'This is **not** a successful original frozen final review. All eight actual',
        'model/per-case commands exit0, but the original final reviewer and driver',
        'exit1. Its same unconditional function requires the normal-artifact flag',
        'both False and True. The separate CPU correction changes exactly one',
        'Boolean AST constant (False to True), preserving every other assertion.',
        'The original failure is reproduced first and all148hashes are checked',
        'before/after. Original review, strong/release passed=false and driver1',
        'remain untouched. Corrected review passes all770physical frontiers and',
        'all768 full128-ID output streams; no task-quality result follows.', '',
        '## Complete unchanged protocol', '',
        'Normal R757/R784 distinct executables; automatic shared C17 path and no',
        'private attention selector. Original Qwen Q2 C1 AR/noMTP, PP2048/',
        'chunk2048/TG128, every2K frontier through256K, capacity262273/Yarn2,',
        'RAM0/liveOFF/SSD0/restoreauto and unchanged temporary checkpoint policy.',
        'Two256K/TG1 profiles and two full process warmups are excluded from',
        'the four unprofiled ABBA rate samples by their predeclared roles only.',
        'Every loss, order and context is retained, with no gain floor or fitted',
        'context selector. The already-tested R702 comparison policy remains',
        'unchanged: this mixed prefill observation does not select R784.', '',
        '| Context | Selected PP | Candidate PP | PP change | Selected AR | Candidate AR | AR change |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rates['per_context']:
        lines.append(f"| {row['context']//1024}K | {row['control']['PP']:.3f} | {row['candidate']['PP']:.3f} | {row['PP_delta_percent']:+.6f}% | {row['control']['AR']:.4f} | {row['candidate']['AR']:.4f} | {row['AR_delta_percent']:+.6f}% |")
    lines += ['', f"Context/order signs: {rates['context_order_sign_counts']}.", '',
        'Existing early-wave dispatch envelope4K..64K PP is negative in both',
        'orders; the pre-existing late-V66K..256K envelope is mixed. Retain every',
        'local positive as evidence, without constructing a post-hoc selector.', '',
        '## Diagnostic attribution and independent retirement', '',
        'Each actual profile reaches12dense and1524sparse calls,372early/',
        '1152late, with exact loaded selected images and unchanged unrelated',
        'kernel counts/geometry. Target instrumented delta+959905505ns; other',
        'kernels+4720733462ns. Complete kernel/overlap/gap/span ledger closes0.',
        'These are instrumented intervals, not model throughput, physical DRAM',
        'traffic, occupancy or a demonstrated resource cause. AR guard gains',
        'with unchanged decode dispatch are not an isolated decode optimization.', '',
        'External safety verification independently passes two empty owned',
        'PID/start/group/KFD scans, unchanged boot/modelstat and exact registry',
        'receipt links. The safety release does not turn the failed final',
        'review into a pass. CPU correction launches no GPU work or rerun.',
        'Owner-requested Mini R787 uses unchanged selected R757 and occupies',
        '.157 separately; no concurrent optimization test is admitted.', '',
        f"[All768samples]({PREFIX}-RECOVERED-SAMPLES.csv),",
        f"[all128contexts]({PREFIX}-RECOVERED-CONTEXTS.csv),",
        f"[bothorders]({PREFIX}-RECOVERED-ORDERS.csv),",
        f"[completesignedkernels]({PREFIX}-RECOVERED-PROFILE-KERNELS.csv).", '',
        f"Plan `{proof['plan_sha256']}`.", f"Strong `{proof['strong_sha256']}`.",
        f"Release `{proof['release_sha256']}`.", '',
        'The broader2300PP/37ordinaryAR target remains open. Next distinct',
        'decode candidate is original generic Q8 CU-mode R786, prepared from',
        'the current measured122calls/4.531560ms; its GPU numerical/operator',
        'and final model gates remain open behind Mini.']
    report = '\n'.join(lines) + '\n'
    report_path = DOCS / (PREFIX + '-RECOVERED.md')
    assert not report_path.exists()
    report_path.write_text(report)
    for name in ['samples', 'contexts', 'orders', 'profile-kernels']:
        dest = DOCS / (PREFIX + '-RECOVERED-' + name.upper() + '.csv')
        with dest.open('xb') as output:
            output.write((RECOVERY / (name + '.csv')).read_bytes())
    result = dict(passed=True, original_frozen_review_passed=False, original_driver_exit_code=1,
        corrected_CPU_review_passed=True, original_failure_preserved=True,
        aggregate=rates['aggregate'], order_pair_delta_percent=pairs,
        context_order_sign_counts=rates['context_order_sign_counts'], existing_dispatch_envelopes=envelopes,
        decision=proof['decision'], selected_normal_changed=False, selected_normal='R757',
        all768_samples_retained=True, no_post_hoc_context_selector=True,
        report=str(report_path.relative_to(ROOT)), report_sha256=sha(report_path),
        plan_sha256=proof['plan_sha256'], recovery_proof_sha256=sha(RECOVERY / 'recovery-proof.json'),
        publisher_sha256=sha(Path(__file__)), GPU_used=False, future_grant=False)
    with (RECOVERY / 'publication.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=True, report=str(report_path), decision=proof['decision'],
        aggregate=rates['aggregate'], original_failure_preserved=True)))


if __name__ == '__main__':
    main()
