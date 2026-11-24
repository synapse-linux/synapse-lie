#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the closed R215 upload/runtime observations without model access.

Complete retained bitmaps are compared to the actual pages in each row read.
System reclaim counters are evidence of activity, not per-allocation causality.
"""
import collections
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r215-upload-residency'
DEST = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
OUTPUT = ROOT / 'docs/development/validation/qwen-upload-residency-2026-10-22.json'
PEAK = 0


def thermal(*_):
    global PEAK
    for hw in Path('/sys/class/hwmon').glob('hwmon*'):
        try:
            name = (hw / 'name').read_text().strip()
        except FileNotFoundError:
            continue
        if name == 'k10temp':
            for p in hw.glob('temp*_input'):
                value = int(p.read_text())
                PEAK = max(PEAK, value)
                assert value <= 98000, 'local CPU thermal limit'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def proc_values(text):
    result = {}
    for line in text.splitlines():
        parts = line.split()
        assert len(parts) >= 2 and parts[1].isdigit()
        result[parts[0].rstrip(':')] = int(parts[1])
    return result


def snapshots(records):
    out, previous = [], None
    for x in records:
        mem, vm, io = (proc_values(x[k]) for k in ('meminfo', 'vmstat', 'process_io'))
        pressure = {line.split()[0]: int(line.split('total=')[1])
                    for line in x['memory_pressure'].splitlines()}
        item = {k: v for k, v in x.items() if k not in
                ('meminfo', 'vmstat', 'process_io', 'memory_pressure')}
        item.update(memory_kib=mem, vmstat=vm, process_io=io,
                    memory_pressure_total_us=pressure)
        item['elapsed_since_previous_s'] = (x['begin_ns'] - previous['end_ns']) / 1e9 if previous else None
        item['vmstat_delta'] = {k: vm[k] - previous['vmstat'][k] for k in vm} if previous else {}
        item['process_io_delta'] = {k: io[k] - previous['process_io'][k] for k in io} if previous else {}
        item['pressure_delta_us'] = {k: pressure[k] - previous['memory_pressure_total_us'][k]
                                    for k in pressure} if previous else {}
        out.append(item)
        previous = item
    return out


def correlate(stage, stem, run, plan, decoder):
    upload = run['upload_residency']
    header = upload['header']
    packed = header['bitmap_bytes']
    bits = (stage / (stem + '-upload.bits')).read_bytes()
    assert len(bits) == 4 * packed
    initial = bits[2 * packed:3 * packed]  # after-upload-close
    final = bits[3 * packed:]
    touched = bytearray(packed)
    points = []
    bench = []
    with (stage / (stem + '.jsonl')).open() as stream:
        for line in stream:
            if '"walk_point"' in line[:100]:
                bench.append(json.loads(line))
    assert len(bench) == len(run['points']) == 64
    with (stage / (stem + '-rows.bin')).open('rb') as stream:
        for index, point in enumerate(run['points']):
            raw = stream.read(decoder.HEADER.size)
            assert len(raw) == decoder.HEADER.size
            h = decoder.HEADER.unpack(raw)
            magic, width, count, sequence, submitted, ready = h[:6]
            assert magic == decoder.MAGIC and width == decoder.RECORD.size
            assert sequence == index + 1 and count == point['service']['reads']['calls']
            assert submitted == point['service']['submitted_ns'] and ready == point['service']['ready_ns']
            raw = stream.read(count * width)
            assert len(raw) == count * width
            counts = collections.Counter()
            for values in decoder.RECORD.iter_unpack(raw):
                start, end, _, requested, at, returned = values[:6]
                pages, before, after, valid, saved_errno = values[14:19]
                assert valid == 1 and returned == requested == 320 and saved_errno >= 0
                assert submitted <= start <= end <= ready
                assert plan['table_offset'] <= at < plan['table_offset'] + plan['table_bytes']
                initial_mask = 0
                for i in range(pages):
                    page = at // 4096 + i
                    byte, bit = divmod(page, 8)
                    present = (initial[byte] >> bit) & 1
                    initial_mask |= present << i
                    touched[byte] |= 1 << bit
                    counts['page_observations'] += 1
                    counts['initially_resident_page_observations_missing_at_read'] += present and not (before >> i) & 1
                full = (1 << pages) - 1
                counts['reads'] += 1
                counts['initially_full_resident_reads'] += initial_mask == full
                counts['initially_not_full_resident_reads'] += initial_mask != full
                counts['missing_at_read'] += before != full
                counts['reads_with_initially_resident_page_missing_at_read'] += bool(initial_mask & ~before)
                counts['initially_full_but_missing_at_read'] += initial_mask == full and before != full
                counts['initially_missing_still_missing_at_read'] += initial_mask != full and before != full
                counts['initially_missing_now_full_at_read'] += initial_mask != full and before == full
                counts['fully_resident_after_read'] += after == full
            service, consumer, b = point['service'], point['consumer'], bench[index]
            assert b['prompt_tokens'] == point['context'] and b['prefill_tokens'] == 2048
            assert counts['missing_at_read'] == sum(service['by_residency'][k]['calls'] for k in ('absent', 'partial'))
            assert counts['initially_full_but_missing_at_read'] + counts['initially_missing_still_missing_at_read'] == counts['missing_at_read']
            late = max(0, ready - consumer['start_ns'])
            points.append(dict(case=run['case'], context=point['context'], **counts,
                service_ms=service['service_ns'] / 1e6, exposed_readiness_ms=late / 1e6,
                diagnostic_PP_ms=b['prefill_ns'] / 1e6,
                PP_minus_readiness_ms=(b['prefill_ns'] - late) / 1e6,
                resident_read_median_ns=service['by_residency']['resident']['median_ns'],
                absent_read_median_ns=service['by_residency']['absent']['median_ns']))
            thermal()
        assert not stream.read(1)
    touch = int.from_bytes(touched, 'little')
    before, after = (int.from_bytes(x, 'little') for x in (initial, final))
    return points, dict(distinct_requested_pages=touch.bit_count(),
        requested_pages_resident_after_upload=(touch & before).bit_count(),
        requested_pages_resident_at_exit=(touch & after).bit_count(),
        requested_pages_missing_at_exit=(touch & ~after).bit_count(),
        initially_resident_requested_pages_missing_at_exit=(touch & before & ~after).bit_count(),
        initially_missing_requested_pages_resident_at_exit=(touch & ~before & after).bit_count())


def numerical_priorities(module_hash):
    home = HOME.parent / 'r207-hc-mix-parallel-128k'
    plan = load(home / 'window-plan.json')
    stage = home / plan['label']
    review, verification = load(stage / 'independent-review.json'), load(home / 'verification.json')
    strong = load(stage / 'strong-closure.json')
    assert review['passed'] and verification['passed']
    assert plan['hip_fatbin_sha256'] == module_hash
    assert sha(stage / 'independent-review.json') == strong['artifact_hashes']['independent-review.json']
    profile = next(p for p in review['profiles'] if p['case'] == 'profile-control-ar')
    trace = stage / profile['path']
    assert sha(trace) == profile['sha256']
    reporter = module('r207_report', home / 'report.py')
    attributed = reporter.attribute(trace, plan, profile)
    endpoints = []
    for p in profile['points']:
        if p['context'] not in (2048, 131072):
            continue
        kernels = []
        for name, duration in sorted(p['prefill_durations_ns'].items(), key=lambda x: -x[1]):
            kernels.append(dict(kernel=name, milliseconds=duration / 1e6,
                                calls=p['prefill_counts'][name]))
        assert sum(p['prefill_durations_ns'].values()) == p['prefill']['kernel_ns']
        endpoints.append(dict(context=p['context'], kernels=kernels))
    return dict(source_run=plan['label'], trace_sha256=profile['sha256'],
        review_sha256=sha(stage / 'independent-review.json'), module_sha256=module_hash,
        reporter_sha256=sha(home / 'report.py'), family_decoder_sha256=sha(home / 'families.py'),
        all_depth_families=[p for p in attributed if p['phase'] == 'prefill'], endpoint_kernels=endpoints,
        limits='Retained R207 TG1 profile of the identical numerical module, not a new performance run or sustained AR attribution.')


def main():
    os.environ.update(HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CPU, (240, 240))
    signal.alarm(300)
    signal.signal(signal.SIGVTALRM, thermal)
    signal.setitimer(signal.ITIMER_VIRTUAL, 1, 1)
    thermal()
    plan, verification = load(HOME / 'window-plan.json'), load(HOME / 'verification.json')
    stage = HOME / plan['label']
    strong, release, review = (load(stage / n) for n in ('strong-closure.json', 'release.json', 'independent-review.json'))
    external = load(HOME / 'external-check.json')
    assert verification['passed'] and verification['independent_CPU_replay'] and verification['external_passed']
    assert strong['passed'] and review['passed'] and external['passed']
    assert sha(HOME / 'window-plan.json') == sha(stage / 'plan.json') == strong['plan_sha256'] == review['plan_sha256']
    assert verification['strong_sha256'] == sha(stage / 'strong-closure.json') == release['strong_closure_sha256']
    assert verification['release_sha256'] == sha(stage / 'release.json') == external['release_sha256']
    assert external['model_metadata_unchanged'] and external['registry_tail']['receipt_sha256'] == external['release_sha256']
    assert len(external['scans']) == 2
    assert all(not s['owned_pids'] and not s['kfd'] and not any(s['groups'].values()) for s in external['scans'])
    assert plan['leases'] == [] and plan['lease_policy'] == release['lease_policy'] == 'owner-waived-five-fds'
    for name, wanted in strong['artifact_hashes'].items():
        path = ROOT / plan['local_inputs'][name] if name == 'qwen-bench' else stage / name
        assert sha(path) == wanted, name
        thermal()
    decoder = module('residency', stage / 'service-records.py')
    upload_decoder = module('upload', stage / 'upload-records.py')
    cases, all_points, handovers = [], [], []
    previous_exit = None
    for index, run in enumerate(review['runs']):
        stem = f"{index}-{run['case']}"
        checked = upload_decoder.check(stage / (stem + '-upload'), run['upload_residency']['header'])
        assert checked == run['upload_residency']
        packed = checked['header']['bitmap_bytes']
        bits = (stage / (stem + '-upload.bits')).read_bytes()
        lo = plan['table_offset'] // 4096
        mask = (1 << (plan['table_bytes'] // 4096)) - 1
        initial_ple = (int.from_bytes(bits[:packed], 'little') >> lo) & mask
        if previous_exit is not None:
            handovers.append(dict(to_case=run['case'],
                lost_PLE_pages=(previous_exit & ~initial_ple).bit_count(),
                gained_PLE_pages=(initial_ple & ~previous_exit).bit_count()))
        previous_exit = (int.from_bytes(bits[3 * packed:], 'little') >> lo) & mask
        points, coverage = correlate(stage, stem, run, plan, decoder)
        phases = snapshots(checked['snapshots'])
        obs = load(stage / ('case-' + stem + '.observations.json'))
        missing = [p['context'] for p in points if p['missing_at_read']]
        lost = [p['context'] for p in points if p['reads_with_initially_resident_page_missing_at_read']]
        sums = {k: sum(p[k] for p in points) for k in points[0] if k not in
                ('case', 'context', 'resident_read_median_ns', 'absent_read_median_ns')}
        sums['missing_reads_already_not_full_at_upload_pct'] = 100 * sums['initially_missing_still_missing_at_read'] / sums['missing_at_read']
        assert sums['fully_resident_after_read'] == sums['reads']
        cases.append(dict(case=run['case'], snapshot_comparison=phases,
            requested_page_coverage=coverage, sums=sums,
            first_missing_page_depth=min(missing, default=None), depths_with_missing_pages=len(missing),
            first_initially_resident_page_lost_depth=min(lost, default=None), depths_with_initially_resident_page_loss=len(lost),
            telemetry_samples=len(obs), minimum_observed_memory_available_kib=min(o['memory_available_kib'] for o in obs),
            peak_CPU_millidegrees=max(o['sensors'].get('k10temp/temp1_input', 0) for o in obs),
            points=points, bitmap_sha256=checked['bitmap_sha256'], log_sha256=checked['log_sha256']))
        all_points.extend(points)
    csv_path = DEST / 'UPLOAD-RESIDENCY-128K.csv'
    with csv_path.open('w') as stream:
        w = csv.DictWriter(stream, fieldnames=list(all_points[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(all_points)
    os.environ['MPLCONFIGDIR'] = '/tmp/lie-r215-matplotlib'
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'lie-r215-upload-residency'
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for run, color in zip(cases, ('#1368aa', '#b44c00')):
        p = run['points']
        x = [q['context'] / 1024 for q in p]
        axes[0].plot(x, [q['exposed_readiness_ms'] for q in p], color=color, label=run['case'])
        axes[1].plot(x, [q['initially_full_but_missing_at_read'] for q in p], color=color, label=run['case'])
    axes[0].set_ylabel('Exposed readiness (ms)')
    axes[1].set_ylabel('Reads: initially resident, later missing')
    axes[1].set_xlabel('Physical context (Ki tokens); 2048 new tokens per point')
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend()
    fig.suptitle('R215: loader versus runtime page residency through 128K')
    fig.text(.5, .015, 'TG1 diagnostics, identical numerical module. System reclaim is not an allocation attribution.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    svg_path = csv_path.with_suffix('.svg')
    fig.savefig(svg_path, metadata={'Date': None})
    plt.close(fig)
    svg_lines = svg_path.read_text().splitlines()
    svg_lines.insert(1, '<!-- SPDX-License-Identifier: MIT -->')
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_lines) + '\n')
    thermal()
    result = dict(SPDX_License_Identifier='MIT', schema='synapse-lie.upload-runtime-residency-audit.v1',
        plan_sha256=strong['plan_sha256'], cases=cases, inter_process_PLE_residency=handovers, verification=verification,
        external_verification=external, source_sha256=sha(Path(__file__)),
        csv_sha256=sha(csv_path), svg_sha256=sha(svg_path),
        production_binding=load(stage / 'binding.json'), CPU_fixtures=load(HOME / 'cpu-fixtures.json'),
        negative_controls=load(HOME / 'selftest.json'),
        numerical_priorities=numerical_priorities(plan['hip_fatbin_sha256']),
        original_model_jobs=review['original_model_jobs'], numerical_module_identical=review['numerical_module_identical'],
        all_output_IDs_match_R210_native=review['all_output_IDs_match_R210_native'],
        peak_local_CPU_millidegrees=PEAK, performance_assessed=False, quality_assessed=False, default_changed=False,
        limits=[
            'Whole-file snapshots are sequential mincore observations, not atomic page-cache snapshots.',
            'The final interval includes runtime setup, all inference, snapshots, teardown and process exit.',
            'Per-read initial-versus-current page bits demonstrate residency changes; they do not name the evicting allocation.',
            'Global reclaim/refault/PSI and process IO counters are not per-file physical disk bytes or decompression time.',
            'No global cache drop, model rewriting, cache pinning or prewarming intervention was used.',
            'Two walks in retained host cache history; diagnostic overhead is not isolated; no sustained TG128 rate claim.'
        ])
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, cases=[{k: v for k, v in c.items() if k not in
        ('points', 'snapshot_comparison')} for c in cases], local_CPU_peak_c=PEAK / 1000)))


if __name__ == '__main__':
    main()
