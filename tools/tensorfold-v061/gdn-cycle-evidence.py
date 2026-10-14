# SPDX-License-Identifier: MIT
"""Complete cycle witness inventories and opaque-byte verification; no model math."""
from pathlib import Path
import hashlib
import importlib.util
import json
import copy

spec = importlib.util.spec_from_file_location('cycle_window_evidence',
    Path(__file__).with_name('window-shift-evidence.py'))
windows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(windows)
digest = windows.digest
raw_witness = windows.raw_witness
unpack_archive = windows.unpack_archive
MODES = windows.MODES
ACTIONS = ('full', 'mixed', 'suppressed', 'discard', 'zero', 'tail', 'one', 'full', 'commit-failed')
GEOMETRIES = [(nv, layers, streams, capacity) for nv in (24, 48)
    for layers, streams, capacity in ((1, 1, 65), (2, 3, 132), (36, 1, 9), (2, 1, 2048))]


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def identity(item, size):
    if type(item.get('bytes')) is not int or item['bytes'] != size or not sha(item.get('sha256')):
        raise RuntimeError('Complete field size or raw identity differs')
    return {key: item[key] for key in ('bytes', 'sha256')}


def lengths_for(layers, streams, capacity):
    if streams == 3:
        return [[1, 2, 3], [2, 3, 1], [31, 1, 33], [63, 65, 2], [3, 2, 1],
                [31, 1, 33], [2, 3, 1], [1, 2, 3], [33, 31, 1]]
    if capacity == 2048:
        return [[x] for x in (1, 33, 65, 2048, 33, 65, 1, 2048, 3)]
    return [[x] for x in (range(1, 10) if layers == 36 else (1, 2, 3, 31, 33, 63, 65, 2, 3))]


def audit_report(report, *, event_observer="asynchronous"):
    if event_observer not in ("asynchronous","api-synchronized"):
        raise RuntimeError("Unknown event observer")
    if event_observer=="api-synchronized" and (report.get("event_observer")!=event_observer or report.get("private_host_gate") is not False or report.get("numerical_coverage_reduced") is not False or report.get("production_callbacks_changed") is not False):
        raise RuntimeError("Explicit synchronized observer scope missing")
    if report['exit_code'] or report['errors'] or report['case_count'] != 8 or report['rounds'] != 72 or (
            report['fields_exact'] != 1032 or len(report['cases']) != 8):
        raise RuntimeError('Complete cycle matrix missing')
    if any(report[key] for key in ('production_model_selection', 'complete_conversion_accepted', 'performance_accepted')):
        raise RuntimeError('Cycle acceptance scope differs')
    expected_fields, expected_inputs, case_fields = {}, {}, {}
    for ci, (nv, layers, streams, capacity) in enumerate(GEOMETRIES):
        case = report['cases'][ci]
        if [case[key] for key in ('case', 'nv', 'layers', 'streams', 'capacity_rows')] != [ci, nv, layers, streams, capacity]:
            raise RuntimeError('Actual cycle geometry differs')
        if len(case['rounds']) != 9 or case['fields_exact'] != 129 or (event_observer=='asynchronous' and case['actual_not_ready_polls'] <= 0) or (event_observer=='api-synchronized' and case.get('completed_event_frontiers')!=16):
            raise RuntimeError('Round or real event observation coverage differs')
        nk = nv // 3
        channels = (2 * nk + nv) * 128
        sizes = {'conv': streams * layers * 3 * channels * 2,
                 'recurrent': streams * 2 * layers * nv * 128 * 128 * 4,
                 'q': capacity * nk * 128 * 4, 'k': 2 * layers * capacity * nk * 128 * 4,
                 'v': 2 * layers * capacity * nv * 128 * 2,
                 'g': 2 * layers * capacity * nv * 4, 'beta': 2 * layers * capacity * nv * 4,
                 'projection': layers * capacity * (channels + nv * 128 + 2 * nv) * 2,
                 'y': layers * capacity * nv * 128 * 2, 'out': layers * capacity * nv * 128 * 2,
                 'xs': layers * capacity * nv * 16}
        local = {f'case-{ci:02}-initial-{name}': sizes[name]
                 for name in ('conv', 'recurrent', 'q', 'k', 'v', 'g', 'beta')}
        for name, size in {'conv_w': layers * channels * 4 * 2, 'alog': layers * nv * 4,
                           'bias': layers * nv * 4, 'norm': layers * 128 * 2}.items():
            expected_inputs[f'case-{ci:02}-initial-{name}'] = size
        held = {101 + i: 0 for i in range(streams)}
        parity = accepted = 0
        for ri, (action, lengths) in enumerate(zip(ACTIONS, lengths_for(layers, streams, capacity))):
            current = case['rounds'][ri]
            ordered = list(range(101, 101 + streams))
            if ri % 2:
                ordered = ordered[1:] + ordered[:1]
            if (current['round'], current['action'], current['ids'], current['lengths']) != (ri, action, ordered, lengths):
                raise RuntimeError('Actual action or reordered cohort differs')
            before, after = current['before'], current['after']
            if (before['current_parity'], before['accepted_rounds']) != (parity, accepted):
                raise RuntimeError('Original deferred frontier sequence differs')
            rsizes = {name: sizes[name] for name in ('q', 'k', 'v', 'g', 'beta', 'projection', 'y', 'out', 'xs')}
            rsizes.update({'conv-before-commit': sizes['conv'], 'recurrent-both-banks': sizes['recurrent'],
                'integer-tables': (8 * sum(lengths) + 2 * streams + 1 + streams * max(1, *held.values())) * 4})
            if action not in ('suppressed', 'discard'):
                rsizes.update({'conv-after-commit': sizes['conv'], 'integer-tables-after-commit': rsizes['integer-tables']})
                if action != 'commit-failed':
                    kept = [length if action == 'full' else min(1, length) if action == 'one' else
                        max(0, length - 1) if action == 'tail' else 0 if action == 'zero' else min(i % 3, length)
                        for i, length in enumerate(lengths)]
                    held.update(zip(ordered, kept))
                    accepted += 1
                    parity ^= 1
            elif action == 'discard':
                held = {key: 0 for key in held}
            if (after['current_parity'], after['accepted_rounds'], after['phase']) != (
                    parity, accepted, 4 if action == 'commit-failed' else 0):
                raise RuntimeError('Accepted/discarded/failed publication differs')
            if set(current['fields']) != set(rsizes):
                raise RuntimeError('Complete per-round field inventory differs')
            for name, size in rsizes.items():
                label = f'case-{ci:02}-round-{ri:02}-{name}'
                local[label] = size
                if report['fields'].get(label) != current['fields'][name]:
                    raise RuntimeError('Per-round and whole-report field bindings differ')
            if action == 'zero' and current['fields']['conv-before-commit']['sha256'] != current['fields']['conv-after-commit']['sha256']:
                raise RuntimeError('Zero accepted prefix changed convolution')
            if action not in ('suppressed', 'discard') and (
                    current['fields']['integer-tables']['sha256'] != current['fields']['integer-tables-after-commit']['sha256']):
                raise RuntimeError('Commit changed immutable original integer tables')
        if len(local) != 129 or case['exact_bytes'] != sum(local.values()):
            raise RuntimeError('Complete case byte accounting differs')
        case_fields[ci] = local
        expected_fields.update(local)
    if set(report['fields']) != set(expected_fields) or set(report['inputs']) != set(expected_inputs):
        raise RuntimeError('Complete raw/input inventory differs')
    if report['exact_bytes'] != sum(expected_fields.values()):
        raise RuntimeError('Whole-control byte accounting differs')
    fields = {name: identity(report['fields'][name], size) for name, size in expected_fields.items()}
    inputs = {name: identity(report['inputs'][name], size) for name, size in expected_inputs.items()}
    return {'fields': fields, 'inputs': inputs, 'case_fields': case_fields}


def merge_partitions(reports, *, event_observer='asynchronous'):
    """Audit eight complete fresh-process geometries; never invent one execution."""
    if len(reports) != 8:
        raise RuntimeError('Complete process partition inventory missing')
    indexed = {}
    for report in reports:
        index = report.get('case_selection')
        if type(index) is not int or index not in range(8) or index in indexed:
            raise RuntimeError('Duplicate or unknown process partition')
        if (report.get('exit_code') != 0 or report.get('errors') != [] or
                report.get('case_count') != 1 or report.get('rounds') != 9 or
                report.get('fields_exact') != 129 or len(report.get('cases', [])) != 1 or
                report['cases'][0].get('case') != index or
                report.get('event_observer') != event_observer or
                report.get('private_host_gate') is not (event_observer == 'asynchronous') or
                report.get('numerical_coverage_reduced') is not False or
                report.get('production_callbacks_changed') is not False):
            raise RuntimeError('Incomplete process partition coverage')
        prefix = f'case-{index:02}-'
        if (len(report['fields']) != 129 or len(report['inputs']) != 4 or
                any(not name.startswith(prefix) for name in (*report['fields'], *report['inputs']))):
            raise RuntimeError('Process partition field/input ownership differs')
        indexed[index] = report
    first = indexed[0]
    for report in indexed.values():
        for key in ('original_sources_sha256', 'original_compiler',
                    'production_model_selection', 'complete_conversion_accepted', 'performance_accepted'):
            if report[key] != first[key]:
                raise RuntimeError('Process partition source/compiler/scope differs')
    combined = copy.deepcopy(first)
    combined.update(case_selection=None, process_partitioned=True, process_count=8,
                    cases=[indexed[i]['cases'][0] for i in range(8)],
                    fields={k: v for i in range(8) for k, v in indexed[i]['fields'].items()},
                    inputs={k: v for i in range(8) for k, v in indexed[i]['inputs'].items()},
                    case_count=8, rounds=72, fields_exact=1032,
                    exact_bytes=sum(indexed[i]['exact_bytes'] for i in range(8)),
                    started_ns=min(x['started_ns'] for x in reports),
                    ended_ns=max(x['ended_ns'] for x in reports))
    audit_report(combined, event_observer=event_observer)
    return combined


def audit_operators(campaign, raw_case=None, witness_campaign=None):
    frozen = None
    controls = {}
    for mode in MODES:
        arm = campaign / ('equal-input-' + mode)
        report = json.loads((arm / 'operator/result.json').read_text())
        observer='api-synchronized' if mode=='initcheck' and report.get('event_observer')=='api-synchronized' else 'asynchronous'
        bound = audit_report(report,event_observer=observer)
        numerical = {key: bound[key] for key in ('fields', 'inputs')}
        source = {key: report[key] for key in ('original_sources_sha256', 'original_compiler')}
        if mode == 'ordinary':
            frozen = (numerical, source)
            original = report
        elif (numerical, source) != frozen:
            raise RuntimeError('Frozen original inputs/results/compiler differ: ' + mode)
        text = (arm / 'command.log').read_text()
        if mode in ('memcheck', 'initcheck', 'synccheck') and 'ERROR SUMMARY: 0 errors' not in text:
            raise RuntimeError('Actual CUDA sanitizer summary differs: ' + mode)
        if mode == 'racecheck' and '0 errors, 0 warnings' not in text:
            raise RuntimeError('Actual racecheck summary differs')
        controls[mode] = {'cases': 8, 'rounds': 72, 'fields_exact': 1032, 'exact_bytes': report['exact_bytes'],
                         'result_sha256': digest(arm / 'operator/result.json'), 'command_log_sha256': digest(arm / 'command.log')}
    witness_campaign = campaign if witness_campaign is None else witness_campaign
    oracle = json.loads((witness_campaign / 'equal-input-ordinary/operator/result.json').read_text())
    oracle_bound = audit_report(oracle)
    if {key: oracle_bound[key] for key in ('fields', 'inputs')} != frozen[0] or (
            oracle['original_sources_sha256'] != original['original_sources_sha256']):
        raise RuntimeError('Original immutable numerical witnesses differ')
    files = {}
    raw_bytes = 0
    if raw_case is not None:
        if type(raw_case) is not int or raw_case not in range(8):
            raise RuntimeError('Unknown bounded raw cycle partition')
        for kind, suffix in (('fields', '-equal.bin.gz'), ('inputs', '-input.bin.gz')):
            for label, item in oracle[kind].items():
                if not label.startswith(f'case-{raw_case:02}-'):
                    continue
                name = label + suffix
                if item['archive'] != name or not sha(item['archive_sha256']):
                    raise RuntimeError('Original compressed raw field binding differs')
                path = witness_campaign / 'equal-input-ordinary/operator' / name
                if path.is_symlink() or digest(path) != item['archive_sha256'] or raw_witness(path, item['bytes']) != item['sha256']:
                    raise RuntimeError('Complete compressed/raw cycle witness differs')
                files[str(path.relative_to(witness_campaign.parent))] = item['archive_sha256']
                raw_bytes += item['bytes']
        if len(files) != 133:
            raise RuntimeError('Complete raw partition inventory differs')
    return {'actual_controls': controls, 'raw_case': raw_case, 'raw_files': files,
            'compressed_raw_members_verified': len(files), 'complete_raw_bytes_verified': raw_bytes}
