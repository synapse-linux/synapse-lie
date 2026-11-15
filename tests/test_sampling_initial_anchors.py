#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic HOST wire/forwarding controls, never original-model inference."""
from pathlib import Path
import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'tools/qualification'))
import sampling_initial_anchor_reader as reader
import sampling_selection_reader as selection
from sampling_trace_reader import InvalidTrace, fnv


def main():
    assert len(sys.argv) == 3
    os.umask(0o077)
    binary = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not output.is_symlink() and stat.S_IMODE(output.stat().st_mode) == 0o700
    run = Path(tempfile.mkdtemp(prefix='run-', dir=output))
    native = run / 'native';native.mkdir(mode=0o700)
    environment = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
    actual = subprocess.run([str(binary), str(native)], capture_output=True, env=environment, timeout=90)
    (run / 'native.stdout').write_bytes(actual.stdout)
    (run / 'native.stderr').write_bytes(actual.stderr)
    (run / 'native-exit.json').write_text(json.dumps(dict(actual_exit_code=actual.returncode)) + '\n')
    assert actual.returncode == 0, 'Native HOST contract failed; retain actual exit/logs'
    assert actual.stdout == b'Initial target anchors: PASS (HOST-NOT-INFERENCE)\n'
    expected = {'normal': 2, 'interleaved': 2, 'threaded': 8, 'short-writes': 1,
                'restrictive-umask': 1, 'empty': 0, 'anchored-selection': 2}
    for name, count in expected.items():
        path = native / name / 'sampling-initial-targets.jsonl'
        value = reader.summary(path)
        status = json.loads(path.with_name('fixture-exit.json').read_bytes())
        assert value['framing_valid'] and value['source_coverage_valid'] and value['captured_first_targets'] == count
        assert not value['qualified_inference'] and not value['final_io_receipt_checked']
        assert status['writer_actual_status'] == 0 and status['finished'] and not status['failed']
        assert status['source_events'] == status['forwarded_events']
    path = native / 'normal/sampling-initial-targets.jsonl'
    header, anchors, footer, digest = reader.read(path)
    assert len(anchors) == 2 and footer['source_events'] == 4
    for anchor in anchors.values():
        assert anchor['rng_before'] == 2**64-8 and anchor['rng_after'] == 19 and anchor['configured_seed'] == -1
        assert anchor['logits_fnv64'] == f'{fnv(struct.pack("<4I", 0x7fc01234,0x7f800000,0x80000000,0x3f800000)):016x}'
        assert anchor['history_fnv64'] == anchor['dry_history_fnv64'] == f'{fnv(struct.pack("<4I",11,12,3,11)):016x}'
        assert anchor['identity_fnv64'] == f'{fnv(b"fixture-output"):016x}'
    standalone = reader.summary(native / 'anchor-only/sampling-initial-targets.jsonl')
    standalone_status = json.loads((native/'anchor-only/fixture-exit.json').read_bytes())
    assert standalone['source_coverage_valid'] and standalone['captured_first_targets']==1
    assert standalone_status['writer_actual_status']==0 and standalone_status['source_events']==1 and standalone_status['forwarded_events']==0
    for name in ('late', 'deferred', 'forced', 'missing', 'job-cap', 'event-cap', 'byte-cap',
                 'source-mismatch', 'forward-source-bound', 'zero-job','core-gap','missed-callback','oversized-target'):
        value = reader.summary(native / name / 'sampling-initial-targets.jsonl')
        assert not value['source_coverage_valid'] and value['diagnostic_failed']
        status = json.loads((native / name / 'fixture-exit.json').read_bytes())
        assert status['writer_actual_status'] != 0 and status['failed'] and status['finished']
        assert status['source_events'] == status['forwarded_events']
    for name in ('sync-fault', 'close-fault'):
        value = reader.summary(native / name / 'sampling-initial-targets.jsonl')
        status = json.loads((native / name / 'fixture-exit.json').read_bytes())
        # A readable pre-close footer is not successful final writer I/O.
        assert value['source_coverage_valid'] and not value['final_io_receipt_checked']
        assert status['writer_actual_status'] != 0 and status['failed'] and not status['source_coverage']
    for name in ('header-write-fault', 'row-write-fault'):
        try:
            reader.read(native / name / 'sampling-initial-targets.jsonl')
        except (InvalidTrace, OSError):
            pass
        else:
            raise AssertionError('Partial failed writer artifact accepted')
        assert json.loads((native / name / 'fixture-exit.json').read_bytes())['writer_actual_status'] != 0
    for filename in ('sampling.trace', 'sampling-selection.json'):
        assert (native / 'plain-selection' / filename).read_bytes() == (native / 'anchored-selection' / filename).read_bytes()
    old = selection.summary(native / 'anchored-selection/sampling.trace', native / 'anchored-selection/sampling-selection.json')
    assert old['source_coverage_valid'] and not old['full_inference_coverage']

    bad = run / 'refusals';bad.mkdir(mode=0o700)
    original = [json.loads(line) for line in path.read_bytes().splitlines()]
    cases = []
    def framed(rows):
        value = [dict(row) for row in rows]
        raw = b''.join((json.dumps(row,separators=(',',':'))+'\n').encode()for row in value[:-1])
        value[-1]['bytes_before_footer'] = len(raw)
        return raw + (json.dumps(value[-1],separators=(',',':'))+'\n').encode()
    def mutate(name, change):
        rows = [dict(row) for row in original];change(rows);cases.append((name,framed(rows)))
    mutate('duplicate-job',lambda rows: rows[2].update(job=rows[1]['job']))
    mutate('boolean-RNG',lambda rows: rows[1].update(rng_before=True))
    mutate('overflow-RNG',lambda rows: rows[1].update(rng_before=2**64))
    mutate('fingerprint',lambda rows: rows[1].update(logits_fnv64='X'*16))
    mutate('unknown-record-field',lambda rows: rows[1].update(unbound='unused'))
    mutate('job-cap',lambda rows: rows[0].update(max_jobs=1))
    mutate('source-cap',lambda rows: rows[0].update(max_source_events=1))
    def false_coverage(rows):
        rows[1]['first_kind']=2;rows[-1]['late_targets']=1
    mutate('false-source-coverage',false_coverage)
    mutate('footer-count',lambda rows: rows[-1].update(anchors=3))
    cases.append(('truncated',path.read_bytes()[:-5]))
    cases.append(('missing-footer',b''.join(line+b'\n'for line in path.read_bytes().splitlines()[:-1])))
    cases.append(('trailing-data',path.read_bytes()+b'{}\n'))
    cases.append(('duplicate-key',path.read_bytes().replace(b'"mode":',b'"mode":"initial-targets-only","mode":',1)))
    cases.append(('invalid-UTF8',path.read_bytes().replace(b'initial-targets-only',b'\xff',1)))
    refusal_categories = {
        'duplicate-job':'duplicate_or_excess_anchor_job', 'boolean-RNG':'invalid_anchor_scalar',
        'overflow-RNG':'invalid_anchor_scalar', 'fingerprint':'invalid_anchor_fingerprint',
        'unknown-record-field':'invalid_anchor_record', 'job-cap':'duplicate_or_excess_anchor_job',
        'source-cap':'false_anchor_source_coverage', 'false-source-coverage':'false_anchor_source_coverage',
        'footer-count':'anchor_footer_count_mismatch', 'truncated':'anchor_line_limit_or_truncation',
        'missing-footer':'missing_anchor_footer_or_trailing_data', 'trailing-data':'anchor_footer_position_mismatch',
        'duplicate-key':'duplicate_anchor_key', 'invalid-UTF8':'invalid_anchor_json'}
    for name, raw in cases:
        target = bad / (name+'.jsonl');target.write_bytes(raw)
        try:reader.read(target)
        except InvalidTrace as error:assert str(error)==refusal_categories[name],name
        else:raise AssertionError('Invalid anchor accepted: '+name)
    public = bad / 'non-private.jsonl';public.write_bytes(path.read_bytes());public.chmod(0o644)
    try:reader.read(public)
    except InvalidTrace as error:assert str(error)=='private_anchor_file_required'
    else:raise AssertionError('Non-private metadata accepted')
    link = bad / 'symlink.jsonl';link.symlink_to(path)
    try:reader.read(link)
    except OSError:pass
    else:raise AssertionError('Symlink accepted')
    cli = subprocess.run([sys.executable,'-B',str(R/'tools/qualification/sampling_initial_anchor_reader.py'),str(path)],
                         capture_output=True,env=environment,timeout=10)
    assert cli.returncode==0
    visible=json.loads(cli.stdout)
    assert set(visible)==set(reader.summary(path)) and not any(k in visible for k in('rng_before','rng_after','job','token'))
    result=dict(passed=True,native_actual_exit_code=actual.returncode,positive_wire_profiles=len(expected)+1,
        source_condition_failures=13,final_IO_failures=2,partial_writer_failures=2,
        semantic_or_framing_mutations=len(cases),additional_privacy_refusals=2,
        old_selected_trace_and_policy_bytes_identical=True,actual_model_or_GPU_used=False,
        source_schema_does_not_claim_final_IO=True,raw_model_seed_or_ID_exported=False,
        artifact_root=str(run),source_sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),R/'tools/qualification/sampling_initial_anchor_reader.py',
                      R/'tools/qualification/sampling_initial_anchors.c',R/'tools/qualification/sampling_initial_anchors.h']})
    (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
