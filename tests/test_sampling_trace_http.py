#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original C HTTP/core with a synthetic executor; no real inference claim."""
import http.client
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/qualification'))
import sampling_trace_reader as reader
import sampling_trace_witness as witness_binding
import sampling_selection_reader as selection
import sampling_initial_anchor_reader as initial


@contextmanager
def fixture_directory():
    if len(sys.argv) > 2:
        parent = Path(sys.argv[2])
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        assert not parent.is_symlink() and stat.S_IMODE(parent.stat().st_mode) == 0o700
        # Keep actual failed/successful HOST artifacts for qualification.
        yield tempfile.mkdtemp(prefix='run-', dir=parent)
    else:
        with tempfile.TemporaryDirectory(prefix='lie-sampling-http-') as folder:
            yield folder


def same_observations(first, second, selected=False):
    def read(root):
        events = list(selection.frames(root/'sampling.trace', root/'sampling-selection.json')
            if selected else reader.frames(root/'sampling.trace'))
        identities = {}
        for event in events:
            if event['kind'] != 255:
                identity = bytes(event['identity'])
                assert identity.startswith(b'lie-') and len(identity) < 64
                assert identities.setdefault(event['job_id'], identity) == identity
        assert len(set(identities.values())) == len(identities) == 2
        # Each core creates its own random output namespace. Preserve it in
        # artifacts; compare every other decoded bit/count, including footers.
        return [{k: v for k, v in event.items() if k != 'identity'} for event in events]
    assert read(first) == read(second)


def bind_actual_witnesses(root, server, actual_exit_code, stderr):
    """Use actual synthetic-server exports, not handwritten witness records."""
    def sha(path):
        with path.open('rb') as source:
            return hashlib.file_digest(source, 'sha256').hexdigest()
    def save(name, value):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        fd = os.open(root/name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as output:
            output.write(data)
    def ref(name):
        return {'file': name, 'sha256': sha(root/name)}
    save('server.log', stderr.encode())
    save('server-exit.json', {'schema': 'synapse-lie.sampling-capture-server-exit.v1',
         'actual_exit_code': actual_exit_code, 'server_sha256': sha(Path(server)),
         'trace_sha256': sha(root/'sampling.trace')})
    jobs = []
    for path in sorted(root.glob('*.witness.json')):
        prefix = path.name.removesuffix('.witness.json')
        request_prefix = prefix.rsplit('.', 1)[0]
        jobs.append({'witness': ref(path.name), 'prompt': ref(prefix+'.prompt.json'),
                     'output': ref(prefix+'.output.json'), 'request': ref(request_prefix+'.request.json')})
    assert len(jobs) == 2
    manifest = {'schema': 'synapse-lie.sampling-physical-binding.v1',
                'trace': ref('sampling.trace'), 'server_log': ref('server.log'),
                'server_exit': ref('server-exit.json'), 'jobs': jobs}
    save('binding.json', manifest)
    result = witness_binding.bind(root/'binding.json', 2048)
    assert result['physical_output_coverage_complete'] and result['jobs'] == 2
    assert result['server_success_and_final_io_report_checked']
    assert not result['qualified_inference'] and not result['conditional_laws_checked']
    assert not result['GPU_used'] and not result['stop_token_semantics_checked']


def physical_tokens(root):
    jobs = {}
    for witness in root.glob('*.witness.json'):
        prefix = witness.name.removesuffix('.witness.json')
        job = json.loads(witness.read_bytes())['job_id']
        assert job not in jobs
        jobs[job] = tuple(json.loads((root / (prefix + suffix)).read_bytes())
                          for suffix in ('.prompt.json', '.output.json'))
    assert len(jobs) == 2
    return jobs


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def transfer(port_number, method, path, body=None):
    c = http.client.HTTPConnection('127.0.0.1', port_number, timeout=4)
    try:
        c.request(method, path, json.dumps(body) if body is not None else None,
                  {'Content-Type': 'application/json'})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


def run(server, root, traced, unsupported=False, mtp=False, poll_fault=False,
        limits=None, capped=False, tokens=None, anchors=False, anchor_io=None,
        retained_owner=False, anchors_only=False, thought_only=False):
    api, management = port(), port()
    while management == api:
        management = port()
    model = ':fixture-model-retained-close-failure:' if retained_owner else ':fixture:'
    args = [server, '--model', model, '--context', '256' if thought_only else '128', '--prefill-chunk', '4',
            '--port', str(api), '--management-port', str(management)]
    if mtp:
        args += ['--mtp']
    if traced:
        args += ['--debug-sampling-dir', str(root)]
    if traced or thought_only:
        args += ['--debug-request-dir', str(root)]
    if limits is not None:
        args += ['--debug-sampling-max-mb', str(limits[0]),
                 '--debug-sampling-max-events', str(limits[1])]
    if tokens is not None:
        for token in tokens:
            args += ['--debug-sampling-token', str(token)]
    if anchors_only:
        args += ['--debug-sampling-initial-only']
    elif anchors:
        args += ['--debug-sampling-initial-targets']
    has_anchors = anchors or anchors_only
    env = dict(os.environ)
    if unsupported:
        env['LIE_TEST_SAMPLING_SCOPE_UNSUPPORTED'] = '1'
    if poll_fault:
        env['LIE_TEST_WORKER_POLL_START_FAILURE'] = '1'
    if anchor_io:
        env['LIE_TEST_INITIAL_ANCHOR_'+anchor_io.upper()+'_FAILURE'] = '1'
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         text=True, env=env)
    replies = []
    try:
        if poll_fault:
            p.wait(timeout=10)
        else:
            deadline = time.monotonic() + 10
            while True:
                assert p.poll() is None, 'synthetic server startup failed'
                try:
                    if transfer(management, 'GET', '/actuator/health/readiness')[0] == 200:
                        break
                except OSError:
                    pass
                assert time.monotonic() < deadline, 'synthetic readiness timeout'
                time.sleep(.01)
            # A client-supplied diagnostic field cannot opt into raw capture.
            payload = {'model': 'cpu-test-fixture',
                       'messages': [{'role': 'user', 'content': 'fixture'}],
                       'max_tokens': 4, 'temperature': 0}
            if thought_only:
                payload['messages'][0]['content'] = 'REASONING-UNCLOSED'
                payload.update(reasoning_effort='medium', max_tokens=128)
            for key, value in [('debug_sampling_dir', '/untrusted-client-field'),
                               ('debug_sampling_max_mb', 1),
                               ('debug_sampling_max_events', 1),
                               ('debug_sampling_token', 1),
                               ('debug_sampling_tokens', [1]),
                               ('debug_sampling_initial_targets', True), ('debug_sampling_initial_only', True)]:
                status, _ = transfer(api, 'POST', '/v1/chat/completions',
                                     dict(payload, **{key: value}))
                assert status == 400
            for _ in range(2):
                status, body = transfer(api, 'POST', '/v1/chat/completions', payload)
                assert status == 200
                if thought_only:
                    choice, = body['choices']
                    assert choice['finish_reason'] == 'stop' and choice['message']['content'] == ''
                    assert choice['message']['reasoning_content'] == 'Unclosed thought 🙂.'
                replies.append((body['choices'][0]['message']['content'],
                    {key: body['usage'][key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}))
    finally:
        if p.poll() is None:
            p.terminate()
        try:
            _, stderr = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill();p.communicate(timeout=5)
            raise AssertionError('owned synthetic server shutdown timeout')
    assert p.returncode == (1 if unsupported or poll_fault or capped or anchor_io or retained_owner else 0), stderr
    if retained_owner:
        assert has_anchors and traced
        assert 'synthetic_retained_model_close_failure' in stderr
        assert 'Sampling trace:' not in stderr and 'Initial sampling anchors:' not in stderr
        readers = [(initial.read, [root/'sampling-initial-targets.jsonl'])]
        if anchors_only:
            assert not (root/'sampling.trace').exists()
        elif tokens is not None:
            readers.append((selection.summary, [root/'sampling.trace', root/'sampling-selection.json']))
        else:
            readers.append((reader.summary, [root/'sampling.trace']))
        for read, args in readers:
            try:
                read(*args)
            except reader.InvalidTrace:
                pass
            else:
                raise AssertionError('retained owner received a false final capture')
        return replies
    if traced and not anchors_only:
        assert 'Sampling trace:' in stderr
        result = reader.summary(root / 'sampling.trace')
        assert result['footer_complete_claim'] == (
            tokens is None and not unsupported and not poll_fault and not capped)
        assert result['decisions'] > 0 or unsupported or poll_fault or capped or tokens is not None
        with (root / 'sampling.trace').open('rb') as f:
            header = struct.unpack('<8sIIQQQII', f.read(48))
        assert header[3:6] == ((int(limits[0]) * 1048576 if limits else 2 * 1024**3),
                               int(limits[1]) if limits else 4096, 8 * 1024**2)
        if tokens is not None:
            def sha(p):
                return hashlib.sha256(p.read_bytes()).hexdigest()
            def save(name, data):
                fd = os.open(root/name, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, 'wb') as f:
                    f.write(data)
            policy = root/'sampling-selection.json'
            assert json.loads(policy.read_bytes())['tokens'] == [int(t) for t in tokens]
            r = selection.summary(root/'sampling.trace', policy)
            assert not r['full_inference_coverage'] and not r['selection_complete']
            assert r['source_coverage_valid'] == (not unsupported and not poll_fault and not capped)
            success = not unsupported and not poll_fault and not capped
            assert ('Sampling selection: complete=yes full_inference_coverage=no' in stderr) == success
            if success and not anchor_io:
                save('server.log', stderr.encode())
                receipt = {'schema': 'synapse-lie.sampling-selection-server-exit.v1',
                           'actual_exit_code': p.returncode, 'server_sha256': sha(Path(server)),
                           'trace_sha256': sha(root/'sampling.trace'),
                           'selection_sha256': sha(policy), 'server_log_sha256': sha(root/'server.log')}
                save('server-exit.json', json.dumps(receipt).encode())
                result = selection.summary(root/'sampling.trace', policy,
                    server_log=root/'server.log', server_exit=root/'server-exit.json')
                assert result['selection_complete'] and result['final_io_receipt_checked']
                assert not result['qualified_inference'] and not result['terminal_semantics_checked']
                for key, invalid in [('actual_exit_code', 1), ('trace_sha256', '0'*64),
                                     ('selection_sha256', '0'*64), ('server_log_sha256', '0'*64)]:
                    save('bad-'+key+'.json', json.dumps(dict(receipt, **{key: invalid})).encode())
                    try:
                        selection.summary(root/'sampling.trace', policy,
                            server_log=root/'server.log', server_exit=root/('bad-'+key+'.json'))
                    except reader.InvalidTrace:
                        pass
                    else:
                        raise AssertionError('invalid selected close accepted')
        elif not unsupported and not poll_fault and not capped and not anchor_io:
            bind_actual_witnesses(root, server, p.returncode, stderr)
    else:
        assert 'Sampling trace:' not in stderr
        assert not (root / 'sampling.trace').exists() and not (root / 'sampling-selection.json').exists()
    sidecar = root/'sampling-initial-targets.jsonl'
    assert sidecar.exists() == has_anchors
    assert ('Initial sampling anchors:' in stderr) == has_anchors
    if has_anchors:
        header, rows, footer, _ = initial.read(sidecar)
        source_ok = not unsupported and not poll_fault and not capped
        assert bool(footer['source_coverage']) == source_ok
        assert header['max_source_events'] == (initial.MAX_SOURCE_EVENTS if anchors_only or tokens is not None else
            int(limits[1]) if limits else 4096)
        success = source_ok and not anchor_io
        assert ('source_complete=yes final_io=ok status=0' in stderr) == success
        # A readable good footer cannot conceal the actual producer's failed
        # fsync/close. The existing reader explicitly makes no final-I/O claim.
        report = initial.summary(sidecar)
        assert not report['final_io_receipt_checked'] and not report['qualified_inference']
        if source_ok:
            assert len(rows) == footer['jobs'] == 2
            if anchors_only:
                # The synthetic provider emits one target per observed row.
                # Both requests must finish through the ordinary decode path.
                assert footer['source_events'] == 3 * len(rows), footer

            assert report['source_coverage_valid']
            decisions = [] if anchors_only else [e for e in (selection.frames(root/'sampling.trace', root/'sampling-selection.json')
                if tokens is not None else reader.frames(root/'sampling.trace')) if e['kind'] == 2]
            # Selected terminal capture can omit the first draw. Use the real
            # synthetic job witness identity, not an invented request ID.
            witnesses = [json.loads(p.read_bytes()) for p in root.glob('*.witness.json')]
            assert len(witnesses) == 2
            assert {w['job_id'] for w in witnesses} == set(rows)
            if not anchors_only and (tokens is None or tokens == [1]):
                first = {}
                for event in decisions:
                    first.setdefault(event['job_id'], event['decision'])
                assert set(first) == set(rows)
                for job, row in rows.items():
                    assert all(row[k] == first[job][k] for k in ('token', 'rng_before', 'rng_after'))
            if decisions:
                for event in decisions:
                    assert rows[event['job_id']]['identity_fnv64'] == f"{reader.fnv(event['identity']):016x}"
            for witness in witnesses:
                row = rows[witness['job_id']]
                assert row['position'] == witness['prompt_tokens']
                assert row['flags'] & 2 == row['deferred'] == 0 and row['first_kind'] == 1
            if anchor_io:
                assert p.returncode == 1 and 'final_io=failed' in stderr
    return replies


def main():
    os.umask(0o077)
    server = sys.argv[1]
    with fixture_directory() as folder:
        root = Path(folder)
        def child(name):
            p = root / name;p.mkdir(mode=0o700);return p
        baseline = run(server, child('disabled'), False)
        assert run(server, child('enabled'), True) == baseline
        assert run(server, child('unsupported'), True, unsupported=True) == baseline
        assert run(server, child('mtp'), True, mtp=True) == baseline
        run(server, child('poll-fault'), True, poll_fault=True)
        assert run(server, child('max-limits'), True, limits=(65536, 4194304)) == baseline
        # Preserve the shared CLI integer spelling: strtoul accepts a leading
        # space or plus; trailing text, negatives and overflow are rejected.
        assert run(server, child('event-cap'), True, limits=(' 1', '+1'), capped=True) == baseline
        assert run(server, child('selected'), True, tokens=[1]) == baseline
        assert run(server, child('selected-empty'), True, tokens=[2**32-1]) == baseline
        assert run(server, child('selected-mtp'), True, tokens=['+1'], mtp=True) == baseline
        assert run(server, child('selected-maximum'), True, tokens=list(range(16))) == baseline
        assert run(server, child('selected-unsupported'), True, tokens=[1], unsupported=True) == baseline
        assert run(server, child('selected-cap'), True, tokens=[1], limits=(1, 1), capped=True) == baseline
        run(server, child('selected-poll-fault'), True, tokens=[1], poll_fault=True)
        assert run(server, child('anchors-full'), True, anchors=True) == baseline
        assert run(server, child('anchors-selected'), True, anchors=True, tokens=[1]) == baseline
        assert run(server, child('anchors-omitted-first'), True, anchors=True, tokens=[2**32-1]) == baseline
        assert run(server, child('anchors-mtp'), True, anchors=True, mtp=True, tokens=[1]) == baseline
        assert run(server, child('anchors-unsupported'), True, anchors=True, unsupported=True) == baseline
        assert run(server, child('anchors-cap'), True, anchors=True, limits=(1, 1), capped=True) == baseline
        run(server, child('anchors-poll-fault'), True, anchors=True, poll_fault=True)
        for fault in ('fsync', 'close'):
            assert run(server, child('anchors-'+fault), True, anchors=True, anchor_io=fault) == baseline
        assert run(server, child('anchors-retained-owner'), True, anchors=True, retained_owner=True) == baseline
        assert run(server, child('anchors-selected-retained-owner'), True, anchors=True,
                   retained_owner=True, tokens=[1]) == baseline
        for mode, mtp, traced_pair in [('ar', False, 'anchors-full'), ('mtp', True, 'anchors-mtp')]:
            folder = child('initial-only-'+mode)
            assert run(server, folder, True, anchors_only=True, mtp=mtp) == baseline
            _, observed, footer, _ = initial.read(folder/'sampling-initial-targets.jsonl')
            _, paired, paired_footer, _ = initial.read(root/traced_pair/'sampling-initial-targets.jsonl')
            # Four tokens take four AR cycles or one synthetic MTP burst.
            assert paired_footer['source_events'] == footer['source_events'] * (1 if mtp else 4)
            assert physical_tokens(folder) == physical_tokens(root/traced_pair)
            # The two servers have different request IDs, hence different identity fingerprints.
            for job, row in observed.items():
                assert {k: v for k, v in row.items() if k != 'identity_fnv64'} == {
                    k: v for k, v in paired[job].items() if k != 'identity_fnv64'}
        empty_control = run(server, child('empty-plain'), False, thought_only=True)
        assert run(server, child('empty-initial-only'), True, anchors_only=True, thought_only=True) == empty_control
        assert physical_tokens(root/'empty-initial-only') == physical_tokens(root/'empty-plain')
        assert run(server, child('initial-only-unsupported'), True, anchors_only=True, unsupported=True) == baseline
        assert run(server, child('initial-only-close-fault'), True, anchors_only=True, anchor_io='close') == baseline
        assert run(server, child('initial-only-retained-owner'), True, anchors_only=True, retained_owner=True) == baseline
        same_observations(root/'enabled', root/'anchors-full')
        same_observations(root/'selected', root/'anchors-selected', selected=True)
        assert (root/'selected/sampling-selection.json').read_bytes() == (root/'anchors-selected/sampling-selection.json').read_bytes()
        full = [e['decision'] for e in reader.frames(root/'enabled/sampling.trace') if e['kind'] == 2]
        part = [e['decision'] for e in selection.frames(root/'selected/sampling.trace',
                root/'selected/sampling-selection.json') if e['kind'] == 2]
        assert part == full
        for args in [[], ['--model', ':fixture:', '--debug-sampling-dir', 'relative'],
                     ['--model', ':fixture:', '--debug-sampling-dir', str(root),
                      '--debug-sampling-dir', str(root)]]:
            if not args:
                args = ['--debug-sampling-dir', str(root)]
            q = subprocess.run([server, *args], capture_output=True, timeout=10)
            assert q.returncode == 2
        prefix = [server, '--model', ':fixture:', '--debug-sampling-dir', str(root)]
        for other in [['--debug-sampling-initial-targets'], ['--debug-sampling-token', '1'],
                      ['--debug-sampling-max-events', '10'], ['--debug-sampling-max-mb', '1']]:
            q = subprocess.run([*prefix, '--debug-sampling-initial-only', *other], capture_output=True, timeout=10)
            assert q.returncode == 2
        q = subprocess.run([server, '--model', ':fixture:', '--debug-sampling-initial-only'], capture_output=True, timeout=10)
        assert q.returncode == 2
        for invalid in ['', '-1', '1 ', '1x', '1.0', str(2**32), '18446744073709551616']:
            q = subprocess.run([*prefix, '--debug-sampling-token', invalid], capture_output=True, timeout=10)
            assert q.returncode == 2
        for args in [['--debug-sampling-token'],
                     ['--debug-sampling-token', '1', '--debug-sampling-token', '1'],
                     sum((['--debug-sampling-token', str(i)] for i in range(17)), [])]:
            q = subprocess.run([*prefix, *args], capture_output=True, timeout=10)
            assert q.returncode == 2
        q = subprocess.run([server, '--model', ':fixture:', '--debug-sampling-token', '1'],
                           capture_output=True, timeout=10)
        assert q.returncode == 2
        for args in [[], ['--model', ':fixture:'], ['--debug-sampling-dir', str(root)]]:
            q = subprocess.run([server, *args, '--debug-sampling-initial-targets'], capture_output=True, timeout=10)
            assert q.returncode == 2
        # Startup cannot overwrite an old sidecar or follow file/directory
        # symlinks. Each owned fixture uses private ephemeral loopback ports.
        for kind in ('existing', 'file-symlink', 'directory-symlink', 'nonprivate', 'missing'):
            folder = child('anchors-refuse-'+kind)
            target = folder/'sampling-initial-targets.jsonl'
            original = None
            if kind == 'existing':
                original = b'preserved existing sidecar\n';target.write_bytes(original)
            elif kind == 'file-symlink':
                original = b'preserved symlink target\n'
                (folder/'target').write_bytes(original);target.symlink_to(folder/'target')
            elif kind == 'directory-symlink':
                link = root/'directory-link';link.symlink_to(folder, target_is_directory=True);folder = link
            elif kind == 'nonprivate':
                folder.chmod(0o755)
            elif kind == 'missing':
                folder = folder/'absent'
            api, management = port(), port()
            while management == api:
                management = port()
            q = subprocess.run([server, '--model', ':fixture:', '--port', str(api),
                '--management-port', str(management), '--debug-sampling-dir', str(folder),
                '--debug-sampling-initial-targets'], capture_output=True, timeout=10)
            assert q.returncode == 1
            if original is not None:
                assert target.read_bytes() == original
        for option, maximum in [('--debug-sampling-max-mb', 65536),
                                ('--debug-sampling-max-events', 4194304)]:
            prefix = [server, '--model', ':fixture:', '--debug-sampling-dir', str(root)]
            for invalid in ['', '0', '-1', '1 ', '1x', '1.0',
                            str(maximum + 1), '18446744073709551616']:
                q = subprocess.run([*prefix, option, invalid], capture_output=True, timeout=10)
                assert q.returncode == 2
            for args in [[option], [option, '1', option, '1']]:
                q = subprocess.run([*prefix, *args], capture_output=True, timeout=10)
                assert q.returncode == 2
            q = subprocess.run([server, '--model', ':fixture:', option, '1'],
                               capture_output=True, timeout=10)
            assert q.returncode == 2
        (root/'fixture-summary.json').write_text(json.dumps(dict(passed=True,
            baseline_HTTP_cases=14,additional_anchor_HTTP_cases=11,anchor_startup_refusals=5,
            standalone_HTTP_cases=6,standalone_empty_stop_matches_plain_HTTP=True,
            anchor_final_IO_failures=2,all_sampler_fields_and_source_counters_unchanged=True,
            retained_owner_refuses_both_writer_closures=True,
            per_core_output_namespaces_checked_separately=True,
            original_model_or_GPU_used=False,qualified_inference=False), indent=2)+'\n')
    print('Sampling diagnostics: startup, limits, unchanged synthetic HTTP output/sampling, initial anchors, MTP, physical witness binding, refusal and lifetime PASS (NOT-INFERENCE)')


if __name__ == '__main__':
    main()
