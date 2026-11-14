#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original C HTTP/core with a synthetic executor; no real inference claim."""
import http.client
import hashlib
import json
import os
from pathlib import Path
import socket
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
        limits=None, capped=False, tokens=None):
    api, management = port(), port()
    while management == api:
        management = port()
    args = [server, '--model', ':fixture:', '--context', '128', '--prefill-chunk', '4',
            '--port', str(api), '--management-port', str(management)]
    if mtp:
        args += ['--mtp']
    if traced:
        args += ['--debug-sampling-dir', str(root), '--debug-request-dir', str(root)]
    if limits is not None:
        args += ['--debug-sampling-max-mb', str(limits[0]),
                 '--debug-sampling-max-events', str(limits[1])]
    if tokens is not None:
        for token in tokens:
            args += ['--debug-sampling-token', str(token)]
    env = dict(os.environ)
    if unsupported:
        env['LIE_TEST_SAMPLING_SCOPE_UNSUPPORTED'] = '1'
    if poll_fault:
        env['LIE_TEST_WORKER_POLL_START_FAILURE'] = '1'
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
            for key, value in [('debug_sampling_dir', '/untrusted-client-field'),
                               ('debug_sampling_max_mb', 1),
                               ('debug_sampling_max_events', 1),
                               ('debug_sampling_token', 1),
                               ('debug_sampling_tokens', [1])]:
                status, _ = transfer(api, 'POST', '/v1/chat/completions',
                                     dict(payload, **{key: value}))
                assert status == 400
            for _ in range(2):
                status, body = transfer(api, 'POST', '/v1/chat/completions', payload)
                assert status == 200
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
    assert p.returncode == (1 if unsupported or poll_fault or capped else 0), stderr
    if traced:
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
            if success:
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
        elif not unsupported and not poll_fault and not capped:
            bind_actual_witnesses(root, server, p.returncode, stderr)
    else:
        assert not (root / 'sampling.trace').exists()
    return replies


def main():
    server = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix='lie-sampling-http-') as folder:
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
    print('Sampling diagnostics: startup, limits, unchanged synthetic HTTP output, MTP, physical witness binding, refusal and lifetime PASS (NOT-INFERENCE)')


if __name__ == '__main__':
    main()
