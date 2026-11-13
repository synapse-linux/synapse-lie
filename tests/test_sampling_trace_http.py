#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original C HTTP/core with a synthetic executor; no real inference claim."""
import http.client
import importlib.util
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
spec = importlib.util.spec_from_file_location('sampling_trace_reader',
    ROOT / 'tools/qualification/sampling_trace_reader.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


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
        limits=None, capped=False):
    api, management = port(), port()
    while management == api:
        management = port()
    args = [server, '--model', ':fixture:', '--context', '128', '--prefill-chunk', '4',
            '--port', str(api), '--management-port', str(management)]
    if mtp:
        args += ['--mtp']
    if traced:
        args += ['--debug-sampling-dir', str(root)]
    if limits is not None:
        args += ['--debug-sampling-max-mb', str(limits[0]),
                 '--debug-sampling-max-events', str(limits[1])]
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
                               ('debug_sampling_max_events', 1)]:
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
        assert result['footer_complete_claim'] == (not unsupported and not poll_fault and not capped)
        assert result['decisions'] > 0 or unsupported or poll_fault or capped
        with (root / 'sampling.trace').open('rb') as f:
            header = struct.unpack('<8sIIQQQII', f.read(48))
        assert header[3:6] == ((int(limits[0]) * 1048576 if limits else 2 * 1024**3),
                               int(limits[1]) if limits else 4096, 8 * 1024**2)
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
        for args in [[], ['--model', ':fixture:', '--debug-sampling-dir', 'relative'],
                     ['--model', ':fixture:', '--debug-sampling-dir', str(root),
                      '--debug-sampling-dir', str(root)]]:
            if not args:
                args = ['--debug-sampling-dir', str(root)]
            q = subprocess.run([server, *args], capture_output=True, timeout=10)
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
    print('Sampling diagnostics: explicit startup, bounded limits, unchanged synthetic HTTP output, MTP, refusal and lifetime PASS (NOT-INFERENCE)')


if __name__ == '__main__':
    main()
