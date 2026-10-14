#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stored admission rollback through the synthetic C HTTP/core pipeline."""
import http.client
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from test_tools_http import exchange, port


def delete(port_number, path):
    client = http.client.HTTPConnection('127.0.0.1', port_number, timeout=30)
    client.request('DELETE', path)
    response = client.getresponse()
    result = response.status, response.read().decode('utf-8')
    client.close()
    return result


def main():
    api, management = port(), port()
    while api == management:
        management = port()
    with tempfile.TemporaryDirectory(prefix='lie-stored-admission-') as directory:
        log_path = Path(directory) / 'server.log'
        with log_path.open('wb') as log:
            process = subprocess.Popen(
                [sys.argv[1], '--model', ':fixture:', '--port', str(api),
                 '--management-port', str(management), '--context', '8192',
                 '--response-store-records', '1', '--response-store-ram-mb', '1'],
                stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 5
                while True:
                    assert process.poll() is None, log_path.read_text()
                    try:
                        if exchange(management, '/actuator/health/readiness')[0] == 200:
                            break
                    except OSError:
                        pass
                    assert time.monotonic() < deadline
                    time.sleep(.01)
                request = {'model': 'cpu-test-fixture', 'input': 'hello',
                           'max_output_tokens': 16, 'store': True}
                before = json.loads(exchange(management, '/actuator/llm')[1])
                status, body = exchange(
                    api, '/v1/responses', dict(request, max_output_tokens=240))
                assert status == 429 and 'response_store_full' in body, body
                # The owner observes a cancelled queued job asynchronously.
                # The 429 response confirms rollback, not metric publication.
                deadline = time.monotonic() + 5
                while True:
                    after = json.loads(exchange(management, '/actuator/llm')[1])
                    if after['scheduler']['cancelled'] == \
                            before['scheduler']['cancelled'] + 1:
                        break
                    assert time.monotonic() < deadline, after['scheduler']
                    time.sleep(.01)
                status, body = exchange(api, '/v1/responses', request)
                assert status == 200, body
                first = json.loads(body)
                status, body = exchange(api, '/v1/responses', request)
                assert status == 429 and 'response_store_full' in body, body
                path = '/v1/responses/' + first['id']
                status, body = exchange(api, path)
                assert status == 200 and json.loads(body)['id'] == first['id'], body
                status, body = exchange(api, '/v1/chat/completions/' + first['id'])
                assert status == 404 and 'response_not_found' in body, body
                status, body = delete(api, path)
                assert status == 200 and json.loads(body)['deleted'], body
                status, body = exchange(api, path)
                assert status == 404 and 'response_not_found' in body, body
                deadline = time.monotonic() + 5
                while True:
                    status, body = exchange(api, '/v1/responses', request)
                    if status == 200:
                        break
                    assert status == 429 and time.monotonic() < deadline, body
                    time.sleep(.02)
                assert json.loads(body)['id'] != first['id'], body
                last = json.loads(body)
                status, body = delete(api, '/v1/responses/' + last['id'])
                assert status == 200 and json.loads(body)['deleted'], body

                # The retained first choice and the choices collection have
                # separate references. Exercise attach, retrieve and release.
                multi = {'model': 'cpu-test-fixture',
                         'messages': [{'role': 'user', 'content': 'hello'}],
                         'max_tokens': 16, 'n': 2, 'store': True}
                deadline = time.monotonic() + 5
                while True:
                    status, body = exchange(api, '/v1/chat/completions', multi)
                    if status == 200:
                        break
                    assert status == 429 and time.monotonic() < deadline, body
                    time.sleep(.02)
                result = json.loads(body)
                assert len(result['choices']) == 2, body
                status, body = exchange(api, '/v1/chat/completions/' + result['id'])
                assert status == 200 and len(json.loads(body)['choices']) == 2, body
                status, body = delete(api, '/v1/chat/completions/' + result['id'])
                assert status == 200 and json.loads(body)['deleted'], body
                status, body = exchange(api, '/v1/chat/completions/' + result['id'])
                assert status == 404 and 'response_not_found' in body, body
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            assert process.returncode == 0, log_path.read_text()


if __name__ == '__main__':
    main()
