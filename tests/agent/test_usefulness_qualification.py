# SPDX-License-Identifier: MIT
"""Qualify the G09 driver against actual C tools and a synthetic HTTP peer.

No original weights, GPU operations or model-quality/cost evidence.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from types import SimpleNamespace

agent, node, manifest, source, output = [str(Path(p).resolve()) for p in sys.argv[1:6]]
source, output = Path(source), Path(output)
output.mkdir(mode=0o700)
spec = importlib.util.spec_from_file_location('usefulness_driver', source/'tools/agent-usefulness-qualification.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
items = {v['id']: v for v in driver.cases(driver.CASES)}
requests, failures = [], []
final_only = False
compiler = shutil.which('cc')
assert compiler


def tool(name, arguments):
    return {'tool_calls': [{'index': 0, 'id': 'fixture_'+name+'_'+str(len(requests)), 'type': 'function',
                           'function': {'name': name, 'arguments': json.dumps(arguments)}}]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *unused):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(request)
            user = next(v['content'] for v in reversed(request['messages'])
                        if v['role'] == 'user' and v['content'].startswith('Qualification case: '))
            item = items[re.search(r'Qualification case: ([a-z0-9-]+)[.]', user)[1]]
            replies = [json.loads(v['content']) for v in request['messages'] if v['role'] == 'tool']
            codemode = any(v['function']['name'] == 'codemode' for v in request['tools'])
            if final_only or (codemode and replies) or len(replies) == 4:
                delta, finish = {'content': 'Synthetic fixture task complete.'}, 'stop'
            elif codemode:
                code = (
                    'const original = await tools.read_file('+json.dumps({'path': item['target']})+');'
                    'if (original.error) throw new Error(original.error);'
                    'const patched = await tools.apply_patch({path:'+json.dumps(item['target'])+
                    ',expected_sha256:original.sha256,old_text:'+json.dumps(item['old_text'])+
                    ',new_text:'+json.dumps(item['new_text'])+'});'
                    'if (patched.error) throw new Error(patched.error);'
                    'const compiled = await tools.run_command('+json.dumps({
                        'argv': driver.compile_argv(compiler, item), 'timeout_ms': 10000})+');'
                    'if (compiled.exit_code !== 0) throw new Error("Compiler failed");'
                    'const checked = await tools.run_command({argv:["./fixture-check"],timeout_ms:10000});'
                    'if (checked.exit_code !== 0) throw new Error("Test failed");'
                    'return {checked:true};')
                delta, finish = tool('codemode', {'code': code}), 'tool_calls'
            elif not replies:
                delta, finish = tool('read_file', {'path': item['target']}), 'tool_calls'
            elif len(replies) == 1:
                assert replies[0]['content'] == item['source']
                delta, finish = tool('apply_patch', {
                    'path': item['target'], 'expected_sha256': replies[0]['sha256'],
                    'old_text': item['old_text'], 'new_text': item['new_text']}), 'tool_calls'
            elif len(replies) == 2:
                assert 'error' not in replies[-1]
                delta, finish = tool('run_command', {
                    'argv': driver.compile_argv(compiler, item), 'timeout_ms': 10000}), 'tool_calls'
            else:
                assert replies[-1]['exit_code'] == 0
                delta, finish = tool('run_command', {
                    'argv': ['./fixture-check'], 'timeout_ms': 10000}), 'tool_calls'
            frames = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                      {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]},
                      {'choices': [], 'usage': {'prompt_tokens': 32, 'completion_tokens': 16,
                                               'total_tokens': 48}}]
            raw = b''.join(b'data: '+json.dumps(v).encode()+b'\n\n' for v in frames)+b'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    profile = output/'codemode.json'
    profile.write_text(json.dumps({'schema': 1, 'node': node,
                                  'host': str(source/'agent-codemode/host.mjs'),
                                  'runtime_manifest': manifest, 'timeout_ms': 10000}))
    args = SimpleNamespace(agent=agent, compiler=compiler, cases=str(driver.CASES),
                           output=str(output/'positive'), trials=1, backend='http',
                           endpoint=f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                           model='SYNTHETIC-NO-INFERENCE', context=8192, chunk=2048,
                           max_tokens=1024, timeout=30, codemode_profile=str(profile))
    admit = lambda _: (time.time()+60, {'synthetic_fixture_only': True})
    report = driver.run_suite(args, 'synthetic-controller-fixture', admit)
    assert report['passed'] and report['metrics_complete'], report
    assert report['codemode_root_tools'] == 'codemode'
    assert json.loads((Path(args.output)/'codemode-root-only.json').read_text())['root_tools'] == 'codemode'
    assert 'root_tools' not in json.loads(profile.read_text())
    assert len(report['cases']) == 4 and report['not_attempted_cases'] == 0
    assert not report['real_model'] and not report['quality_preserved_for_observed_real_tasks']
    assert not report['original_weight_task_scope_complete'] and not report['full_G09_matrix_complete']
    assert report['arms']['individual']['model_requests'] == 10
    assert report['arms']['codemode']['model_requests'] == 4
    assert len(requests) == 14 and not failures, failures
    for row in report['cases']:
        assert row['timing']['complete'] and row['timing']['other_observed_wall_ms'] >= 0
        assert row['timing']['pure_model_compute_ms'] is None
        assert row['timing']['transport_only_ms'] is None
        assert len(row['journal']['effects']) == (5 if row['arm'] == 'codemode' else 4)
        assert row['independent_check']['test_exit'] == 0
    # Existing outputs and missing token data must never become fabricated successes.
    before = (output/'positive/report.json').read_bytes()
    try:
        driver.run_suite(args, 'synthetic-controller-fixture', admit)
        raise AssertionError('Existing evidence was overwritten')
    except FileExistsError:
        pass
    assert before == (output/'positive/report.json').read_bytes()
    try:
        driver.tokens([{'prompt_tokens': -1, 'completion_tokens': 16}])
        raise AssertionError('Invalid token observations accepted')
    except ValueError:
        pass
    assert driver.tokens([])['prompt_plus_completion'] is None
    budget = {'bounded_job_memory_bytes': 100, 'expected_gtt_envelope_bytes': 80}
    assert driver.headroom(100, 100, 20, budget)['gtt_used_bytes'] == 20
    for values in ((99, 100, 20), (100, 100, 21), (100, 100, 101)):
        try:
            driver.headroom(*values, budget)
            raise AssertionError('Invalid or insufficient native memory admitted')
        except ValueError:
            pass
    measured = dict(budget, min_available_ram_bytes=90)
    admitted = driver.headroom(90, 100, 20, measured)
    assert admitted['min_available_ram_bytes'] == 90
    assert admitted['container_hard_memory_limit_bytes'] == 100
    for invalid in (dict(measured, min_available_ram_bytes=101),
                    dict(measured, min_available_ram_bytes=0),
                    dict(measured, min_available_ram_bytes=True),
                    dict(measured, min_available_ram_bytes=90.0),
                    dict(measured, bounded_job_memory_bytes=-1),
                    dict(measured, expected_gtt_envelope_bytes=0)):
        try:
            driver.headroom(100, 100, 20, invalid)
            raise AssertionError('Malformed measured memory budget admitted')
        except ValueError:
            pass
    for values in ((89, 100, 20), (90, 100, 21)):
        try:
            driver.headroom(*values, measured)
            raise AssertionError('Measured RAM/GTT boundary violated')
        except ValueError:
            pass
    model_stub = output/'not-an-agent.gguf'
    model_stub.write_bytes(b'GGUFnot-a-model')
    try:
        driver.agent_sha(model_stub)
        raise AssertionError('Model path accepted as an agent executable')
    except ValueError:
        pass
    oversized = output/'oversized.json'
    oversized.write_bytes(b' '*32)
    try:
        driver.load(oversized, 16)
        raise AssertionError('Oversized qualification JSON accepted')
    except ValueError:
        pass
    # A final assistant sentence without real tools/patch/tests cannot pass.
    final_only = True
    args.output = str(output/'false-completion')
    try:
        driver.run_suite(args, 'synthetic-controller-fixture', admit)
        raise AssertionError('False completion passed the task oracle')
    except ValueError as error:
        assert 'expected patch' in str(error)
    refused = driver.load(output/'false-completion/report.json')
    assert not refused['passed'] and refused['attempted_cases'] == 1 and refused['not_attempted_cases'] == 3
    assert len(requests) == 15 and not failures, failures
    # An expired test receipt is negative data, never an authorization.
    receipt = output/'expired-NOT-A-GRANT.json'
    receipt.write_text(json.dumps({
        'target': 'pop@192.168.5.161', 'nonce': 'expired-test-only',
        'lease_order': driver.LOCKS, 'leases': [{}, {}],
        'state': 'BUILT_NOT_MODEL_QUALIFIED',
        'authorization': 'SYNTHETIC NEGATIVE TEST; NOT A GRANT',
        'maximum_window_seconds': 900, 'window_deadline_epoch': time.time()-1,
        'containers': [{'phase_deadline_epoch': time.time()-1}]}))
    args.coordinator_result = str(receipt)
    previous = os.environ.get('LIE_AGENT_GPU_WINDOW')
    os.environ['LIE_AGENT_GPU_WINDOW'] = 'expired-test-only'
    try:
        try:
            driver.admission(args)
            raise AssertionError('Expired coordinator admission accepted')
        except ValueError as error:
            assert 'Insufficient admitted time' in str(error)
    finally:
        if previous is None:
            os.environ.pop('LIE_AGENT_GPU_WINDOW')
        else:
            os.environ['LIE_AGENT_GPU_WINDOW'] = previous
    assert len(requests) == 15
    print(json.dumps({'passed': True, 'scope': 'G09 driver CPU synthetic HTTP fixture only',
                      'tasks': 4, 'negative_false_completion': True,
                      'expired_admission_refused_before_request': True,
                      'actual_C_compiler_and_tests': True, 'actual_QuickJS_nested_C_tools': True,
                      'real_model_or_G09_acceptance': False, 'report': str(output/'positive/report.json')}))
finally:
    server.shutdown()
    server.server_close()
    thread.join()
    driver.save(output/'peer-audit.json', {
        'classification': 'synthetic-controller-fixture',
        'requests': requests, 'failures': failures})
