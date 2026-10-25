# SPDX-License-Identifier: MIT
"""Actual pinned Pi/QuickJS workers through the C-owned protocol runner.

The C callback is a bounded oracle, not product policy/journal integration.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

driver, node, host, manifest = [str(Path(path).resolve()) for path in sys.argv[1:5]]
environment = dict(os.environ)
for name in ('NODE_OPTIONS', 'NODE_PATH', 'NODE_COMPILE_CACHE'):
    environment.pop(name, None)


def call(op, **params):
    return {'op': op, 'params': params}


def execute(code, tools=('echo', 'deny', 'reentrant'), timeout_ms=1000):
    return call('execute', code=code, tools=[{'name': name, 'description': 'Owned C protocol fixture '+name} for name in tools],
                timeout_ms=timeout_ms)


with tempfile.TemporaryDirectory(prefix='lie-agent-codemode-') as directory:
    root = Path(directory)
    profile = root/'profile.json'
    profile.write_text(json.dumps({'schema': 1, 'runtime_manifest': manifest}))
    commands_path = root/'commands.json'
    retirements = []

    def run(commands, selected=profile, timeout=5000):
        commands_path.write_text(json.dumps(commands))
        result = subprocess.run([driver, node, host, str(selected), str(commands_path), str(timeout), str(root)],
                                env=environment, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0 and not result.stderr, (result.returncode, result.stdout, result.stderr)
        value = json.loads(result.stdout)
        assert value['closed'], value
        assert 'AddressSanitizer' not in value['logs'] and 'runtime error:' not in value['logs'], value
        retirements.append({'operations': len(commands), 'driver_exit_code': result.returncode,
                            'owned_runner_exit_code': value.get('exit_code'),
                            'cleanup_completed': value.get('cleanup_completed'), 'closed': value['closed']})
        return value

    commands = [call('hello'),
                execute('text("actual QuickJS worker"); return {answer: 6*7, names: ALL_TOOLS.map(t=>t.name)};'),
                execute('const a=await tools.echo({n:1}); const b=await tools.echo({n:a.ordinal+1}); return [a,b];'),
                execute('return await Promise.all([tools.echo({n:3}),tools.echo({n:4})]);'),
                execute('try {await tools.deny({});} catch (e) {return {refused:e.message};}'),
                execute('return await tools.reentrant({});'),
                execute('throw new Error("owned script error");'),
                execute('return {process:typeof process, require:typeof require, fetch:typeof fetch};'),
                execute('return await import("node:fs");'),
                execute('store("scratch",{a:7}); return load("scratch");'),
                execute('return load("scratch");'),
                execute('while(true) {}', timeout_ms=30),
                execute('while(true) await Promise.resolve();', timeout_ms=30),
                execute('const a=[]; for(;;) a.push(new Array(1000).fill("owned memory fixture"));', timeout_ms=1000),
                execute('let ok=0, refused=0; for(let i=0;i<66;i++){try{await tools.echo({i});ok++;}catch{refused++;}} return {ok,refused};'),
                execute('text("x".repeat(100000)); return "y".repeat(100000);'),
                execute('text("\uD83D\uDE00".repeat(40000)); return "x".repeat(80000);'),
                execute('return 9007199254740992;'),
                execute('tools.echo({unawaited:true}); text("script returned");'),
                execute('return {reused:true};')]
    result = run(commands)
    assert not result['error'] and len(result['responses']) == len(commands), result
    assert result['exit_code'] == 0 and result['cleanup_completed'] and result['close_result'] == 0, result
    hello, *runs = result['responses']
    assert hello['engine'] == 'pi-codemode' and hello['version'] == '1.4.0' and hello['quickjs'] == '3.6.2'
    assert hello['node'] == '22.23.0' and hello['limits']['heap_bytes'] == 33554432
    assert hello['limits']['calls'] == 64 and hello['runtime_manifest_sha256'] == hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    for number, value in enumerate(runs, 1):
        assert value['worker_retired'] and value['sdk_calls_retired'] and not value['execution_replayed'], value
        assert value['workers_started'] == value['workers_exited'] == number, value
        assert len(json.dumps(value).encode()) < 70000
    assert runs[0]['ok'] and runs[0]['value']['answer'] == 42
    assert runs[0]['value']['names'] == ['echo', 'deny', 'reentrant']
    assert [value['arguments']['n'] for value in runs[1]['value']] == [1, 2]
    assert [value['arguments']['n'] for value in runs[2]['value']] == [3, 4]
    assert 'refused' in runs[3]['value']
    assert runs[4]['value']['name'] == 'reentrant'
    assert not runs[5]['ok'] and runs[5]['error']['kind'] == 'script'
    assert runs[6]['value'] == {'process': 'undefined', 'require': 'undefined', 'fetch': 'undefined'}
    assert not runs[7]['ok']
    assert runs[8]['value'] == {'a': 7}
    assert not runs[9]['has_value']  # Store is execution-local in this host contract.
    assert all(not value['ok'] and value['error']['kind'] == 'timeout' for value in runs[10:12])
    assert not runs[12]['ok'] and 'memory' in runs[12]['error']['message'].lower(), runs[12]
    assert runs[13]['value'] == {'ok': 64, 'refused': 2}
    assert runs[14]['truncated'] and runs[14]['value_omitted']
    assert runs[15]['truncated'] and runs[15]['value_omitted']
    assert not runs[16]['ok'] and runs[16]['error']['kind'] == 'encoding'
    assert runs[18]['value'] == {'reused': True}
    assert sum(value['arguments'].get('unawaited', False) for value in result['calls']) <= 1
    assert [value['arguments']['i'] for value in result['calls'] if 'i' in value['arguments']] == list(range(64))

    # Pre-send cancellation and C timeout retain the existing actual tree-close
    # contract. Neither case is proof of product effect recovery or GPU work.
    cancelled = execute('await tools.echo({must_not_run:true});')
    cancelled['cancel_after'] = 1
    result = run([call('hello'), cancelled])
    assert result['error'] and result['last_phase'] == 0 and not result['calls'], result
    assert len(result['responses']) == 1
    timed = run([call('hello'), execute('while(true) {}', timeout_ms=60000)], timeout=700)
    assert timed['error'] and not timed['calls'] and timed['closed'], timed
    assert timed['last_phase'] == 1 and len(timed['responses']) == 1, timed

    for params in ({'code': 'return 1;', 'tools': [], 'timeout_ms': 60001},
                   {'code': 'x'*32769, 'tools': [], 'timeout_ms': 100},
                   {'code': 'return 1;', 'tools': [{'name': 'a', 'description': ''}]*2, 'timeout_ms': 100},
                   {'code': 'return 1;', 'tools': [{'name': 'a-b', 'description': ''}], 'timeout_ms': 100}):
        result = run([call('hello'), call('execute', **params)])
        assert result['error'] and len(result['responses']) == 1 and not result['calls'], result

    qualified = json.loads(Path(manifest).read_text())
    bad = copy.deepcopy(qualified)
    first = next(iter(bad['records'][0]['files']))
    bad['records'][0]['files'][first] = '0'*64
    bad_manifest = root/'bad-inventory.json'
    bad_manifest.write_text(json.dumps(bad))
    bad_profile = root/'bad-profile.json'
    bad_profile.write_text(json.dumps({'schema': 1, 'runtime_manifest': str(bad_manifest)}))
    result = run([call('hello')], bad_profile)
    assert 'inventory pin mismatch' in result['error'] and not result['responses'], result

    bad = copy.deepcopy(qualified)
    fault = root/'fault-payload'
    fault.mkdir()
    target = fault/first
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('Owned fault bytes; never executed as package code.\n')
    bad['records'][0]['root'] = str(fault)
    bad_manifest.write_text(json.dumps(bad))
    result = run([call('hello')], bad_profile)
    assert 'runtime payload changed' in result['error'] and not result['responses'], result
    print(json.dumps({'qualification': 'Actual unmodified Pi codemode 1.4.0 and quickjs-wasi 3.6.2 through the C runner',
                      'vm_executions': len(runs), 'workers_started': runs[-1]['workers_started'],
                      'workers_exited': runs[-1]['workers_exited'], 'retirements': retirements,
                      'product_policy_journal_integration': False, 'original_weight_inference': False}))

print('Actual pinned Pi codemode/QuickJS workers passed through C: bounded VM/calls/output, serial and Promise.all bridge, refusal, timeout/OOM, worker-exit-before-result, clean reuse, immutable payload pins and owned process retirement. Component oracle only; product registry/journal/CLI integration remains open.')
