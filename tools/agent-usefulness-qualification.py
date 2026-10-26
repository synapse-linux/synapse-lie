#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare controlled C17 tasks using direct tools and codemode.

Original-weight execution belongs inside the existing .161 lease-owning
coordinator. This tool neither acquires leases nor stops or starts services.
Its measured backend spans include protocol/transport/journal work; they are
not pure model compute time. The separate CPU test imports run_suite with an
owned synthetic HTTP fixture and labels every result accordingly.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import sqlite3
import subprocess
import time
from urllib.parse import urlsplit

CASES = Path(__file__).resolve().parents[1]/'tests/agent/usefulness_cases.json'
LOCKS = ['/home/pop/workspace/synapse-lie/campaign.lock',
         '/run/lock/synapse-lie-laya-npu-161-fixedshape-session-r3.lock']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path, limit=1048576):
    with Path(path).open('rb') as stream:
        data = stream.read(limit+1)
    if len(data) > limit:
        raise ValueError('Qualification JSON exceeds its limit')
    return json.loads(data)


def agent_sha(path):
    # Inspect the executable signature before hashing; never hash model weights
    # when an operator accidentally supplies a GGUF path instead of the agent.
    with Path(path).open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            raise ValueError('The agent must be the existing C ELF executable')
        stream.seek(0)
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def cases(path):
    value = load(path, 65536)
    if value['schema'] != 1 or not 2 <= len(value['cases']) <= 8:
        raise ValueError('Unsupported usefulness fixture set')
    seen = set()
    for item in value['cases']:
        if not re.fullmatch(r'[a-z0-9-]{1,64}', item['id']) or item['id'] in seen:
            raise ValueError('Invalid or duplicate fixture identity')
        seen.add(item['id'])
        if not re.fullmatch(r'[a-z0-9_-]+[.]c', item['target']):
            raise ValueError('Fixture target must be a simple C file name')
        if item['source'].count(item['old_text']) != 1:
            raise ValueError('Fixture patch must have exactly one preimage')
        item['expected'] = item['source'].replace(item['old_text'], item['new_text'], 1)
    return value['cases']


def compile_argv(compiler, item, output='fixture-check'):
    return [compiler, '-std=c17', '-Wall', '-Wextra', '-Werror',
            item['target'], 'check.c', '-o', output]


def prompt(item, compiler, arm):
    strategy = (
        'Execution strategy: codemode only. Every top-level tool call must be '
        'named codemode, including the first call that reads the source. '
        'Call read_file, apply_patch and run_command only as nested '
        'await tools.NAME(...) calls inside codemode JavaScript.\n'
        if arm == 'codemode' else 'Execution strategy: individual tools.\n')
    common = (
        'Qualification case: '+item['id']+'.\n'+item['task']+'\n'
        +strategy+
        'Change only '+item['target']+'. Do not change check.c or AGENTS.md. '
        'The target filename and compiler command below are complete. '
        'Perform only this sequence: read the target once, apply the patch, '
        'compile, run the test, then give the final response. Do not list '
        'files, inspect Git, read other files or reread the patched source. '
        'Inspect the source with read_file. Use its returned SHA256 as '
        'apply_patch.expected_sha256; supply path, old_text and new_text. '
        'File paths are workspace-relative. Compile with run_command argv '+
        json.dumps(compile_argv(compiler, item))+' and timeout_ms 10000. '
        'After compilation succeeds, run a separate run_command with argv '
        '["./fixture-check"] and timeout_ms 10000. Check both exit codes. '
        'Do not install anything, use networking or retry uncertain effects. '
        'Use at most one top-level tool call per assistant response. Finish '
        'with a brief final response after the patch and both commands succeed.\n')
    if arm == 'individual':
        return common+'Use the individual tools directly.'
    return common+(
        'The first tool call must be codemode. Combine the dependent steps '
        'inside its JavaScript, starting with '
        'await tools.read_file({path}), tools.apply_patch({path,'
        'expected_sha256,old_text,new_text}) and tools.run_command({argv,'
        'timeout_ms}). Each call returns its JSON result. Check errors and '
        'exit codes, then return the result. No Node APIs are available.')


def headroom(available, total, used, budget):
    if (any(type(v) is not int or v < 0 for v in (available, total, used)) or
        used > total or not total):
        raise ValueError('Invalid native model memory observation')
    limit = budget['bounded_job_memory_bytes']
    minimum = budget.get('min_available_ram_bytes', limit)
    gtt = budget['expected_gtt_envelope_bytes']
    if (any(type(v) is not int or v <= 0 for v in (limit, minimum, gtt)) or
        minimum > limit):
        raise ValueError('Invalid native model memory budget')
    if available < minimum or total-used < gtt:
        raise ValueError('Fresh native model memory admission refused')
    return {'host_available_bytes': available, 'gtt_total_bytes': total,
            'gtt_used_bytes': used, 'min_available_ram_bytes': minimum,
            'container_hard_memory_limit_bytes': limit}


def native_headroom(budget):
    # Read-only host counters, not a HIP call or a model/GPU operation.
    with Path('/proc/meminfo').open() as stream:
        meminfo = stream.read(65536)
    available = next(int(line.split()[1])*1024 for line in meminfo.splitlines()
                     if line.startswith('MemAvailable:'))
    device = Path('/sys/class/drm/renderD128/device')
    def value(name):
        with (device/name).open() as stream:
            return int(stream.read(64).strip())
    return headroom(available, value('mem_info_gtt_total'),
                    value('mem_info_gtt_used'), budget)


def admission(args):
    """Check the live coordinator receipt, never create a new authorization."""
    value = load(args.coordinator_result, 16*1024*1024)
    nonce = os.environ.get('LIE_AGENT_GPU_WINDOW')
    if (not nonce or value.get('nonce') != nonce or
        value.get('target') != 'pop@192.168.5.161' or
        value.get('lease_order') != LOCKS or len(value.get('leases', [])) != 2 or
        value.get('state') != 'BUILT_NOT_MODEL_QUALIFIED' or
        not value.get('authorization') or value.get('ended_at')):
        raise ValueError('A live existing .161 coordinator admission is required')
    if not 0 < value.get('maximum_window_seconds', 0) <= 3600:
        raise ValueError('Invalid coordinator window')
    deadline = min(value['window_deadline_epoch']-90,
                   value['containers'][-1]['phase_deadline_epoch'])
    if deadline-time.time() < args.timeout+5:
        raise ValueError('Insufficient admitted time; retain cleanup reserve')
    profile = value['qualification_profile']
    if (profile['context'] != args.context or profile['chunk'] != args.chunk or
        profile['max_tokens'] != args.max_tokens or profile['model_id'] != args.model):
        raise ValueError('Task profile differs from the admitted profile')
    expected = value['build_result']['binaries']['src/agent/lie-agent']
    if agent_sha(args.agent) != expected:
        raise ValueError('Agent binary differs from the coordinator build')
    receipt = {
        key: value[key] for key in ('target', 'nonce', 'window_deadline_epoch',
                                   'qualification_profile', 'models_before',
                                   'model_source_receipt_sha256')}
    if args.backend == 'native':
        receipt['native_model_memory_before_case'] = native_headroom(value['memory_admission'])
    return deadline, receipt


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def capture(argv, project, env, directory, timeout):
    """Bounded output and monotonic observation times; only own this child."""
    events, pending, totals = [], b'', {'stdout': 0, 'stderr': 0}
    limits = {'stdout': 16*1024*1024, 'stderr': 4*1024*1024}
    started = time.monotonic_ns()
    child = subprocess.Popen(argv, cwd=project, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    try:
        with selectors.DefaultSelector() as selector, \
             (directory/'agent.jsonl').open('xb') as stdout, \
             (directory/'agent.stderr').open('xb') as stderr, \
             (directory/'observed.jsonl').open('x') as observed:
            streams = {'stdout': stdout, 'stderr': stderr}
            selector.register(child.stdout, selectors.EVENT_READ, 'stdout')
            selector.register(child.stderr, selectors.EVENT_READ, 'stderr')
            while selector.get_map():
                if (time.monotonic_ns()-started)/1e9 >= timeout:
                    raise TimeoutError('Owned agent task deadline')
                for key, _ in selector.select(.1):
                    data = os.read(key.fileobj.fileno(), 65536)
                    now = time.monotonic_ns()
                    if not data:
                        selector.unregister(key.fileobj)
                        continue
                    name = key.data
                    totals[name] += len(data)
                    if totals[name] > limits[name]:
                        raise ValueError('Owned agent output exceeds its bound')
                    streams[name].write(data)
                    if name != 'stdout':
                        continue
                    pending += data
                    if len(pending) > 1048576 and b'\n' not in pending:
                        raise ValueError('Agent event exceeds its bound')
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n', 1)
                        if len(line) > 1048576:
                            raise ValueError('Agent event exceeds its bound')
                        event = json.loads(line)
                        record = {'received_ns': now, 'event': event}
                        observed.write(json.dumps(record)+'\n')
                        events.append(record)
            if pending:
                raise ValueError('Truncated JSONL event')
            code = child.wait(timeout=5)
    finally:
        stop(child)
        child.stdout.close()
        child.stderr.close()
    return code, (time.monotonic_ns()-started)/1e6, events


def timing(events, wall_ms):
    backend_start = tool_start = None
    backend_ms = tool_ms = 0.
    backend_spans = tool_spans = 0
    for record in events:
        event, now = record['event'], record['received_ns']
        kind, data = event['type'], event['data']
        if kind == 'context.budget' and data.get('admitted'):
            if backend_start is not None or tool_start is not None:
                raise ValueError('Overlapping measured backend/tool spans')
            backend_start = now
        elif kind == 'backend.closed':
            if backend_start is None:
                raise ValueError('Backend retirement lacks admission boundary')
            backend_ms += (now-backend_start)/1e6
            backend_start = None
            backend_spans += 1
        elif kind == 'tool.started':
            if tool_start is not None or backend_start is not None:
                raise ValueError('Overlapping measured backend/tool spans')
            tool_start = now
        elif kind == 'tool.finished':
            if tool_start is None:
                raise ValueError('Tool completion lacks dispatch boundary')
            tool_ms += (now-tool_start)/1e6
            tool_start = None
            tool_spans += 1
    complete = backend_start is None and tool_start is None
    residual = wall_ms-backend_ms-tool_ms
    if residual < -.01:
        raise ValueError('Observed spans exceed process wall time')
    return {'process_wall_ms': wall_ms, 'backend_path_observed_ms': backend_ms,
            'root_tool_path_observed_ms': tool_ms,
            'other_observed_wall_ms': max(0., residual),
            'backend_spans': backend_spans, 'root_tool_spans': tool_spans,
            'complete': complete, 'pure_model_compute_ms': None,
            'transport_only_ms': None,
            'definition': 'Monotonic stream observation: context.budget to '
            'backend.closed; tool.started to tool.finished. Backend includes '
            'transport/protocol/journal work. Root codemode includes nested '
            'tools and runner overhead; nested spans are never added again. '
            'Other wall includes startup, context work, journalling and shutdown.'}


def tokens(usage):
    result = {}
    for field in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'cached_tokens'):
        values = [item.get(field) for item in usage]
        valid = all(type(value) is int and value >= 0 for value in values)
        if field in ('prompt_tokens', 'completion_tokens') and not valid:
            raise ValueError('Required provider token counts are missing or invalid')
        result[field] = sum(values) if valid and values else None
    result['prompt_plus_completion'] = (
        result['prompt_tokens']+result['completion_tokens']) if usage else None
    result['definition'] = 'Reasoning/cache counts are reported separately, never added again to prompt/completion counts.'
    return result


def patch_sequence(patches, item, policy):
    """Check observed patch lineage; final policy counts corrections as cost."""
    if policy not in ('single', 'final') or not patches or (policy == 'single' and len(patches) != 1):
        raise ValueError('Expected exactly one successful patch' if policy == 'single' else 'Missing successful patch')
    current = item['source']
    for patch in patches:
        args, result = patch['intent']['arguments'], patch['result']
        old, new = args.get('old_text'), args.get('new_text')
        if (args.get('path') != item['target'] or not isinstance(old, str) or not old or
            not isinstance(new, str) or current.count(old) != 1 or
            args.get('expected_sha256') != sha(current.encode())):
            raise ValueError('Patch does not continue the observed source lineage')
        current = current.replace(old, new, 1)
        if (result.get('sha256') != sha(current.encode()) or
            result.get('bytes') != len(current.encode())):
            raise ValueError('Patch metadata differs from the reconstructed UTF-8 file')
    if current != item['expected']:
        raise ValueError('Final patch sequence differs from the expected source')
    return len(patches)


def journal(state, item, compiler, arm, patch_policy='single'):
    paths = list((state/'sessions').glob('*/journal.sqlite'))
    if len(paths) != 1:
        raise ValueError('Expected one isolated session journal')
    with contextlib.closing(sqlite3.connect(paths[0].as_uri()+'?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Journal integrity failure')
        rows = [{'operation': op, 'state': status, 'intent': json.loads(raw),
                 'result': json.loads(result) if result else None}
                for op, status, raw, result in db.execute(
                    'SELECT operation,state,arguments,result FROM effects ORDER BY rowid')]
        edges = db.execute('SELECT child,parent FROM effect_edges').fetchall()
        timeline = [{'seq': seq, 'at_ms': at, 'kind': kind, 'data': json.loads(raw)}
                    for seq, at, kind, raw in db.execute(
                        "SELECT seq,at_ms,kind,data FROM events WHERE "
                        "kind IN ('tool.nested.dispatched','tool.nested.result') ORDER BY seq")]
    for row in rows:
        value = row['result']
        if (row['state'] != 'completed' or not isinstance(value, dict) or
            value.get('error') or value.get('outcome_unknown') or
            value.get('sdk_refused') or value.get('external_result')):
            raise ValueError('A tool did not produce a known successful result')
    roots = [row for row in rows if row['operation'] not in dict(edges)]
    if arm == 'codemode' and (not roots or any(v['intent']['name'] != 'codemode' for v in roots)):
        raise ValueError('Codemode arm escaped the selected strategy')
    if arm == 'individual' and edges:
        raise ValueError('Individual arm unexpectedly contains nested tools')
    named = lambda name: [row for row in rows if row['intent']['name'] == name]
    reads, patches, commands = named('read_file'), named('apply_patch'), named('run_command')
    if not any(v['result'].get('content') == item['source'] and
               v['result'].get('sha256') == sha(item['source'].encode()) for v in reads):
        raise ValueError('No successful read of the original source')
    count = patch_sequence(patches, item, patch_policy)
    if [v['intent']['arguments']['argv'] for v in commands] != [
            compile_argv(compiler, item), ['./fixture-check']]:
        raise ValueError('Expected separate compiler and test commands, once each')
    if any(v['result'].get('exit_code') != 0 for v in commands):
        raise ValueError('Agent compiler or test command failed')
    return {'path': str(paths[0]), 'effects': rows, 'edges': edges,
            'patch_policy': patch_policy, 'successful_patches': count,
            'nested_journal_timeline': timeline}


def oracle(directory, item, compiler):
    command = compile_argv(compiler, item, 'oracle-check')
    compiled = subprocess.run(command, cwd=directory, capture_output=True, timeout=10)
    result = {'argv': command, 'compiler_exit': compiled.returncode,
              'compiler_stdout': compiled.stdout.decode(errors='replace'),
              'compiler_stderr': compiled.stderr.decode(errors='replace')}
    if compiled.returncode == 0:
        checked = subprocess.run(['./oracle-check'], cwd=directory, capture_output=True, timeout=5)
        result.update(test_exit=checked.returncode)
    return result


def run_suite(args, classification, admit):
    """The CPU test supplies an owned fixture admission; CLI uses admission()."""
    output = Path(args.output)
    output.mkdir(mode=0o700)
    items = cases(args.cases)
    report = {'schema': 1, 'classification': classification,
              'real_model': classification == 'original-weight',
              'backend': args.backend, 'model': args.model, 'trials': args.trials,
              'runner_sha256': sha(Path(__file__).read_bytes()),
              'agent_sha256': agent_sha(args.agent),
              'cases_sha256': sha(Path(args.cases).read_bytes()),
              'codemode_profile_sha256': sha(Path(args.codemode_profile).read_bytes()),
              'profile': {'context': args.context, 'chunk': args.chunk,
                          'max_tokens': args.max_tokens, 'max_turns': 8},
              'compiler': args.compiler, 'cases': [], 'oracle_checks': [],
              'planned_cases': len(items)*2*args.trials,
              'passed': False, 'automatic_retries': 0, 'full_G09_matrix_complete': False,
              'patch_policy': getattr(args, 'patch_policy', 'single')}
    save(output/'report.json', report)
    # Select the comparison strategy in C while preserving the caller's profile.
    selected_profile = output/'codemode-root-only.json'
    profile = load(args.codemode_profile, 65536)
    profile['root_tools'] = 'codemode'
    save(selected_profile, profile)
    report['input_codemode_profile_sha256'] = report['codemode_profile_sha256']
    report['codemode_profile_sha256'] = sha(selected_profile.read_bytes())
    report['codemode_root_tools'] = 'codemode'
    save(output/'report.json', report)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('LIE_AGENT_', 'NODE_'))}
    env.update(LC_ALL='C', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    try:
        for item in items:
            directory = output/('oracle-'+item['id'])
            directory.mkdir()
            (directory/item['target']).write_text(item['source'])
            (directory/'check.c').write_text(item['test'])
            before = oracle(directory, item, args.compiler)
            (directory/item['target']).write_text(item['expected'])
            after = oracle(directory, item, args.compiler)
            report['oracle_checks'].append({'case': item['id'], 'before': before, 'after': after})
            save(output/'report.json', report)
            if before.get('test_exit') != 1 or after.get('test_exit') != 0:
                raise ValueError('Fixture oracle must fail before and pass after the expected patch')
        for trial in range(args.trials):
            for index, item in enumerate(items):
                arms = ['individual', 'codemode']
                if (trial+index) % 2:
                    arms.reverse()
                for arm in arms:
                    deadline, admitted = admit(args)
                    directory = output/(item['id']+'-'+arm+'-'+str(trial))
                    directory.mkdir()
                    project, state = directory/'project', directory/'state'
                    project.mkdir()
                    (project/item['target']).write_text(item['source'])
                    (project/'check.c').write_text(item['test'])
                    guidance = 'Isolated C17 qualification fixture. Change only '+item['target']+'. Preserve check.c and this file.\n'
                    (project/'AGENTS.md').write_text(guidance)
                    argv = [args.agent, 'run',
                            '--workspace', str(project), '--state-dir', str(state),
                            '--model', args.model, '--context', str(args.context),
                            '--max-tokens', str(args.max_tokens), '--max-turns', '8',
                            '--max-total-tokens', '131072', '--allow-write',
                            '--allow-command', '--jsonl', '--prompt', prompt(item, args.compiler, arm)]
                    if args.backend == 'native':
                        argv += ['--model-path', args.model_path, '--chunk', str(args.chunk)]
                    else:
                        argv += ['--endpoint', args.endpoint]
                    if arm == 'codemode':
                        argv += ['--codemode', str(selected_profile.resolve())]
                    row = {'case': item['id'], 'arm': arm, 'trial': trial,
                           'argv': argv, 'admission': admitted, 'passed': False}
                    report['cases'].append(row)
                    save(output/'report.json', report)
                    try:
                        code, wall_ms, events = capture(argv, project, env, directory,
                                                       min(args.timeout, deadline-time.time()))
                        row.update(exit_code=code, timing=timing(events, wall_ms))
                        usage = [v['event']['data'] for v in events if v['event']['type'] == 'usage.observed']
                        row['usage'] = usage
                        row['tokens'] = tokens(usage)
                        row['usage_scope'] = 'original provider observations' if report['real_model'] else 'synthetic fixture counts'
                        finished = [v['event']['data'] for v in events if v['event']['type'] == 'run.finished']
                        row['finished'] = finished
                        if code or not finished or finished[-1]['status'] != 'completed':
                            raise ValueError('Agent did not finish the controlled task')
                        if args.backend == 'native':
                            retired = [v['event']['data'] for v in events
                                       if v['event']['type'] == 'native.retirement']
                            row['native_retirement'] = retired
                            if not retired or not retired[-1].get('model_retired') or retired[-1].get('lease_held'):
                                raise ValueError('Native model retirement is not proven')
                        if (project/item['target']).read_text() != item['expected']:
                            raise ValueError('Source differs from the expected patch')
                        if (project/'check.c').read_text() != item['test'] or (project/'AGENTS.md').read_text() != guidance:
                            raise ValueError('An immutable fixture input changed')
                        row['journal'] = journal(state, item, args.compiler, arm, report['patch_policy'])
                        row['successful_patches'] = row['journal']['successful_patches']
                        row['independent_check'] = oracle(project, item, args.compiler)
                        if row['independent_check'].get('test_exit') != 0:
                            raise ValueError('Independent patched-source test failed')
                        row['metrics_complete'] = (row['timing']['complete'] and bool(usage) and
                            row['timing']['backend_spans'] == finished[-1]['model_requests'] == len(usage))
                        row['passed'] = True
                    except Exception as error:
                        row['error'] = str(error)
                        save(output/'report.json', report)
                        raise
                    save(output/'report.json', report)
        report['passed'] = all(v['passed'] for v in report['cases'])
        report['metrics_complete'] = all(v.get('metrics_complete') for v in report['cases'])
        report['arms'] = {}
        for arm in ('individual', 'codemode'):
            selected = [v for v in report['cases'] if v['arm'] == arm]
            report['arms'][arm] = {
                'attempted': len(selected), 'passed': sum(v['passed'] for v in selected),
                'model_requests': sum(v['finished'][-1]['model_requests'] for v in selected),
                'successful_patches': sum(v['successful_patches'] for v in selected),
                'prompt_plus_completion_tokens': (
                    sum(v['tokens']['prompt_plus_completion'] for v in selected)
                    if all(v['tokens']['prompt_plus_completion'] is not None for v in selected) else None),
                'process_wall_ms': sum(v['timing']['process_wall_ms'] for v in selected)}
        report['quality_preserved_for_observed_real_tasks'] = report['real_model'] and report['passed']
        report['original_weight_task_scope_complete'] = report['real_model'] and report['passed'] and report['metrics_complete']
        report['numerical_speedup_claim'] = False
        report['measurement_limit'] = 'Backend path is not pure model compute. Transport-only time is unavailable; residual wall is not a claim of pure C agent overhead.'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report['attempted_cases'] = len(report['cases'])
        report['not_attempted_cases'] = report['planned_cases']-len(report['cases'])
        save(output/'report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('agent', 'model', 'codemode-profile', 'output', 'coordinator-result'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--backend', required=True, choices=('http', 'native'))
    p.add_argument('--patch-policy', choices=('single', 'final'), default='single',
                   help='final accepts verified corrective patches and records their cost; single retains the historical oracle')
    p.add_argument('--endpoint')
    p.add_argument('--model-path')
    p.add_argument('--cases', default=str(CASES))
    p.add_argument('--compiler', default='cc')
    p.add_argument('--context', type=int, default=8192)
    p.add_argument('--chunk', type=int, default=2048)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--trials', type=int, default=1, choices=range(1, 4))
    p.add_argument('--timeout', type=int, default=75, choices=range(10, 301))
    args = p.parse_args()
    args.agent = str(Path(args.agent).resolve(strict=True))
    args.compiler = shutil.which(args.compiler)
    if not args.compiler:
        p.error('An existing C17 compiler is required; no installation is performed')
    args.codemode_profile = str(Path(args.codemode_profile).resolve(strict=True))
    args.output = str(Path(args.output).resolve())
    if args.backend == 'native' and not args.model_path:
        p.error('Native qualification requires a model path')
    if args.backend == 'http':
        endpoint = urlsplit(args.endpoint or '')
        if (endpoint.scheme != 'http' or endpoint.hostname not in ('127.0.0.1', '::1') or
            endpoint.username or endpoint.password or endpoint.fragment or endpoint.query):
            p.error('Use the owned coordinator loopback HTTP endpoint')
    identity = subprocess.run([args.agent, '--build-info'], capture_output=True, text=True, timeout=10)
    if identity.returncode or json.loads(identity.stdout).get('inference_backend') != ('NATIVE' if args.backend == 'native' else 'REMOTE'):
        p.error('Qualification backend must match the compiled agent variant')
    admission(args)
    result = run_suite(args, 'original-weight', admission)
    print(json.dumps({'report': str(Path(args.output)/'report.json'),
                      'passed': result['passed'], 'real_model': True}))
    return 0 if result['original_weight_task_scope_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
