#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Shared-core consumer/accounting fixtures; never model inference."""
import copy
import base64
import importlib.util
import hashlib
import os
import json
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import tempfile
import unittest

BINARY=str(Path(sys.argv.pop(1)).resolve())
NATIVE_REPORT=None
if len(sys.argv)>2 and sys.argv[1]=='--native-report':
    sys.argv.pop(1)
    NATIVE_REPORT=str(Path(sys.argv.pop(1)).resolve())
REPORT=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/bench-report.py'))
RUNNER=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/run-bench.py'))


class CoreBench(unittest.TestCase):
    def test_walk_stdout_retains_input_and_output_ids(self):
        with tempfile.TemporaryDirectory(prefix='lie-walk-stdout-') as tmp:
            root = Path(tmp)
            source = root / 'tokens.json'
            source.write_text(json.dumps([7] * 256))
            output = root / 'file.jsonl'
            args = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                    '--tokens-file', str(source), '--ctx-start', '128', '--ctx-max', '256',
                    '--step-incr', '128', '--ctx-alloc', '512', '--prefill-chunk', '128',
                    '--gen-tokens', '16', '--kv-cache-ram-mb', '0',
                    '--kv-live-session-cache', 'off', '--output']
            file_run = subprocess.run([*args, str(output)], capture_output=True, timeout=15)
            stdout_run = subprocess.run([*args, '-'], capture_output=True, timeout=15)
            self.assertEqual(file_run.returncode, 0, file_run.stderr)
            self.assertEqual(stdout_run.returncode, 0, stdout_run.stderr)
            self.assertEqual(file_run.stdout, b'')

            def witness(raw):
                events = [json.loads(line) for line in raw.splitlines()]
                self.assertEqual(events[-1], {'event': 'complete', 'exit_code': 0})
                return [(r['event'], r.get('physical_ids'), r.get('output_ids')) for r in events]

            self.assertEqual(witness(output.read_bytes()), witness(stdout_run.stdout))
            graphs = root / 'graphs'
            rejected = subprocess.run([*args, '-', '--graphs', str(graphs)],
                                      capture_output=True, timeout=15)
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertFalse(graphs.exists())

    def test_physical_cohort_inputs_and_reports(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-cohort-') as tmp:
            root = Path(tmp)
            source = root/'tokens.json'
            tokens = [65536+i for i in range(160)]
            source.write_text(json.dumps(tokens))
            args = [BINARY, '--suite','core', '--model',':physical-cohort:',
                    '--tokens-file',str(source), '--users','8', '--context','128',
                    '--prefill-chunk','4', '--warmups','1', '--repetitions','2',
                    '--kv-cache-ram-mb','0', '--kv-live-session-cache','off',
                    '--ignore-eos', '--tg','8', '--cohort-length','16', '--cohort-stride','20']
            def native(path, label, reference=None, success=True):
                out = root/label
                cmd = [NATIVE_REPORT, str(path), '--output',str(out)]
                if reference:
                    cmd.extend(['--compare',str(reference)])
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode == 0, success, result.stderr)
                if success:
                    return json.loads((out/'summary.json').read_text())

            for mode in ('ar','mtp'):
                path = root/(mode+'.jsonl')
                cmd = args+['--output',str(path)]+(['--mtp'] if mode=='mtp' else [])
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                self.assertEqual(run.returncode,0,run.stderr)
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                inputs = [r for r in rows if r['event']=='input']
                self.assertEqual([r['user'] for r in inputs],list(range(8)))
                self.assertEqual([r['physical_ids'] for r in inputs],
                                 [tokens[i:i+16] for i in range(0,160,20)])
                reference = REPORT['read_result'](path)
                point = reference['configurations'][0]
                self.assertEqual(point['scheduler_policy'], 'cold-exclusive')
                self.assertEqual(reference['loading'][0]['scheduler_policy'], 'cold-exclusive')
                self.assertTrue(all(j['prefill_calls']==4 for j in reference['jobs']))
                self.assertEqual([ids[0] for ids in point['cohort_output_ids']],list(range(0,160,20)))
                self.assertEqual(point['cohort_input_sha256'],[r['physical_ids_sha256'] for r in inputs])
                if NATIVE_REPORT:
                    other = native(path,mode)['primary']['configurations'][0]
                    for key in ('cohort_input_sha256','cohort_output_ids','cohort_stride_tokens','scheduler_policy'):
                        self.assertEqual(point[key],other[key])

            for policy in ('fair', 'sweep', 'cold-exclusive'):
                other = root/(policy+'.jsonl')
                run = subprocess.run(args+['--mtp','--scheduler',policy,'--output',str(other)],
                                     capture_output=True,text=True,timeout=15)
                self.assertEqual(run.returncode,0,run.stderr)
                parsed = REPORT['read_result'](other)
                self.assertEqual(parsed['loading'][0]['scheduler_policy'], policy)
                if policy != 'cold-exclusive':
                    with self.assertRaisesRegex(ValueError,'scheduler'):
                        REPORT['compare_core'](reference, parsed)
                if NATIVE_REPORT:
                    native(other,policy,path,success=policy=='cold-exclusive')
            for flags in (['--scheduler','unknown'], ['--scheduler','fair','--scheduler','sweep']):
                run = subprocess.run(args+flags+['--output',str(root/'invalid.jsonl')],
                                     capture_output=True,text=True,timeout=15)
                self.assertEqual(run.returncode,2)
            for damage in ('missing','mismatch','unknown','legacy'):
                altered = copy.deepcopy(rows)
                ready = next(r for r in altered if r['event']=='core_ready')
                if damage in ('missing','legacy'):
                    del ready['scheduler_policy']
                if damage == 'legacy':
                    del altered[0]['scheduler_policy']
                elif damage == 'mismatch':
                    ready['scheduler_policy'] = 'fair'
                elif damage == 'unknown':
                    ready['scheduler_policy'] = altered[0]['scheduler_policy'] = 'other'
                bad = root/(damage+'.jsonl')
                bad.write_text(''.join(json.dumps(r)+'\n' for r in altered))
                if damage == 'legacy':
                    old = REPORT['read_result'](bad)
                    with self.assertRaisesRegex(ValueError,'scheduler'):
                        REPORT['compare_core'](reference, old)
                    if NATIVE_REPORT:
                        native(bad,'legacy-ok')
                        native(bad,'legacy-mixed',path,success=False)
                else:
                    with self.assertRaisesRegex(ValueError,'scheduler'):
                        REPORT['read_result'](bad)
                    if NATIVE_REPORT:
                        native(bad,damage,success=False)

            # A change in the last stream must never be hidden by row zero.
            for field in ('input-hash','user','length','last-stream','stride','last-answer'):
                altered = copy.deepcopy(rows)
                last = [r for r in altered if r['event']=='input'][-1]
                if field=='input-hash':
                    last['physical_ids'][0]+=1
                if field=='user':
                    last['user']=0
                if field=='length':
                    altered[0]['cohort_prompt_tokens']=15
                if field=='last-stream':
                    last['physical_ids'][0]+=1
                    packed=b''.join(i.to_bytes(4,'little') for i in last['physical_ids'])
                    last['physical_ids_sha256']=hashlib.sha256(packed).hexdigest()
                if field=='stride':
                    altered[0]['cohort_stride_tokens']=21
                if field=='last-answer':
                    for job in altered:
                        if job['event']=='job' and job['user']==7:
                            job['output_ids'][0]+=1
                changed=root/(field+'.jsonl')
                changed.write_text(''.join(json.dumps(r)+'\n' for r in altered))
                if field=='last-answer':
                    compared=REPORT['compare_core'](reference, REPORT['read_result'](changed))
                    self.assertFalse(compared[0]['eligible'])
                    if NATIVE_REPORT:
                        self.assertFalse(native(changed,field,path)['comparison'][0]['eligible'])
                else:
                    with self.assertRaises(ValueError):
                        REPORT['compare_core'](reference, REPORT['read_result'](changed))
                    if NATIVE_REPORT:
                        native(changed,field,path,success=False)

    def test_physical_cohort_rejects_bad_geometry(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-cohort-invalid-') as tmp:
            root=Path(tmp)
            source=root/'tokens.json'
            source.write_text(json.dumps([1]*32))
            for users,length,stride in ((1,16,16),(2,None,16),(2,16,None),(2,16,17),
                                        (2,16,0),(2,125,1),(8,1,1048576),(2,16,16)):
                output=root/'invalid.jsonl'
                cmd=[BINARY,'--suite','core','--model',':fixture:','--tokens-file',str(source),
                     '--users',str(users),'--context','128','--tg','8','--output',str(output)]
                if length is not None:
                    cmd.extend(['--cohort-length',str(length)])
                if stride is not None:
                    cmd.extend(['--cohort-stride',str(stride)])
                if (users,length,stride)==(2,16,16):
                    cmd.extend(['--cohort-length','16'])
                run=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
                self.assertEqual(run.returncode,2,(cmd,run.stderr))
                self.assertFalse(output.exists())

    def test_ar_frontier_details_retains_unsupported_capture(self):
        with tempfile.TemporaryDirectory(prefix='lie-ar-frontier-') as tmp:
            root = Path(tmp)
            source = root / 'tokens.json'
            source.write_text(json.dumps([7] * 256))
            output = root / 'details.jsonl'
            args = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                    '--tokens-file', str(source), '--output', str(output),
                    '--ctx-start', '128', '--ctx-max', '128', '--ctx-alloc', '512',
                    '--prefill-chunk', '128', '--gen-tokens', '8',
                    '--kv-cache-ram-mb', '0', '--kv-live-session-cache', 'off',
                    '--restore', 'replay', '--ar-frontier-details']
            result = subprocess.run(args, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 1, result.stderr)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[0]['measurement_contract'], 'core-ar-frontier-v1')
            job, = [row for row in rows if row['event'] == 'job']
            self.assertEqual(len(job['output_ids']), 8)
            summary, = [row for row in rows if row['event'] == 'ar_frontier_summary']
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['captured_tokens'], 0)
            self.assertEqual(summary['incomplete_scopes'], 8)
            self.assertEqual(rows[-1]['event'], 'failed')
            args[args.index('--ctx-max') + 1] = '256'
            args[args.index('--output') + 1] = str(root / 'invalid.jsonl')
            refused = subprocess.run(args, capture_output=True, text=True, timeout=15)
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertFalse((root / 'invalid.jsonl').exists())

    def test_cache_off_corpus_walk_needs_no_policy_overrides(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-cold-walk-') as tmp:
            root = Path(tmp); source = root / 'tokens.json'
            source.write_text(json.dumps([i % 200 for i in range(384)]))
            for mtp in (False, True):
                output = root / ('mtp.jsonl' if mtp else 'ar.jsonl')
                args = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                        '--tokens-file', str(source), '--output', str(output),
                        '--ctx-start', '128', '--ctx-max', '384', '--step-incr', '128',
                        '--ctx-alloc', '512', '--prefill-chunk', '128',
                        '--gen-tokens', '16', '--ignore-eos', '--kv-cache-ram-mb', '0',
                        '--kv-live-session-cache', 'off', '--restore', 'cold',
                        '--warmups', '0', '--repetitions', '1']
                if mtp:
                    args.append('--mtp')
                result = subprocess.run(args, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(rows[0]['measurement_contract'], 'core-cold-corpus-walk-v1')
                self.assertEqual(rows[0]['cache_policy'], 'off')
                self.assertEqual(rows[0]['checkpoint_policy'], 'ds4')
                points = [row for row in rows if row['event'] == 'walk_point']
                self.assertEqual([(p['prompt_tokens'], p['cached_tokens'], p['prefill_tokens'])
                                  for p in points], [(128, 0, 128), (256, 0, 256), (384, 0, 384)])
                self.assertEqual(rows[-1], {'event': 'complete', 'exit_code': 0})

    def test_literal_catalog_inputs_and_cache_off_mtp(self):
        source_root = Path(__file__).resolve().parents[1]
        provenance = json.loads((source_root / 'data/bench/prompts.provenance.json').read_text())
        catalog = source_root / 'data/bench/prompts.yaml'
        with tempfile.TemporaryDirectory(prefix='lie-core-catalog-') as tmp:
            root = Path(tmp)
            for key, expected in provenance['entries'].items():
                output = root / (key + '.jsonl')
                args = [BINARY, '--suite', 'core', '--model', ':fixture:',
                        '--prompt-type', key, '--output', str(output),
                        '--context', '32768', '--tg', '4', '--ignore-eos',
                        '--kv-cache-ram-mb', '0', '--kv-live-session-cache', 'off',
                        '--warmups', '1', '--repetitions', '1']
                result = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(rows[0]['prompt_type'], key)
                self.assertEqual(rows[0]['prompt_text_sha256'], expected['sha256'])
                self.assertEqual(rows[0]['prompt_text_bytes'], expected['bytes'])
                self.assertEqual(rows[0]['cache_policy'], 'off')
                jobs = [row for row in rows if row['event'] == 'job']
                self.assertEqual(len(jobs), 2)
                self.assertTrue(all(j['cached_tokens'] == 0 and j['output_tokens'] == 4 for j in jobs))
                if key != 'repetitive':
                    continue
                mtp = root / 'mtp.jsonl'
                args[args.index(str(output))] = str(mtp)
                result = subprocess.run(args + ['--mtp', '--prompt-catalog', str(catalog)],
                                        cwd=root, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                other = [json.loads(line) for line in mtp.read_text().splitlines()]
                mtp_jobs = [row for row in other if row['event'] == 'job']
                self.assertEqual(other[0]['mode'], 'mtp')
                self.assertEqual([j['output_ids'] for j in jobs], [j['output_ids'] for j in mtp_jobs])
                self.assertTrue(all(j['cached_tokens'] == 0 for j in mtp_jobs))
            for extra in (['--prompt-type', 'mixed', '--tokens-file', 'never-read'],
                          ['--prompt-type', 'mixed', '--prompt-file', 'never-read'],
                          ['--prompt-type', 'mixed', '--chat-file', 'never-read'],
                          ['--prompt-type', 'unknown'], ['--prompt-type', 'bad/key'],
                          ['--prompt-catalog', str(catalog)],
                          ['--prompt-type', 'mixed', '--prompt-type', 'mixed'],
                          ['--prompt-type', 'mixed', '--ctx-start', '2048']):
                refused = subprocess.run([BINARY, '--suite', 'core', '--build-info', *extra],
                                         cwd=root, capture_output=True, text=True, timeout=15)
                self.assertEqual(refused.returncode, 2, refused.stdout)
            refused = subprocess.run([BINARY, '--suite', 'corpus-walk-core', '--build-info',
                                      '--prompt-type', 'mixed'], capture_output=True, text=True, timeout=15)
            self.assertEqual(refused.returncode, 2)

    def test_catalog_runner_requires_an_immutable_bound_file(self):
        with tempfile.TemporaryDirectory(prefix='lie-catalog-binding-') as tmp:
            root = Path(tmp); data = b'my_case: literal prompt\n'
            (root / 'catalog.yaml').write_bytes(data)
            identity = {'path': 'catalog.yaml', 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest()}
            manifest = {'benchmark_input': identity, 'files': {'catalog.yaml': identity['sha256']}}
            args = ['--suite', 'core', '--prompt-type', 'my_case']
            with self.assertRaises(ValueError):
                RUNNER['bind_args'](args, root, {})
            self.assertEqual(RUNNER['bind_args'](args + ['--prompt-catalog', 'catalog.yaml'], root, manifest),
                             args + ['--prompt-catalog', str(root / 'catalog.yaml')])
            (root / 'catalog.yaml').write_bytes(b'my_case: changed prompt\n')
            with self.assertRaises(ValueError):
                RUNNER['bind_args'](args + ['--prompt-catalog', 'catalog.yaml'], root, manifest)

    def test_core_corpus_walk_reuses_exact_prefix_for_ar_and_mtp(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-corpus-') as tmp:
            source = Path(tmp) / 'tokens.json'
            source.write_text(json.dumps([i % 200 for i in range(384)]))
            outputs = []
            for mode in ('ar', 'mtp'):
                output = Path(tmp) / (mode + '.jsonl')
                command = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                           '--tokens-file', str(source), '--output', str(output),
                           '--ctx-start', '128', '--ctx-max', '384', '--step-incr', '128',
                           '--ctx-alloc', '512', '--prefill-chunk', '128',
                           '--gen-tokens', '16', '--ignore-eos',
                           '--kv-cache-min-tokens', '128', '--warmups', '0',
                           '--repetitions', '1']
                if mode == 'mtp':
                    command.append('--mtp')
                result = subprocess.run(command, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(rows[0]['measurement_contract'], 'core-corpus-walk-v2')
                self.assertIsNone(rows[0]['prefix_cache_bytes'])
                self.assertEqual(rows[0]['cache_budget_mode'], 'auto')
                self.assertEqual(rows[0]['temporary_checkpoint_max_payload_bytes'], 1 << 30)
                self.assertEqual(rows[0]['mode'], mode)
                points = [row for row in rows if row['event'] == 'walk_point']
                self.assertEqual([(p['prompt_tokens'], p['cached_tokens'], p['prefill_tokens'])
                                  for p in points], [(128, 0, 128), (256, 128, 128),
                                                    (384, 256, 128)])
                self.assertTrue(all(p['prefill_scope'] in
                                    ('prepared_phase_elapsed', 'completed_executor_calls', 'core_sync_elapsed')
                                    for p in points))
                jobs = [row for row in rows if row['event'] == 'job']
                self.assertEqual(len(jobs), 3)
                self.assertTrue(all(job['output_tokens'] == 16 for job in jobs))
                self.assertTrue(all(job['checkpoint_payload_bytes'] > 0 for job in jobs[:-1]))
                self.assertEqual(jobs[-1]['checkpoint_payload_bytes'], 0)
                if mode == 'mtp':
                    self.assertTrue(all(job['mtp_drafted_tokens'] > 0 for job in jobs))
                self.assertEqual(rows[-1], {'event': 'complete', 'exit_code': 0})
                outputs.append([job['output_ids'] for job in jobs])
            self.assertEqual(outputs[0], outputs[1])

    def test_core_walk_temporary_snapshot_and_replay_are_equivalent(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-checkpoint-') as tmp:
            root = Path(tmp); source = root / 'tokens.json'
            source.write_text(json.dumps([i % 200 for i in range(385)]))
            for mtp in (False, True):
                reference = None
                for restore, limit in [('auto', None), ('replay', None), ('auto', '1')]:
                    output = root / f'{mtp}-{restore}-{limit}.jsonl'
                    command = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                               '--tokens-file', str(source), '--output', str(output),
                               '--ctx-start', '128', '--ctx-max', '385', '--step-incr', '128',
                               '--ctx-alloc', '512', '--prefill-chunk', '128',
                               '--gen-tokens', '16', '--ignore-eos', '--restore', restore,
                               '--warmups', '0', '--repetitions', '1']
                    if mtp: command.append('--mtp')
                    env = dict(os.environ)
                    for key in ('LIE_BENCH_SNAPSHOT_MAX_BYTES', 'LIE_BENCH_DISABLE_SNAPSHOT',
                                'LIE_BENCH_FORCE_SNAPSHOT'):
                        env.pop(key, None)
                    if limit: env['LIE_BENCH_SNAPSHOT_MAX_BYTES'] = limit
                    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows = [json.loads(line) for line in output.read_text().splitlines()]
                    points = [r for r in rows if r['event'] == 'walk_point']
                    jobs = [r for r in rows if r['event'] == 'job']
                    self.assertEqual([p['prefill_tokens'] for p in points], [128, 128, 128, 1])
                    self.assertEqual([p['prompt_tokens'] for p in points], [128, 256, 384, 385])
                    outputs = [j['output_ids'] for j in jobs]
                    if reference is None: reference = outputs
                    else: self.assertEqual(outputs, reference)
                    replay = restore == 'replay' or limit == '1'
                    self.assertEqual([p['replayed_tokens'] for p in points],
                                     [0, 128, 256, 384] if replay else [0, 0, 0, 0])
                    self.assertEqual([p['restore_method'] for p in points],
                                     ['none'] + [('replay' if replay else 'snapshot')] * 3)
                    self.assertTrue(all(j['checkpoint_replay_ns'] > 0 for j in jobs[1:]) if replay
                                    else all(j['checkpoint_replay_ns'] == 0 for j in jobs))
                    self.assertEqual(rows[-1], {'event': 'complete', 'exit_code': 0})

    def test_core_walk_records_pause_between_retired_points(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-walk-pause-') as tmp:
            root = Path(tmp)
            source = root / 'tokens.json'
            source.write_text(json.dumps([i % 200 for i in range(384)]))
            command = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                       '--tokens-file', str(source), '--ctx-start', '128', '--ctx-max', '384',
                       '--step-incr', '128', '--ctx-alloc', '512', '--prefill-chunk', '128',
                       '--gen-tokens', '16']
            env = dict(os.environ)
            for key in ('LIE_BENCH_WALK_PAUSE_MS', 'LIE_BENCH_SNAPSHOT_MAX_BYTES',
                        'LIE_BENCH_DISABLE_SNAPSHOT', 'LIE_BENCH_FORCE_SNAPSHOT'):
                env.pop(key, None)
            references = []
            for paced in (False, True):
                if paced:
                    env['LIE_BENCH_WALK_PAUSE_MS'] = '40'
                output = root / f'{paced}.jsonl'
                completed = subprocess.run(command + ['--output', str(output)], env=env,
                                           capture_output=True, text=True, timeout=15)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                events = [row['event'] for row in rows if row['event'] in ('walk_point', 'walk_pause')]
                self.assertEqual(events, ['walk_point', 'walk_pause', 'walk_point', 'walk_pause', 'walk_point']
                                 if paced else ['walk_point'] * 3)
                self.assertEqual(rows[0].get('between_frontiers_pause_ms'), 40 if paced else None)
                for pause in (row for row in rows if row['event'] == 'walk_pause'):
                    self.assertFalse(pause['interrupted'])
                    self.assertGreaterEqual(pause['elapsed_ns'], 40_000_000)
                    self.assertEqual(pause['elapsed_ns'], pause['end_monotonic_ns'] - pause['begin_monotonic_ns'])
                    self.assertEqual(pause['prompt_tokens'], 128 * (pause['after_point'] + 1))
                points = [row for row in rows if row['event'] == 'walk_point']
                self.assertEqual([row['restore_method'] for row in points], ['none', 'snapshot', 'snapshot'])
                self.assertEqual([row['cached_tokens'] for row in points], [0, 128, 256])
                references.append([row['output_ids'] for row in rows if row['event'] == 'job'])
            self.assertEqual(references[0], references[1])
            env['LIE_BENCH_WALK_PAUSE_MS'] = '300001'
            invalid = root / 'invalid.jsonl'
            refused = subprocess.run(command + ['--output', str(invalid)], env=env,
                                     capture_output=True, text=True, timeout=15)
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertFalse(invalid.exists())

    def test_core_walk_oversize_and_failed_transfers_are_explicit(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-checkpoint-fail-') as tmp:
            root = Path(tmp); source = root / 'tokens.json'
            source.write_text(json.dumps([i % 200 for i in range(256)]))
            for model, ok in [(':snapshot-limit:', True), (':capture-failure:', False),
                              (':restore-failure:', False)]:
                output = root / (model.strip(':') + '.jsonl')
                args = [BINARY, '--suite', 'corpus-walk-core', '--model', model,
                        '--tokens-file', str(source), '--output', str(output),
                        '--ctx-start', '128', '--ctx-max', '256', '--step-incr', '128',
                        '--ctx-alloc', '512', '--prefill-chunk', '128', '--gen-tokens', '16',
                        '--ignore-eos', '--warmups', '0', '--repetitions', '1']
                result = subprocess.run(args, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0 if ok else 1, result.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(rows[-1]['event'], 'complete' if ok else 'failed')
                points = [r for r in rows if r['event'] == 'walk_point']
                if ok:
                    self.assertEqual(points[1]['restore_method'], 'replay')
                    self.assertEqual(points[1]['prefill_tokens'], 128)
                    self.assertEqual(points[1]['replayed_tokens'], 128)
                else:
                    self.assertEqual(len(points), 0 if model == ':capture-failure:' else 1)

    def test_core_walk_defaults_are_independent_of_serving_ram_budget(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-walk-defaults-') as tmp:
            root = Path(tmp); source = root / 'tokens.json'
            source.write_text(json.dumps([i % 200 for i in range(256)]))
            reference = None
            for budget in (None, '0', '1'):
                output = root / f'{budget}.jsonl'
                args = [BINARY, '--suite', 'corpus-walk-core', '--model', ':fixture:',
                        '--tokens-file', str(source), '--output', str(output),
                        '--ctx-start', '128', '--ctx-max', '256', '--step-incr', '128',
                        '--prefill-chunk', '128']
                if budget is not None: args += ['--kv-cache-ram-mb', budget]
                result = subprocess.run(args, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                identity = rows[0]
                self.assertEqual(identity['measurement_contract'], 'core-corpus-walk-v2')
                self.assertEqual(identity['context_capacity'], 385)
                self.assertEqual(identity['repetitions'], 1)
                self.assertEqual(identity['temporary_checkpoint_max_payload_bytes'], 1 << 30)
                points = [r for r in rows if r['event'] == 'walk_point']
                jobs = [r for r in rows if r['event'] == 'job']
                self.assertEqual([p['prefill_tokens'] for p in points], [128, 128])
                self.assertEqual([p['output_tokens'] for p in points], [128, 128])
                self.assertEqual(points[1]['restore_method'], 'snapshot')
                self.assertTrue(all(j['cache_capture_ns'] == 0 and j['cache_restore_ns'] == 0
                                    and j['live_cached_tokens'] == 0 for j in jobs))
                outputs = [j['output_ids'] for j in jobs]
                if reference is None: reference = outputs
                else: self.assertEqual(outputs, reference)

    def test_integrated_mtp_flag_uses_model_and_rejects_missing_predictor(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-integrated-mtp-') as tmp:
            source = Path(tmp) / 'tokens.json'
            source.write_text(json.dumps([0, 1, 2, 3]))
            # The accounting fixture now supports embedded MTP on :eos: for
            # actual EOS-policy tests. :nan: still has no predictor binding.
            for model, accepted in ((':fixture:', True), (':eos:', True), (':nan:', False)):
                output = Path(tmp) / (model.strip(':') + '.jsonl')
                command = [BINARY, '--suite', 'core', '--model', model, '--mtp',
                           '--tokens-file', str(source), '--context', '128',
                           '--prefill-chunk', '4', '--tg', '32', '--warmups', '0',
                           '--repetitions', '1', '--kv-cache-ram-mb', '0',
                           '--output', str(output)]
                result = subprocess.run(command, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0 if accepted else 1, result.stderr)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                identity = rows[0]
                self.assertEqual(identity['mode'], 'mtp')
                self.assertEqual(identity['mtp_model'], model)
                self.assertEqual(identity['mtp_draft_tokens_requested'], 0)
                if accepted:
                    job = next(row for row in rows if row['event'] == 'job')
                    self.assertGreater(job['mtp_drafted_tokens'], 0)
                    self.assertEqual(rows[-1], {'event': 'complete', 'exit_code': 0})
                else:
                    self.assertEqual(rows[-1]['event'], 'failed')

    def test_direct_reactive_held_loan_peer_and_cancel(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-reactive-') as tmp:
            root=Path(tmp);source=root/'tokens.json';source.write_text(json.dumps([0,1,2,3]))
            output=root/'reactive.jsonl'
            command=[BINARY,'--suite','core','--model',':fixture:',
                     '--output',str(output),'--tokens-file',str(source),
                     '--context','128','--chunk','4','--users','2','--tg','32',
                     '--warmups','0','--repetitions','1','--kv-cache-ram-mb','0',
                     '--timeout-ms','30000','--reactive-probe']
            p=subprocess.run(command,capture_output=True,text=True,timeout=15)
            self.assertEqual(p.returncode,0,p.stderr)
            rows=[json.loads(line) for line in output.read_text().splitlines()]
            self.assertTrue(rows[0]['synthetic'])
            self.assertTrue(rows[0]['reactive_probe'])
            ready=next(row for row in rows if row['event']=='core_ready')
            self.assertEqual(ready['kernel_plan']['scope'],'admitted-static-selection')
            self.assertFalse(ready['kernel_plan']['supported'])
            self.assertFalse(ready['kernel_plan']['launch_verified'])
            self.assertEqual(ready['kernel_plan']['entries'],[])
            probe=next(row for row in rows if row['event']=='reactive')
            self.assertEqual(probe['scope'],'direct-c-core-held-loan-peer-cancel')
            self.assertEqual(probe['peer_output_tokens'],32)
            self.assertGreater(probe['held_borrowed_tokens'],0)
            self.assertEqual(probe['held_output_tokens'],8)
            self.assertEqual(probe['held_output_blocked'],1)
            self.assertEqual(probe['completed_delta'],1)
            self.assertEqual(probe['cancelled_delta'],1)
            self.assertEqual(rows[-1],{'event':'complete','exit_code':0})
            refused=subprocess.run(command[:-1]+['--reactive-probe','--reactive-probe'],
                                   capture_output=True,text=True,timeout=15)
            self.assertEqual(refused.returncode,2)

    def test_reactive_probe_mtp_bursts_and_failed_peer_cleanup(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-reactive-mtp-') as tmp:
            root=Path(tmp);source=root/'tokens.json';source.write_text(json.dumps([0,1,2,3]))
            base=[BINARY,'--suite','core','--tokens-file',str(source),
                  '--context','128','--chunk','4','--users','2','--tg','32',
                  '--warmups','0','--repetitions','1','--kv-cache-ram-mb','0',
                  '--timeout-ms','30000','--reactive-probe']
            for name,predictor in [('mtp',':fixture:'),('wide-mtp',':wide-fixture:')]:
                with self.subTest(predictor=predictor):
                    output=root/(name+'.jsonl')
                    p=subprocess.run(base+['--model',predictor,'--mtp',
                                           '--output',str(output)],capture_output=True,text=True,timeout=15)
                    self.assertEqual(p.returncode,0,p.stderr)
                    rows=[json.loads(line) for line in output.read_text().splitlines()]
                    probe=next(row for row in rows if row['event']=='reactive')
                    self.assertGreater(probe['mtp_accepted_delta'],0)
                    self.assertEqual(probe['peer_output_tokens'],32)
                    self.assertEqual(probe['held_output_blocked'],1)
                    self.assertEqual(probe['completed_delta'],1)
                    self.assertEqual(probe['cancelled_delta'],1)
                    self.assertEqual(rows[-1],{'event':'complete','exit_code':0})
            for model in [':eos:',':failure:']:
                with self.subTest(model=model):
                    output=root/(model.strip(':')+'.jsonl')
                    p=subprocess.run(base+['--model',model,'--output',str(output)],
                                     capture_output=True,text=True,timeout=15)
                    self.assertEqual(p.returncode,1,p.stderr)
                    rows=[json.loads(line) for line in output.read_text().splitlines()]
                    self.assertEqual(rows[-1]['event'],'failed')
                    self.assertFalse(any(row['event']=='reactive' for row in rows))

    def test_model_load_error_is_preserved(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-load-failure-') as tmp:
            p,path=self.run_case(tmp,model=':load-failure:')
            self.assertEqual(p.returncode,1,p.stderr)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[-1]['error'],'core readiness failed: synthetic model allocation failure')

    def test_model_close_failure_is_not_reported_as_complete(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-close-failure-') as tmp:
            p,path=self.run_case(tmp,model=':model-close-failure:')
            self.assertEqual(p.returncode,1,p.stderr)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertTrue(any(row['event']=='sample' for row in rows))
            self.assertEqual(rows[-1],{
                'event':'failed','exit_code':1,
                'error':'core shutdown failed: synthetic_model_close_failure'})
    def test_retained_close_failure_exits_without_false_complete(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-retained-close-') as tmp:
            p,path=self.run_case(tmp,model=':model-retained-close-failure:')
            self.assertEqual(p.returncode,1,p.stderr)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertTrue(any(row['event']=='sample' for row in rows))
            self.assertEqual(rows[-1],{
                'event':'failed','exit_code':1,
                'error':'core shutdown retained resources: synthetic_retained_model_close_failure'})

    def test_state_ssd_cross_process_exact_pairs_and_corruption(self):
        with tempfile.TemporaryDirectory(prefix='lie-state-ssd-') as tmp:
            root=Path(tmp);source=root/'tokens.json';source.write_text(json.dumps(list(range(12))))
            store=root/'store'
            def run(name,mode,checkpoint=8):
                output=root/(name+'.jsonl')
                p=subprocess.run([BINARY,'--suite','state','--model',':fixture:','--output',str(output),
                                  '--tokens-file',str(source),'--pp',str(checkpoint),'--chunk','4','--context','128',
                                  ('--kv-disk-mode' if mode=='write' else '--state-ssd-mode'),mode,
                                  ('--kv-disk-dir' if mode=='write' else '--prefix-ssd-dir'),str(store),
                                  '--prefix-ssd-quota-mib','1','--prefix-ssd-staging-mib','1'],capture_output=True,text=True,timeout=15)
                return p,output
            p,path=run('write','write');self.assertEqual(p.returncode,0,p.stderr)
            written=REPORT['read_result'](path);self.assertEqual(written['pairs'],[])
            self.assertEqual(written['ssd_transfer']['writes'],1)
            p,path=run('read','read');self.assertEqual(p.returncode,0,p.stderr)
            restored=REPORT['read_result'](path)
            self.assertEqual(restored['ssd']['stable_identity_sha256'],written['ssd']['stable_identity_sha256'])
            self.assertEqual(len(restored['pairs']),3)
            self.assertEqual(restored['pairs'][0]['new_tokens'],4)
            self.assertEqual(restored['pairs'][0]['output_ids'],list(range(16)))
            # A shorter available prefix is not sufficient for this exact gate.
            p,path=run('wrong-frontier','read',12);self.assertEqual(p.returncode,1)
            with self.assertRaises(ValueError):REPORT['read_result'](path)
            p,path=run('nonempty-write','write');self.assertEqual(p.returncode,1)
            checkpoint=next(store.glob('*.lie'))
            with checkpoint.open('r+b') as f:
                f.seek(-1,2);byte=f.read(1);f.seek(-1,2);f.write(bytes([byte[0]^1]))
            p,path=run('corrupt','read');self.assertEqual(p.returncode,1)
            with self.assertRaises(ValueError):REPORT['read_result'](path)

    def test_ssd_restart_accounting(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-ssd-') as tmp:
            root=Path(tmp);store=root/'store';results=[]
            args=['--prefix-ssd-dir',str(store),'--prefix-ssd-quota-mib','1','--prefix-ssd-staging-mib','1']
            for index in range(2):
                case=root/str(index);case.mkdir()
                p,path=self.run_case(case,*args)
                self.assertEqual(p.returncode,0,p.stderr)
                result=REPORT['read_result'](path);results.append(result)
                self.assertEqual(result['identity']['cache_policy'],'ssd')
                self.assertEqual(result['jobs'][0]['ssd_cached_tokens'],0 if index==0 else 4)
                if index==1:self.assertEqual(result['jobs'][0]['prefill_ns'],0)
                rows=[json.loads(line) for line in path.read_text().splitlines()]
                drained=next(row for row in rows if row['event']=='ssd_drained')
                self.assertEqual(drained['pending'],0)
                self.assertEqual(drained['errors'],0)
                self.assertEqual(drained['evictions'],0)
                self.assertEqual(drained['skipped'],0)
                self.assertGreater(drained['allocated_bytes'],0)
                self.assertGreater(drained['entries'],0)
            self.assertEqual(results[0]['configurations'][0]['output_ids'],results[1]['configurations'][0]['output_ids'])
            if importlib.util.find_spec('matplotlib'):
                REPORT['export'](results[1],root/'graphs','SSD fixture')
                self.assertIn('ssd_read_median_ms',(root/'graphs/summary.csv').read_text())
            bad=copy.deepcopy(results[1]);bad['configurations'][0]['ssd_staging_bytes']*=2
            with self.assertRaises(ValueError):REPORT['compare'](results[1],bad)

    def test_state_report_retains_native_frontier_and_stop_diagnostics(self):
        with tempfile.TemporaryDirectory(prefix='lie-state-diagnostics-') as tmp:
            root=Path(tmp);source=root/'input.json';source.write_text(json.dumps(list(range(12))))
            output=root/'state.jsonl'
            command=[BINARY,'--suite','state','--model',':eos:',
                     '--output',str(output),'--tokens-file',str(source),
                     '--pp','5','--chunk','4','--context','128','--verify-capture']
            run=subprocess.run(command,capture_output=True,text=True,timeout=15)
            self.assertEqual(run.returncode,0,run.stderr)
            data=REPORT['read_result'](output)
            frontiers=[r for r in data['diagnostics'] if r['event']=='first_frontier']
            stops=[r for r in data['diagnostics'] if r['event']=='decode_stop']
            self.assertEqual(len(frontiers),9)
            self.assertEqual(len(stops),9)
            self.assertEqual({r['arm'] for r in frontiers},{'fresh','restore','capture_only'})
            self.assertTrue(all(r['top_logits'][0]['token']==255 and
                                r['top_logits'][0]['is_stop'] is True for r in frontiers))
            self.assertTrue(all(r['terminal_token']==255 and r['result_token']==-1 and
                                r['step']==7 and r['emitted']==0 for r in stops))
            self.assertEqual(len(data['pairs']),3)
            rows=[json.loads(line) for line in output.read_text().splitlines()]
            broken=root/'broken.jsonl'
            def rejected(changed):
                broken.write_text(''.join(json.dumps(row)+'\n' for row in changed))
                with self.assertRaises(ValueError):REPORT['read_result'](broken)
            for update in ({'pair':True},{'arm':'unknown'},{'full_logits_sha256':'x'*64}):
                changed=copy.deepcopy(rows)
                next(r for r in changed if r['event']=='first_frontier').update(update)
                rejected(changed)
            changed=copy.deepcopy(rows)
            next(r for r in changed if r['event']=='decode_stop')['terminal_token']='255'
            rejected(changed)
            changed=copy.deepcopy(rows)
            changed.insert(-1,frontiers[0])
            rejected(changed)
            changed=copy.deepcopy(rows)
            changed[-1]['exit_code']=1
            rejected(changed)
            rejected(rows[:-1])
            # Retained v1 files without diagnostic events stay readable.
            legacy=[r for r in rows if r['event'] not in ('first_frontier','decode_stop')]
            output.write_text(''.join(json.dumps(row)+'\n' for row in legacy))
            old=REPORT['read_result'](output)
            self.assertEqual(old['diagnostics'],[])
            self.assertEqual(old['pairs'],data['pairs'])

    def test_typed_state_clone_and_suffix(self):
        with tempfile.TemporaryDirectory(prefix='lie-state-bench-') as tmp:
            root=Path(tmp);source=root/'input.json';source.write_text(json.dumps(list(range(12))))
            for checkpoint in (8,12):
                output=root/f'state-{checkpoint}.jsonl'
                p=subprocess.run([BINARY,'--suite','state','--model',':fixture:','--output',str(output),'--tokens-file',str(source),'--pp',str(checkpoint),'--chunk','4','--context','128'],capture_output=True,text=True,timeout=15)
                self.assertEqual(p.returncode,0,p.stderr)
                data=REPORT['read_result'](output)
                self.assertEqual(len(data['pairs']),3)
                self.assertEqual(data['pairs'][0]['reused_tokens'],checkpoint)
                self.assertEqual(data['pairs'][0]['new_tokens'],12-checkpoint)
                self.assertEqual(data['pairs'][0]['output_ids'],list(range(16)))

    def run_case(self,root,*args,model=':fixture:',tokens=None,text=None,cache='0'):
        root=Path(root);source=root/'input';output=root/'result.jsonl'
        source.write_text(text if text is not None else json.dumps(tokens or [0,1,2,3]))
        kind='--prompt-file' if text is not None else '--tokens-file'
        p=subprocess.run([BINARY,'--suite','core','--kv-cache-policy','legacy','--model',model,'--output',str(output),kind,str(source),
                          '--tg','16','--repetitions','2',*(['--prefix-cache-mib',cache] if cache is not None else []),*args],capture_output=True,text=True,timeout=15)
        return p,output

    def test_state_capture_after_generated_frontier(self):
        with tempfile.TemporaryDirectory(prefix='lie-state-generated-') as tmp:
            root=Path(tmp);source=root/'input.json';source.write_text(json.dumps(list(range(12))))
            output=root/'state.jsonl'
            p=subprocess.run([BINARY,'--suite','state','--model',':fixture:','--output',str(output),
                              '--tokens-file',str(source),'--pp','12','--chunk','4','--context','128',
                              '--capture-decode','4'],capture_output=True,text=True,timeout=15)
            self.assertEqual(p.returncode,0,p.stderr)
            data=REPORT['read_result'](output)
            self.assertEqual(data['input']['capture_decode_tokens'],4)
            self.assertEqual(data['input']['prompt_tokens'],16)
            for pair in data['pairs']:
                self.assertEqual(pair['generation'],'greedy')
                self.assertEqual(pair['output_ids'],list(range(4,20)))
                self.assertGreater(pair['fresh_decode_replay_ns'],0)

    def test_real_core_lifecycle_counts_and_replay(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-bench-') as tmp:
            p,path=self.run_case(tmp,'--users','4','--warmups','1')
            self.assertEqual(p.returncode,0,p.stderr)
            r=REPORT['read_result'](path)
            self.assertTrue(r['identity']['synthetic'])
            self.assertEqual(r['identity']['execution'],'shared-reactive-core')
            self.assertEqual(len(r['jobs']),12)
            self.assertEqual(len(r['samples']),3)
            for row in r['jobs']:
                self.assertEqual(row['prefill_tokens'],4)
                self.assertEqual(row['output_tokens'],16)
                self.assertEqual(row['output_ids'],list(range(16)))
            for row in r['samples']:
                self.assertEqual(row['output_tokens'],64)
                self.assertAlmostEqual(row['output_per_total_wall_tps'],64e9/row['wall_ns'])
                service=row['decode_service']
                self.assertEqual(service['scope'],'completed_executor_calls')
                self.assertEqual(service['tokens'],64)
                self.assertEqual(service['calls'],row['decode_batches']+row['decode_single_calls'])
                self.assertGreater(service['duration_ns'],0)
                self.assertLessEqual(service['duration_ns'],row['wall_ns'])
                self.assertAlmostEqual(service['tokens_per_second'],64e9/service['duration_ns'])
                for key in ('cache_skipped','ssd_evictions','ssd_skipped','ssd_errors'):
                    self.assertEqual(row[key],0)
            rates=[row['decode_service']['tokens_per_second']
                   for row in r['samples'] if not row['warmup']]
            self.assertEqual(r['configurations'][0]['decode_service_tps']['all'],rates)
            self.assertTrue(REPORT['compare'](r,r)[0]['eligible'])
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            legacy=Path(tmp)/'legacy.jsonl'
            legacy.write_text('\n'.join(json.dumps({k:v for k,v in row.items() if k!='decode_service'})
                                        for row in rows)+'\n')
            self.assertIsNone(REPORT['read_result'](legacy)['configurations'][0]['decode_service_tps'])
            wrong=copy.deepcopy(rows)
            next(row for row in wrong if row['event']=='sample')['decode_service']['tokens']+=1
            bad_service=Path(tmp)/'bad-service.jsonl'
            bad_service.write_text('\n'.join(json.dumps(row) for row in wrong)+'\n')
            with self.assertRaisesRegex(ValueError,'aggregate decode service'):
                REPORT['read_result'](bad_service)
            if NATIVE_REPORT:
                root=Path(tmp)
                for source,label,expected in ((path,'service',rates),(legacy,'legacy',None)):
                    destination=root/label
                    native=subprocess.run([NATIVE_REPORT,'--suite','report',str(source),
                                           '--output',str(destination)],capture_output=True,text=True,timeout=15)
                    self.assertEqual(native.returncode,0,native.stderr)
                    summary=json.loads((destination/'summary.json').read_text())
                    metric=summary['primary']['configurations'][0]['decode_service_tps']
                    self.assertEqual(metric['all'] if metric else None,expected)
                native=subprocess.run([NATIVE_REPORT,'--suite','report',str(bad_service),
                                       '--output',str(root/'bad-service')],capture_output=True,text=True,timeout=15)
                self.assertNotEqual(native.returncode,0)
                self.assertIn('aggregate decode service',native.stderr)
            for key in ('cache_skipped','ssd_evictions','ssd_skipped','ssd_errors'):
                bad=copy.deepcopy(rows);next(row for row in bad if row['event']=='sample')[key]=-1
                broken=Path(tmp)/'bad-admission.jsonl'
                broken.write_text('\n'.join(json.dumps(row) for row in bad)+'\n')
            with self.assertRaises(ValueError):REPORT['read_result'](broken)

    def test_core_loop_policy_matches_server_parser_and_report_identity(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-loop-policy-') as tmp:
            root=Path(tmp)
            baseline=root/'baseline';baseline.mkdir()
            changed=root/'changed';changed.mkdir()
            p,path=self.run_case(baseline)
            self.assertEqual(p.returncode,0,p.stderr)
            standard=REPORT['read_result'](path)
            p,path=self.run_case(changed,'--loop-detection','stop','--loop-max-period','32',
                                 '--loop-min-repeats','3','--loop-min-tokens','16')
            self.assertEqual(p.returncode,0,p.stderr)
            custom=REPORT['read_result'](path)
            self.assertEqual(custom['configurations'][0]['loop_policy'],{
                'loop_detection':'stop','loop_max_period':32,
                'loop_min_repeats':3,'loop_min_tokens':16})
            with self.assertRaisesRegex(ValueError,'loop policy mismatch'):
                REPORT['compare'](standard,custom)
            changed_reasoning=copy.deepcopy(custom)
            changed_reasoning['configurations'][0]['reasoning_policy']['mode']='on'
            with self.assertRaisesRegex(ValueError,'reasoning policy mismatch'):
                REPORT['compare'](custom,changed_reasoning)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            rows[0]['loop_max_period']=2049
            bad=root/'invalid.jsonl';bad.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            with self.assertRaisesRegex(ValueError,'invalid core loop policy'):
                REPORT['read_result'](bad)
            close=root/'close';close.mkdir()
            p,path=self.run_case(close,'--loop-detection','close-reasoning','--loop-max-period','2048')
            self.assertEqual(p.returncode,0,p.stderr)
            active=REPORT['read_result'](path)
            self.assertEqual(active['configurations'][0]['loop_policy']['loop_max_period'],2048)
            self.assertEqual(active['configurations'][0]['loop_policy']['loop_detection'],
                             'close-reasoning')
            with self.assertRaisesRegex(ValueError,'loop policy mismatch'):
                REPORT['compare'](standard,active)
            refused=root/'refused';refused.mkdir()
            p,_=self.run_case(refused,'--loop-min-repeats','1')
            self.assertEqual(p.returncode,2)

    def test_snapshot_explicit_off_live_session_default_on(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-cache-default-') as tmp:
            p,path=self.run_case(tmp,cache='0')
            self.assertEqual(p.returncode,0,p.stderr)
            result=REPORT['read_result'](path)
            self.assertEqual(result['identity']['cache_policy'],'off')
            self.assertEqual(result['identity']['prefix_cache_bytes'],0)
            self.assertTrue(result['identity']['live_session_cache'])
            self.assertTrue(all(job['cached_tokens']==0 for job in result['jobs']))
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            for live_job in (row for row in rows if row['event']=='job' and not row['warmup']):
                live_job.update(cached_tokens=live_job['prompt_tokens'],
                                live_cached_tokens=live_job['prompt_tokens'],
                                prefill_tokens=0,prefill_ns=0,prefill_calls=0)
            live_path=Path(tmp)/'live.jsonl'
            live_path.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            live_result=REPORT['read_result'](live_path)
            self.assertEqual(live_result['configurations'][0]['live_cached_tokens']['median'],4)
            if NATIVE_REPORT:
                native=subprocess.run([NATIVE_REPORT,'--suite','report',str(live_path),
                                       '--output',str(Path(tmp)/'native-live-report')],
                                      capture_output=True,text=True,timeout=15)
                self.assertEqual(native.returncode,0,native.stderr)
                summary=json.loads((Path(tmp)/'native-live-report'/'summary.json').read_text())
                point=summary['primary']['configurations'][0]
                self.assertTrue(point['live_session_cache'])
                self.assertEqual(point['cache_policy'],'off')
                self.assertEqual(point['live_cached_tokens']['median'],4)
            rows[0]['live_session_cache']=False
            cold_path=Path(tmp)/'invalid-live.jsonl'
            cold_path.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            with self.assertRaisesRegex(ValueError,'live cached token'):
                REPORT['read_result'](cold_path)

    def test_snapshot_automatic_budget_is_observable_and_reported(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-auto-cache-') as tmp:
            p,path=self.run_case(tmp,cache=None)
            self.assertEqual(p.returncode,0,p.stderr)
            result=REPORT['read_result'](path)
            self.assertEqual(result['identity']['cache_budget_mode'],'auto')
            self.assertIsNone(result['identity']['prefix_cache_bytes'])
            self.assertEqual(result['identity']['cache_policy'],'ram')
            self.assertTrue(result['identity']['live_session_cache'])
            self.assertTrue(REPORT['compare'](result,result)[0]['eligible'])
            if NATIVE_REPORT:
                native=subprocess.run([NATIVE_REPORT,'--suite','report',str(path),
                                       '--output',str(Path(tmp)/'auto-report')],
                                      capture_output=True,text=True,timeout=15)
                self.assertEqual(native.returncode,0,native.stderr)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            for status in ('explicit','garbage'):
                bad=copy.deepcopy(rows)
                next(r for r in bad if r['event']=='sample')['cache_budget_status']=status
                invalid=Path(tmp)/'bad-auto.jsonl'
                invalid.write_text('\n'.join(json.dumps(r) for r in bad)+'\n')
                with self.assertRaises(ValueError):REPORT['read_result'](invalid)
                if NATIVE_REPORT:
                    native=subprocess.run([NATIVE_REPORT,'--suite','report',str(invalid),
                                           '--output',str(Path(tmp)/('invalid-'+status))],
                                          capture_output=True,text=True,timeout=15)
                    self.assertNotEqual(native.returncode,0)
            bad=copy.deepcopy(rows);bad[0]['prefix_cache_bytes']=1024
            invalid=Path(tmp)/'auto-with-fixed.jsonl'
            invalid.write_text('\n'.join(json.dumps(r) for r in bad)+'\n')
            with self.assertRaises(ValueError):REPORT['read_result'](invalid)
            if NATIVE_REPORT:
                native=subprocess.run([NATIVE_REPORT,'--suite','report',str(invalid),
                                       '--output',str(Path(tmp)/'invalid-fixed')],
                                      capture_output=True,text=True,timeout=15)
                self.assertNotEqual(native.returncode,0)

    def test_ram_opt_in_and_accounted_full_hit(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-cache-') as tmp:
            p,path=self.run_case(tmp,'--warmups','1',cache='4')
            self.assertEqual(p.returncode,0,p.stderr)
            result=REPORT['read_result'](path)
            self.assertEqual(result['identity']['cache_policy'],'ram')
            self.assertEqual(result['identity']['prefix_cache_bytes'],4*1024**2)
            self.assertTrue(result['identity']['live_session_cache'])
            self.assertEqual(result['jobs'][0]['cached_tokens'],0)
            expected_output=result['jobs'][0]['output_ids']
            for job in result['jobs'][1:]:
                self.assertEqual(job['cached_tokens'],4)
                self.assertEqual(job['prefill_tokens'],0)
                self.assertEqual(job['prefill_ns'],0)
                self.assertEqual(job['output_ids'],expected_output)
            self.assertIsNone(result['configurations'][0]['job_prefill_tps'])
            if importlib.util.find_spec('matplotlib'):
                REPORT['export'](result,Path(tmp)/'graphs','RAM fixture')
                self.assertTrue((Path(tmp)/'graphs/benchmark.png').exists())
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            for row in rows:
                if row['event']=='job' and not row['warmup']:
                    row['live_cached_tokens']=row['cached_tokens']
                if row['event']=='sample' and not row['warmup']:
                    row['cache_hits']=row['cache_misses']=0
            combined=Path(tmp)/'ram-live.jsonl'
            combined.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            mixed=REPORT['read_result'](combined)
            self.assertEqual(mixed['configurations'][0]['live_cached_tokens']['median'],4)
            if NATIVE_REPORT:
                native=subprocess.run([NATIVE_REPORT,'--suite','report',str(combined),
                                       '--output',str(Path(tmp)/'native-ram-live')],
                                      capture_output=True,text=True,timeout=15)
                self.assertEqual(native.returncode,0,native.stderr)
            next(r for r in rows if r['event']=='job' and not r['warmup'])['cached_tokens']=5
            bad=Path(tmp)/'bad.jsonl';bad.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            with self.assertRaises(ValueError):REPORT['read_result'](bad)

    def test_raw_text_and_early_eos(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-raw-') as tmp:
            p,path=self.run_case(tmp,model=':eos:',text='abc def ghi jkl')
            self.assertEqual(p.returncode,0,p.stderr)
            r=REPORT['read_result'](path)
            self.assertEqual(r['identity']['input_kind'],'raw-text')
            self.assertEqual(r['configurations'][0]['prompt_tokens'],4)
            self.assertFalse(r['configurations'][0]['full_output_budget'])
            self.assertEqual(r['jobs'][0]['output_tokens'],7)
            self.assertEqual(r['jobs'][0]['finish'],'stop')

    def test_chat_request_uses_server_parser_and_core_mapping(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-chat-') as tmp:
            root=Path(tmp);source=root/'chat.json';output=root/'chat.jsonl'
            request={'model':'cpu-test-fixture',
                     'messages':[{'role':'system','content':'Be concise.'},
                                 {'role':'user','content':'one two three'}],
                     'max_tokens':16,
                     'chat_template_kwargs':{'enable_thinking':False}}
            source.write_text(json.dumps(request))
            base=[BINARY,'--suite','core','--model',':fixture:',
                  '--chat-file',str(source),'--output',str(output),
                  '--context','128','--chunk','4','--kv-cache-ram-mb','0',
                  '--repetitions','2']
            run=subprocess.run(base,capture_output=True,text=True,timeout=15)
            self.assertEqual(run.returncode,0,run.stderr)
            result=REPORT['read_result'](output)
            self.assertEqual(result['identity']['input_kind'],'chat-messages')
            self.assertEqual(result['identity']['model_id'],'cpu-test-fixture')
            self.assertEqual(result['identity']['output_limit'],16)
            self.assertEqual(result['identity']['reasoning_mode'],'off')
            self.assertGreaterEqual(result['configurations'][0]['prompt_tokens'],3)
            self.assertEqual(len(result['jobs']),2)
            self.assertEqual(result['jobs'][0]['output_ids'],result['jobs'][1]['output_ids'])
            output.unlink()
            for change in ({'model':'wrong-model'}, {'stream':True},
                           {'temperature':0.7}):
                bad=request|change;source.write_text(json.dumps(bad))
                run=subprocess.run(base,capture_output=True,text=True,timeout=15)
                self.assertEqual(run.returncode,2,run.stderr)
                self.assertFalse(output.exists())
            source.write_text(json.dumps(request))
            for extra in (['--tg','17'],['--temperature','0.1'],
                          ['--prompt-file',str(source)]):
                run=subprocess.run(base+extra,capture_output=True,text=True,timeout=15)
                self.assertEqual(run.returncode,2,run.stderr)
                self.assertFalse(output.exists())

    def test_chat_vision_uses_server_image_mapping(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-chat-vision-') as tmp:
            root=Path(tmp);source=root/'chat.json';output=root/'vision.jsonl'
            encoded='iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGMQUDAAAACkAGE0Zn1yAAAAAElFTkSuQmCC'
            request={'model':'cpu-test-fixture',
                     'messages':[{'role':'user','content':[
                         {'type':'text','text':'look'},
                         {'type':'image_url','image_url':{'url':'data:image/png;base64,'+encoded}}]}],
                     'max_tokens':16}
            source.write_text(json.dumps(request))
            base=[BINARY,'--suite','core','--model',':fixture:',
                  '--chat-file',str(source),'--output',str(output),
                  '--context','128','--chunk','4','--kv-cache-ram-mb','0',
                  '--repetitions','1']
            no_encoder=subprocess.run(base,capture_output=True,text=True,timeout=15)
            self.assertEqual(no_encoder.returncode,2,no_encoder.stderr)
            self.assertFalse(output.exists())
            run=subprocess.run(base+['--model-vision',':vision-a:'],
                               capture_output=True,text=True,timeout=15)
            self.assertEqual(run.returncode,0,run.stderr)
            result=REPORT['read_result'](output)
            identity=result['identity']
            self.assertEqual(identity['input_kind'],'chat-messages-with-image')
            self.assertEqual(identity['vision_model'],':vision-a:')
            self.assertEqual(identity['image_inputs'],[{
                'sha256':hashlib.sha256(base64.b64decode(encoded)).hexdigest(),
                'bytes':len(base64.b64decode(encoded)),
                'format':1,'message_index':0,'text_offset':4}])
            self.assertEqual(len(result['jobs']),1)
            self.assertGreater(result['jobs'][0]['prompt_tokens'],4)
            self.assertEqual(result['jobs'][0]['finish'],'length')
            altered=copy.deepcopy(result)
            altered['configurations'][0]['image_inputs'][0]['sha256']='0'*64
            with self.assertRaises(ValueError):
                REPORT['compare'](result,altered)
            if NATIVE_REPORT:
                native=subprocess.run([NATIVE_REPORT,'--suite','report',str(output),
                                       '--output',str(root/'native-report')],
                                      capture_output=True,text=True,timeout=15)
                self.assertEqual(native.returncode,0,native.stderr)
                altered_rows=[json.loads(line) for line in output.read_text().splitlines()]
                altered_rows[0]['image_inputs'][0]['sha256']='0'*64
                altered_file=root/'altered.jsonl'
                altered_file.write_text(''.join(json.dumps(row)+'\n' for row in altered_rows))
                mismatch=subprocess.run([NATIVE_REPORT,'--suite','report',str(output),
                                         '--output',str(root/'native-compare'),
                                         '--compare',str(altered_file)],
                                        capture_output=True,text=True,timeout=15)
                self.assertNotEqual(mismatch.returncode,0)
                self.assertIn('comparison input/settings mismatch',mismatch.stderr)
            rows=[json.loads(line) for line in output.read_text().splitlines()]
            rows[0]['image_inputs'][0]['format']=99
            corrupt=root/'corrupt.jsonl'
            corrupt.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with self.assertRaises(ValueError):
                REPORT['read_result'](corrupt)
            output.unlink()
            request['n']=2
            source.write_text(json.dumps(request))
            choices=subprocess.run(base+['--model-vision',':vision-a:'],
                                   capture_output=True,text=True,timeout=15)
            self.assertEqual(choices.returncode,0,choices.stderr)
            multi=REPORT['read_result'](output)
            self.assertEqual(multi['identity']['cohort_kind'],'chat-choices')
            self.assertEqual(len(multi['jobs']),2)

    def test_chat_choices_are_one_core_request_not_independent_users(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-chat-choices-') as tmp:
            root=Path(tmp);source=root/'chat.json';output=root/'chat.jsonl'
            request={'model':'cpu-test-fixture','messages':[{'role':'user','content':'one two three'}],
                     'max_tokens':16,'n':2,'chat_template_kwargs':{'enable_thinking':False}}
            source.write_text(json.dumps(request))
            base=[BINARY,'--suite','core','--model',':fixture:',
                  '--chat-file',str(source),'--output',str(output),
                  '--context','128','--chunk','4','--kv-cache-ram-mb','0',
                  '--repetitions','2']
            run=subprocess.run(base,capture_output=True,text=True,timeout=15)
            self.assertEqual(run.returncode,0,run.stderr)
            result=REPORT['read_result'](output)
            self.assertEqual(result['identity']['cohort_kind'],'chat-choices')
            self.assertEqual(result['identity']['scheduler_policy'],'cold-exclusive')
            self.assertEqual(result['identity']['users'],2)
            self.assertEqual([r['user'] for r in result['jobs']],[0,1,0,1])
            self.assertEqual(len(result['samples']),2)
            self.assertEqual(result['jobs'][0]['output_ids'],result['jobs'][1]['output_ids'])
            output.unlink()
            refused=subprocess.run(base+['--users','3'],capture_output=True,text=True,timeout=15)
            self.assertEqual(refused.returncode,2,refused.stderr)
            self.assertFalse(output.exists())
            request.update(temperature=1.7,seed=7)
            source.write_text(json.dumps(request))
            sampled_base=base.copy();sampled_base[sampled_base.index(':fixture:')]=':sampled-choices:'
            sampled=subprocess.run(sampled_base,capture_output=True,text=True,timeout=15)
            self.assertEqual(sampled.returncode,0,sampled.stderr)
            sampled_result=REPORT['read_result'](output)
            jobs=sampled_result['jobs']
            self.assertNotEqual(jobs[0]['output_ids'],jobs[1]['output_ids'])
            self.assertEqual(jobs[0]['output_ids'],jobs[2]['output_ids'])
            self.assertEqual(jobs[1]['output_ids'],jobs[3]['output_ids'])
            self.assertEqual(sampled_result['configurations'][0]['choice_output_ids'],
                             [jobs[0]['output_ids'],jobs[1]['output_ids']])
            altered=copy.deepcopy(sampled_result)
            altered['configurations'][0]['choice_output_ids'][1][0]+=1
            self.assertFalse(REPORT['compare'](sampled_result,altered)[0]['tokens_equal'])
            rows=[json.loads(line) for line in output.read_text().splitlines()]
            choice_one=next(row for row in rows if row['event']=='job' and row['rep']==1 and row['user']==1)
            choice_one['output_ids'][0]+=1
            corrupt=root/'corrupt.jsonl';corrupt.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            with self.assertRaises(ValueError):REPORT['read_result'](corrupt)

    def test_failure_preserved_and_no_average(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-failure-') as tmp:
            p,path=self.run_case(tmp,model=':failure:')
            self.assertEqual(p.returncode,1,p.stderr)
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(rows[-1]['event'],'failed')
            with self.assertRaises(ValueError):REPORT['read_result'](path)

    def test_invalid_input_and_exclusive_output(self):
        for tokens in [[-1],[2147483648],[True],[256]]:
            with tempfile.TemporaryDirectory(prefix='lie-core-invalid-') as tmp:
                p,path=self.run_case(tmp,tokens=tokens)
                self.assertNotEqual(p.returncode,0)
                if path.exists():self.assertEqual(json.loads(path.read_text().splitlines()[-1])['event'],'failed')
        with tempfile.TemporaryDirectory(prefix='lie-core-exclusive-') as tmp:
            path=Path(tmp)/'result.jsonl';path.write_text('preserve\n')
            p,_=self.run_case(tmp)
            self.assertEqual(p.returncode,1);self.assertEqual(path.read_text(),'preserve\n')

    def test_report_rejects_corruption_and_scope_mismatch(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-report-') as tmp:
            p,path=self.run_case(tmp);self.assertEqual(p.returncode,0,p.stderr)
            original=[json.loads(x) for x in path.read_text().splitlines()]
            for mode in ['count','hash','ids','time','missing','retention','compression','expanded','codec','format']:
                rows=copy.deepcopy(original)
                if mode=='missing':rows.pop()
                elif mode=='hash':next(r for r in rows if r['event']=='input')['physical_ids_sha256']='bad'
                elif mode=='ids':next(r for r in rows if r['event']=='job')['output_ids'][0]=5
                elif mode=='count':next(r for r in rows if r['event']=='sample')['output_tokens']=0
                elif mode=='retention':rows[0]['cache_retention_policy']='unknown'
                elif mode=='compression':rows[0]['checkpoint_compression']=1
                elif mode=='codec':rows[0]['checkpoint_codec']='unknown'
                elif mode=='format':rows[0]['state_format']='unknown'
                elif mode=='expanded':next(r for r in rows if r['event']=='sample')['cache_expanded_bytes']=-1
                else:next(r for r in rows if r['event']=='job')['first_token_ns']=-1
                bad=Path(tmp)/'bad.jsonl';bad.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
                with self.assertRaises(ValueError):REPORT['read_result'](bad)
            result=REPORT['read_result'](path);other=copy.deepcopy(result)
            other['configurations'][0]['prefill_chunk']=1
            with self.assertRaises(ValueError):REPORT['compare'](result,other)
            for field,value in [('cache_retention_policy','different'),('checkpoint_compression',not result['identity']['checkpoint_compression']),('state_format','ds4-kvc-payload')]:
                other=copy.deepcopy(result);other['configurations'][0][field]=value
                with self.assertRaises(ValueError):REPORT['compare'](result,other)
                comparison=REPORT['compare'](result,other,True)[0]
                self.assertTrue(comparison['eligible'] and comparison['cache_build_comparison'])
                self.assertIn(field,comparison['build_setting_differences'])
                other['configurations'][0]['prefill_chunk']=1
                with self.assertRaises(ValueError):REPORT['compare'](result,other,True)

    def test_report_cuda_state_format_is_provider_bound(self):
        state_format = 'qwen4exp-cuda-aligned-v2'
        with tempfile.TemporaryDirectory(prefix='lie-core-report-cuda-state-') as tmp:
            root = Path(tmp)
            completed, input_path = self.run_case(tmp)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            # Only the report identity is under test. The raw sample comes
            # from the host fixture and does not qualify CUDA inference.
            rows = [json.loads(line) for line in input_path.read_text().splitlines()]
            for name, provider, synthetic, accepted in (
                ('cuda', 'qwen4exp-cuda', False, True),
                ('foreign', 'unknown', False, False),
                ('synthetic', 'qwen4exp-cuda', True, False),
            ):
                with self.subTest(case=name):
                    rows[0].update(provider=provider, synthetic=synthetic, state_format=state_format)
                    candidate = root / f'{name}.jsonl'
                    candidate.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
                    if accepted:
                        result = REPORT['read_result'](candidate)
                        self.assertEqual(result['configurations'][0]['state_format'], state_format)
                    else:
                        with self.assertRaisesRegex(ValueError, 'invalid core state format'):
                            REPORT['read_result'](candidate)
                    if NATIVE_REPORT:
                        native_result = subprocess.run(
                            [NATIVE_REPORT, str(candidate), '--output', str(root / f'{name}-report')],
                            capture_output=True, text=True, timeout=15,
                        )
                        if accepted:
                            self.assertEqual(native_result.returncode, 0, native_result.stderr)
                        else:
                            self.assertNotEqual(native_result.returncode, 0)
                            self.assertIn('Invalid state format', native_result.stderr)

    def test_supervisor_binds_core_input_and_ports(self):
        bind=RUNNER['bind_args']
        with tempfile.TemporaryDirectory(prefix='lie-core-binding-') as tmp:
            root=Path(tmp);p=root/'tokens.json';p.write_text('[1,2,3]')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            manifest={'files':{'tokens.json':digest},'benchmark_input':{'path':'tokens.json','bytes':p.stat().st_size,'sha256':digest}}
            args=['--suite','core','--tokens-file','tokens.json','--users','2']
            self.assertEqual(bind(args,root,manifest)[3],str(p))
            for invalid in [args+['--tokens-file','tokens.json'],args+['--prompt-file','tokens.json'],
                            ['--suite','core'],['--suite','core','--tokens-file','../tokens.json'],
                            args+['--execution','serial'],args+['--output','escape']]:
                with self.assertRaises(ValueError):bind(invalid,root,manifest)
            for key,value in [('bytes',0),('bytes',True),('bytes',100),('sha256','wrong'),('path','elsewhere')]:
                bad=copy.deepcopy(manifest);bad['benchmark_input'][key]=value
                with self.assertRaises(ValueError):bind(args,root,bad)
            p.write_text('[4,5,6]')
            with self.assertRaises(ValueError):bind(args,root,manifest)
            p.unlink();p.symlink_to(root/'missing')
            with self.assertRaises(OSError):bind(args,root,manifest)
        ports=RUNNER['H']['serving_ports']
        self.assertEqual(ports({}),(19879,19880))
        self.assertEqual(ports({'api_port':8000}),(8000,19880))
        for cfg in [{'api_port':True},{'api_port':19880},{'management_port':65536}]:
            with self.assertRaises(ValueError):ports(cfg)
        self.assertGreaterEqual(int(RUNNER['H']['process_status'](os.getpid())['Threads']),1)

    def test_ssd_supervisor_admission_and_sealed_restart(self):
        with tempfile.TemporaryDirectory(prefix='lie-ssd-admission-') as tmp:
            root=Path(tmp);producer=root/'writer';producer.mkdir();consumer=root/'reader';consumer.mkdir()
            args=['--suite','core','--prefix-cache-mib','0','--prefix-ssd-dir','prefix-store',
                  '--prefix-ssd-quota-mib','1','--prefix-ssd-staging-mib','1']
            cfg={'ssd_store':{'mode':'create','quota_bytes':1024**2,'staging_bytes':1024**2,
                              'full_model_hash_authorized':True,'checkpoint_hash_authorized':True}}
            bound,record=RUNNER['bind_ssd'](args,producer,cfg)
            self.assertEqual(bound[5],str(producer/'prefix-store'))
            self.assertFalse((producer/'prefix-store').exists())
            for change in ({'full_model_hash_authorized':False},{'staging_bytes':True},{'mode':'unknown'}):
                bad=copy.deepcopy(cfg);bad['ssd_store'].update(change)
                with self.assertRaises(ValueError):RUNNER['bind_ssd'](args,producer,bad)
            with self.assertRaises(ValueError):RUNNER['bind_ssd'](args[:6],producer,cfg)
            default_ram_args=args[:2]+args[4:]
            bound_default,_=RUNNER['bind_ssd'](default_ram_args,producer,cfg)
            self.assertEqual(bound_default[3],str(producer/'prefix-store'))
            store=producer/'prefix-store';store.mkdir(mode=0o700)
            payload=store/('a'*64+'.lie');payload.write_bytes(b'checkpoint fixture');payload.chmod(0o600)
            kvc=store/('b'*40+'.kv');kvc.write_bytes(b'KVC fixture');kvc.chmod(0o600)
            inventory=RUNNER['ssd_inventory'](store)
            self.assertEqual(set(inventory),{payload.name,kvc.name})
            results=producer/'results';results.mkdir();receipt=results/'result.json'
            receipt.write_text(json.dumps({'state':'SIMPLIFIED_BENCHMARK_PASS_NOT_INDEPENDENT_QUALIFICATION',
                                           'child_exit_code':0,'ssd_store':record,'ssd_after':inventory}))
            cfg['ssd_store'].update(mode='reuse',source_run=producer.name,source_result_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
            bound,record=RUNNER['bind_ssd'](args,consumer,cfg);self.assertEqual(bound[5],str(store))
            bad=copy.deepcopy(cfg);bad['ssd_store']['source_run']='../writer'
            with self.assertRaises(ValueError):RUNNER['bind_ssd'](args,consumer,bad)
            payload.write_bytes(b'changed checkpoint')
            with self.assertRaises(ValueError):RUNNER['bind_ssd'](args,consumer,cfg)
            payload.chmod(0o644)
            with self.assertRaises(ValueError):RUNNER['ssd_inventory'](store)
            link=root/'alias';link.symlink_to(store,target_is_directory=True)
            with self.assertRaises(OSError):RUNNER['ssd_inventory'](link)

    def test_http_ssd_supervisor_profile_and_reference_binding(self):
        with tempfile.TemporaryDirectory(prefix='lie-http-ssd-admission-') as tmp:
            root=Path(tmp);producer=root/'writer';producer.mkdir();reader=root/'reader';reader.mkdir()
            source=producer/'cases.json';source.write_text('[{"id":"a","prompt":"a","max_tokens":16}]')
            digest=hashlib.sha256(source.read_bytes()).hexdigest()
            args=['--suite','http-ssd','--cases-file','cases.json','--context','262144','--chunk','2048',
                  '--users','2','--phase','write','--prefix-cache-mib','0','--prefix-ssd-dir','prefix-store',
                  '--prefix-ssd-quota-mib','1','--prefix-ssd-staging-mib','1']
            m={'files':{'cases.json':digest},'benchmark_input':{'path':'cases.json','bytes':source.stat().st_size,'sha256':digest},
               'build_info':{'engine':'test-only-NOT-INFERENCE'},'http_model_id':'fixture',
               'ssd_store':{'mode':'create','quota_bytes':1024**2,'staging_bytes':1024**2,
                            'full_model_hash_authorized':True,'checkpoint_hash_authorized':True}}
            bound=RUNNER['bind_args'](args,producer,m)
            bound,store=RUNNER['bind_ssd'](bound,producer,m)
            plan=RUNNER['http_ssd_plan'](bound,producer,m)
            self.assertEqual(plan['ports'],[8000,19880])
            self.assertIn(str(producer/'cases.json'),plan['client'])
            self.assertIn(str(producer/'prefix-store'),plan['server'])
            for key,value in [('--users','1'),('--users','8'),('--context','1048576'),('--chunk','0'),
                              ('--prefix-cache-mib','1'),('--phase','unknown'),('--timeout-ms','1800001'),
                              ('--repetitions','0'),('--overlap','1'),('--slow-client','1')]:
                opts=dict(zip(bound[::2],bound[1::2]));opts[key]=value
                invalid=[v for pair in opts.items() for v in pair]
                with self.assertRaises(ValueError):RUNNER['http_ssd_plan'](invalid,producer,m)
            with self.assertRaises(ValueError):RUNNER['http_ssd_plan'](bound,producer,dict(m,api_port=19880))
            with self.assertRaises(ValueError):RUNNER['bind_args'](args+['--output','escape'],producer,m)
            results=producer/'results';results.mkdir();summary=results/'http.jsonl.summary.json'
            summary.write_text('{"state":"PASS","phase":"write"}')
            receipt=results/'result.json';prior={'state':RUNNER['HTTP_SSD_PASS'],'child_exit_code':0,
                                               'ssd_store':store,'http_summary_sha256':hashlib.sha256(summary.read_bytes()).hexdigest()}
            receipt.write_text(json.dumps(prior))
            m['ssd_store'].update(mode='reuse',source_run='writer',source_result_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
            opts=dict(zip(bound[::2],bound[1::2]));opts['--phase']='read';opts['--overlap']='1'
            read_args=[v for pair in opts.items() for v in pair]
            plan=RUNNER['http_ssd_plan'](read_args,reader,m)
            self.assertIn(str(summary),plan['client']);self.assertIn('--overlap',plan['client'])
            summary.write_text('{"state":"PASS","phase":"changed"}')
            with self.assertRaises(ValueError):RUNNER['http_ssd_plan'](read_args,reader,m)
            # A direct-core producer cannot qualify an HTTP reader.
            prior['state']=RUNNER['BENCH_PASS'];receipt.write_text(json.dumps(prior))
            m['ssd_store']['source_result_sha256']=hashlib.sha256(receipt.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):RUNNER['http_ssd_plan'](read_args,reader,m)

    def test_supervisor_thermal_sensor_limits(self):
        with tempfile.TemporaryDirectory(prefix='lie-thermal-admission-') as tmp:
            root=Path(tmp);sensor=root/'hwmon0';sensor.mkdir()
            (sensor/'name').write_text('k10temp\n');(sensor/'temp1_input').write_text('59000\n')
            (sensor/'temp1_max').write_text('60000\n')
            rows=RUNNER['temperatures'](root);RUNNER['require_cool'](rows)
            (sensor/'temp1_input').write_text('61000\n')
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](RUNNER['temperatures'](root))
            with self.assertRaises(ValueError):RUNNER['temperatures'](root,99)
            cpu=root/'cpuinfo';cpu.write_text('model name: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n')
            (sensor/'temp1_max').unlink();(sensor/'temp1_input').write_text('97000\n')
            RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu))
            (sensor/'temp1_crit').write_text('96000\n')
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu))
            (sensor/'temp1_crit').unlink();(sensor/'temp1_input').write_text('50000\n')
            ssd=root/'hwmon1';ssd.mkdir();(ssd/'name').write_text('nvme\n');(ssd/'temp1_input').write_text('86000\n')
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu))
            cpu.write_text('different CPU\n')
            with self.assertRaises(ValueError):RUNNER['temperatures'](root,98,cpu)
            (sensor/'name').write_text('amdgpu\n')
            with self.assertRaises(ValueError):RUNNER['temperatures'](root)

    def test_legacy_observation_flag_preserves_cpu_and_ssd_guard(self):
        with tempfile.TemporaryDirectory(prefix='lie-thermal-observe-') as tmp:
            root=Path(tmp);cpu=root/'cpuinfo';cpu.write_text('AMD Ryzen AI Max+ 395\n')
            sensor=root/'hwmon0';sensor.mkdir();(sensor/'name').write_text('k10temp\n')
            (sensor/'temp1_input').write_text('99000\n')
            rows=RUNNER['temperatures'](root,98,cpu,True)
            self.assertEqual(rows[0]['limit_c'],98)
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](rows)
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu))
            (sensor/'temp1_crit').write_text('99000\n')
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu,True))
            (sensor/'temp1_crit').unlink();(sensor/'temp1_input').write_text('97000\n')
            gpu=root/'hwmon1';gpu.mkdir();(gpu/'name').write_text('amdgpu\n');(gpu/'temp1_input').write_text('101000\n')
            RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu,True))
            (gpu/'temp1_max').write_text('100000\n')
            rows=RUNNER['temperatures'](root,98,cpu,True);RUNNER['require_cool'](rows)
            self.assertIsNone(next(r for r in rows if r['name']=='amdgpu')['limit_c'])
            (gpu/'temp1_max').unlink()
            disk=root/'hwmon2';disk.mkdir();(disk/'name').write_text('nvme\n');(disk/'temp1_input').write_text('85000\n')
            with self.assertRaises(RuntimeError):RUNNER['require_cool'](RUNNER['temperatures'](root,98,cpu,True))
            with self.assertRaises(ValueError):RUNNER['temperatures'](root,98,cpu,'true')
            cpu.write_text('unqualified CPU\n')
            with self.assertRaises(ValueError):RUNNER['temperatures'](root,85,cpu,True)

    def test_port_probe_rejects_listener_but_allows_retired_tcp(self):
        probe=RUNNER['H']['probe_ports']
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            listener.bind(('127.0.0.1',0));listener.listen()
            address=listener.getsockname()
            with self.assertRaises(OSError):probe((address[1],))
            with socket.create_connection(address,timeout=2) as client:
                peer,_=listener.accept();listener.close()
                with peer:
                    peer.shutdown(socket.SHUT_WR)
                    self.assertEqual(client.recv(1),b'')
        # The active closer leaves a TIME_WAIT tuple on this private port.
        with socket.socket() as legacy:
            with self.assertRaises(OSError):legacy.bind(address)
        probe((address[1],))

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'),'optional matplotlib unavailable')
    def test_core_graphs(self):
        with tempfile.TemporaryDirectory(prefix='lie-core-graphs-') as tmp:
            graphs=Path(tmp)/'charts with spaces'
            p,path=self.run_case(tmp,'--graphs',str(graphs))
            self.assertEqual(p.returncode,0,p.stderr)
            for name in ['summary.json','summary.csv','benchmark.svg','benchmark.png']:
                self.assertGreater((graphs/name).stat().st_size,0)
            self.assertEqual(REPORT['read_result'](path)['identity']['suite'],'core')


if __name__=='__main__':unittest.main()
