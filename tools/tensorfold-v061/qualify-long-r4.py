# SPDX-License-Identifier: MIT
"""Exercise the unmodified complete recipe over its original HTTP server."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--model', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
ROOT, OUT = a.source.resolve(strict=True), a.output.resolve(strict=True)
VENDOR = ROOT / 'third_party/tensorfold-v061-path'
RECIPE = ROOT / 'third_party/tensorfold-v061-recipe'


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def verified_sources():
    for vendor in (VENDOR, RECIPE):
        m = json.loads((vendor / 'manifest.json').read_text())
        for name, expected in m['files'].items():
            digest = expected['sha256'] if isinstance(expected, dict) else expected
            if hashlib.sha256((vendor / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Source changed: ' + name)
    return {'engine_files': len(json.loads((VENDOR / 'manifest.json').read_text())['files']),
            'recipe_files': len(json.loads((RECIPE / 'manifest.json').read_text())['files'])}


def emit(row):
    with (OUT / 'requests.jsonl').open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {k: row.get(k) for k in ('stage', 'name', 'clients', 'trial', 'ok', 'prompt_tokens',
                                       'completion_tokens', 'cached', 'prefill_s', 'decode_tps', 'ttft', 'error')}
    print(json.dumps(summary), flush=True)
    if not row.get('ok'):
        raise RuntimeError('Original request failed: ' + str(row.get('error')))


verified = verified_sources()
sys.path.insert(0, str(RECIPE / 'tools'))
spec = importlib.util.spec_from_file_location('original_recipe_bench', RECIPE / 'tools/bench.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
from tokenizers import Tokenizer
from tensorfold.cuda.chat_template import ChatTemplate
prompt_tokenizer = Tokenizer.from_file(str(a.model/'tokenizer.json'))
prompt_template = ChatTemplate(a.model)


def exact_prose(target, seed):
    """Original recipe prose; trim at word boundaries, pad to exact chat count."""
    words = bench.prose(int(target/.75)+1024, seed).split()
    suffix = '\n\nRead the text above, then write a long tutorial in English on how weather forecasts work. Explain observations, physical models, numerical grids, chaos, uncertainty, ensembles and practical decisions. Use at least 3000 words across many detailed paragraphs with concrete examples. Avoid a short summary; develop every topic fully.'
    def build(n, padding=0):
        return ' '.join(words[:n]) + ' x'*padding + suffix
    def count(text):
        rendered = prompt_template.render([{'role':'user','content':text}], tools=None, enable_thinking=True)
        return len(prompt_tokenizer.encode(rendered, add_special_tokens=False).ids)
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo+hi+1)//2
        if count(build(mid)) <= target:
            lo = mid
        else:
            hi = mid-1
    text = build(lo)
    padding = target-count(text)
    if padding < 0 or padding > 16:
        raise RuntimeError('Unexpected exact-prose token adjustment')
    text = build(lo,padding)
    if count(text) != target:
        raise RuntimeError('Exact-prose padding did not match physical count')
    return text


env = dict(os.environ, PYTHONPATH=str(VENDOR / 'src'), API_URL='http://127.0.0.1:8000', PORT='8000')
bench.API_URL, bench.URL = env['API_URL'], env['API_URL'] + '/v1/chat/completions'
argv = [sys.executable, '-B', '-m', 'tensorfold', 'serve', str(a.model), '--backend', 'cuda',
        '--host', '127.0.0.1', '--port', '8000', '--name', 'Qwen3.8-Flash-Next',
        '--parallel', '5', '--context', '262144', '--kv-dtype', 'int8', '--ple-on-ssd',
        '--mtp-drafts', '6', '--mtp-confidence', '.60', '--temperature', '1.0',
        '--top-p', '.95', '--top-k', '20', '--max-tokens', '32768', '--thinking',
        '--vision', '--vision-max-images', '50']
record = {'started_ns': time.time_ns(), 'source': verified, 'server_argv': argv,
          'scope': 'Complete upstream v0.6.1 plus its exact default recipe patch; original HTTP and numeric path; no C conversion',
          'transport': 'HTTP port8000 inside private test container', 'exit_code': 125, 'errors': [], 'checks': [], 'original_recipe_controls': 'tensorfold-v061-baseline-r2', 'profile': 'Original code thinking-off control and original heterogeneous suite; additional occupied-context long-answer workload, historical published prompt identity not claimed', 'original_code_control_thinking': False, 'occupied_context_thinking': 'server default on', 'external_cooling_intervals': True, 'requested_contexts': [8192,16384,32768,65536], 'requested_output_tokens': 2048}
server = None
fd = None
log = (OUT / 'server.log').open('xb')
try:
    server = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    fd = os.pidfd_open(server.pid)
    record['server_pid'] = server.pid
    save('qualification.json', record)
    start = time.monotonic()
    while time.monotonic() - start < 2400:
        if server.poll() is not None:
            raise RuntimeError('Original server exited during startup: ' + str(server.returncode))
        try:
            with urllib.request.urlopen(env['API_URL'] + '/health', timeout=2) as response:
                health = json.load(response)
            with urllib.request.urlopen(env['API_URL'] + '/v1/models', timeout=2) as response:
                models = json.load(response)
            if any(m['id'] == 'Qwen3.8-Flash-Next' for m in models.get('data', [])):
                save('ready.json', {'health': health, 'models': models, 'startup_s': time.monotonic()-start})
                break
        except (OSError, ValueError):
            pass
        time.sleep(1)
    else:
        raise RuntimeError('Original server did not become ready')
    # Full numerical requests, not health-only qualification. The benchmark
    # helper, template, engine, cache, drafting and sampler remain upstream.
    warm = bench.complete('Explain why the sky is blue in a few paragraphs.', 256, seed=1234,
                          return_token_ids=True, name='warmup')
    emit(dict(warm, stage='warmup', clients=1, trial=0))
    for trial in range(5):
        row=bench.complete('Write a Python quicksort with docstring and tests.',2048,temperature=0,seed=1234,
                           thinking=False,return_token_ids=True,name=f'original-code-visible-t{trial}')
        emit(dict(row,stage='original-code-thinking-off',clients=1,trial=trial,requested_output_tokens=2048))
        time.sleep(20)
    time.sleep(30)  # External idle interval, never counted as inference time.
    # Fresh random prose at the documented approximate context sizes. Physical
    # token counts and prefix hits are retained rather than assuming text length.
    for size in (8192, 16384, 32768, 65536):
        for trial in range(3):
            prompt = exact_prose(size, 2234 + size + trial*7919)
            row = bench.complete(prompt, 2048, seed=1234, return_token_ids=True,
                                 name=f'prefill-size{size}-t{trial}')
            emit(dict(row, stage='occupied-context-long-output', clients=1, trial=trial, requested_prose_size=size, idle_interval_s=30, requested_output_tokens=2048))
            if row['prompt_tokens'] != size:
                raise RuntimeError('Original HTTP rendered token count differs from expected physical context')
            time.sleep(30)  # Hold numerical/profile settings; cool between complete requests.
    record['checks'].append({'name':'long-output-profile','contexts':[8192,16384,32768,65536],'requested_output_tokens':2048})
    time.sleep(30)
    jobs=[dict(j,return_token_ids=True) for j in bench._default_suite(1,512,None)]
    started=time.perf_counter()
    rows=bench.concurrent(jobs)
    wall=time.perf_counter()-started
    for row in rows:
        emit(dict(row,stage='official-suite-c5',clients=5,trial=0,group_wall_s=wall,requested_output_tokens=512))
    record['checks'].append({'name':'unchanged-original-default-suite','seed':1,'clients':5,'requested_output_tokens':512})
    record['exit_code'] = 0
except BaseException as exc:
    record['errors'].append({'type': type(exc).__name__, 'message': str(exc)})
finally:
    if server:
        try:
            if server.poll() is None:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    server.wait(timeout=30)
            record['server_exit_code'] = server.returncode
            record['server_termination'] = 'Owned test server pidfd, after requests or retained failure; reference container unchanged'
        except BaseException as exc:
            record['errors'].append({'phase': 'retirement', 'type': type(exc).__name__, 'message': str(exc)})
            record['exit_code'] = 125
    if fd is not None:
        os.close(fd)
    log.close()
    record['ended_ns'] = time.time_ns()
    record['source_after'] = verified_sources()
    save('qualification.json', record)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
