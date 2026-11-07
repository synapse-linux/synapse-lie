# SPDX-License-Identifier: MIT
"""Compare native metadata with pinned client fallback literals; export no text."""
import ast
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import re

root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r871')
raw = (root / 'plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
p = json.loads(raw)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == p['boot_id']
source = Path(p['harbor_original_source_root']) / 'agents/terminus_2/terminus_2.py'
bits = source.read_bytes()
assert hashlib.sha256(bits).hexdigest() == p['harbor_original_sources']['agents/terminus_2/terminus_2.py']
method, = [x for x in ast.walk(ast.parse(bits)) if isinstance(x, ast.AsyncFunctionDef) and x.name == '_query_llm']
literals = set()
for node in ast.walk(method):
    if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Call): continue
    call = node.value
    if not isinstance(call.func, ast.Name) or call.func.id != 'LLMResponse': continue
    for keyword in call.keywords:
        if keyword.arg == 'content' and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            literals.add(keyword.value.value)
assert 0 < len(literals) <= 8
session = json.loads((root / 'q2/session.json').read_bytes())
command, = [x for x in session['commands'] if x['name'] == 'runner-02']
assert type(command.get('actual_exit_code')) is int
job = p['evaluation']['jobs'][1]; assert job['task'] == 'fix-ocaml-gc'
trial, = [x for x in (root / 'q2/benchmark/jobs' / job['job_name']).glob('*__*') if x.is_dir()]
directory = trial / 'agent'
assert sorted(x.name for x in directory.glob('trajectory*.json') if
    re.fullmatch(r'trajectory(?:\.cont-[1-9][0-9]*)?\.json', x.name)) == ['trajectory.json']
file = directory / 'trajectory.json'
assert file.is_file() and not file.is_symlink() and file.stat().st_size <= 4 * 1024**2
raw = file.read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'da1e65462e8f2760138adfdfbb97b51c4d3cf46610636b67ac9a3779cfafddf7'
value = json.loads(raw); assert value.get('continued_trajectory_ref') is None
counts = Counter(); matches = Counter()
for step in value['steps']:
    if step.get('source') != 'agent' or step.get('is_copied_context'): continue
    counts['agent_turns'] += 1
    metrics = step.get('metrics') or {}
    zero = metrics.get('prompt_tokens') == metrics.get('completion_tokens') == 0
    matching = step.get('message') in literals
    parse = any((x.get('content') or '').startswith('Previous response had parsing errors:')
        for x in (step.get('observation') or {}).get('results', []))
    counts['zero_usage'] += zero; counts['parse_error'] += parse
    counts['source_literal_match'] += matching
    counts['zero_usage_and_source_literal_match'] += zero and matching
    counts['parse_error_and_source_literal_match'] += parse and matching
    counts['parse_error_and_zero_usage_and_source_literal_match'] += parse and zero and matching
    counts['parse_error_without_source_literal_match'] += parse and not matching
    if matching: matches[hashlib.sha256(step['message'].encode()).hexdigest()] += 1
print(json.dumps(dict(schema='lie.Mini-source-literal-fallback-metadata.v1',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), task=job['task'],
    native_runner_actual_exit_code=command['actual_exit_code'], final_trajectory_sha256=hashlib.sha256(raw).hexdigest(),
    original_client_source_sha256=hashlib.sha256(bits).hexdigest(), source_literal_count=len(literals),
    source_literal_metadata=sorted([dict(sha256=hashlib.sha256(x.encode()).hexdigest(), bytes=len(x.encode())) for x in literals], key=lambda x:x['sha256']),
    counts=dict(counts), matched_literal_hash_counts=dict(matches),
    rejected_request_physical_count_known=False, MTP_kernel_cause_proven=False,
    new_model_or_GPU_work=False, raw_text_exported=False, read_only=True)))
