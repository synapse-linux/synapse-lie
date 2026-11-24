# SPDX-License-Identifier: MIT
"""Classify finished failed-response sizes/tags; never export interaction text."""
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path


def shape(text):
    return dict(utf8_bytes=len(text.encode()), empty=text == '',
                whitespace_only=bool(text) and not text.strip(),
                open_brace='{' in text, close_brace='}' in text,
                fenced_JSON='```json' in text.casefold(),
                reasoning_tag=any(t in text for t in ['<think>', '</think>']),
                turn_delimiter=any(t in text for t in ['<|im_start|>', '<|im_end|>', '<|endoftext|>']),
                nonwhitespace_ASCII_control=any(ord(c) < 32 and c not in '\r\n\t' for c in text))


assert shape('')['empty'] and not shape('')['whitespace_only']
assert shape(' \n\t')['whitespace_only'] and not shape(' \n\t')['nonwhitespace_ASCII_control']
assert shape('\x00')['nonwhitespace_ASCII_control']
assert shape('{}')['open_brace'] and shape('{}')['close_brace']
assert shape('```json\n{}\n```')['fenced_JSON']
assert shape('<think></think>')['reasoning_tag']
assert shape('<|im_end|>')['turn_delimiter']
root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r867')
sha = lambda bits: hashlib.sha256(bits).hexdigest()
plan_bits = (root / 'plan.json').read_bytes()
assert sha(plan_bits) == '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
plan = json.loads(plan_bits)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == plan['boot_id']
job = plan['evaluation']['jobs'][0]
assert job['task'] == 'break-filter-js-from-html'
trials = [p for p in (root / 'q2/benchmark/jobs' / job['job_name']).glob('*__*') if p.is_dir()]
assert len(trials) == 1 and not trials[0].is_symlink()
receipt = (trials[0] / 'result.json').read_bytes()
assert sha(receipt) == 'a843f89ea58c91d915ae7f8acd1c9c4e8426ad93835338847d2b8c6ea9e61f61'
assert json.loads(receipt)['finished_at']
path = trials[0] / 'agent/trajectory.json'
assert not path.is_symlink() and path.stat().st_size <= 4 * 1024**2
bits = path.read_bytes()
assert sha(bits) == '7768dbc26737e88f1ca34cf17125dd471fd2257e7ec86a8bc1ff45a41ca5ab12'
value = json.loads(bits)
assert not value.get('continued_trajectory_ref')
counts, sizes, repeats, shapes = Counter(), Counter(), Counter(), {}
for step in value['steps']:
    if step.get('source') != 'agent' or step.get('is_copied_context'):
        continue
    feedback = [r.get('content') or '' for r in (step.get('observation') or {}).get('results', [])]
    if not any(x.startswith('Previous response had parsing errors:') for x in feedback):
        continue
    text = step['message']
    assert isinstance(text, str) and len(text.encode()) < 1024**2
    row = shape(text)
    sizes[row['utf8_bytes']] += 1
    for key, flag in row.items():
        if key != 'utf8_bytes':
            counts[key] += int(flag)
    digest = sha(text.encode())
    repeats[digest] += 1
    shapes[digest] = row
assert sum(sizes.values()) == 417 and len(repeats) == 18 and max(repeats.values()) == 355
dominant = max(repeats, key=repeats.get)
all_tokens = Counter()
dominant_tokens = Counter()
all_prompts = []
dominant_prompts = []
unknown_tokens = 0
for step in value['steps']:
    if step.get('source') != 'agent' or step.get('is_copied_context'):
        continue
    feedback = [r.get('content') or '' for r in (step.get('observation') or {}).get('results', [])]
    if not any(x.startswith('Previous response had parsing errors:') for x in feedback):
        continue
    metrics = step.get('metrics') or {}
    completion = metrics.get('completion_tokens')
    prompt = metrics.get('prompt_tokens')
    for number in [completion, prompt]:
        assert number is None or type(number) is int and 0 <= number <= 10000000
    is_dominant = sha(step['message'].encode()) == dominant
    if completion is None:
        unknown_tokens += 1
    else:
        all_tokens[completion] += 1
        if is_dominant:
            dominant_tokens[completion] += 1
    if prompt is not None:
        all_prompts.append(prompt)
        if is_dominant:
            dominant_prompts.append(prompt)
assert sum(all_tokens.values()) + unknown_tokens == 417
bounds = lambda a: dict(count=len(a), minimum=min(a) if a else None, maximum=max(a) if a else None)
print(json.dumps(dict(schema='lie.terminal-failed-response-token-metadata.v1',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    plan_sha256=sha(plan_bits), trajectory_sha256=sha(bits), failed_turns=417,
    completion_token_histogram=dict(all_tokens), missing_completion_metrics=unknown_tokens,
    dominant_identical_response_count=repeats[dominant], dominant_completion_token_histogram=dict(dominant_tokens),
    prompt_token_bounds=bounds(all_prompts), dominant_prompt_token_bounds=bounds(dominant_prompts),
    original_ATIF_metrics=True, finish_reason_available_from_these_fields=False,
    raw_response_transferred=False, raw_command_transferred=False, raw_feedback_transferred=False,
    original_harness_changed=False, new_model_request=False, GPU_used=False, future_grant=False)))
