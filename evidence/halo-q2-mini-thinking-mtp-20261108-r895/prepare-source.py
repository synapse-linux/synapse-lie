# SPDX-License-Identifier: MIT
"""Prepare one original thinking-ON Mini after the complete OFF campaign."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
OFF = H.parent / 'halo-q2-mini-nothink-mtp-20261108-r893'
FIRST = H.parent / 'halo-q2-mini-nothink-mtp-20261108-r891'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


assert not (H / 'plan-draft.json').exists()
old = read(OFF / 'window-plan.json')
first = read(FIRST / 'window-plan.json')
assert sha(OFF / 'window-plan.json') == '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
assert old['server_sha256'] == first['server_sha256']
same = ['common.py', 'external-check.py', 'q2_process.py', 'trial_result.py',
        'executor_outcomes.py', 'launch-window.py', 'read-status.py', 'collect.py',
        'artifact.py', 'normal-build-binding.json']
for name in same:
    (H / name).write_bytes((OFF / name).read_bytes())

session = (OFF / 'session.py').read_text()
session = replace(session,
    "    assert not choice['message'].get('reasoning_content'),'Unexpected thinking response'",
    "    assert choice['message'].get('reasoning_content','').strip(),'No actual thinking response'")
session = replace(session,
    "    assert after['scheduler']['reasoning_tokens']==before['scheduler']['reasoning_tokens'],'Thinking was enabled'",
    "    assert after['scheduler']['reasoning_tokens']>before['scheduler']['reasoning_tokens'],'No actual reasoning tokens'")
session = replace(session,
    "        assert content.get('content','').strip()and not content.get('reasoning_content')",
    "        assert content.get('content','').strip()and content.get('reasoning_content','').strip()")
session = replace(session,
    "        assert after['scheduler']['reasoning_tokens']==before['scheduler']['reasoning_tokens']",
    "        assert after['scheduler']['reasoning_tokens']>reuse_before['scheduler']['reasoning_tokens']")
session = replace(session, '        thinking_disabled=True,quality_gate=False,',
    '        thinking_enabled=True,actual_reasoning_tokens=True,quality_gate=False,')
session = replace(session,
    "        assert value['diagnostics']['reasoning_tokens']==0,'Thinking changed during task'",
    "        assert value['diagnostics']['reasoning_tokens']>=0,'Invalid reasoning counter'\n"
    "        if value['diagnostics']['generated_tokens']:\n"
    "            assert value['diagnostics']['reasoning_tokens']>0,'Thinking not observed in an exercised task'")
(H / 'session.py').write_text(session)

review = (OFF / 'review.py').read_text()
review = replace(review, "{'--thinking':'off'", "{'--thinking':'on'")
review = replace(review,
    "    assert proof['passed'] and proof['actual_MTP_drafts'] and proof['thinking_disabled']",
    "    assert proof['passed'] and proof['actual_MTP_drafts'] and proof['thinking_enabled'] and proof['actual_reasoning_tokens']")
review = replace(review, "        assert audit['reasoning_tokens']==0",
    "        assert type(audit['reasoning_tokens'])is int and audit['reasoning_tokens']>=0\n"
    "        if audit['generated_tokens']:\n"
    "            assert audit['reasoning_tokens']>0,'Thinking not observed in an exercised original task'")
review = replace(review,
    "            mtp_drafted_tokens=audit['mtp']['mtp_drafted_tokens'],",
    "            reasoning_tokens=audit['reasoning_tokens'],\n"
    "            mtp_drafted_tokens=audit['mtp']['mtp_drafted_tokens'],")
review = replace(review, 'len(tasks)==18 and len(session[\'task_results\'])==18',
    'len(tasks)==19 and len(session[\'task_results\'])==19')
review = replace(review, 'attempted=18,requested=18', 'attempted=19,requested=19')
(H / 'review.py').write_text(review)

runner = (FIRST / 'window-runner.py').read_text()
runner = replace(runner, "p['schema'] != 'synapse-lie.mini-nothink-mtp.v1'",
    "p['schema'] != 'synapse-lie.mini-thinking-mtp.v1'")
runner = replace(runner, "p['label'].startswith('halo-q2-mini-nothink-mtp-')",
    "p['label'].startswith('halo-q2-mini-thinking-mtp-')")
runner = replace(runner, 'lie-q2-mini-mtp-r891-', 'lie-q2-mini-thinking-mtp-r895-')
runner = replace(runner, '    return root\n\n\ndef copy_original_mini',
    "    args=p['server_arguments']\n"
    "    for flag,value in {'--thinking':'on','--prefill-chunk':'2048','--context':'262144',\n"
    "                       '--max-active':'1','--kv-cache-ram-mb':'auto','--kv-live-session-cache':'on'}.items():\n"
    "        if args.count(flag)!=1 or args[args.index(flag)+1]!=value:\n"
    "            raise ValueError('Thinking comparison geometry differs: '+flag)\n"
    "    if args.count('--mtp')!=1 or '--model-mtp'in args:\n"
    "        raise ValueError('Embedded MTP differs')\n"
    "    probe=p['admission_request']\n"
    "    if probe['chat_template_kwargs']['enable_thinking']is not True or probe['max_tokens']!=512:\n"
    "        raise ValueError('Actual thinking admission probe differs')\n"
    "    return root\n\n\ndef copy_original_mini")
(H / 'window-runner.py').write_text(runner)
functions = lambda s: {n.name: ast.dump(n) for n in ast.parse(s).body if isinstance(n, ast.FunctionDef)}
a, b = functions((FIRST / 'window-runner.py').read_text()), functions(runner)
assert a.keys() == b.keys() and {n for n in a if a[n] != b[n]} == {'validate'}

summary = (OFF / 'make-summary.py').read_text()
summary = replace(summary, 'len(tasks)+len(missing)==18', 'len(tasks)+len(missing)==19')
summary = replace(summary, 'requested=18,', 'requested=19,')
summary = summary.replace('len(tasks)==18', 'len(tasks)==19')
summary = replace(summary, "thinking='off'", "thinking='on'")
(H / 'make-summary.py').write_text(summary)

p = read(OFF / 'window-plan.json')
for key in ('local_validation', 'continuation'):
    p.pop(key, None)
p['schema'] = 'synapse-lie.mini-thinking-mtp.v1'
p['label'] = H.name
p['server_arguments'][p['server_arguments'].index('--thinking') + 1] = 'on'
p['admission_request']['chat_template_kwargs']['enable_thinking'] = True
p['admission_request']['max_tokens'] = 512
p['inference_profile'] = p['inference_profile'].replace('thinking-off', 'thinking-on')
p['evaluation']['jobs'] = read(FIRST / 'window-plan.json')['evaluation']['jobs']
for index, job in enumerate(p['evaluation']['jobs']):
    job['job_name'] = 'lie-q2-mini-thinking-mtp-r895-' + str(index + 1).zfill(2) + '-' + job['task']
p['evaluation']['selected_tasks'] = [j['task'] for j in p['evaluation']['jobs']]
p['evaluation']['tasks_per_model'] = 19
p['evaluation']['diagnostic_subset_not_full_score'] = False
p['evaluation']['thinking_mode'] = 'on'
p['scope'] = ('Owner-requested original Mini thinking comparison: all19 original Core-19 tasks in original order, '
    'C1/one attempt, thinking ON and embedded MTP ON. Same saved R886 server/model, original Mini/Harbor '
    'prompts/sampling/verifiers/history/timeouts, context256K/Yarn2/chunk2048/output16384/KVauto/liveON/ds4. '
    'Only thinking mode changes for scored requests. Unscored admission/prefix probes also enable thinking '
    'and use output512 to verify positive reasoning and MTP drafts. Wait for complete verified R891+R893 '
    'retirement/collection and fresh live gates before freeze/stage; preserve all previous native failures. '
    'Strict original executor-outcome policy retained. Owned strong closure/release/external checks; '
    'owner-waived FD/port lists remain empty. No build/install/tuning/harness patch or future grant.')
p['owner_direction'] = p['scope']
p['thinking_comparison'] = dict(reference_first_label=FIRST.name, reference_first_plan_sha256=sha(FIRST/'window-plan.json'),
    reference_tail_label=OFF.name, reference_tail_plan_sha256=sha(OFF/'window-plan.json'),
    reference_process_scopes=2, original_first_timeout_preserved=True, same_server_binary=True,
    scored_change='thinking OFF to ON only; embedded MTP remains ON', unscored_probe_max_output_tokens=512,
    primary_endpoints=['original per-task verdict','exception category','cross-turn repetitions','native task wall seconds'],
    performance_comparison_not_fixed_PP2048_benchmark=True, quality_improvement_unproven=True)
for name in p['local_inputs']:
    if name != 'synapse-lie-server':
        p['local_inputs'][name] = str((H/name).relative_to(R))
    p['staged_sha256'][name] = sha(R/p['local_inputs'][name])
p['runner_source_sha256'] = sha(H/'window-runner.py')
assert p['server_sha256'] == sha(R/p['local_inputs']['synapse-lie-server'])
(H/'plan-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
record=dict(passed=True, GPU_used=False, admitted=False, remote_stage=False, original_harness_pins_identical=True,
    unchanged_helpers=same, unchanged_helper_sha256={n:sha(H/n)for n in same}, server_sha256=p['server_sha256'],
    normal_build_binding_sha256=sha(H/'normal-build-binding.json'), original_failure_preserved=True,
    scoped_runner_functions_changed=['validate'], source_sha256={n:sha(H/n)for n in same}, future_grant=False)
(H/'preparation.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,original_tasks=19,thinking='on',MTP='embedded',same_saved_binary=True,
 unscored_probe_output_limit=512,scored_output_limit=16384,admitted=False,GPU_used=False)))
