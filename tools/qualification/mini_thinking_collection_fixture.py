# SPDX-License-Identifier: MIT
"""Synthetic retired collection for CPU reader tests; never GPU evidence."""
import copy
import hashlib
import json
from pathlib import Path

import mini_thinking_comparison as comparison

REAL_ROOT = comparison.R


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True)+'\n')


def make(base):
    directory = Path(base)/'evidence'/comparison.LABEL
    directory.mkdir(parents=True)
    root = directory/comparison.LABEL
    root.mkdir()
    remote = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/comparison.LABEL
    plan = comparison.read(REAL_ROOT/'evidence'/comparison.LABEL/'plan-draft.json')
    binary = Path(base)/'synthetic-server'
    binary.write_bytes(b'CPU fixture only; never an inference executable\n')
    plan['server_sha256'] = comparison.sha(binary)
    plan['local_inputs'] = {'synapse-lie-server':'synthetic-server'}
    plan['staged_sha256'] = {'synapse-lie-server':comparison.sha(binary)}
    for name in ('trial_result.py','make-summary.py'):
        source = REAL_ROOT/'evidence'/comparison.LABEL/name
        (directory/name).write_bytes(source.read_bytes())
    (root/'trial_result.py').write_bytes((directory/'trial_result.py').read_bytes())
    plan['staged_sha256']['trial_result.py'] = comparison.sha(root/'trial_result.py')
    benchmark = root/'q2/benchmark/terminal_bench.py'
    benchmark.parent.mkdir(parents=True)
    benchmark.write_text('# CPU source-custody fixture; never executed\n')
    plan['benchmark_source_manifest']['files'] = {'terminal_bench.py':comparison.sha(benchmark)}
    controls = dict(passed=True,GPU_used=False,source_sha256={'make-summary.py':comparison.sha(directory/'make-summary.py')})
    write(directory/'host-controls.json',controls)
    plan['local_validation'] = {'host-controls.json':comparison.sha(directory/'host-controls.json')}
    reference = copy.deepcopy(plan)
    reference['server_arguments'][reference['server_arguments'].index('--thinking')+1] = 'off'
    reference['inference_profile'] = reference['inference_profile'].replace('thinking-on','thinking-off')
    write(directory/'window-plan.json',plan)
    (root/'plan.json').write_bytes((directory/'window-plan.json').read_bytes())
    digest = comparison.sha(root/'plan.json')
    (directory/'window-plan.sha256').write_text(digest+'\n')
    controls_module = comparison.original.load('collection_outcome_fixture',REAL_ROOT/'tools/qualification/test-mini-executor-outcomes.py')
    before = controls_module.evidence()[0]
    before['scheduler'].update(reasoning_tokens=0,generated_tokens=0)
    before['scheduler']['executor'].update(mtp_drafted_tokens=0,mtp_accepted_tokens=0)
    before['throughput']['cached_tokens'] = 0
    after = copy.deepcopy(before)
    after['scheduler'].update(reasoning_tokens=2,generated_tokens=4)
    after['scheduler']['executor'].update(mtp_drafted_tokens=3,mtp_accepted_tokens=2,decode_started=4,decode_returned=4)
    after['throughput']['decode'].update(calls=4,tokens=16,duration_ns=200)
    after['diagnostics']['decode'].update(calls=4,tokens=16,duration_ns=200)
    phase_reader = comparison.original.load('fixture_phase_reader',directory/'make-summary.py')
    phases = phase_reader.phase_deltas(before,after)
    proof = dict(passed=True,actual_MTP_drafts=True,thinking_enabled=True,actual_reasoning_tokens=True)
    write(root/'q2/admission-proof.json',proof)
    write(root/'q2/admission-before.json',before)
    write(root/'q2/admission-after.json',after)
    reused = copy.deepcopy(after);reused['throughput']['cached_tokens'] = 2048
    write(root/'q2/prefix-probe-3-after.json',reused)
    session = dict(actual_exit_code=0,server_argv=[str(remote/'synapse-lie-server'),*plan['server_arguments']],
                   commands=[],task_results=[])
    entries = []
    for index,job in enumerate(plan['evaluation']['jobs']):
        raw = dict(task_name='terminal-bench/'+job['task'],started_at='2026-01-01T00:00:00+00:00',
                   finished_at='2026-01-01T00:01:00+00:00',verifier_result={'rewards':{'reward':1}},exception_info=None)
        path = root/'q2/benchmark/jobs'/job['job_name']/(job['task']+'__CPUfixture')/'result.json'
        write(path,raw)
        entry = dict(task=job['task'],passed=True,rewards={'reward':1},exception=None,
            original_receipt_sha256=comparison.sha(path),task_wall_seconds=60,command_wall_seconds=61,
            actual_runner_exit_code=0,reasoning_tokens=2,MTP={'mtp_drafted_tokens':3,'mtp_accepted_tokens':2},
            phase_deltas=copy.deepcopy(phases),PP_tps=phases['prefill']['tokens_per_second'],TG_tps=phases['decode']['tokens_per_second'])
        entries.append(entry)
        for suffix,value in (('before',before),('after',after)):
            write(root/'q2'/(job['task']+'-'+suffix+'.json'),value)
        native = dict(passed=True,exception_info=None)
        session['task_results'].append(dict(executor_outcome=comparison.original.retirement.classify(before,after,native)))
        session['commands'].append(dict(name='runner-'+str(index+1).zfill(2),actual_exit_code=0,wall_seconds=61))
    write(root/'q2/session.json',session)
    summary = dict(plan_sha256=digest,requested=19,completed=19,complete=True,original_operational_passed=True,
                   thinking='on',MTP='embedded',reward_one=19,exceptions=0,tasks=entries)
    write(directory/'task-summary.json',summary)
    write(root/'admission.json',dict(plan_sha256=digest,lease_policy='owner-waived-five-fds',
          masked_preflights_exit=[0,0],supervisor_pid=999991,supervisor_start_ticks=111))
    write(root/'independent-review.json',dict(plan_sha256=digest,passed=True,complete=True,attempted=19,requested=19,reward_one=19,exceptions=0))
    scans = [dict(kfd=[],groups={'999992':[]}),dict(kfd=[],groups={'999992':[]})]
    strong = dict(plan_sha256=digest,label=comparison.LABEL,passed=True,future_grant=False,
        independent_review_exit_code=0,commands=[dict(name='original-mini-core19',actual_exit_code=0)],
        container_closure=dict(owned_containers_remaining=[],query_actual_exit_code=0),
        owned_identities=[dict(pid=999992,start_ticks=112,process_group=999992)],scans=scans)
    strong['artifact_hashes'] = {str(p.relative_to(root)):comparison.sha(p)for p in root.rglob('*')if p.is_file()}
    strong['artifact_hashes']['synapse-lie-server'] = comparison.sha(binary)
    write(root/'strong-closure.json',strong)
    write(root/'release.json',dict(plan_sha256=digest,label=comparison.LABEL,passed=True,future_grant=False,
          lease_policy='owner-waived-five-fds',strong_closure_sha256=comparison.sha(root/'strong-closure.json')))
    external = dict(passed=True,release_sha256=comparison.sha(root/'release.json'),scans=scans,container_query_exit=0,
        owned_containers_remaining=[],ports_free={},model_metadata_unchanged=True,
        registry_tail=dict(event='window_release',label=comparison.LABEL,future_grant=False,owner='synapse-lie-root',
            receipt=str(remote/'release.json'),receipt_sha256=comparison.sha(root/'release.json'),
            strong_closure_sha256=comparison.sha(root/'strong-closure.json'),boot_id=plan['boot_id']))
    write(root/'external-check.json',external)
    write(root/'external-check-exit.json',dict(actual_exit_code=0))
    (root/'external-check.stderr').write_bytes(b'')
    write(directory/'collection-verification.json',dict(plan_sha256=digest,passed=True,inventory_verified=True,external_passed=True,
        original_operational_passed=True,original_review_passed=True,strong_sha256=comparison.sha(root/'strong-closure.json'),
        release_sha256=comparison.sha(root/'release.json'),artifact_hashes_verified=len(strong['artifact_hashes'])))
    write(directory/'automatic-result.json',dict(plan_sha256=digest,actual_exit_code=0,requested=19,completed=19,future_grant=False))
    return directory,root,reference


def reseal_synthetic(directory, root):
    """Rehash a changed CPU fixture so semantic refusals cannot rely on stale SHA."""
    strong = comparison.read(root/'strong-closure.json')
    for name in strong['artifact_hashes']:
        path = directory.parent.parent/'synthetic-server' if name == 'synapse-lie-server' else root/name
        strong['artifact_hashes'][name] = comparison.sha(path)
    write(root/'strong-closure.json',strong)
    release = comparison.read(root/'release.json')
    release['strong_closure_sha256'] = comparison.sha(root/'strong-closure.json')
    write(root/'release.json',release)
    external = comparison.read(root/'external-check.json')
    external['release_sha256'] = comparison.sha(root/'release.json')
    external['registry_tail']['receipt_sha256'] = external['release_sha256']
    external['registry_tail']['strong_closure_sha256'] = release['strong_closure_sha256']
    write(root/'external-check.json',external)
    verified = comparison.read(directory/'collection-verification.json')
    verified['strong_sha256'] = release['strong_closure_sha256']
    verified['release_sha256'] = external['release_sha256']
    write(directory/'collection-verification.json',verified)
