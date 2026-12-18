# SPDX-License-Identifier: MIT
"""Standalone when appended to walk/timeline.py and dual/decision.py."""
import hashlib
import json
from pathlib import Path
import sys

if __name__ != '__main__':
    from decision import decisions
    from walk.timeline import audit, records, timeline, check_preparation

ORDER = ['base-a','probe-a','select-a','select-b','probe-b','base-b']


def load(path):
    return json.loads(path.read_bytes())


def inspect_case(name, plan, tokens, rows, lines):
    model,mode,policy,tag = name.split('-')
    audit((model,mode)==('q4','ar') and policy+'-'+tag in ORDER, 'name')
    audit([r['event'] for r in rows] == ['identity','core_ready'] +
          ['input','job','sample','walk_point']*4 + ['kernel_dispatch','complete'] and
          rows[-1]['exit_code']==0 and rows[-2]['kernel_plan']['host_dispatch_observed'], 'events')
    expected = dict(suite='corpus-walk-core',measurement_contract='core-corpus-walk-v2',
                    ctx_start=2048,ctx_max=8192,step_incr=2048,frontier_count=4,
                    context_capacity=262273,rope_scaling='yarn2',users=1,mode='ar',
                    prefill_chunk=2048,output_limit=128,warmups=0,repetitions=1,
                    eos_policy='ignore',cache_policy='off',prefix_cache_bytes=0,
                    live_session_cache=False,build_id=plan['assets']['bench']['identity']['build_id'])
    audit(all(rows[0].get(k)==v for k,v in expected.items()),'benchmark')
    jobs = rows[3:18:4]
    for i,j in enumerate(jobs):
        walk = rows[5+i*4]
        audit(rows[2+i*4]['physical_ids']==tokens[:2048*(i+1)] and j['prompt_tokens']==2048*(i+1)
              and j['cached_tokens']==2048*i and j['prefill_tokens']==2048 and j['prefill_calls']==1
              and j['checkpoint_replayed_tokens']==walk['replayed_tokens']==0
              and walk['restore_method']==('snapshot' if i else 'none')
              and j['output_tokens']==j['decode_calls']==len(j['output_ids'])==128
              and j['finish']=='length' and j['mtp_drafted_tokens']==j['mtp_accepted_tokens']==0
              and j['checkpoint_prefill_ns']==walk['prefill_ns']>0
              and j['checkpoint_decode_ns']==walk['decode_ns']>0, 'workload')
    output = json.dumps([j['output_ids'] for j in jobs],separators=(',',':')).encode()
    audit(hashlib.sha256(output).hexdigest()==plan['expected_output_sha256']['ar'],'output')
    view, steps = timeline(lines,jobs)
    check_preparation(steps,[s['preparation'] for s in rows[4:18:4]])
    alt = plan['alternate']
    orig = plan['model_assets']['qwen_q4']['stat']
    audit(view==[orig['device'],orig['inode'],alt['offset'],alt['length']],'primary')
    storage = [v for v in lines if v.startswith('LIE_QWEN_ROW_STORAGE ')]
    audit(storage==['LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 '
                    'verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0'],'backing')
    pp = [s['prefill'] for s in steps]
    audit(all(p['primary']+p['alternate']==p['reads'] for p in pp),'PP actual reads')
    tickets = {c['ticket']['g']:c['ticket'] for s in steps for c in s['calls']}
    audit(len(tickets)==512 and all(t['rows']==16 for t in tickets.values()),'decode')
    counters = list(records(lines,'G01_PP_STORAGE',3))
    audit(counters==[[sum(p[k] for p in pp) for k in ('primary','alternate')] +
                     [sum(t['jobs'] for t in tickets.values())]],'PP and demand coverage')
    traces = decisions(lines,policy,tickets)
    result = []
    for step,job in zip(steps,jobs,strict=True):
        calls = step['calls']
        audit(all(c['reserved']==1 and c['skipped']==0 and c['timed']==(2 if i else 0)
                  and c['streams']==int(i>0) for i,c in enumerate(calls)), 'graph coverage')
        group = [traces[c['ticket']['g']] for c in calls]
        point = {k:sum(d[k] for d in group) for k in group[0]}
        p = step['prefill']
        point.update(frontier=job['prompt_tokens'],pp=job['checkpoint_prefill_ns'],
                     tg=job['checkpoint_decode_ns'],pp_exposed=p['exposed'],
                     pp_reads=p['reads'],pp_alternate=p['alternate'],
                     reader=sum(c['reader'] for c in calls),peak=max(c['reader'] for c in calls),
                     graph=sum(c['graph'] for c in calls[1:]))
        result.append(point)
    return result


def review(root, digest):
    raw = (root/'plan.json').read_bytes()
    audit(hashlib.sha256(raw).hexdigest()==digest,'plan')
    plan = json.loads(raw)
    raw = (root/'tokens.json').read_bytes()
    tokens = json.loads(raw)
    audit(hashlib.sha256(raw).hexdigest()==plan['tokens_sha256'] and len(tokens)==8192,'input')
    audit([w['name'] for w in plan['work']]==['preflight-bench']+['q4-ar-'+t for t in ORDER],'order')
    cases = {}
    for w in plan['work']:
        name = w['name']
        status = load(root/(name+'-exit.json'))
        audit(status['actual_exit_code']==0 and status['error'] is None
              and status['peak_cpu_mc']<=plan['cpu_limit_mc'], name)
        if name=='preflight-bench':
            continue
        cmd = load(root/(name+'-command.json'))
        audit(cmd['argv']==w['argv'] and cmd['env']==dict(w['env'],PATH='/usr/bin:/bin',
              LANG='C',LC_ALL='C',LD_LIBRARY_PATH='/opt/rocm/lib'), 'effective command')
        rows = list(map(json.loads,(root/(name+'.jsonl')).read_text().splitlines()))
        lines = (root/(name+'.stderr')).read_text().splitlines()
        cases[name] = inspect_case(name,plan,tokens,rows,lines)
    return dict(plan_sha256=digest,generated_ids=3072,streams=24,cases=cases)


if __name__ == '__main__':
    result = review(Path(sys.argv[1]),sys.argv[2])
    raw = json.dumps(result,sort_keys=True,indent=2)+'\n'
    if sys.argv[3:]==['--stdout']:
        sys.stdout.write(raw)
    else:
        with (Path(sys.argv[1])/'matched-comparison.json').open('x') as out:
            out.write(raw)
