# SPDX-License-Identifier: MIT
"""Independent walk review. Distinguish invalid execution from a valid negative result."""
import re
import hashlib
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_bytes())


def extract(path,tokens,mode,revision,limit):
    entries=[json.loads(line) for line in path.read_text().splitlines()]
    def events(kind):
        return [r for r in entries if r['event']==kind]
    identity,=events('identity')
    match=dict(build_id=revision,suite='corpus-walk-core',measurement_contract='core-corpus-walk-v2',
        ctx_start=2048,ctx_max=20480,step_incr=2048,frontier_count=10,
        context_capacity=262273,rope_scaling='yarn2',users=1,mode=mode,prefill_chunk=2048,
        input_kind='physical-tokens',output_limit=limit,warmups=0,repetitions=1,
        eos_policy='ignore',cache_policy='off',prefix_cache_bytes=0,live_session_cache=False,
        temporary_checkpoint_policy='snapshot-auto')
    assert all(identity.get(k)==v for k,v in match.items()),path
    assert entries[-1]['event']=='complete' and entries[-1]['exit_code']==0
    results=[]
    for i,(inp,job,point) in enumerate(zip(events('input'),events('job'),events('walk_point'),strict=True)):
        n=2048*(i+1)
        assert point['point']==i and inp['physical_ids']==tokens[:n]
        assert point['prompt_tokens']==job['prompt_tokens']==n
        assert point['prefill_tokens']==job['prefill_tokens']==2048 and job['prefill_calls']==1
        assert point['output_tokens']==job['output_tokens']==len(job['output_ids'])==limit
        assert job['finish']=='length' and not job['warmup']
        assert job['live_cached_tokens']==job['ssd_cached_tokens']==0
        assert point['cached_tokens']==n-2048 and point['restore_method']==('snapshot' if i else 'none')
        assert point['replayed_tokens']==job['checkpoint_replayed_tokens']==0
        assert point['prefill_scope']=='core_sync_elapsed'
        for phase in ('prefill','decode'):
            assert 0<point[phase+'_ns']==job['checkpoint_'+phase+'_ns']
        obs=dict(snapshot=point['snapshot_payload_bytes'],ids=job['output_ids'],counts=[job[f] for f in ('mtp_drafted_tokens','mtp_accepted_tokens','decode_calls')])
        if limit==128:
            obs.update(pp=2048e9/point['prefill_ns'],tg=128e9/point['decode_ns'])
        results.append(obs)
    assert len(results)==10
    return results


def sessions(lines, mode, enabled):
    """Match growth and retirement in order, even when a session never grows."""
    records = [line for line in lines if line.startswith(("G01_CONTEXT", "G01_GROW"))]
    if not enabled:
        assert not records
        return []
    layers = 13 if mode == "mtp" else 12
    first = layers * 2560 * 16384
    expected = layers * (2048 * 262273 + 512 * 524288)
    rows = []
    pos = 0
    last = 0
    for i in range(1, 11):
        depth = i * 2048
        growth = None
        if depth >= 12288:
            match = re.fullmatch(r"G01_GROW previous=(\d+) end=(\d+) segments=2 added=(\d+) start=(\d+) stop=(\d+)", records[pos])
            assert match, (depth, records[pos])
            pos += 1
            prev, end, added, start, stop = map(int, match.groups())
            assert last < start < stop and added == first
            if depth == 12288:
                assert prev == depth and depth < end <= depth + (8 if mode == "mtp" else 1)
                phase = "decode"
            elif depth == 14336:
                assert prev == 12288 and end == depth
                phase = "prefill"
            else:
                assert prev == 0 and end == depth - 2048
                phase = "restore"
            last = stop
            growth = dict(phase=phase, previous=prev, end=end, added=added, ns=stop-start)
        match = re.fullmatch(r"G01_CONTEXT arrays=(\d+) logical=(\d+) first=(\d+) high=(\d+) segments=(\d+)", records[pos])
        assert match, (depth, records[pos])
        pos += 1
        arrays, logical, initial, high, segments = map(int, match.groups())
        assert (arrays, logical, initial) == (3*layers, expected, first)
        assert 128 <= high-depth <= (136 if mode == "mtp" else 128)
        assert segments == (2 if growth else 1)
        rows.append(dict(depth=depth, high=high, mapped=segments*initial, growth=growth))
    assert pos == len(records)
    return rows


def review(root,digest):
    assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==digest
    p=load(root/'plan.json')
    assert hashlib.sha256((root/'tokens.json').read_bytes()).hexdigest()==p['tokens_sha256']
    tokens=load(root/'tokens.json')
    assert len(tokens)==20480
    runs={}
    asset=p['assets']['bench']
    for step in p['work']:
        key=step['name']
        status=load(root/(key+'-exit.json'))
        command=load(root/(key+'-command.json'))
        assert command['argv']==step['argv'] and command['env']==dict(PATH='/usr/bin:/bin',LANG='C',LC_ALL='C',LD_LIBRARY_PATH='/opt/rocm/lib',**step['env'])
        assert status['actual_exit_code']==0 and status['error'] is None and status['peak_cpu_mc']<=p['cpu_limit_mc']
        if key=='preflight-bench':
            assert load(root/(key+'.stdout'))==asset['identity']
            continue
        _,_,mode,arm,_=key.split('-')
        assert asset['path']==step['argv'][0] and ('--mtp' in step['argv'])==(mode=='mtp')
        assert step['env'].get('LIE_DIAG_Q4_CONTEXT_PAGES')==('1' if arm=='pages' else None) and 'LIE_DIAG_F32_LONG_QUAD' not in step['env']
        result=extract(root/(key+'.jsonl'),tokens,mode,asset['identity']['build_id'],128)
        lines=(root/(key+'.stderr')).read_text().splitlines()
        def records(tag):
            return [json.loads(v.split(' ',1)[1]) for v in lines if v.startswith(tag+' ')]
        owner = sessions(lines, mode, arm == 'pages')
        pages=records('G01_PREFILL_PAGES')
        tickets=records('G01_WALK')
        gaps=[i for i,t in enumerate(tickets) if t[1]==32768]
        tg=records('G01_TG')
        assert len(gaps)==len(pages)==10 and gaps[0]==0
        assert len(tg)==len(records('G01_GRAPH'))==sum(r['counts'][2] for r in result)
        assert not records('G01_PP_STORAGE')
        for i,r in enumerate(result):
            assert r.pop('ids') == p['archived_outputs'][i], (key, i, 'output IDs')
            assert r['counts'] == p['expected_counts']['q4-'+mode][i], (key, i, 'draft counts')
            k=gaps[i]
            ticket=tickets[k]
            g,begin,end,pn,missing,sig,blocks,batches=pages[i]
            assert g==ticket[0]==k+1 and ticket[4]<=begin<=end<=ticket[5]<=ticket[6]
            assert 0<=missing<=pn and batches==(ticket[2]+7)//8 and ticket[-2:]==[0,0]
            assert ticket[2]+ticket[3]==32768 and ticket[9]<=ticket[2]
            if i==0:assert pn==34002 and ticket[2]==32055
            r.update(owner=owner[i] if owner else None,pages=pn,missing=missing,blocks=blocks,survey_ns=end-begin,signature=sig,
                     wait_ns=max(0,ticket[5]-ticket[7]) if ticket[7] else 0)
        runs[key]=result
    assert len(runs)==8 and all(len({r[i]['signature'] for r in runs.values()})==1 for i in range(10))
    for mode in ('ar', 'mtp'):
        group = [v for k, v in runs.items() if k.startswith('timing-q4-'+mode+'-')]
        assert len(group) == 4
        for points in zip(*group, strict=True):
            assert len({point['snapshot'] for point in points}) == 1
    return dict(plan_sha256=digest,exact=True,runs=runs)

if __name__=='__main__':
    if not __debug__:
        sys.exit('Requires active review assertions')
    print(json.dumps(review(Path(sys.argv[1]),sys.argv[2]),indent=2,sort_keys=True))
