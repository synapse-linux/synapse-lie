#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay cold disconnect, cohort saturation and C1 return on one HTTP process."""
import hashlib
import json
from pathlib import Path
import re
import sys


def trace(lines, *, decode_cancel=None):
    """Validate ownership and dispatch ordering before interpreting any elapsed times."""
    *events, footer = map(json.loads, lines)
    assert footer == dict(finished=True, mode=2, records=len(events), dropped=0, pending=0, exact=1)
    admitted, acquired, retired, releases, starts, ends, decodes = [], [], {}, {}, {}, {}, []
    owner = pending = None
    clock = 0
    for i, event in enumerate(events, 1):
        assert event['clock_valid'] and event['serial'] == i and event['ns'] >= clock
        clock = event['ns']
        kind, rows, status = event['kind'], event['rows'], event['status']
        ids = tuple(row[0] for row in rows)
        job = ids[0]
        assert len(set(ids)) == len(ids) <= 8
        assert status in (0, 4)
        if kind == 'admitted':
            assert len(ids) == 1 and job not in admitted and status == 0
            admitted.append(job)
        assert all(j in admitted and j not in retired for j in ids)
        if kind == 'cold_acquired':
            assert len(ids) == 1 and owner is pending is None and job not in acquired
            owner = job
            acquired.append(job)
            starts[job], ends[job] = [], []
        elif kind == 'prefill_begin':
            assert ids == (owner,) and pending is None
            assert rows[0][1] == sum(e['rows'][0][2] for e in ends[job])
            starts[job].append(event)
            pending = ('prefill', ids)
        elif kind == 'prefill_end':
            assert ids == (owner,) and pending == ('prefill', ids)
            ends[job].append(event)
            pending = None
        elif kind == 'cold_released':
            assert ids == (owner,) and pending is None and ends[job]
            assert status == ends[job][-1]['status']
            releases[job] = event
            owner = None
        elif kind == 'decode_begin':
            assert owner is pending is None and all(j in releases and not releases[j]['status'] for j in ids)
            pending = ('decode', ids)
            decodes.append((i, ids))
        elif kind == 'decode_end':
            assert pending == ('decode', ids) and owner is None and status == 0
            pending = None
        elif kind == 'retired':
            assert job in releases and len(ids) == 1
            if job == decode_cancel:
                assert status == 4 and releases[job]['status'] == 0 and pending is None
                assert any(job in batch for _, batch in decodes)
            else:
                assert status == releases[job]['status']
            retired[job] = event
        else:
            assert kind in ('admitted', 'output_blocked', 'output_resumed'), kind
    assert owner is pending is None and sorted(acquired) == sorted(admitted) == sorted(retired)
    assert decode_cancel is None or decode_cancel in retired
    return admitted, starts, ends, releases, retired, decodes


def disconnect(jobs, when, parsed):
    _, starts, ends, releases, retired, decodes = parsed
    *peers, victim, follow = jobs
    assert len(peers) == 6 and releases[victim]['status'] == retired[victim]['status'] == 4
    first, second = starts[victim]
    returned, cancelled = ends[victim]
    assert first['rows'][0][2] == 512 and returned['rows'][0][2] == 512 and not returned['status']
    assert second['ns'] < when <= cancelled['ns'] <= releases[victim]['ns'] <= retired[victim]['ns']
    assert cancelled['status'] == 4 and cancelled['rows'][0][2] == 0
    before = {j for i, ids in decodes if i < first['serial'] for j in ids}
    after = {j for i, ids in decodes if i > releases[victim]['serial'] for j in ids}
    assert set(peers) <= before & after and follow in after
    return dict(job=victim, resumed=len(peers), release_ns=releases[victim]['ns'] - when,
                retirement_ns=retired[victim]['ns'] - when)


def cohort(jobs, sample, parsed):
    _, starts, _, releases, _, decodes = parsed
    peers, (a, b) = jobs[:-2], jobs[-2:]
    assert len(peers) == 6 and len(starts[a]) == len(starts[b]) == 4
    assert sample['overflow']['status'] == 429
    assert sample['overflow']['body']['error']['code'] == 'queue_full'
    assert any(i < starts[a][0]['serial'] and set(ids) == set(peers) for i, ids in decodes)
    assert any(releases[a]['serial'] < i < starts[b][0]['serial'] and set(peers) <= set(ids)
               for i, ids in decodes)
    wide = [ids for i, ids in decodes if i > releases[b]['serial'] and set(ids) == set(jobs)]
    assert wide
    return len(wide)


def stream(reply):
    assert reply['status'] == 200 and reply['sse_content_ns']
    text = ''.join(choice['delta'].get('content') or '' for _, frame in reply['frames']
                   for choice in frame['choices'])
    assert text and reply['usage']['completion_tokens'] > 0
    return text


def review(root, phase):
    def load(suffix):
        return json.loads((root / (phase + suffix)).read_bytes())

    assert load('.server-exit.json')['returncode'] == 0
    sample = load('.result.json')
    parsed = trace((root / (phase + '.trace.jsonl')).read_text().splitlines())
    jobs, _, _, releases, retired, decodes = parsed
    assert len(jobs) == 18 and sample['policy'] == 'cold-exclusive' and sample['witness']
    assert sample['mode'] == ('ar' if phase.endswith('-ar') else 'mtp')
    for key, count in [('middle', 8), ('drained', 16), ('final', 17)]:
        s = sample[key]
        assert s['completed'] == count and s['cancelled'] == 1
        assert s['failed'] == s['queued'] == s['active'] == s['output_blocked'] == 0
        assert s['executor']['cancel_during_prefill'] == 1
    trigger = sample['cancelled']['disconnect']
    stop = disconnect(jobs[1:9], trigger['sent_ns'], parsed)
    wide = cohort(jobs[9:17], sample['busy'], parsed)
    assert all(retired[j]['status'] == 0 for j in jobs if j != stop['job'])
    for j in jobs[9:17]:
        assert retired[j]['ns'] < sample['single_after']['start_ns']
    assert any(ids == (jobs[-1],) and i > releases[jobs[-1]]['serial'] for i, ids in decodes)
    replies = [sample['single_before'], *sample['cancelled']['completed'],
               *sample['busy']['completed'], sample['single_after']]
    assert len(replies) == len({r['id'] for r in replies}) == 17
    outputs = [stream(r) for r in replies]
    assert outputs[0] == outputs[-1] and replies[0]['usage'] == replies[-1]['usage']
    assert replies[0]['usage']['completion_tokens'] == 24
    counters = sample['final']['executor']
    assert counters['prefill_started'] == counters['prefill_returned']
    assert counters['decode_started'] == counters['decode_returned'] == len(decodes)
    drafted, accepted = counters['mtp_drafted_tokens'], counters['mtp_accepted_tokens']
    assert (drafted == accepted == 0 if sample['mode'] == 'ar' else drafted >= accepted > 0)
    splits = []
    for line in (root / (phase + '.server.log')).read_text().splitlines():
        if 'G01_SEED ' in line:
            match = re.fullmatch(r'G01_SEED selected=(\d+) ready=(\d+) initial=(\d+) batches=1 batched=(\d+) status=0', line)
            assert match, line
            width, ready, initial, batched = map(int, match.groups())
            assert ready == batched >= 2 and initial > 0 and width == ready + initial <= 8
            splits.append(width)
    assert (8 in splits if phase.endswith('-split') else not splits), splits
    return dict(disconnect=stop, width_eight=wide, completed=17, overflow=429, splits=splits,
                single_sha256=hashlib.sha256(outputs[-1].encode()).hexdigest(),
                drafted=drafted, accepted=accepted, decodes=len(decodes))


def main():
    if not __debug__:
        raise SystemExit('Validation requires assertions')
    root, digest = Path(sys.argv[1]), sys.argv[2]
    raw = (root / 'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    phases = ['reentry-q4-' + suffix for suffix in ('ar', 'mtp', 'split')]
    work = json.loads(raw)['work']
    assert [r['name'] for r in work] == ['preflight-trace', *phases]
    results = {phase: review(root, phase) for phase in phases}
    assert results[phases[1]]['single_sha256'] == results[phases[2]]['single_sha256']
    payload = json.dumps(dict(plan_sha256=digest, phases=results), sort_keys=True, indent=2) + '\n'
    if sys.argv[3:] == ['--stdout']:
        sys.stdout.write(payload)
    else:
        with (root / 'serving-review.json').open('x') as out:
            out.write(payload)


if __name__ == '__main__':
    main()
