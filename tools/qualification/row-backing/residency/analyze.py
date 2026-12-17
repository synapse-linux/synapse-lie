# SPDX-License-Identifier: MIT
"""Observe the full sorted prompt at submission and bound actual visible stalls."""
from timeline import audit, records, timeline, check_preparation


def survey(lines, prompts, *, frontiers=4):
    rows = list(records(lines, 'G01_PREFILL_PAGES', 8))
    audit(len(rows) == len(prompts) == frontiers, 'missing or unexpected prompt surveys')
    result = []
    for row, pp in zip(rows, prompts, strict=True):
        g, begin, end, pages, missing, signature, blocks, batches = row
        audit(g == pp['g'] and pp['rows'] == 32768 and pp['primary'] == pp['alternate'] == 0,
              'wrong ticket or backing')
        audit(pp['submit'] <= begin <= end <= pp['ready'] <= pp['collected']
              and (not pp['start'] or end <= pp['start']), 'survey boundary')
        audit(0 < pages <= 2*pp['jobs'] and missing <= pages and signature < 1 << 64
              and batches == (pp['jobs']+7)//8, 'page or batch count')
        result.append(dict(pages=pages, missing=missing, signature=signature, blocks=blocks,
                           jobs=pp['jobs'], reads=pp['reads'], survey_ns=end-begin,
                           ready_ns=pp['ready']-end, wait_ns=pp['exposed']))
    return result


def summarize(lines, jobs, observations, *, frontiers=4):
    view, steps = timeline(lines, jobs, frontiers=frontiers)
    check_preparation(steps, observations, frontiers=frontiers)
    probes = survey(lines, [s['prefill'] for s in steps], frontiers=frontiers)
    result = []
    for pp, step, job in zip(probes, steps, jobs, strict=True):
        calls = step['calls']
        elapsed = job['checkpoint_prefill_ns']
        audit(pp['survey_ns']+pp['wait_ns'] <= elapsed, 'prefill time')
        service = sum(c['service'] for c in calls)
        host = {key:sum(c[key] for c in calls) for key in
                ('reader', 'stream', 'event', 'launch', 'copy', 'sync', 'other')}
        audit(sum(host.values()) == service, 'host time')
        disk = {key:sum(c['ticket'][key] for c in calls) for key in
                ('cold','physical','exposed','wait','blocks','jobs','cold_reads')}
        audit(disk['cold'] <= disk['physical'] <= disk['exposed'] <= disk['wait']
              <= host['reader'], 'overlapping decode charges')
        audit(all(not c['skipped'] and c['streams'] <= 1 for c in calls), 'incomplete graph events')
        slowest = max(calls, key=lambda c: c['reader'])
        result.append(dict(pp=pp, pp_ns=elapsed,
                           pp_remaining_ns=elapsed-pp['survey_ns']-pp['wait_ns'],
                           tg_ns=job['checkpoint_decode_ns'], tg_host=host, tg_reads=disk,
                           tg_outside_ns=step['outside'], calls=len(calls),
                           graph_count=sum(c['timed'] for c in calls),
                           graph_ns=sum(c['graph'] or 0 for c in calls),
                           slowest_position=slowest['position'], slowest_reader_ns=slowest['reader'],
                           slowest_cold_ns=slowest['ticket']['cold']))
    return dict(view=view, points=result)
