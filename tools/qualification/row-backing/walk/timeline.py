# SPDX-License-Identifier: MIT
"""Disjoint read/wait intersections in a single-pool C1 walk. Pure CPU replay."""
import json


def audit(ok, reason):
    if not ok:
        raise ValueError(reason)


def merged_ns(ranges):
    end = total = 0
    for start, stop in sorted(ranges):
        total += max(0, stop-max(start, end))
        end = max(end, stop)
    return total


def records(lines, tag, width):
    for line in lines:
        if line.startswith(tag+' '):
            row = json.loads(line[len(tag)+1:])
            audit(type(row) is list and len(row) == width and
                  all(type(n) is int and n >= 0 for n in row), tag)
            yield row


def ticket_log(lines, *, frontiers=4):
    audit(frontiers in (4, 10), 'unqualified walk length')
    (device, inode, origin, size), = records(lines, 'G01_VIEW', 4)
    audit(inode and size and size % 320 == 0, 'file')
    stamps = {}
    for g, a, b in records(lines, 'G01_VIEW_TIME', 3):
        audit(g not in stamps and 0 < a <= b, 'duplicate or invalid sample')
        stamps[g] = (a,b)
    physical = {}
    for row in records(lines,'G01_READ',14):
        physical.setdefault(row[0],[]).append(row[1:])
    tickets = []
    for g, rows, jobs, copies, submit, ready, collected, start, end, calls, hits, alt in records(
            lines,'G01_WALK',12):
        audit(g == len(tickets)+1 and 0 < submit <= ready <= collected and
              (start == end == 0 or submit <= start <= collected <= end), 'ticket times')
        audit(0 < rows and jobs+copies <= rows and calls <= jobs, 'read count')
        item = dict(g=g, rows=rows, jobs=jobs, copies=copies, submit=submit, ready=ready,
                    collected=collected, start=start, end=end, wait=end-start,
                    exposed=max(0,ready-start) if start else 0)
        if rows == 32768:
            audit(jobs+copies == rows and hits+alt in (0,calls), 'prefill coverage')
            # Large gathers resolve cache hits inside read_one, after submission.
            tickets.append(dict(**item, reads=calls, primary=hits, alternate=alt))
            continue
        audit(rows <= 48 and calls == jobs and hits == alt == 0 and g in stamps, 'decode routing')
        a,b = stamps.pop(g)
        audit(submit <= a <= b <= ready and start > 0, 'queue sampling')
        seen = set()
        clipped = []
        cold = []
        samples = physical.pop(g,[])
        audit(len(samples) == jobs, 'missing physical read')
        max_ns = blocks = cold_count = switches = max_cpu = 0
        for expected, sample in enumerate(samples):
            i,offset,queued,before,after,enter,t,dt,leave,cpu,io,vol,invol = sample
            audit(i == expected and origin <= offset <= origin+size-320 and
                  (offset-origin)%320 == 0 and offset not in seen, 'physical offset')
            seen.add(offset)
            mask = 3 if offset%4096 + 320 > 4096 else 1
            audit(max(queued,before,after) <= mask and b <= enter <= t <= t+dt <= leave <= ready,
                  'physical bounds')
            interval = max(t,start), min(t+dt,end)
            clipped.append(interval)
            if before != mask:
                cold.append(interval)
                cold_count += 1
            if dt > max_ns:
                max_ns, max_cpu = dt, cpu
            blocks += io
            switches += vol+invol
        overlap = merged_ns(clipped)
        cold_overlap = merged_ns(cold)
        audit(0 <= cold_overlap <= overlap <= item['exposed'] <= item['wait'], 'overlap')
        tickets.append(dict(**item, physical=overlap, cold=cold_overlap, cold_reads=cold_count,
                            blocks=blocks, switches=switches, max_read=max_ns, max_cpu=max_cpu))
    audit(not stamps and not physical and frontiers < len(tickets) <= frontiers*129, 'unmatched jobs')
    return [device,inode,origin,size], tickets


def check_preparation(steps, samples, *, frontiers=4):
    """The core samples the lifetime counters after PP, before this step's TG."""
    audit(len(steps) == len(samples) == frontiers, 'sample count')
    reads = hits = 0
    for i, (step, sample) in enumerate(zip(steps, samples, strict=True), 1):
        pp = step['prefill']
        reads += pp['reads']
        hits += pp['jobs'] - pp['reads']
        audit(sample['available'] and sample['timing_valid'] and not sample['io_failures']
              and sample['submitted'] == sample['bound'] == sample['consumed'] == i
              and sample['read_calls'] == reads and sample['read_bytes'] == reads*320
              and sample['cache_hits'] == hits, 'core preparation balance')
        for call in step['calls']:
            ticket = call['ticket']
            reads += ticket['jobs']
            hits += ticket['rows'] - ticket['copies'] - ticket['jobs']


def timeline(lines, jobs, *, frontiers=4):
    view, tickets = ticket_log(lines, frontiers=frontiers)
    audit(len(jobs) == frontiers, 'frontiers')
    tg = [json.loads(v.split(' ',1)[1]) for v in lines if v.startswith('G01_TG ')]
    graphs = list(records(lines,'G01_GRAPH',10))
    audit(len(tg) == len(graphs) == sum(j['decode_calls'] for j in jobs), 'dispatch count')
    audit(len(tickets) == frontiers+len(tg), 'unexpected reader multiplicity')
    result = []
    ordinal = previous = 0
    for step, job in enumerate(jobs, 1):
        pp = tickets[ordinal+step-1]
        audit(pp['rows'] == 32768 and pp['submit'] >= previous, 'prompt generation')
        calls = []
        position = 2048*step
        previous = pp['collected']
        for _ in range(job['decode_calls']):
            g, pos, emitted, reserved, drafted, accepted, timed, skipped, streams, device = graphs[ordinal]
            i, width, begin, finish, cpu, *parts = tg[ordinal]
            read = tickets[ordinal+step]
            audit(i == g == ordinal and width == 1 and pos == position and
                  0 < emitted <= reserved and accepted <= drafted, 'logical position')
            audit(previous <= begin <= read['submit'] <= read['start'] <= read['end'] <= finish,
                  'decode ticket binding')
            audit(len(parts)==6 and all(0 <= peak <= ns <= peak*count for count,ns,peak in parts),
                  'host categories')
            reader, stream, event, graph, copy, sync = parts
            audit(reader[0] == 1 and reader[1] >= read['wait'] and
                  timed+skipped == graph[0] and streams <= 2 and
                  (not timed or streams > 0) and (timed or not device), 'graph accounting')
            other = finish-begin-sum(v[1] for v in parts)
            audit(other >= 0, 'overlapping direct host charges')
            calls.append(dict(position=pos, reserved=reserved, emitted=emitted, drafted=drafted,
                              accepted=accepted, service=finish-begin, cpu=cpu, reader=reader[1],
                              stream=stream[1], event=event[1], launch=graph[1], copy=copy[1],
                              sync=sync[1], other=other, timed=timed, skipped=skipped, streams=streams,
                              graph=device if streams==1 and not skipped else None, ticket=read))
            previous = finish
            position += emitted
            ordinal += 1
        audit(position == 2048*step+128 and
              sum(c['drafted'] for c in calls) == job['mtp_drafted_tokens'] and
              sum(c['accepted'] for c in calls) == job['mtp_accepted_tokens'], 'generated tokens')
        elapsed = sum(c['service'] for c in calls)
        audit(elapsed <= job['checkpoint_decode_ns'], 'timer scope')
        result.append(dict(prefill=pp, calls=calls, outside=job['checkpoint_decode_ns']-elapsed))
    return view,result
