# SPDX-License-Identifier: MIT
"""Join primary page observations to the adjacent plain and primary recheck."""
import sys
from pathlib import Path

if __name__ != '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from walk.timeline import records, audit, merged_ns


def decisions(lines, mode, tickets):
    audit(mode in ('base','probe','select') and
          [s for s in lines if s.startswith('G01_DUAL_MODE ')] == ['G01_DUAL_MODE '+mode],
          'mode')
    pairs = {}
    for g,i,a,b,other,again,pick in records(lines,'G01_DUAL',7):
        audit((g,i) not in pairs and g in tickets, 'duplicate or extra decision')
        pairs[g,i] = a,b,other,again,pick
    results = {g:[] for g in tickets}
    for g,i,off,_,before,_,enter,t,dt,_,_,blocks,_,_ in records(lines,'G01_READ',14):
        audit((g,i) in pairs, 'missing decision')
        a,b,other,again,pick = pairs.pop((g,i))
        full = 3 if off%4096+320 > 4096 else 1
        check = before != full and mode != 'base'
        if check:
            audit(enter <= a <= b <= t and max(other,again) <= full, 'probe span')
        else:
            audit(not (a or b or other or again), 'unexpected probe')
        hit = check and again != full and other == full
        audit(pick == int(hit and mode == 'select'), 'wrong row source')
        results[g].append(dict(missing=before!=full, checked=check, returned=check and again==full,
                               eligible=hit, switched=bool(pick), probe=(a,b), read=(t,t+dt),
                               blocks=blocks, split=full==3))
    audit(not pairs, 'unmatched decision')
    summary = {}
    for g,ticket in tickets.items():
        rows = results[g]
        audit(len(rows) == ticket['jobs'], 'issue count')
        def union(key, subset):
            return merged_ns((max(row[key][0],ticket['start']),min(row[key][1],ticket['end']))
                             for row in subset)
        switched = [r for r in rows if r['switched']]
        eligible = [r for r in rows if r['eligible']]
        # These are overlapping subsets. Report each union independently.
        stats = {k:sum(r[k] for r in rows) for k in
                 ('missing','checked','returned','eligible','switched','blocks','split')}
        stats.update(issued=len(rows), probe_worker_wall=sum(r['probe'][1]-r['probe'][0] for r in rows),
                     probe_union=union('probe',rows), read_union=union('read',rows),
                     eligible_union=union('read',eligible), switched_union=union('read',switched),
                     switched_blocks=sum(r['blocks'] for r in switched),
                     eligible_blocks=sum(r['blocks'] for r in eligible),
                     slow=sum(r['read'][1]-r['read'][0]>=10_000_000 for r in rows),
                     slow_eligible=sum(r['read'][1]-r['read'][0]>=10_000_000 for r in eligible))
        audit(stats['read_union']==ticket['physical'] and stats['probe_union']<=ticket['exposed'],
              'overlap')
        summary[g]=stats
    return summary
