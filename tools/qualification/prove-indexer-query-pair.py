#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Integer causal/ownership proof; never numeric or GPU performance evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re

CASES=[(2,0,0,4,512,1024,0),(3,2050,0,4,512,1024,0),
 (17,4096,11,4,512,2048,0),(31,8190,17,4,512,4096,0),
 (32,8191,3,4,512,4096,0),(33,16360,0,4,512,8192,0),
 (127,32641,19,4,512,16384,0),(128,65408,7,4,512,32768,0),
 (129,130943,5,4,512,65600,0),(511,130561,0,4,512,65600,0),
 (512,130560,0,4,512,65600,0),(513,130559,0,4,512,65600,0),
 (17,32751,0,4,512,16384,1),(17,32751,0,4,512,16384,2),
 (17,32751,0,4,512,16384,3),(17,32751,0,4,512,16384,4)]


def rows(spec,wrong_bound=False):
    n,start,first,ratio,budget,blocks,_=spec
    assert 2<=n<=1024 and start+first+n<=0xffffffff
    expected=[(start+first+t+1)//ratio for t in range(n)]
    assert max(expected)<=blocks
    covered={};loads=0
    for pair in range((n+1)//2):
        base=2*pair
        final=(start+first+min(base+1,n-1)+1)//ratio
        if final>budget:
            loads+=final
        for which in (0,1):
            t=base+which
            if t>=n:continue
            assert t not in covered
            live=final if wrong_bound else (start+first+t+1)//ratio
            assert live<=final
            covered[t]=live if live>budget else 0
    target={t:v if v>budget else 0 for t,v in enumerate(expected)}
    assert covered==target,'Causal score interval differs'
    assert sum(covered.values())==sum(target.values())
    for row in range(n):
        if covered[row]:
            start_at=row*blocks
            assert 0<=start_at<start_at+covered[row]<=n*blocks
    return dict(rows=n,start=start,first=first,ratio=ratio,budget=budget,
                max_blocks=blocks,unique_output_scores=sum(target.values()),
                native_key_rows_loaded=sum(target.values()),pair_key_rows_loaded=loads,
                native_query_grid=n,pair_query_grid=(n+1)//2,
                all_live_intervals_match=True,odd_query_skipped=bool(n%2))


def prove():
    source=Path(__file__).with_name('indexer-query-pair-gpu.cpp')
    text=source.read_text().split('static constexpr Spec cases[]={',1)[1].split('};',1)[0]
    actual=[tuple(map(int,v.split(',')))for v in re.findall(r'\{([0-9, ]+)\}',text)]
    assert actual==CASES,'Fixture case list changed'
    cases=[rows(s)for s in CASES]
    more=[]
    for n in (2,3,17,31,32,33,127,128,129,511,512,513,1023,1024):
        for ratio in (1,3,4,16):
            for start in (0,3,511*ratio-1,512*ratio-1,513*ratio-1,131072-n):
                spec=(n,start,17,ratio,512,65600,0)
                if (start+17+n)//ratio<=65600:more.append(rows(spec))
    rejected=0
    for spec in [(3,2050,0,4,512,1024,0),(17,4096,10,4,512,2048,0)]:
        try:rows(spec,wrong_bound=True)
        except AssertionError:rejected+=1
        else:raise AssertionError('Pair maximum incorrectly accepted for each row')
    # A query/base mapping that starts on the second row skips an owner.
    assert {2*p+w+1 for p in range(9)for w in (0,1)if 2*p+w+1<17}!=set(range(17))
    return dict(passed=True,CPU_only=True,GPU_used=False,
                device_numerical_qualified=False,performance_assessed=False,
                exact_fixture_cases=cases,additional_cases=len(more),
                per_row_causal_negative_controls=rejected,wrong_pair_base_rejected=True,
                fixture_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);a=p.parse_args()
    result=prove()
    if a.output:
        with a.output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k!='exact_fixture_cases'}))
