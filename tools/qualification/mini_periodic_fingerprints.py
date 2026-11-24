# SPDX-License-Identifier: MIT
"""Bounded periodicity counts over fingerprints; never stop an agent or export text."""
import hashlib
import json
import re


def periodic_runs(keys, max_period=32, minimum_cycles=3):
    if not isinstance(keys,list) or not keys or len(keys)>100000:
        raise ValueError('Missing or excessive fingerprint sequence')
    if type(max_period)is not int or not 1<=max_period<=64:
        raise ValueError('Invalid maximum period')
    if type(minimum_cycles)is not int or not 2<=minimum_cycles<=100000:
        raise ValueError('Invalid minimum cycles')
    if any(type(k)is not str or re.fullmatch(r'[0-9a-f]{64}',k)is None for k in keys):
        raise ValueError('Expected SHA256 fingerprints, not raw text')
    candidates=[]
    for period in range(1,min(max_period,len(keys)//minimum_cycles)+1):
        run=0;best=None
        for index in range(period,len(keys)):
            run=run+1 if keys[index]==keys[index-period] else 0
            span=run+period
            if span//period<minimum_cycles:
                continue
            start=index-span+1
            if best is None or span>best['span_turns']:
                pattern=keys[start:start+period]
                best=dict(period_turns=period,start_agent_index=start,end_agent_index_exclusive=index+1,
                    span_turns=span,complete_cycles=span//period,partial_final_cycle_turns=span%period,
                    pattern_sha256=hashlib.sha256(json.dumps(pattern,separators=(',',':')).encode()).hexdigest())
        if best is not None:candidates.append(best)
    candidates.sort(key=lambda row:(-row['span_turns'],row['period_turns'],row['start_agent_index']))
    return dict(schema='lie.native-fingerprint-periods.v1',agent_turns=len(keys),max_period=max_period,
        minimum_complete_cycles=minimum_cycles,strongest_observed_period=candidates[0]if candidates else None,
        per_period_longest=candidates,raw_text_exported=False,unproductive_loop_cause_proven=False,
        task_verdict_inferred=False,agent_or_model_modified=False)
