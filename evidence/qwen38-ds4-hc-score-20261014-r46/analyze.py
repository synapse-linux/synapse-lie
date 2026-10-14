# SPDX-License-Identifier: MIT
import hashlib,json,math
from pathlib import Path
root=Path(__file__).resolve().parent
window=root/'window'
rows=[]
for case in range(3):
    arms={}
    for arm in ['control','candidate']:
        p=window/f'{arm}-case-{case}.jsonl'
        events=[json.loads(line) for line in p.read_text().splitlines()]
        assert events[-1]=={'event':'completion','exit_code':0}
        identity=events[0]
        assert identity['schema']=='synapse-lie.score.v1' and not identity['synthetic']
        assert identity['prefix_tokens']==2048 and identity['scored_tokens']==512 and identity['prefill_chunk']==2048
        corpus=next(x for x in events if x['event']=='corpus')
        scores=[x for x in events if x['event']=='token_score']
        assert len(scores)==512 and corpus['prompt_tokens']==2560
        assert [x['position'] for x in scores]==list(range(2048,2560))
        assert [x['expected_id'] for x in scores]==corpus['physical_ids'][2048:]
        assert all(math.isfinite(x['nll']) and x['nll']>=0 for x in scores)
        summary=next(x for x in events if x['event']=='score')
        assert math.isclose(summary['nll_sum'],sum(x['nll'] for x in scores),abs_tol=1e-9)
        assert math.isclose(summary['conditional_perplexity'],math.exp(summary['mean_nll']),rel_tol=1e-12)
        policy=next(x for x in events if x['event']=='model_loaded')['admitted_execution_policy']
        assert policy['hc_q8_phase_mask']==(arm=='candidate')
        assert policy['hc_q8_bytes']==(679608324 if arm=='candidate' else 0)
        arms[arm]={'corpus':corpus,'scores':scores,'summary':summary,'policy':policy,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    a,b=arms['control'],arms['candidate']
    assert a['corpus']==b['corpus']
    pa,pb=dict(a['policy']),dict(b['policy'])
    for p in [pa,pb]:
        del p['hc_q8_phase_mask'];del p['hc_q8_bytes']
    assert pa==pb
    delta=b['summary']['mean_nll']-a['summary']['mean_nll']
    rows.append({'case':case,'control':a['summary'],'candidate':b['summary'],
        'mean_nll_delta':delta,'conditional_perplexity_change_pct':100*math.expm1(delta),
        'argmax_changes':sum(x['argmax_id']!=y['argmax_id'] for x,y in zip(a['scores'],b['scores'])),
        'max_abs_token_nll_delta':max(abs(x['nll']-y['nll']) for x,y in zip(a['scores'],b['scores'])),
        'physical_ids_sha256':a['corpus']['physical_ids_sha256'],
        'raw_sha256':{arm:arms[arm]['sha256'] for arm in arms}})
result=json.loads((window/'result.json').read_text())
closure=json.loads((window/'postflight.json').read_text())
assert result['exit_code']==result['container_exit_code']==0 and result['container_removed'] and not result['errors']
assert closure['released'] and len(closure['scans'])==2
for s in closure['scans']:assert not s['owned_live'] and not s['owned_containers'] and not s['compute_clients'] and s['lease_available']
delta=sum(x['mean_nll_delta'] for x in rows)/len(rows)
out={'scope':'Paired fixed independent continuation quality diagnostic; three local upstream texts, not representative validation or throughput evidence','cases':rows,'aggregate_scored_tokens':1536,'aggregate_mean_nll_delta':delta,'aggregate_conditional_perplexity_change_pct':100*math.expm1(delta),'closure':closure}
(root/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
