# SPDX-License-Identifier: MIT
"""Pure saved-record arithmetic; never inference, selection or a GPU oracle."""
import math


def tables(review, plan):
    depths=list(range(2048,262145,2048))
    assert plan['depths']==depths and plan['chunk']==2048 and plan['tg']==128
    expected=plan['case_specs'][2:]
    assert [x['name']for x in expected]==['control-warmup','candidate-warmup',
        'control-a','candidate-a','candidate-b','control-b']
    assert len(review['runs'])==6
    assert review['measured_frontiers']==512 and review['predeclared_warmup_frontiers']==256
    assert review['all_physical_prefixes_and_full_native_outputs_checked']
    samples=[]
    for case,spec in zip(review['runs'],expected,strict=True):
        assert case['case']==spec['name'] and case['candidate']is spec['candidate']
        assert case['performance_assessed']is spec['measured']
        assert case['predeclared_process_warmup']is spec['warmup']
        assert [x['context']for x in case['points']]==depths
        for point in case['points']:
            assert type(point['prefill_ns'])is type(point['decode_ns'])is int
            assert point['prefill_ns']>0 and point['decode_ns']>0
            samples.append(dict(case=case['case'],context=point['context'],
                candidate=case['candidate'],warmup=spec['warmup'],
                performance_assessed=spec['measured'],prefill_ns=point['prefill_ns'],
                decode_ns=point['decode_ns'],PP_tps=2048e9/point['prefill_ns'],
                AR_tps=128e9/point['decode_ns'],core_total_ns=point['total_ns'],
                checkpoint_capture_ns=point['checkpoint_capture_ns'],
                checkpoint_restore_ns=point['checkpoint_restore_ns'],
                snapshot_payload_bytes=point['snapshot_payload_bytes'],
                physical_input_sha256=point['physical_input_sha256']))
    assert len(samples)==768
    measured=[x for x in samples if x['performance_assessed']]
    assert len(measured)==512
    rows=[]
    for n,saved in zip(depths,review['points'],strict=True):
        assert saved['context']==n
        row=dict(context=n,control={},candidate={},pair_changes={})
        for role,flag in [('control',False),('candidate',True)]:
            selected=[x for x in measured if x['candidate']is flag and x['context']==n]
            assert len(selected)==2
            for metric,column,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
                value=2*tokens*1e9/sum(x[column]for x in selected)
                assert value==saved[role][metric]
                row[role][metric]=value
                row[role][metric+'_range']=[min(x[metric+'_tps']for x in selected),
                                           max(x[metric+'_tps']for x in selected)]
        for metric,column in [('PP','prefill_ns'),('AR','decode_ns')]:
            delta=(row['candidate'][metric]/row['control'][metric]-1)*100
            assert delta==saved[metric+'_delta_percent']
            signs=[]
            for pair in ['a','b']:
                c=next(x for x in measured if x['case']=='control-'+pair and x['context']==n)
                a=next(x for x in measured if x['case']=='candidate-'+pair and x['context']==n)
                signs.append((c[column]/a[column]-1)*100)
            assert sum(x>0 for x in signs)==saved[metric+'_positive_pairs']
            row[metric+'_delta_percent']=delta
            row['pair_changes'][metric]=signs
        rows.append(row)
    aggregate={}
    for role,flag in [('control',False),('candidate',True)]:
        selected=[x for x in measured if x['candidate']is flag]
        assert len(selected)==256
        aggregate[role]={metric:len(selected)*tokens*1e9/sum(x[column]for x in selected)
            for metric,column,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]}
    for metric in ['PP','AR']:
        aggregate[metric+'_delta_percent']=(aggregate['candidate'][metric]/aggregate['control'][metric]-1)*100
    pairs=[]
    for pair in ['a','b']:
        row=dict(pair=pair)
        for metric,column in [('PP','prefill_ns'),('AR','decode_ns')]:
            c=[x for x in measured if x['case']=='control-'+pair]
            a=[x for x in measured if x['case']=='candidate-'+pair]
            assert len(c)==len(a)==128
            row[metric+'_delta_percent']=(sum(x[column]for x in c)/sum(x[column]for x in a)-1)*100
        pairs.append(row)
    return dict(samples=samples,points=rows,equal_token_aggregate=aggregate,
                aggregate_pairs=pairs,warmup_samples=256,measured_samples=512,
                discarded_samples=0,profiles_excluded_from_throughput=True)
