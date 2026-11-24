# SPDX-License-Identifier: MIT
"""Replay the validated SQLite block-17 observations and their instrumentation controls."""
import json
import math

from audit_mini_sqlite_frontiers import SOURCES, check_window, read, require, sha
from audit_mini_sqlite_cold_prefill import COLD_PLAN, COLD_SCOPE
from sqlite_router_review import compare, load_row, relative_l2

GRAPH_WINDOW = ('mini-sqlite-router-prefill-20261121-r1309',
                'a75b407dde4c3e17274dba8f9140dd9d7c947a17119793e9b47d6d18d2f4c9b2', True)
FUSED_WINDOW = ('mini-sqlite-router-fused-20261121-r1310',
                '984faab37473a9ca8b80c906883feeee65855e4f24686e9d37d938fcc2a06c84', True)


def score_pair(directory):
    scores = load_row(directory, 'router-logits.f32', 512)
    rank = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return dict(rank_386=rank.index(386)+1, rank_471=rank.index(471)+1,
                score_386=scores[386], score_471=scores[471], margin_386_minus_471=scores[386]-scores[471])


def graph_effect(observed, baseline):
    changed = []
    for block in range(48):
        for stage, width in [('attention', 2560), ('ffn', 10240)]:
            file = f'activation-{block:02}-{stage}.f32'
            if sha(observed/file) != sha(baseline/file):
                changed.append((file, width))
    def metric(i):
        name, width = changed[i]
        left, right = (load_row(d, name, width) for d in (observed,baseline))
        return dict(file=name, changed_numeric_values=sum(a!=b for a,b in zip(left,right,strict=True)),
                    max_abs=max(abs(a-b) for a,b in zip(left,right,strict=True)), relative_l2=relative_l2(left,right))
    return dict(changed_rows=len(changed), first=metric(0) if changed else None, last=metric(-1) if changed else None)


def main():
    orig, _, _, original_receipt = check_window(*SOURCES[0][:3])
    cold, cold_plan, _, cold_receipt = check_window(COLD_SCOPE, COLD_PLAN, True)
    graph, graph_plan, _, graph_receipt = check_window(*GRAPH_WINDOW)
    fused, fused_plan, _, fused_receipt = check_window(*FUSED_WINDOW)
    require(graph_plan['protected_plan_sha256']==COLD_PLAN and fused_plan['protected_plan_sha256']==GRAPH_WINDOW[1],
            'predecessor chain')
    for p in (graph_plan, fused_plan):
        for field in ('model_assets','generation_controls','reference_module_paths','physical_prefix_sha256'):
            if field=='physical_prefix_sha256':
                require(p[field]['cold']==cold_plan[field]['cold'],field)
            else:
                require(p[field]==cold_plan[field],field)
    require(read(cold/'cold.case.json')==read(graph/'cold.case.json')==read(fused/'cold.case.json'),'physical replay')
    native, split, plain = graph/'capture/lie-router', graph/'capture/reference-router', fused/'capture/reference-router'
    original_ref = orig/'capture/reference-prefill'
    baseline_lie = cold/'capture/lie-layers'
    for directory, baseline, logit in ((native,baseline_lie,'forced-frontier.f32'),(plain,original_ref,'target-logits.f32')):
        rows=list(baseline.glob('activation-*.f32'))
        require(len(rows)==96 and all(sha(r)==sha(directory/r.name) for r in rows),'neutrally captured layers')
        require(sha(directory/logit)==sha(baseline/logit),'neutrally captured logits')
    require(sha(plain/'target-logits.f32')==sha(cold/'capture/reference-cold/target-logits.f32'),'untraced reference')
    controls=read(graph/'independent-review.json')['observer_controls']
    effects=graph_effect(split,original_ref)
    require(effects['changed_rows']==96-controls['reference']['identical_layers'], 'instrumentation control')
    joint=compare(native,plain)
    require(joint['reference']==read(fused/'independent-review.json')['reference_decision'],'fused router decision')
    for engine in ('native','reference'):
        require(joint[engine]['matches_ranked_scores'] and
                math.isclose(joint[engine]['weight_sum'],1,rel_tol=0,abs_tol=1e-6),'top ten or normalization')
    router_files = ['router-input.f32','router-logits.f32','router-selected.i32','router-weights.f32']
    weights = [load_row(d,'router-weights.f32',10) for d in (plain,split)]
    host_check = fused.parent/'check-pair-locally-on-target.py'
    host_result = fused.parent/'cpu-pair-order.json'
    require(sha(host_check)=='be5996c4b268e428b855649446178544e021f1c3028992b9be263261793c7980'
            and sha(host_result)=='b8c67d3b27398b59e07dbfa2bdfd5412afe63ff475998b7ac723bb9f573fc740',
            'bounded post-release CPU experiment')
    host = read(host_result)
    require(set(host)=={'lie_reproduces_observed_pair_order','reference_reproduces_observed_pair_order'}
            and all(type(v) is bool for v in host.values()), 'two pair-order outcomes')

    return dict(task='sqlite-with-gcov',turn=8,position=5175,prompt_tokens=5176,block=17,
                windows=[original_receipt,cold_receipt,graph_receipt,fused_receipt],
                native_and_fused_reference_controls=dict(identical_activation_rows_per_engine=96,
                    identical_vocab_scores_per_engine=248320),
                graph_node_probe=dict(observer_controls=controls,affected_reference_layers=effects,
                    same_router_values_as_fused={n:sha(split/n)==sha(plain/n) for n in router_files},
                    max_abs_weight_change=max(abs(a-b) for a,b in zip(*weights,strict=True))),
                score_pair={k:score_pair(v) for k,v in [('lie',native),('reference',plain)]},
                same_weight_pair_order=dict(**host,method='binary64 product and math.fsum over 2560 original F32 weights',
                    tensor='blk.17.ffn_gate_inp.weight',experts=[386,471],weight_payload_bytes_read=20480,
                    inputs={k:sha(d/'router-input.f32') for k,d in [('lie',native),('reference',plain)]},
                    method_source_sha256=sha(host_check),result_sha256=sha(host_result),GPU_used=False),
                measured_router=joint,original_task_retries=0,task_quality_measured=False)


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
