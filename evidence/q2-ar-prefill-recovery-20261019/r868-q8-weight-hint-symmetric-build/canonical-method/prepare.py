# SPDX-License-Identifier: MIT
"""Prepare the existing canonical context protocol for the same Q8 hypothesis."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[3]
E = H.parents[1]
OLD = E / 'r843-indexer-word-model256k'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def function(source, name):
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.dump(node, include_attributes=False)


def main():
    assert not (H / 'method-contract.json').exists(), 'No implicit preparation rewrite'
    original = read(OLD / 'window-plan.json')
    assert read(OLD / 'verification.json')['passed']
    assert read(OLD / 'completion-result.json')['passed']
    worker = (OLD / 'core-case.py').read_text()
    selector = "LIE_DIAG_INDEXER_WORD_MARK='1'if spec['candidate']else'0'"
    replacement = "LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',\n        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='0'"
    assert worker.count(selector) == 1
    worker = worker.replace(selector, replacement)
    review = (OLD / 'review.py').read_text()
    assert review.count(selector) == 1
    review = review.replace(selector, replacement)
    review = review.replace("synapse-lie.indexer-word-model256k.v1", "synapse-lie.q8-weight-hint-model256k.v1")
    review = review.replace("normal_selected='R757'", "normal_selected='R790 matched private leaf-only composition'")
    # The output parser, PP/TG durations, checkpoint checks and ABBA arithmetic
    # are retained exactly. No benchmark frontend or model code is changed.
    assert function(review, 'rates') == function((OLD / 'review.py').read_text(), 'rates')
    for name in ['main', 'record']:
        assert function(worker, name) == function((OLD / 'core-case.py').read_text(), name)
    (H / 'core-case.py').write_text(worker)
    (H / 'review.py').write_text(review)
    (H / 'walk-review.py').write_bytes((OLD / 'walk-review.py').read_bytes())
    names = ['control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b']
    cases = [dict(name=n, start=2048, maximum=262144, tg=128,
                  candidate=n.startswith('candidate'), warmup=n.endswith('warmup'),
                  measured=not n.endswith('warmup'), profiled=False,
                  loaded_roles=dict(parent='cu', candidate='hint')) for n in names]
    contract = dict(schema='lie.q8-hint-canonical-method-only.v1',
        method_only=True, admission=False, actual_model_run=False,
        actual_build_required='R868 symmetric real C17 owner, 31 actual CTests, current HTTP fix',
        actual_runtime_route_witness_required=True, predecessor_not_frozen=True,
        model_inference_planned=True, model_inference_executed=False,
        original_successful_protocol_plan_sha256=sha(OLD / 'window-plan.json'),
        depths=list(range(2048, 262145, 2048)), case_specs=cases,
        protocol=dict(suite='corpus-walk-core', shared_C17_core=True, users=1,
            physical_tokens_per_frontier=2048, prefill_chunk=2048, generated_tokens=128,
            context_capacity=262273, step=2048, rope_scaling='yarn2',
            RAM_cache_mb=0, live_session_cache=False, restore='auto',
            original_snapshot_policy_retained=True, MTP=False,
            process_warmups=2, measured_order='ABBA', same_executable=True,
            profiler=False, all_samples_retained=True, excluded_samples=0,
            measured_frontiers=512, warmup_frontiers=256, total_frontiers=768),
        selector='LIE_DIAG_Q8_WEIGHT_CACHE_HINT', hot_dispatch_counters=False,
        actual_target_modules_required=['native CU', 'qualified hint'],
        original_numerical_objects_reused=True, output_IDs_diagnostic_only=True,
        quality_assessed=False, throughput_gain_claimed=False, normal_default_changed=False,
        source_sha256={n:sha(H/n) for n in ['prepare.py', 'core-case.py', 'review.py', 'walk-review.py']},
        unchanged_reference_sha256={n:sha(OLD/n) for n in ['core-case.py', 'review.py', 'walk-review.py']},
        future_grant=False)
    (H / 'method-contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    print(json.dumps(dict(prepared=True, CPU_only=True, model_run=False, admission=False,
                         total_frontiers=768, benchmark_frontend_changed=False)))


if __name__ == '__main__':
    main()
