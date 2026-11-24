# SPDX-License-Identifier: MIT
"""Prepare CPU-only closed-result publication; never touch frozen GPU inputs."""
import ast
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
OLD=H.parent/'r745-q8-cu-mode-model8k-r2'
assert not (H/'publish-result.py').exists()
source=(OLD/'publish-result.py').read_text()
source=source[:source.index("text = f'''")]
source=source.replace('R745','R746').replace('r745','r746')
source=source.replace('MODEL8K','MODEL256K').replace('model8k','model256k')
source=source.replace("== len(run['points']) == 4","== len(run['points']) == 128")
source=source.replace("len(samples) == 24 and sum(x['measured'] for x in samples) == 16",
    "len(samples) == 768 and sum(x['measured'] for x in samples) == 512")
source=source.replace("assert aggregate['AR']['delta_percent'] > 0\nassert all(x['AR']['delta_percent'] > 0 for x in whole_orders.values())",'''ar_orders=[x['AR']['delta_percent'] for x in whole_orders.values()]
if aggregate['AR']['delta_percent'] > 0 and all(x > 0 for x in ar_orders):
    decision='POSITIVE_AR_FULL_CONTEXT_RETAIN_NORMAL_DELIVERY_PENDING'
    next_step='Retain the small positive without a gain floor. Review unchanged-prefill guard and context/order evidence, then deliver the supported variant through the normal shared core when qualified; no fitted selector.'
elif aggregate['AR']['delta_percent'] < 0 and all(x < 0 for x in ar_orders):
    decision='NEGATIVE_AR_FULL_CONTEXT_RETAIN_POSITIVE_COMPONENT'
    next_step='Keep normalR718; retain the positive component and R745 scoped observations. Explain the measured model/operator difference before any unchanged retry; no fitted context selector.'
else:
    decision='MIXED_AR_FULL_CONTEXT_RETAIN_ALL_ORDER_EVIDENCE'
    next_step='Retain all signed model/component/context/order observations. Resolve the measured order or operand confound before normal admission; no unchanged retry or fitted selector.'
assert len(review['points'])==128
assert [x['depth'] for x in review['profile_ledgers']]==[262144]''')
source=source.replace("decision='SMALL_POSITIVE_AR_MODEL_RETAIN_LONG_CONTEXT_GATE_PENDING'","decision=decision")
source=source.replace('all24_unprofiled_samples_retained','all768_unprofiled_samples_retained')
source=source.replace('measured_frontiers=16','measured_frontiers=512')
source=source.replace('predeclared_warmup_frontiers=8','predeclared_warmup_frontiers=256')
source=source.replace('full_context_tested=False','full_context_tested=True')
source=source.replace("next='Retain the small positive. Qualify the same supported AR path through256K before automatic normal admission; no fitted context selector or unchanged negative retry.'",
    'next=next_step')
source += '''
# The report consumes the independently totalled result; it cannot relabel a
# negative or mixed test as positive. This occurs only after exact saved replay.
import runpy
runpy.run_path(str(H/'render-report.py'),run_name='__main__')
print(json.dumps(dict(passed=True,decision=decision,aggregate=aggregate,
    whole_curve_orders=whole_orders,samples=len(samples),integer_time_publication_verified=True)),flush=True)
'''
compile(source,str(H/'publish-result.py'),'exec')
assert 'assert aggregate[\'AR\'][\'delta_percent\'] > 0' not in source
assert 'POSITIVE_AR_FULL_CONTEXT_RETAIN_NORMAL_DELIVERY_PENDING' in source
assert 'NEGATIVE_AR_FULL_CONTEXT_RETAIN_POSITIVE_COMPONENT' in source
assert 'MIXED_AR_FULL_CONTEXT_RETAIN_ALL_ORDER_EVIDENCE' in source
assert 'lineterminator=\'\\n\'' in source
(H/'publish-result.py').write_text(source)
old_names=(OLD/'publish-result.py').read_text().replace('R745','R746').replace('r745','r746')
old_names=old_names.replace('MODEL8K','MODEL256K').replace('model8k','model256k')
old_ast=ast.parse(old_names)
new_ast=ast.parse(source)
def functions(tree):return {x.name:ast.dump(x)for x in tree.body if isinstance(x,ast.FunctionDef)}
assert all(functions(old_ast)[n]==functions(new_ast)[n]for n in ('sha','write_csv','rate','compare'))
(H/'postprocessing-preparation.json').write_text(json.dumps(dict(passed=True,
    new_GPU_work=False,frozen_workload_changed=False,numerical_code_changed=False,
    inherited_integer_time_and_CSV_functions=['sha','write_csv','rate','compare'],
    all768_samples_and128_contexts_required=True,all_three_result_signs_publishable=True,
    source_sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,publication_prepared=True,result_assessed=False)))
