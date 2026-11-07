# SPDX-License-Identifier: MIT
"""Price actual original Q8 tensor groups against retained ordinary-AR calls.

Logical distinct weight surfaces only, not counters of DRAM/cache transactions.
No model payload read, inference, new timing or hardware ceiling claim.
"""
import copy
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
E = H.parent
analysis_path = E/'r849-reached-kernel-depth-audit/attempt3/analysis.json'
inventory_path = E/'r1-current-profile/ar-weight-inventory.json'
pins_path = E/'r840-indexer-word-model-build/lie-indexer-word-model-build-20261107-r840/workspace/source-inputs.json'
analysis = json.loads(analysis_path.read_bytes())
assert analysis['passed'] and not analysis['GPU_started']
assert hashlib.sha256(inventory_path.read_bytes()).hexdigest() == analysis['input_sha256'][str(inventory_path.relative_to(Path.cwd()))]
inventory = json.loads(inventory_path.read_bytes())
pins = json.loads(pins_path.read_bytes())
sources = ['src/models/qwen_vector.c', 'src/models/qwen_q8_planar.c',
           'kernels/hip/qwen_flash/q8_k_cooperative_body.inc', 'kernels/hip/qwen_flash/q8_planar.hip']
for source in sources:
    raw = Path(source).read_bytes()
    assert len(raw) == pins[source]['bytes'] and hashlib.sha256(raw).hexdigest() == pins[source]['sha256']
family = next(r for r in analysis['actual_covered_full_functions'] if 'mul_mat_vec_q8_k_cu_mode(' in r['kernel'])
vocab = next(r for r in analysis['actual_covered_full_functions'] if 'Q8PlanarVocabularyKernel(' in r['kernel'])


def price(catalog, selected, vocabulary):
    tensors = {r['name']: r for r in catalog['tensors']}
    assert len(tensors) == len(catalog['tensors'])
    assert selected['PP_calls'] == vocabulary['PP_calls'] == 0
    forwards = vocabulary['AR4_calls']
    assert type(forwards) is int and forwards > 0
    groups = []
    for layer in range(48):
        prefix = 'blk.'+str(layer)+'.'
        if prefix+'attn_qkv.weight' in tensors:
            names = [prefix+'attn_qkv.weight', prefix+'attn_gate.weight']
            m = 16384
            shapes = [[2560,10240], [2560,6144]]
        else:
            names = [prefix+'attn_'+role+'.weight' for role in ('q','k','v')]
            m = 13312
            shapes = [[2560,12288], [2560,512], [2560,512]]
        rows = [tensors[n] for n in names]
        for r, shape in zip(rows, shapes):
            assert r['shape'] == shape and r['format'] == 'Q8_0' and r['type_code'] == 8
            exact = shape[0]*shape[1]//32*34
            assert r['logical_weight_bytes_per_matrix'] == r['span_bytes_including_padding'] == exact
            assert r['span_bpw_including_padding'] == 8.5
        weight_bytes = sum(r['logical_weight_bytes_per_matrix'] for r in rows)
        assert weight_bytes == m*2560//32*34
        groups.append(dict(layer=layer,m=m,k=2560,tensor_names=names,
                           distinct_weight_bytes=weight_bytes))
    count_by_m = {m:sum(r['m'] == m for r in groups) for m in (16384,13312)}
    assert count_by_m == {16384:36,13312:12}
    observed = {}
    for g in selected['observed_geometry']:
        assert g[0] == selected['kernel'] and g[1:4] == [64,1,1] and g[5:7] == [1,1]
        assert g[4] % 64 == 0 and type(g[7]) is int and g[7] > 0
        m = g[4]//64
        assert m not in observed and m in count_by_m
        observed[m] = g[7]
    assert observed == {m:n*forwards for m,n in count_by_m.items()}
    assert sum(observed.values()) == selected['AR4_calls'] == 48*forwards
    v = tensors['output.weight']
    assert v['shape'] == [2560,248320] and v['format'] == 'Q8_0'
    vocab_bytes = 248320*2560//32*34
    assert v['logical_weight_bytes_per_matrix'] == v['span_bytes_including_padding'] == vocab_bytes
    assert vocabulary['observed_geometry'] == [[vocabulary['kernel'],32,1,1,248320*32,1,1,forwards]]
    family_bytes = sum(r['distinct_weight_bytes'] for r in groups)
    result = []
    for label, row, weight_bytes in [('selected-CU',selected,family_bytes), ('vocabulary-proxy',vocabulary,vocab_bytes)]:
        ns = row['AR4_profile_ns']
        assert type(ns) is int and ns > 0
        result.append(dict(role=label,observed_dispatches=row['AR4_calls'],observed_forwards=forwards,
            distinct_weight_bytes_per_forward=weight_bytes,
            distinct_weight_bytes_over_observed_dispatches=weight_bytes*forwards,
            observed_profile_ns=ns,profile_ms_per_forward=ns/forwards/1e6,
            distinct_weight_surface_GB_per_profile_second=weight_bytes*forwards/ns))
    return dict(groups=groups,count_by_m=count_by_m,observed_calls_by_m=observed,priced_stages=result)


actual = price(inventory,family,vocab)
negative = []
def refuse(label, call):
    try:call()
    except (AssertionError,KeyError):negative.append(label)
    else:raise AssertionError('Invalid saved cost record accepted: '+label)
for key,value in [('format','F16'),('type_code',1),('logical_weight_bytes_per_matrix',1),
                   ('span_bytes_including_padding',1),('shape',[2560,16384])]:
    bad = copy.deepcopy(inventory)
    r = next(r for r in bad['tensors'] if r['name']=='blk.0.attn_qkv.weight')
    r[key] = value
    refuse('tensor-'+key,lambda:price(bad,family,vocab))
for key,value in [('PP_calls',1),('AR4_calls',191),('AR4_profile_ns',0),('AR4_profile_ns',34.0)]:
    bad = dict(family,**{key:value})
    refuse('profile-'+key,lambda:price(inventory,bad,vocab))
bad = copy.deepcopy(family);bad['observed_geometry'][0][7] += 1
refuse('shape-call-count',lambda:price(inventory,bad,vocab))
bad = dict(vocab,AR4_calls=vocab['AR4_calls']+1)
refuse('forward-divisor',lambda:price(inventory,family,bad))
result = dict(passed=True,CPU_only=True,GPU_used=False,**actual,negative_controls=negative,
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [analysis_path,inventory_path,pins_path,Path(__file__),*[Path(p)for p in sources]]},
    scope='Distinct original tensor weight surfaces divided by saved kernel time, not measured DRAM traffic.',
    weight_addresses_joined_to_each_tensor_at_runtime=False,
    activation_duplicate_scale_and_cache_transaction_bytes_not_counted=True,
    measured_hardware_bandwidth_ceiling=False, bandwidth_bound_classification_proven=False,
    new_performance_measured=False,predicted_gain=False,normal_default_changed=False,future_grant=False)
with(H/'priced-saved-Q8.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in result.items()if k not in('groups','source_sha256')},indent=2))
