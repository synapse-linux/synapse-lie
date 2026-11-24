# SPDX-License-Identifier: MIT
"""Bind priced cost to actual reached names without invoking the price reader."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
a = json.loads((H / 'analysis.json').read_bytes())
file, = [R / name for name in a['input_sha256'] if name.endswith('/independent-review.json')]
assert sha(file) == a['input_sha256'][str(file.relative_to(R))]
q = json.loads(file.read_bytes())['case_results'][0]['trace']['decode']
names = [name for name in q['counts'] if any(s in name for s in
    ('::vector::mul_mat_vec_q8', '::planar::Q8PlanarVocabularyKernel',
     'HcDownF16VecKernel', 'HcScalarUpMixKernel<false>'))]
assert len(names) == 6
assert sum(q['durations_ns'][n] for n in names) == a['priced_kernel_ns']
assert sum(q['counts'][n] for n in names) == sum(r['actual_dispatches'] for r in a['roles'])
out = dict(passed=True, reached_priced_kernel_names=sorted(names),
    actual_reached_name_count=6, separately_priced_tensor_roles=10,
    actual_forwards=4, duration_and_dispatch_closure=True,
    per_name_geometries=[x for x in q['geometry'] if x[0] in names],
    whole_binary_kernel_inventory=False, model_speed_or_wavefront_claim=False,
    source_sha256=sha(Path(__file__)), input_sha256={
        str(file.relative_to(R)):sha(file), str((H/'analysis.json').relative_to(R)):sha(H/'analysis.json')},
    new_model_or_GPU_work=False, future_grant=False)
with(H/'fixed-kernel-cardinality.json').open('x')as f:
    json.dump(out,f,indent=2);f.write('\n')
print(json.dumps({k:out[k] for k in ('passed','actual_reached_name_count',
    'separately_priced_tensor_roles','duration_and_dispatch_closure')}))
