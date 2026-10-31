# SPDX-License-Identifier: MIT
"""Independent conservation and current-artifact checks for the saved intake."""
from collections import Counter
from fractions import Fraction
import csv,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
c=read(H/'costs.json');a=read(H/'q2-current.json');q=H.parent/'r655-ssm-grid4-normal8k'
p=read(q/'window-plan.json');root=q/p['label'];strong=read(root/'strong-closure.json')
assert c['source']['plan_sha256']==sha(q/'window-plan.json')
assert read(q/'decision.json')['selected']=='R654' and read(q/'publication-verification.json')['passed']
assert len(c['kernels'])==110 and len(c['families'])==26
for trace in c['traces']:
    raw=R/trace['path'];relative=str(raw.relative_to(root))
    assert sha(raw)==trace['sha256']==strong['artifact_hashes'][relative]
    arm=trace['arm'];ks=[x for x in c['kernels'] if x['arm']==arm]
    fs=[x for x in c['families'] if x['arm']==arm];proof=read(root/(('1-profile-candidate' if arm=='candidate' else '0-profile-control')+'-8192-case-review.json'))
    assert len(ks)==55 and sum(proof['prefill_counts'].values())==sum(x['calls_per_chunk']*4 for x in ks)
    assert math.isclose(sum(x['ms_per_2048_chunk'] for x in ks),proof['prefill']['kernel_ns']/4e6,abs_tol=1e-8)
    assert math.isclose(sum(x['share_percent'] for x in fs),100,abs_tol=1e-10)
    for family in fs:
        rows=[x for x in ks if x['family']==family['family']]
        assert math.isclose(sum(x['ms_per_2048_chunk'] for x in rows),family['ms_per_2048_chunk'],abs_tol=1e-8)
        assert sum(x['calls_per_chunk'] for x in rows)==family['dispatches_per_chunk']
    t=proof['prefill'];assert t['kernel_ns']-t['overlap_ns']+t['gap_ns']==t['span_ns']
assert sha(R/a['module'])==a['module_sha256'] and a['ISA']['full_function_byte_coverage']
assert sha(R/c['source']['selected_build']/'synapse-lie-bench-captured')==c['source']['selected_binary_sha256']
for source,expected in a['source_sha256'].items():assert sha(R/source)==expected
for name in ['reader','audit']:
    binding=read(H/(name+'-binding.json'))
    assert sha(R/binding['source'])==binding['source_sha256']
    assert sha(H/('reprice.py' if name=='reader' else 'audit-q2.py'))==binding['generated_sha256']
out=dict(passed=True,GPU_used=False,raw_CSVs_bound_to_strong_inventory=True,
    all110_kernel_rows_and26_family_rows_conserve_time=True,
    all_counts_and_signed_interval_totals_verified=True,current_selected_binary_and_sources_verified=True,
    full_static_function_audit_verified=True,no_new_performance_result=True)
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
