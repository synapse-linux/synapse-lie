# SPDX-License-Identifier: MIT
"""Reconcile existing early/late requests with saved instrumented target intervals."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cost=json.loads((H/'closed-profile-costs.json').read_text());descriptor=json.loads((H/'descriptor-resource-check/result.json').read_text());assert cost['passed']and descriptor['passed'];rows=[]
for late in [False,True]:
 arms=[]
 for p in cost['profiles']:
  chunks=[c for c in p['chunks']if c['late_V']is late]
  arms.append(dict(candidate=p['candidate'],chunks=len(chunks),calls=sum(c['target_calls']for c in chunks),target_ns=sum(c['target_ns']for c in chunks)))
 a,b=arms;assert a['calls']==b['calls']==(1152 if late else 372)
 rows.append(dict(envelope='late'if late else'early',existing_compile_time_late_V=late,arms=arms,target_delta_ns=b['target_ns']-a['target_ns'],control_target_share_percent=100*a['target_ns']/cost['profiles'][0]['target_ns'],descriptor_comparison=descriptor['comparison']['late'if late else'early']))
assert sum(x['target_delta_ns']for x in rows)==cost['profiles'][1]['target_ns']-cost['profiles'][0]['target_ns']
assert sum(x['arms'][0]['calls']for x in rows)==1524
q=dict(passed=True,CPU_only=True,GPU_used=False,new_GPU_work=False,pre_existing_kernel_envelopes=True,context_cutoff_fitted=False,model_selection_decided=False,unprofiled_model_performance_assessed=False,causal_hardware_explanation_proven=False,actual_occupancy_measured=False,source_profile_costs_sha256=sha(H/'closed-profile-costs.json'),descriptor_resource_result_sha256=sha(H/'descriptor-resource-check/result.json'),postprocessor_sha256=sha(Path(__file__)),rows=rows)
(H/'descriptor-profile-envelopes.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,existing_envelopes=len(rows),late_parent_target_share_percent=rows[1]['control_target_share_percent'])))
