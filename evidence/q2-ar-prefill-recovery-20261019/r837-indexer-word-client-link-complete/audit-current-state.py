# SPDX-License-Identifier: MIT
"""Check canonical aliases and unchanged frozen build inputs after publication."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
current=read(H.parent/'CURRENT.json')
result=read(H/'final-checks.json')
for name in ['latest_release','active_runtime','active_gpu_window','active_window','latest_build_attempt']:
    assert current[name]['label']==result['label'],name
    assert current[name]['release_sha256']==result['release_sha256'],name
    assert not current[name]['owned_GPU_work_remaining'],name
for name,pin in read(H/'package/workspace-inputs.json').items():
    if name.startswith(('tools/','include/','src/','kernels/','third_party/'))or name=='LICENSE':
        assert hashlib.sha256((R/name).read_bytes()).hexdigest()==pin['sha256'],name
assert not result['GPU_used']and not result['performance_measured']and result['actual_CTests']==7
out=dict(passed=True,current_sources_match_actual_frozen_link=True,
    canonical_runtime_aliases_closed=True,normal_selected='R757',GPU_numerics_pending=True)
(H/'current-state-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
