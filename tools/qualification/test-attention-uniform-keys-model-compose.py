# SPDX-License-Identifier: MIT
"""Identity-only C17 model integration over the canonical shared owner."""
import importlib.util,json
from pathlib import Path
Q=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('model_compose',Q/'attention-uniform-keys-model-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
f=m.generate();body=f['attention-uniform-keys-model-submit.c']
assert '#include "src/models/qwen_attention_tagged_submit.c"'in body
assert 'lie_qwen_attention_model_view_plan(r,v,&plan)'in body
assert 'LIE_DIAG_ATTENTION_UNIFORM_KEYS'in body
assert body.count('_resident(plan.native.late_v)')==2
assert 'candidate ? lie_diag_attention_uniform_keys_submit(v,stream)==0' in body
assert 'lie_diag_attention_qk_tagged_submit(v,stream)==0'in body
assert 'lie_qwen_attention_tagged_model_submit_automatic('in body
assert all('"LIE_DIAG_ATTENTION_CHUNK2048"'not in text for text in f.values())
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,shared_C17_owner_preserved=True,original_device_object_import_required=True)))
