# SPDX-License-Identifier: MIT
import hashlib,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;R=HERE.parents[1]
spec=importlib.util.spec_from_file_location('stage_compose',HERE/'ssm-buffer-stages-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
candidate,proof=m.compose(raw)
assert proof['reverse_projection_exact'] and proof['no_guard_removed']
assert proof['canonical_sha256']==hashlib.sha256(raw).hexdigest()
negatives=0
for old,new in[(b'  fetch_stage(0);',b'  fetch_stage(1);'),
  (b'#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(1);',b'#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(3);'),
  (b'#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(2);',b'#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(3);')]:
    for bad in(raw.replace(old,new),raw+old):
        try:m.compose(bad)
        except AssertionError:negatives+=1
        else:raise AssertionError('Changed/duplicate stage anchor accepted')
assert negatives==6
print(json.dumps(dict(passed=True,GPU_used=False,composition_negatives=negatives,marks=4)))
