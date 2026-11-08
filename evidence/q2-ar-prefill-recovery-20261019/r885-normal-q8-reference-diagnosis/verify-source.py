# SPDX-License-Identifier: MIT
"""Check exact retained source projection; this does not execute CMake or HIP."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
sha=lambda raw:hashlib.sha256(raw).hexdigest()
read=lambda p:json.loads(p.read_bytes())
W=E/'r874-q8-weight-hint-normal-build/lie-q8-weight-hint-normal-build-20261107-r874/workspace'
original=(W/'build/canonical-executor.cpp').read_text()
assert sha(original.encode())=='e9339144a816740dcd1ba14b028dd8c4d1842b6f60ec4f04bd9c7bf625c263c6'
restored=original
for name in ['adapters/gufo-state/qwen-attention-tagged-model-entry-edits.json',
             'adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json']:
 for row in read(W/name)['edits']:
  assert restored.count(row['new'])==1
  restored=restored.replace(row['new'],row['old'])
assert sha(restored.encode())=='450ce6136d91828bc154340d12cf7be18d3b2d149f826c5d14d0a2286dc9b478'
manifest=read(R/'tests/qwen_mtp_view_reference_edits.json')['edits'];assert len(manifest)==3
for row in manifest:
 assert restored.count(row['new'])==1
 restored=restored.replace(row['new'],row['old'])
assert sha(restored.encode())=='61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7'
actual=read(H/'actual-fixed-reference-query.json')
assert actual['actual_exit_code']==actual['observed']['actual_CMake_source_query_exit_code']==0
assert actual['observed']['values']['LIE_REFERENCE_FIXED_SHA']==sha(restored.encode())
assert actual['helper_sha256']==sha((R/'tests/qwen_mtp_view_reference.cmake').read_bytes())
assert actual['manifest_sha256']==sha((R/'tests/qwen_mtp_view_reference_edits.json').read_bytes())
recipe=(R/'tests/qwen_attention_tagged_model_recipe.cmake').read_text()
assert recipe.count('${historical_reference}')==1
assert 'string(SHA256 native_reference_sha "${historical_reference}")'in recipe
assert 'file(WRITE "${OUTPUT_EXECUTOR}.native" "${restored}")'in recipe
assert 'file(WRITE "${OUTPUT_EXECUTOR}" "${code}")'in recipe
assert 'file(WRITE "${OUTPUT_HEADER}" "${declaration}")'in recipe
assert 'foreach(bad RANGE 1 9)'in recipe
out=dict(passed=True,actual_retained_executor_sha256=sha(original.encode()),
 actual_before_MTP_projection_sha256=actual['observed']['values']['LIE_REFERENCE_BEFORE_SHA'],
 historical_reference_sha256=sha(restored.encode()),exact_MTP_view_coordinates=3,
 historical_hash_unchanged=True,projection_is_not_a_compiler_input=True,
 actual_CMake_projection_query_exit_code=0,actual_full_CTest_retry=False,
 nine_CMake_refusal_cases_added_but_not_executed_yet=True,
 numerical_runtime_source_changed=False,new_GPU_work=False,future_grant=False,
 source_sha256={n:sha((R/n).read_bytes())for n in ['tests/qwen_attention_tagged_model_recipe.cmake',
 'tests/qwen_mtp_view_reference.cmake','tests/qwen_mtp_view_reference_edits.json']})
(H/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
