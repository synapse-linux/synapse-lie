# SPDX-License-Identifier: MIT
"""Bind declared model loans to the exact compiled owner's allocation formulas."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;B=H.parent/'r640-attention-wave-model-preparation'
source=B/'model-executor.cpp';text=source.read_text();tests=json.loads((B/'integration-tests.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest()==tests['canonical_private_executor_sha256']
needles=[
 'const std::size_t T = e->options_.max_batch;',
 'auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };',
 's.q = f32(T * c.AttentionQDim());',
 's.attn_gate = f32(T * c.AttentionQDim());',
 's.ctx = f32(T * c.AttentionQDim());',
 's.mask = Alloc<std::uint32_t>(a, T * e->mask_words_, error_msg);',
 'at.k_cache =\n          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,',
 'at.v_cache =\n          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,',
 'const std::size_t kv_row = c.AttentionKvDim();',
 'c.compress_ratio, mask_words_, options_.max_batch, max_context,',
 'static_cast<std::size_t>(n_tokens) * c.AttentionQDim() * sizeof(float);',
 '(static_cast<std::size_t>(start_pos) + n_tokens) * kv_row * sizeof(__half);']
records=[]
for needle in needles:
 assert text.count(needle)==1,needle
 records.append(dict(fragment=needle,line=text[:text.index(needle)].count('\n')+1))
# Admitted n/end bounds come from the already tested unchanged C17 owner.
policy=Path('src/models/qwen_attention_wave_model.c');p=policy.read_text()
for fragment in ['r->rows>r->scratch_rows','r->start_pos>r->context_capacity',
 'r->rows>r->context_capacity-r->start_pos','r->start_pos>262144-r->rows']:
 assert fragment in p
result=dict(passed=True,source_only=True,GPU_used=False,model_inference=False,
 compiled_executor_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
 policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
 owner_and_loan_formulas=records,
 conclusion='Declared active-prefix KV spans use the actually allocated full max_context rows; query/gate/output/mask spans use the same max_batch scratch owner,checked before borrowing.',
 no_assumed_compressed_KV_allocation=True,new_runtime_memory_checker_claimed=False,
 numerical_or_performance_result=False)
(H/'source-extents-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,source_only=True,GPU_used=False,fragments=len(records))))
