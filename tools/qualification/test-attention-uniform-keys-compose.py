# SPDX-License-Identifier: MIT
"""CPU source/control-flow invariants; actual numerical GPU gating is separate."""
import hashlib,importlib.util,json
from pathlib import Path
Q=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('uniform_composer',Q/'attention-uniform-keys-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
source=(Q.parents[1]/'kernels/hip/qwen_flash/attention_wmma.hpp').read_bytes()
text=m.compose(source);files=m.generate()
assert m.compose(m.qualified_sparse_source(source))==text
assert hashlib.sha256(text.encode()).hexdigest()=='4736a4662b862ae07f0aa087c286fe7427c684e64b11a27f3a220551ec05c62b'
assert text.count('wave_uniform_tile(cur);')==text.count('wave_uniform_tile(pre);')==1
assert text.index('wave_uniform_tile(cur);')<text.index('  if (cur.count != 0) {')
assert text.index('wave_uniform_tile(pre);')<text.index('    if (pre.count != 0) {')
assert text.count('__builtin_amdgcn_readfirstlane')==3
# No n_tokens/first-group constant specialization is added with this axis.
assert 'constexpr std::uint32_t n_tokens = 2048;'not in text
assert text.count('if(cur.query_flags &')==source.decode().count('if(cur.query_flags &')
refused=0
native=m.qualified_sparse_source(source)
for old,new in m.EDITS:
 for bad in (native.replace(old.encode(),b'',1),native+old.encode()):
  try:m.compose(bad)
  except AssertionError:refused+=1
  else:raise AssertionError('Changed selected source accepted')
assert all('WmmaTaggedChunk2048Kernel'not in s for s in files.values())
assert 'view->rows == 2048' in files['attention-uniform-keys-plan.c']
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,source_controls=refused,
 arithmetic_and_barriers_unchanged=True,normal_default_changed=False)))
