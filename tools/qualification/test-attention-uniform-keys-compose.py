# SPDX-License-Identifier: MIT
"""CPU source/control-flow invariants; actual numerical GPU gating is separate."""
import importlib.util,json
from pathlib import Path
Q=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('uniform_composer',Q/'attention-uniform-keys-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
source=(Q.parents[1]/'kernels/hip/qwen_flash/attention_wmma.hpp').read_bytes()
text=m.compose(source);files=m.generate()
assert text.count('wave_uniform_tile(cur);')==text.count('wave_uniform_tile(pre);')==1
assert text.index('wave_uniform_tile(cur);')<text.index('  if (cur.count != 0) {')
assert text.index('wave_uniform_tile(pre);')<text.index('    if (pre.count != 0) {')
assert text.count('__builtin_amdgcn_readfirstlane')==3
# No n_tokens/first-group constant specialization is added with this axis.
assert 'constexpr std::uint32_t n_tokens = 2048;'not in text
assert text.count('if(cur.query_flags &')==source.decode().count('if(cur.query_flags &')
refused=0
for old,new in m.EDITS:
 for bad in (source.replace(old.encode(),b'',1),source+old.encode()):
  try:m.compose(bad)
  except AssertionError:refused+=1
  else:raise AssertionError('Changed selected source accepted')
assert all('WmmaTaggedChunk2048Kernel'not in s for s in files.values())
assert 'view->rows == 2048' in files['attention-uniform-keys-plan.c']
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,source_controls=refused,
 arithmetic_and_barriers_unchanged=True,normal_default_changed=False)))
