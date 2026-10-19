#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract selected original metadata planners for independent CPU oracles."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1]
a.output.mkdir(parents=True,exist_ok=True)
new=json.loads((root/'adapters/gufo-state/qwen-catalog-owned-edits.json').read_text())['edits']
old={e['path']:e['old'] for e in new};current={e['path']:e['new'] for e in new}
# The original selected reader implementation is retained in its preceding
# manifest; the new manifest changes only its header's borrowed native hook.
for e in json.loads((root/'adapters/gufo-state/gguf-reader-owned-edits.json').read_text())['edits']:old.setdefault(e['path'],e['new'])
for flavor,files in [('reference',old),('candidate',current)]:
 for name,text in files.items():
  if name.endswith('engine.cpp'):continue
  out=a.output/flavor/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(text)
text=old['src/models/qwen38_flash_next/weights.cpp']
def function(signature):
 start=text.index(signature);at=text.index('{',start)+1;depth=1
 while depth:depth+=(text[at]=='{')-(text[at]=='}');at+=1
 return text[start:at]
(a.output/'recording-layer.inc').write_text('// SPDX-License-Identifier: MIT\n// Exact selected original planner bodies; recording Get supplies no tensor payload.\n'+function('  HcMixer Mixer(')+'\n'+function('  LayerWeights Layer(')+'\n')

import re
config=old['src/models/qwen38_flash_next/config.hpp'];body=config[config.index('  std::uint32_t num_layers{'):config.index('  [[nodiscard]] std::uint32_t HcDim()')]
body=re.sub(r'//[^\n]*','',body)
pattern=r'std::(uint32_t|int32_t|uint64_t)\s+(\w+)\s*\{[^}]*\}\s*;|float\s+(\w+)\s*\{[^}]*\}\s*;|std::array<std::(uint32_t|uint64_t),\s*(\w+)>\s+(\w+)\s*\{\}\s*;'
lines=[];count=0
for m in re.finditer(pattern,body):
 count+=1
 if m[2]:lines.append('assert(native.'+m[2]+'==old->'+m[2]+');')
 elif m[3]:lines.append('assert(std::bit_cast<uint32_t>(native.'+m[3]+')==std::bit_cast<uint32_t>(old->'+m[3]+'));')
 else:lines.append('for(size_t i=0;i<old->'+m[6]+'.size();++i)assert(native.'+m[6]+'[i]==old->'+m[6]+'[i]);')
assert count==41
(a.output/'compare-config.inc').write_text('// SPDX-License-Identifier: MIT\n'+ '\n'.join(lines)+'\n')
header=old['src/models/qwen38_flash_next/weights.hpp'];at=header.index('struct LayerWeights {');end=header.index('\n};',at)
fields=re.findall(r'\b(TensorRef|HcMixer)\s+(\w+)\s*;',header[at:end])
(a.output/'compare-layer.inc').write_text('// SPDX-License-Identifier: MIT\n'+'\n'.join('compare_'+('tensor' if t=='TensorRef' else 'mixer')+'(n.'+name+',r.'+name+');' for t,name in fields)+'\n')
