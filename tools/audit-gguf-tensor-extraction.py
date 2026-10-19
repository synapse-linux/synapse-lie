#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit tensor storage extraction against its actual selected predecessor."""
import argparse,difflib,hashlib,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];reference=root/'.deps/gufo-state-access-refactor-e-provider-r49-20261016'
manifest=json.loads((root/'adapters/gufo-state/gguf-tensors-owned-edits.json').read_text())
changed={e['path'] for e in manifest['edits']}
for e in manifest['edits']:
 assert (reference/e['path']).read_text()==e['old'],e['path']
 assert (a.source/e['path']).read_text()==e['new'],e['path']
 if e['path'].endswith('gguf_reader.hpp'):
  assert 'std::vector<GgufTensorInfo>' not in e['new'] and 'tensor_index_' not in e['new']
  assert 'std::vector<std::uint64_t> dimensions' not in e['new']
 if e['path'].endswith('gguf_reader.cpp'):
  assert 'ReadPod' not in e['new'] and 'ReadString' not in e['new'] and 'quant::EncodedSizeBytes' not in e['new']
  continue
 if e['path'].endswith('gguf_reader.hpp'):continue
 # Exact consumer-body preservation after the declared non-owning projection
 # substitutions. No numerical expression, dispatch or dtype change is allowed.
 old=e['old'];expected=old;names=[]
 def binding(m):names.append(m[1]);return 'const auto '+m[1]+' ='+m[2]
 expected=re.sub(r'const auto\* (\w+) =(\s*reader(?:\.|->)FindTensor\()',binding,expected)
 for name in names:
  expected=re.sub(r'\b'+re.escape(name)+r' == nullptr','!'+name,expected)
  expected=re.sub(r'\b'+re.escape(name)+r' != nullptr',name+'.has_value()',expected)
 expected=expected.replace('reader.FindTensor("d2t") != nullptr','reader.FindTensor("d2t").has_value()')
 expected=expected.replace('tensor->dimensions != std::vector<std::uint64_t>(shape)','!std::ranges::equal(tensor->dimensions,shape)')
 assert expected==e['new'],e['path']
unchanged={}
for old in sorted((reference/'src').rglob('*')):
 if not old.is_file():continue
 name=str(old.relative_to(reference))
 if name in changed:continue
 new=a.source/name;assert new.is_file() and new.read_bytes()==old.read_bytes(),name
 unchanged[name]=hashlib.sha256(new.read_bytes()).hexdigest()
# Shared C17 geometry implementation moves verbatim, changing only the local
# error helper; broader GLM format policy is not copied into Qwen acceptance.
old=subprocess.check_output(['git','show','b4cdf0d9:src/gguf.c'],cwd=root,text=True)
a0=old.index('lie_status lie_gguf_type_geometry(');b0=old.index('\nstatic int compare_tensor_offset',a0)
fn=old[a0:b0].replace('return error(e,','return lie_gguf_decode_error(e,')
new=(root/'src/gguf_geometry.c').read_text()
normalize=lambda s:re.sub(r'\s+','',s)
assert normalize(fn) in normalize(new)
assert (root/'src/gguf.c').read_text()==old[:a0]+old[b0:]
owned={}
for folder in ['kernels/hip','src/models/glm53']:
 for path in sorted((root/folder).rglob('*')):
  if not path.is_file():continue
  name=str(path.relative_to(root));prior=subprocess.check_output(['git','show','b4cdf0d9:'+name],cwd=root)
  assert path.read_bytes()==prior,name;owned[name]=hashlib.sha256(prior).hexdigest()
report={'passed':True,'baseline':'b4cdf0d9','C17_tensor_index_and_dimension_ownership':True,
 'private_consumer_bodies_equal_after_view_binding_substitution':True,
 'shared_C17_geometry_body_preserved':True,'GLM_parser_equal_after_geometry_extraction':True,
 'unchanged_provider_sources':unchanged,'unchanged_HIP_and_GLM_sources':owned,
 'GPU_execution':False,'performance_assessed':False}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'passed':True,'unchanged_provider_sources':len(unchanged),'unchanged_HIP_and_GLM_sources':len(owned)}))
