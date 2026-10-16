#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the metadata-only port against its selected reader and numerical baseline."""
import argparse,hashlib,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'adapters/gufo-state/gguf-metadata-owned-edits.json').read_text())
for e in manifest['edits']:
 assert (a.source/e['path']).read_text()==e['new'],e['path']
reader=next(e for e in manifest['edits'] if e['path']=='src/core/gguf_reader.cpp')
def section(s,start,end):return s[s.index(start):s.index(end,s.index(start))]
assert section(reader['old'],'  // Parse tensor infos','const GgufMetadataValue*')==section(reader['new'],'  // Parse tensor infos','const GgufMetadataValue*')
assert reader['old'][reader['old'].index('const GgufTensorInfo*'):]==reader['new'][reader['new'].index('const GgufTensorInfo*'):]
assert 'metadata_.reserve' not in reader['new'] and 'std::get_if' not in section(reader['new'],'const GgufMetadataValue*','const GgufTensorInfo*')
header=next(e for e in manifest['edits'] if e['path']=='src/core/gguf_reader.hpp')['new']
assert 'std::variant' not in header and 'std::unordered_map<std::string_view, GgufMetadataValue>' not in header
# Selected reader parsing/lifetimes change; every other source follows the exact
# declared five-file edit manifest. Model execution is not part of those edits.
reference=root/'.deps/gufo-state-access-refactor-e-provider-r48-20261016'
changed={e['path'] for e in manifest['edits']};unchanged={}
for old in sorted((reference/'src').rglob('*')):
 if not old.is_file():continue
 rel=str(old.relative_to(reference))
 if rel in changed:continue
 new=a.source/rel
 assert new.is_file() and old.read_bytes()==new.read_bytes(),rel
 unchanged[rel]=hashlib.sha256(new.read_bytes()).hexdigest()
first_party={}
for folder in ['kernels/hip','src/models/glm53']:
 for file in sorted((root/folder).rglob('*')):
  if not file.is_file():continue
  rel=str(file.relative_to(root))
  old=subprocess.check_output(['git','show','311b971a:'+rel],cwd=root)
  assert file.read_bytes()==old,rel
  first_party[rel]=hashlib.sha256(old).hexdigest()
report={'passed':True,'baseline':'311b971a','tensor_parser_geometry_byte_identical':True,
 'tensor_getters_config_and_weight_format_labels_byte_identical':True,
 'CPP_persistent_metadata_storage_removed':True,'unchanged_provider_sources':unchanged,
 'unchanged_HIP_and_GLM_sources':first_party,'GPU_execution':False,'performance_assessed':False}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'passed':True,'unchanged_provider_sources':len(unchanged),'unchanged_HIP_and_GLM_sources':len(first_party)}))
