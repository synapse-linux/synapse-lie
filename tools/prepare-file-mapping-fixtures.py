#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract selected reader sources for CPU temporary-file ownership fixtures."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',action='store_true');p.add_argument('--all',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]
manifests=['file-mapping-owned-edits.json'] if a.reference else ['gguf-tensors-owned-edits.json','gguf-reader-owned-edits.json']
selected={}
for manifest in manifests:
 for e in json.loads((root/'adapters/gufo-state'/manifest).read_text())['edits']:selected[e['path']]=e
for e in selected.values():
 if a.all or e['path'] in ['src/core/gguf_reader.hpp','src/core/gguf_reader.cpp']:
  path=a.output/e['path'];path.parent.mkdir(parents=True,exist_ok=True);path.write_text(e['new'])
