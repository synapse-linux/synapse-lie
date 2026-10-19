#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit GLM registry ownership while preserving every numerical body."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
baseline = '79c42755'
def original(name):
    return subprocess.check_output(['git', 'show', baseline + ':' + name], cwd=root, text=True)
def function(text, signature):
    start = text.index(signature)
    at = text.index('{', start) + 1
    depth = 1
    while depth:
        depth += (text[at] == '{') - (text[at] == '}')
        at += 1
    return text[start:at]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

name = 'src/models/glm53/gpu.hip.cpp'
old, new = original(name), (root / name).read_text()
old_record = old[old.index('struct lie_glm53_gpu_buffer {'):old.index('struct lie_glm53_gpu {')]
header = (root / 'src/models/glm53/gpu_buffer_registry.h').read_text()
new_record = header[header.index('struct lie_glm53_gpu_buffer {'):header.index('typedef struct {')]
def fields(text):
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    return re.sub(r'\s+', '', text).replace('structlie_glm53_gpu*owner;', 'lie_glm53_gpu*owner;')
assert fields(old_record) == fields(new_record), 'Descriptor field/layout change'
restored = new.replace('#include "gpu_buffer_registry.h"\n', '')
restored = restored.replace('struct lie_glm53_gpu {', old_record + 'struct lie_glm53_gpu {', 1)
restored = restored.replace('lie_glm53_gpu_buffer_registry buffer_registry;', 'lie_glm53_gpu_buffer *buffers;')
restored = restored.replace(function(restored, 'static lie_status release_buffers('),
                             function(old, 'static lie_status release_buffers('))
restored = restored.replace('auto *b=lie_glm53_gpu_buffer_new(g);',
    'auto *b=static_cast<lie_glm53_gpu_buffer *>(std::calloc(1,sizeof(lie_glm53_gpu_buffer)));')
restored = restored.replace('lie_glm53_gpu_buffer_discard(b);', 'std::free(b);')
restored = restored.replace('b->bytes=bytes; lie_glm53_gpu_buffer_link(&g->buffer_registry,b);',
    'b->owner=g; b->bytes=bytes; b->next=g->buffers; g->buffers=b;')
assert restored == old, 'Unaccounted GPU shim/algorithm change'
name = 'src/models/glm53/numeric.hip.inc'
old, new = original(name), (root / name).read_text()
restored = new.replace('auto *b=lie_glm53_gpu_buffer_new(g);',
    'auto *b=static_cast<lie_glm53_gpu_buffer *>(std::calloc(1,sizeof(lie_glm53_gpu_buffer)));')
restored = restored.replace('lie_glm53_gpu_buffer_discard(b);', 'std::free(b);')
restored = restored.replace('lie_glm53_gpu_buffer_link(&g->buffer_registry,b);', 'b->next=g->buffers; g->buffers=b;')
assert restored == old, 'Unaccounted registration/view/numerical change'
unchanged = {}
for folder in ['src/models/glm53', 'kernels/hip']:
    for path in sorted((root / folder).rglob('*')):
        if not path.is_file():
            continue
        name = str(path.relative_to(root))
        if name in ['src/models/glm53/gpu.hip.cpp', 'src/models/glm53/numeric.hip.inc',
                    'src/models/glm53/gpu_buffer_registry.h', 'src/models/glm53/gpu_buffer_registry.c']:
            continue
        assert path.read_text() == original(name), name
        unchanged[name] = sha(path)
report = {'passed': True, 'baseline': baseline,
          'original_descriptor_fields_and_order_preserved': True,
          'only_metadata_allocation_link_and_retirement_moved_to_C17': True,
          'SDK_order_calls_error_messages_numerics_dispatch_preserved': True,
          'unchanged_HIP_and_GLM_sources': unchanged,
          'GPU_execution': False, 'performance_assessed': False}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'passed': True, 'unchanged_HIP_and_GLM_sources': len(unchanged)}))
