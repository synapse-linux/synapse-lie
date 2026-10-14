#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU catalog/state qualification only: synthetic token strings, no model forward."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def string(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw)) + raw


def encoded(value):
    if isinstance(value, bool):
        return struct.pack('<I?', 7, value)
    if isinstance(value, int):
        return struct.pack('<II', 4, value)
    if isinstance(value, float):
        return struct.pack('<If', 6, value)
    if isinstance(value, str):
        return struct.pack('<I', 8) + string(value)
    if isinstance(value, list):
        return struct.pack('<IIQ', 9, 5, len(value)) + struct.pack('<'+'i'*len(value), *value)
    if isinstance(value, dict):
        kind, count = value['element_type'], value['count']
        assert kind in (5, 8)
        # Deliberately synthetic values: the fixture cannot tokenize or infer.
        return struct.pack('<IIQ', 9, kind, count) + (string('fixture') if kind == 8 else struct.pack('<i', 1))*count
    raise TypeError(value)


def serialize(metadata, tensors):
    out = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(metadata)))
    for k, v in metadata.items():
        out += string(k) + encoded(v)
    for t in tensors:
        out += string(t['name']) + struct.pack('<I', len(t['ne']))
        out += struct.pack('<'+'Q'*len(t['ne']), *t['ne'])
        out += struct.pack('<IQ', t['type'], t['offset'])
    return out


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT/'config/glm53-compatibility-audit.json').read_text())
    tensors = json.loads((ROOT/'tests/data/glm53-tensors.json').read_text())['tensors']
    meta = dict(audit['architecture_metadata'])
    meta.update({'general.architecture':'glm5-next', 'tokenizer.ggml.model':'gpt2',
        'tokenizer.ggml.pre':'glm4', 'tokenizer.chat_template':'[gMASK]<sop> fixture',
        'tokenizer.ggml.tokens':{'element_type':8, 'count':154880},
        'tokenizer.ggml.token_type':{'element_type':5, 'count':154880},
        'tokenizer.ggml.merges':{'element_type':8, 'count':321649},
        'tokenizer.ggml.bos_token_id':154822, 'tokenizer.ggml.padding_token_id':154821,
        'tokenizer.ggml.eos_token_id':154820, 'tokenizer.ggml.eot_token_id':154827,
        'tokenizer.ggml.eom_token_id':154829})
    journal = []

    def run(label, metadata=meta, catalog=tensors, expected=0, diagnostic=None):
        raw = serialize(metadata, catalog)
        path = work/('valid.catalog' if expected == 0 else 'mutation.catalog')
        path.write_bytes(raw)
        command = [str(executable), str(path), str(audit['model_identity']['st_size'])]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        journal.append(dict(case=label, input_sha256=hashlib.sha256(raw).hexdigest(),
            input_bytes=len(raw), command=command, exit_code=result.returncode,
            stdout=result.stdout, stderr=result.stderr))
        (work/'results.json').write_text(json.dumps(journal, indent=2)+'\n')
        assert result.returncode == expected, (label, result.returncode, result.stderr)
        if diagnostic:
            assert diagnostic in result.stderr, (label, result.stderr)

    run('original-catalog-geometry/synthetic-tokenizer')
    for suffix, value in [('context_length',0), ('embedding_length',2560),
            ('trunk_block_count',46), ('nextn_predict_layers',0),
            ('expert_used_count',10), ('attention.rope_dimension_count',64),
            ('linear_attention.conv_kernel',3), ('expert_weights_norm',False),
            ('swiglu_limit',float('nan')), ('hyper_connection.epsilon',0.0)]:
        m = copy.deepcopy(meta)
        m['glm5-next.'+suffix] = value
        run('metadata-'+suffix,m,expected=2,diagnostic='Unsupported GLM5.3 contract:')
    for key, value in [('general.architecture','qwen4exp'),('tokenizer.ggml.pre','qwen35'),
            ('tokenizer.ggml.eos_token_id',154880), ('tokenizer.ggml.eot_token_id',154820)]:
        m = copy.deepcopy(meta); m[key] = value
        run(key,m,expected=2,diagnostic='Unsupported GLM5.3 contract:')
    m = copy.deepcopy(meta); m['glm5-next.layer_types'][3] = 0
    run('layer-order',m,expected=2,diagnostic='layer_types order')
    m = copy.deepcopy(meta); m['tokenizer.ggml.tokens']['count'] -= 1
    run('vocab-count',m,expected=2,diagnostic='tokenizer.ggml.tokens')
    m = copy.deepcopy(meta); del m['glm5-next.expert_count']
    run('missing-metadata',m,expected=2,diagnostic='expert_count')
    for key in ('blk.0.kda_q.weight','blk.3.ffn_gate_exps.weight','blk.45.nextn.hnorm.weight'):
        ts = [t for t in tensors if t['name'] != key]
        run('missing-'+key,catalog=ts,expected=2,diagnostic=key)
    ts = copy.deepcopy(tensors)
    next(t for t in ts if t['name']=='blk.0.kda_q.weight')['type'] = 10
    run('q4-dense-must-not-be-q2',catalog=ts,expected=2,diagnostic='blk.0.kda_q.weight')
    ts = copy.deepcopy(tensors)
    next(t for t in ts if t['name']=='blk.3.ffn_gate_exps.weight')['ne'][2] = 287
    run('expert-count-shape',catalog=ts,expected=2,diagnostic='blk.3.ffn_gate_exps.weight')
    ts = copy.deepcopy(tensors); ts[-1]['name'] = ts[0]['name']
    run('duplicate-tensor',catalog=ts,expected=1,diagnostic='Duplicate GGUF tensor name')
    ts = copy.deepcopy(tensors); ts[1]['offset'] = ts[0]['offset']
    run('overlap',catalog=ts,expected=1,diagnostic='extent')
    ts = copy.deepcopy(tensors); ts[0]['offset'] = (1 << 64)-32
    run('extent-overflow',catalog=ts,expected=1,diagnostic='extent')
    ts = copy.deepcopy(tensors); ts[0]['type'] = 13
    run('foreign-quantization',catalog=ts,expected=2,diagnostic='Unsupported format/shape')
    print(f'{len(journal)} GLM catalog/state CPU cases passed; no inference or GPU access')


if __name__ == '__main__':
    main()
