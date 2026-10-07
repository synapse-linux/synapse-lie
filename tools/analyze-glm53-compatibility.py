#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize saved header/source observations; never opens a model or GPU."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'evidence/glm53-compatibility-audit-r1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    header = json.loads((EVIDENCE/'model-header.stdout').read_text())
    hf = json.loads((EVIDENCE/'upstream/model-config.json').read_text())['text_config']
    m = header['metadata']
    p = 'glm5-next.'
    assert m['general.architecture'] == 'glm5-next'
    checks = {
        'trunk_block_count':'num_hidden_layers', 'nextn_predict_layers':'num_nextn_predict_layers',
        'context_length':'max_position_embeddings', 'embedding_length':'hidden_size',
        'vocab_size':'vocab_size', 'feed_forward_length':'intermediate_size',
        'expert_feed_forward_length':'moe_intermediate_size', 'expert_count':'n_routed_experts',
        'expert_used_count':'num_experts_per_tok', 'expert_shared_count':'n_shared_experts',
        'leading_dense_block_count':'first_k_dense_replace', 'expert_weights_scale':'routed_scaling_factor',
        'expert_weights_norm':'norm_topk_prob', 'swiglu_limit':'swiglu_limit',
        'attention.head_count':'num_attention_heads', 'attention.key_length':'qk_nope_head_dim',
        'attention.value_length':'v_head_dim', 'attention.q_lora_rank':'q_lora_rank',
        'attention.kv_lora_rank':'kv_lora_rank', 'attention.rope_dimension_count':'qk_rope_head_dim',
        'attention.indexer.head_count':'index_n_heads', 'attention.indexer.key_length':'index_head_dim',
        'attention.indexer.top_k':'index_topk', 'attention.indexer.pool_size':'index_kpool',
        'hyper_connection.count':'hc_mult', 'hyper_connection.sinkhorn_iterations':'hc_sinkhorn_iters',
    }
    assert all(m[p+a] == hf[b] for a,b in checks.items())
    assert m[p+'layer_types'][:-1] == [0 if t=='linear_attention' else 1 for t in hf['layer_types']]
    assert m[p+'block_count'] == m[p+'trunk_block_count']+m[p+'nextn_predict_layers']
    shapes = collections.defaultdict(set)
    totals = collections.Counter()
    codecs = {0:(1,4),30:(1,2),8:(32,34),12:(256,144),16:(256,66),10:(256,84)}
    previous_end = 0
    for t in sorted(header['tensors'],key=lambda t:t['offset']):
        block,width = codecs[t['type']]
        assert t['ne'][0]%block == 0
        size = math.prod(t['ne'])//block*width
        assert t['offset'] >= previous_end and t['offset']%32 == 0
        previous_end = t['offset']+size
        assert header['data_offset']+previous_end <= header['identity']['st_size']
        totals[t['type_name']] += size
        role = '.'.join(t['name'].split('.')[2:]) if t['name'].startswith('blk.') else t['name']
        shapes[role].add((t['type_name'],tuple(t['ne'])))
    assert header['data_offset']+previous_end == header['identity']['st_size']
    assert shapes['ffn_gate_exps.weight'] == {('IQ2_XXS',(4096,2048,288))}
    assert shapes['ffn_up_exps.weight'] == shapes['ffn_gate_exps.weight']
    assert shapes['ffn_down_exps.weight'] == {('Q2_K',(2048,4096,288))}
    assert shapes['kda_q.weight'] == {('Q4_K',(4096,8192))}
    assert shapes['kda_k.weight'] == shapes['kda_q.weight']
    assert shapes['hc_attn_fn.weight'] == {('BF16',(16384,24))}
    reference = json.loads((EVIDENCE/'upstream/antirez-glm-branch.json').read_text())['commit']['sha']
    report = dict(schema='synapse-lie.glm53-compatibility-audit.v1',
        source_branch='feature/glm53-flash-antirez', source_checkpoint='fe604cf8',
        model_path=header['path'], model_identity=header['identity'],
        model_catalog_bytes=header['catalog_end'], model_catalog_sha256=header['catalog_sha256'],
        tensor_payload_read=False, gpu_run=False, model_modified=False,
        architecture=m['general.architecture'], source_model_revision=m['general.source.revision'],
        architecture_metadata={k:v for k,v in m.items() if k.startswith(p)},
        tensor_count=header['tensor_count'], type_counts=header['type_counts'],
        tensor_payload_bytes_by_type=dict(totals), tensor_payload_bytes=sum(totals.values()),
        roles={k:[dict(type=typ,ne=list(ne)) for typ,ne in sorted(v)] for k,v in sorted(shapes.items())},
        official_config_equal_fields=list(checks), official_layer_order_matches=True,
        tokenizer=dict(pre=m['tokenizer.ggml.pre'],bos=m['tokenizer.ggml.bos_token_id'],
            stop_ids=[m[k] for k in ('tokenizer.ggml.eos_token_id','tokenizer.ggml.eot_token_id','tokenizer.ggml.eom_token_id')],
            gguf_padding=m['tokenizer.ggml.padding_token_id'],official_config_padding=hf['pad_token_id'],
            padding_difference_requires_explicit_handling=True,
            chat_template_sha256=hashlib.sha256(m['tokenizer.chat_template'].encode()).hexdigest()),
        antirez_reference_pin=reference, source_verification=json.loads((EVIDENCE/'source-verification.json').read_text()),
        command_exits={name:json.loads((EVIDENCE/(name+'-command.json')).read_text())['exit_code']
                       for name in ('cpu-header','model-header')},
        gaps=['glm5-next loader and exact tensor binder',
              'KDA recurrence/three convolution histories; not Qwen GDN',
              'NoPE MLA, k-pool DSA selection and latent cache',
              'mHC Sinkhorn; not the Qwen low-rank HC mixer',
              'Q4_K dense KDA projections; Qwen dense binder rejects this format',
              'GLM sigmoid MoE routing/clamp and new 4096/2048/288/8 geometry',
              'glm4 tokenizer, GLM chat/tool rendering and three stop tokens',
              'GLM-owned state geometry, restore identity, rollback and memory admission',
              'embedded MTP block and optional vision sidecar qualification'],
        runtime_ready=False, performance_qualified=False, quality_qualified=False,
        scope='Metadata/source compatibility audit only. Existing format codecs do not establish GLM execution support.')
    report['upstream_reference_files'] = [
        row for name in ('fetch-receipts.json', 'source-fetch-receipts.json',
                         'glm-source-fetch-receipts.json')
        for row in json.loads((EVIDENCE/'upstream'/name).read_text())]
    report['collection'] = json.loads((EVIDENCE/'collection.json').read_text())
    out=ROOT/'config/glm53-compatibility-audit.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(report=str(out),tensor_count=report['tensor_count'],
        payload_GiB=report['tensor_payload_bytes']/2**30,config_fields_equal=len(checks),
        runtime_ready=False)))


if __name__ == '__main__':
    main()
