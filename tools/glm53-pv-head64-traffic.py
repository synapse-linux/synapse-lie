#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Count source-requested GLM sparse-PV value bytes; never time a GPU."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/models/glm53/qwen_latent_prefill.hip.cpp"
LAYOUT = ROOT / "src/models/glm53/latent_prefill_layout.c"
SELECTOR = ROOT / "src/models/glm53/index_select_batch.hip.inc"
PROMPTS = (16384, 131072, 262144, 1048576)
DSA_LAYERS = 11
SPARSE_START = 2048
VALUE_BYTES = 512 * 2


def selected_slots(prompt):
    """Maximum valid selected slots for visible positions 2049..prompt."""
    queries = prompt - SPARSE_START
    cycles, remainder = divmod(queries, 4)
    return queries * 2048 + cycles * 6 + sum((1, 2, 3, 0)[:remainder])


def source_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    source = SOURCE.read_text()
    layout = LAYOUT.read_text()
    selector = SELECTOR.read_text()
    required = (
        "kPvHeads=64,kPvThreads=512",
        "kPvHeads=32,kPvThreads=256",
        "for(unsigned start=0;start<count;start+=16)",
        "for(unsigned i=tid;i<16*64;i+=kPvThreads)",
        "latent+(size_t)id*512+d",
        "if(id>=0 && (unsigned)id<visible)",
    )
    if any(marker not in source for marker in required) or \
            "p.score_stride=2112" not in layout or \
            "j<visible%4" not in selector or \
            "selected[2048+j]" not in selector:
        raise ValueError("GLM sparse-PV source geometry changed")
    for prompt in range(SPARSE_START + 1, SPARSE_START + 33):
        expected = sum(2048 + visible % 4
                       for visible in range(SPARSE_START + 1, prompt + 1))
        assert selected_slots(prompt) == expected
    rows = []
    for prompt in PROMPTS:
        queries = DSA_LAYERS * (prompt - SPARSE_START)
        values = DSA_LAYERS * selected_slots(prompt)
        candidate = values * VALUE_BYTES
        rows.append(dict(prompt_tokens=prompt, sparse_query_rows_all_dsa_layers=queries,
                         maximum_valid_selected_value_uses=values,
                         control_two_head_ctas_value_request_bytes=2*candidate,
                         head64_one_cta_value_request_bytes=candidate,
                         nominal_request_bytes_removed=candidate))
    return dict(
        schema="synapse-lie.glm53-pv-head64-source-traffic.v1",
        scope="Static source-requested value loads for complete aligned prompts; no GPU timing, DRAM measurement, cache-hit or model-quality claim",
        source_sha256={str(p.relative_to(ROOT)): source_sha(p)
                       for p in (SOURCE, LAYOUT, SELECTOR)},
        geometry=dict(dsa_layers=DSA_LAYERS, sparse_start=SPARSE_START,
                      selected_pool_ids_per_query=2048,
                      causal_tail_ids="visible % 4, at most 3",
                      f16_value_width=512, value_bytes_per_selected_id=VALUE_BYTES,
                      control_ctas_per_query=2, head64_ctas_per_query=1),
        rows=rows,
        limitations=[
            "This is the maximum valid-ID path: invalid or nonfinite selection entries reduce actual global load requests.",
            "Repeated requests may hit GPU caches; the count is neither measured DRAM traffic nor a throughput forecast.",
            "Sparse-PV work grows with query rows, while index score/refinement and selector work have different context scaling; whole-model rate needs a long-context stage trace.",
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(rows=len(report["rows"]),
                          saved_bytes_128k=report["rows"][1]["nominal_request_bytes_removed"],
                          gpu_run=False)))


if __name__ == "__main__":
    main()
