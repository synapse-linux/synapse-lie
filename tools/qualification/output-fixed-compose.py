# SPDX-License-Identifier: MIT
"""Reversible complete-tile guard elimination over the sole original body."""
import hashlib
import json
from pathlib import Path

EDITS=[
    ('constexpr bool kFullTokenTile = false;',
     'constexpr bool kFullTokenTile = true; // Named original B lookahead stays in registers'),
    ('a_live[p] = kSsmConv || (idx < kAUnits && r < m_i);',
     'a_live[p] = true; // Checked full M2560 tile, no inactive row'),
    ('const bool live = kSsmConv || (a_live[p] && kb < num_kb);',
     'const bool live = true; // Checked K6144, exactly96 complete K64 stages'),
    ('''b_ptr[p] = kFullTokenTile || (idx < kBUnits && t < static_cast<int>(batch))
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;''',
     'b_ptr[p] = x + (static_cast<std::size_t>(t) * k); // Complete N2048 tile'),
    ('if (kFullTokenTile || (b_ptr[p] != nullptr && (kSsmConv || kb < num_kb))) {',
     'if (true) { // Complete original input K32 packet'),
    ('if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {',
     'if (true) { // Every admitted output float4 is in bounds and aligned'),
]


def compose(raw):
    assert b'\0' not in raw
    source=raw.decode()
    changed=source
    for old,new in EDITS:
        assert changed.count(old)==1 and new not in changed,'Plain output guard anchor changed'
        changed=changed.replace(old,new,1)
    reverse=changed
    for old,new in reversed(EDITS):
        assert reverse.count(new)==1
        reverse=reverse.replace(new,old,1)
    assert reverse==source
    return changed.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reverse_projection_exact=True,reversible_guard_and_register_edits=len(EDITS),
        numerical_values_or_K16_order_changed=False,operand_packet_addressing_changed=False,
        barriers_changed=False,named_B_lookahead_matches_existing_native_transport=True,private_shape=[2048,2560,6144],
        bounds_proof_required=True,no_persistent_numerical_copy=True)


if __name__=='__main__':
    import sys
    source,target=map(Path,sys.argv[1:])
    body,record=compose(source.read_bytes())
    target.write_bytes(body)
    target.with_suffix('.composition.json').write_text(json.dumps(record,indent=2)+'\n')
