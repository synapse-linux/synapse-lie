# SPDX-License-Identifier: MIT
"""Independent CPU oracle for the private PP2048 C17 metadata capture."""
import json
import subprocess
from pathlib import Path

PREFIX = 'LIE_QWEN_ROUTE_CAPTURE '
STATE_KEYS = {'max_rows','down_tiles','tiles64','pair_offset','pair_tiles',
              'pair_rows','tail_tiles','tile_rows','tile_cols','mixed'}
KEYS = {'schema','sequence','tokens','experts','used','performance_valid',
        'state','map_tiles','counts','map'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_record(record, sequence, replay=None):
    require(type(record) is dict and set(record) == KEYS, 'record fields')
    require(record['schema'] == 'synapse-lie.qwen-iq2-route-capture.v1', 'schema')
    for key, value in [('sequence',sequence),('tokens',2048),('experts',512),('used',10)]:
        require(type(record[key]) is int and record[key] == value, key)
    require(record['performance_valid'] is False, 'diagnostic timing')
    counts = record['counts']
    require(type(counts) is list and len(counts) == 512 and
            all(type(c) is int and 0 <= c <= 2048 for c in counts) and
            sum(counts) == 20480, 'counts')
    state = record['state']
    require(type(state) is dict and set(state) == STATE_KEYS and
            state['mixed'] is True and
            all(type(v) is int for k,v in state.items() if k != 'mixed'), 'state fields')
    down, wide, tail = [], [], []
    for expert, count in enumerate(counts):
        padded = (count + 15) // 16 * 16
        down.extend(expert | (tile << 16) for tile in range((padded + 47) // 48))
        groups = (count + 63) // 64
        wide.extend(expert | (tile << 16) for tile in range(groups // 2))
        if groups % 2:
            tail.append(expert | ((groups - 1) << 16))
    cols = min(range(16,81,16), key=lambda width:
               sum((c + width - 1) // width * (width + 16) for c in counts))
    expected = dict(max_rows=max(counts) or 1,down_tiles=len(down),tiles64=0,
        pair_offset=len(down),pair_tiles=len(wide),pair_rows=128,
        tail_tiles=len(tail),tile_rows=48,tile_cols=cols,mixed=True)
    require(state == expected, 'state differs from independent encoding')
    descriptors = record['map']
    require(type(descriptors) is list and all(type(d) is int for d in descriptors)
            and descriptors == down + wide + tail, 'map order/offset/content')
    require(type(record['map_tiles']) is int and record['map_tiles'] == len(descriptors),
            'map length')
    if replay is not None:
        result = subprocess.run([str(replay)],input=' '.join(map(str,counts)),
            text=True,capture_output=True,timeout=10,check=True)
        native = json.loads(result.stdout)
        require(native['counts'] == counts and native['state'] == state and
                native['map'] == descriptors and native['map_tiles'] == len(descriptors),
                'original C17 CPU replay')
    hist = {}
    nonzero_offsets = 0
    for descriptor in tail:
        expert, tile = descriptor & 65535, descriptor >> 16
        live = counts[expert] - tile * 64
        require(1 <= live <= 64, 'tail live extent')
        hist[str(live)] = hist.get(str(live),0) + 1
        nonzero_offsets += tile != 0
    return dict(sequence=sequence,experts_active=sum(c > 0 for c in counts),
        down_tiles=len(down),wide_tiles=len(wide),tail_tiles=len(tail),
        tail_nonzero_expert_offsets=nonzero_offsets,tail_live_rows=hist,
        tail_rows=sum(int(k)*v for k,v in hist.items()),
        total_route_slots=sum(counts),performance_valid=False)


def review_log(path, expected_events=48, replay=None):
    lines = Path(path).read_text().splitlines()
    require(not any('LIE_QWEN_ROUTE_CAPTURE_ERROR' in s for s in lines), 'capture failure')
    records = [json.loads(s[len(PREFIX):]) for s in lines if s.startswith(PREFIX)]
    require(len(records) == expected_events, 'missing/extra capture events')
    return [check_record(r,i+1,replay) for i,r in enumerate(records)]
