# SPDX-License-Identifier: MIT
"""Generate private Q2 qualifier data from the exact retained metadata capture."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee'


def generate(raw):
    if len(raw) > 2*1024**2 or hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('Retained route metadata digest differs')
    data = json.loads(raw)
    assert data['schema'] == 'synapse-lie.real-iq2-route-envelope.v1'
    assert data['encoder'] == 'src/models/qwen_route.c:lie_qwen_route_prepare'
    routes = data['routes']; assert len(routes) == 48
    counts = []; maps = []
    for ordinal, route in enumerate(routes,1):
        assert route['sequence'] == ordinal and route['tokens'] == 2048
        assert route['experts'] == 512 and route['used'] == 10 and route['performance_valid'] is False
        c = route['counts']
        assert len(c) == 512 and all(type(v) is int and 0 <= v <= 2048 for v in c)
        assert sum(c) == 20480 and route['state']['tile_rows'] == 48
        down = route['state']['down_tiles']; actual = route['map'][:down]
        expected = [e | (tile << 16) for e,n in enumerate(c)
                    for tile in range(((n+15)//16*16+47)//48)]
        assert actual == expected and down == len(expected)
        counts.append(c); maps.append(actual)
    header = '/* SPDX-License-Identifier: MIT */\n/* Generated only from hash-bound retained counts/maps. Synthetic operand qualifier. */\n#include <stdint.h>\n'
    header += 'static const char lie_q2_real_data_sha256[] = "'+SOURCE_SHA256+'";\n'
    header += 'static const uint32_t lie_q2_real_counts[48][512] = {\n'+',\n'.join('{'+','.join(map(str,c))+'}' for c in counts)+'\n};\n'
    header += 'static const uint32_t lie_q2_real_down_tiles[48] = {'+','.join(str(len(x)) for x in maps)+'};\n'
    header += 'static const int32_t lie_q2_real_down_maps[48]['+str(max(map(len,maps)))+'] = {\n'+',\n'.join('{'+','.join(map(str,m))+'}' for m in maps)+'\n};\n'
    return header.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.source.is_symlink() or not args.source.is_file() or not 0 < args.source.stat().st_size <= 2*1024**2:
        parser.error('A regular retained metadata file no larger than 2 MiB is required')
    header = generate(args.source.read_bytes())
    with args.output.open('xb') as stream:
        stream.write(header)
    print(json.dumps(dict(source_sha256=SOURCE_SHA256,header_sha256=hashlib.sha256(header).hexdigest(),
        banks=48,model_payload_read=False,GPU_used=False)))


if __name__ == '__main__':
    main()
