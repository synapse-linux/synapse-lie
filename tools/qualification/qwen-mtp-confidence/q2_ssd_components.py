# SPDX-License-Identifier: MIT
"""Compare normalized Qwen KVC sections without retaining or transporting tensors."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from q2_ssd_restart import digest, read, require, signature, trial
from q2_ssd_rows import witness


CASES = [('4k-on', 4096, 'a', '1'), ('16k-on', 16384, 'b', '1'),
         ('16k-off', 16384, 'b', '0')]


def checkpoint(raw):
    """Mirror state_kvc.c framing and check every byte before hashing logical sections."""
    def u32(b, pos):
        return struct.unpack_from('<I', b, pos)[0]

    def u64(b, pos):
        return struct.unpack_from('<Q', b, pos)[0]

    raw = memoryview(raw)
    require(len(raw) >= 244, 'truncated checkpoint')
    h, f = bytearray(raw[:52]), bytearray(raw[-192:])
    require(h[:4] == b'KVC\1' and h[4] == 2 and h[20] == 2 and
            f[:8] == b'LIEKVC1\0' and u32(f, 8) in (1, 2) and u32(f, 12) == 192 and
            u32(f, 16) == 0x51573802 and u32(f, 28) == 2, 'KVC version')
    expected = f[64:96].hex()
    h[12:16], h[32:40], f[64:96] = bytes(4), bytes(8), bytes(32)
    checksum = hashlib.sha256(h)
    checksum.update(raw[52:-192])
    checksum.update(f)
    require(checksum.hexdigest() == expected, 'KVC digest')
    n, context = u32(h, 8), u32(h, 16)
    payload, text, client, aux = u64(h, 40), u32(h, 48), u64(f, 128), u64(f, 176)
    count = u32(f, 24)
    start = 52 + text
    table = start + payload + client + aux
    require(0 < n <= context and 0 < count <= 256 and payload == u64(f, 136)
            and table + count*64 + 192 == len(raw) and (u32(f, 8) == 2) == bool(aux),
            'KVC lengths')
    offset, sections = 0, {}
    for i in range(count):
        role, layer, dtype, rank, *dims, length, at = struct.unpack_from('<4I6Q', raw, table+64*i)
        key = f'{role}/{layer}'
        require(role and key not in sections and 1 <= rank <= 4 and dtype in (1, 2, 3, 4)
                and offset == at and length > 0 and offset+length <= payload+aux
                and math.prod(dims[:rank])*(0, 1, 4, 2, 4)[dtype] == length
                and not (offset < payload < offset+length), 'KVC section')
        pos = start + offset + (client if offset >= payload else 0)
        data = raw[pos:pos+length]
        if role == 11:
            require(layer == 0 and length == 52, 'Qwen header')
            fields = list(struct.unpack('<13I', data))
            require(fields[:4] == [0x34565344, 2, context, u32(f, 20)]
                    and fields[7] == n and fields[12] == 0x51573802, 'header geometry')
            # LieStateAccess::Describe uses ContextSize() for both graph capacities.
            require(fields[4] == fields[5] == u32(f, 96) == context, 'graph capacities')
            fields[2] = fields[4] = fields[5] = 0
            data = struct.pack('<13I', *fields)
        if role == 1:
            require(layer == 0 and length == n*4 and dtype == 2, 'token size')
        sections[key] = hashlib.sha256(data).hexdigest()
        offset += length
    require(offset == payload+aux and {'1/0', '2/0', '11/0'} <= sections.keys(), 'KVC coverage')
    return dict(identity=f[32:64].hex(), context=context, tokens=n, bytes=len(raw),
                checksum=expected, layout=hashlib.sha256(raw[table:-192]).hexdigest(),
                sections=sections)


def compare_sections(a, b):
    require(a.keys() == b.keys(), 'changed prompt set')
    counts, users = {}, {}
    for key in a:
        left, right = a[key], b[key]
        require(left['layout'] == right['layout'] and
                left['sections'].keys() == right['sections'].keys(), 'changed component layout')
        changes = sorted(k for k in left['sections'] if left['sections'][k] != right['sections'][k])
        users[key] = changes
        for field in changes:
            counts[field] = counts.get(field, 0) + 1
    return dict(changed_users=[u for u, changed in users.items() if changed],
                differences=users, component_counts=counts)


def examine(root, pin):
    require(hashlib.sha256((root/'plan.json').read_bytes()).hexdigest() == pin, 'plan')
    plan = read(root/'plan.json')
    tokens = read(root/'tokens.json')
    require(digest(tokens) == plan['qualification']['physical_sha256'] and
            hashlib.sha256((root/'tokens.json').read_bytes()).hexdigest() == plan['tokens_sha256'], 'input')
    asset = plan['assets']['bench']
    require(read(root/'preflight-bench.stdout') == asset['identity'], 'build')
    steps = plan['work']
    require([s['name'] for s in steps] == ['preflight-bench']+['q2-'+c[0] for c in CASES], 'order')
    for step in steps:
        name = step['name']
        cmd, status = (read(root/(name+'-'+part+'.json')) for part in ('command', 'exit'))
        require(cmd['argv'] == step['argv'] and cmd['env'] == dict(PATH='/usr/bin:/bin', LANG='C',
                LC_ALL='C', LD_LIBRARY_PATH='/opt/rocm/lib', **step['env']) and
                status['actual_exit_code'] == 0 and status['error'] is None, name)
    trials, states, ids = {}, {}, {}
    expected = [digest(tokens[i:i+2048]) for i in range(0, 16384, 2048)]
    require(len(set(expected)) == 8, 'ambiguous physical prompt')
    for (key, capacity, store, switch), step in zip(CASES, steps[1:], strict=True):
        name, argv, env = step['name'], step['argv'], step['env']
        require(argv[0] == asset['path'] and argv[argv.index('--kv-disk-dir')+1] ==
                str(Path(asset['path']).parent/('ssd-'+store)) and
                env['LIE_DIAG_QWEN_MTP_TARGET_PREFILL'] == '1' and
                env['LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16'] == env['LIE_DIAG_QWEN_Q2_MTP_C8_HC'] == switch,
                'wrong store or switches')
        rows = list(map(json.loads, (root/(name+'.jsonl')).read_bytes().splitlines()))
        require(rows[0]['synthetic'] is False and rows[0]['mtp_model'] ==
                plan['model_assets']['qwen_q2']['path'] and rows[0]['provider'] == asset['identity']['engine']
                and all(rows[0][k] == asset['identity'][k] for k in ('build_id', 'source_pin', 'ownership')),
                'provider')
        jobs = [r for r in rows if r['event'] == 'job']
        sample = next(r for r in rows if r['event'] == 'sample')
        witness((root/(name+'.stderr')).read_text().splitlines(), jobs, sample)
        trials[key] = trial(rows, tokens, False, users=8, context=capacity)
        files = read(root/(name+'-store.json'))
        data = read(root/(name+'-sections.json'))
        require(set(files) == data.keys() | {'.lie-prefix.lock'} and len(data) == 8 and
                sum(files.values()) == trials[key]['disk_bytes'], 'file inventory')
        group = {}
        for file, state in data.items():
            token_hash = state['sections']['1/0']
            require(state['context'] == capacity and state['tokens'] == 2048
                    and files[file] == state['bytes'] and token_hash in expected, 'mismatched checkpoint')
            group[str(expected.index(token_hash))] = state
        require(len(group) == 8 and len({s['identity'] for s in group.values()}) == 1, 'state mapping')
        ids[key] = group['0']['identity']
        states[key] = group
    require(ids['16k-on'] != ids['16k-off'], 'aliased switches')
    comparisons = {}
    for a, b in [('4k-on', '16k-on'), ('16k-on', '16k-off'), ('4k-on', '16k-off')]:
        comparison = compare_sections(states[a], states[b])
        pair = list(zip(signature(trials[a]), signature(trials[b]), strict=True))
        comparison['output_changes'] = [i for i, (x, y) in enumerate(pair) if x[0] != y[0]]
        comparison['count_changes'] = [i for i, (x, y) in enumerate(pair) if x[1:] != y[1:]]
        comparison['same_identity'] = ids[a] == ids[b]
        comparisons[a+' / '+b] = comparison
    return dict(plan_sha256=pin, witness_verified=True, trials=trials, comparisons=comparisons)


if __name__ == '__main__':
    print(json.dumps(examine(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, indent=2))
