# SPDX-License-Identifier: MIT
"""Plan fixed-model pairs and reconstruct the page sample from sealed traces."""
from c1_row_clock import PAGE_PLAN
from report import check, read, sha
from row_pages.reads import observations

ORDERS = {'q4-ar': 'BAABABBA', 'q2-mtp': 'ABBABAAB'}
INVERSE = {label: order.translate(str.maketrans('AB', 'BA')) for label, order in ORDERS.items()}
ORIGINS = {'q2': 44806635520, 'q4': 74879795200}
LENGTH = 102400491520


def timing_names(orders=ORDERS):
    for label, order in orders.items():
        for i, arm in enumerate(order):
            name = 'control' if arm == 'A' else 'quad'
            yield f'timing-{label}-{name}-{"abcd"[i//2]}'


def select(values, count):
    ordered = sorted(values)
    check(count <= len(ordered), 'insufficient distinct pages')
    return [ordered[i*len(ordered)//count] for i in range(count)]


def manifest(directory, prompt, reference):
    remote = directory / 'remote'
    check(sha(remote/'plan.json') == PAGE_PLAN and
          sha(remote/'strong-closure.json') ==
          '8c1ac27dc71ebba5021e1d9721921e8debc09f3510f3ba9ff2c73a81ec76b66b'
          and sha(prompt) == 'f6f7c2bba9d4c87bb9001fc06a248242d0f2fa2e9694351939cd333d42b7c36c',
          'wrong page archive')
    plan = read(remote/'plan.json')
    hashes = read(remote/'strong-closure.json')['artifact_hashes']
    check(all(plan[k] == reference[k] for k in ('tokens_sha256', 'expected_counts',
                                                'archived_outputs', 'model_assets')), 'reference')
    rows = read(prompt)['pp']
    pages = {i for r in rows for i in (r*320//4096, (r*320+319)//4096)}
    check(len(set(rows)) == 32055 and len(pages) == 34002, 'prompt geometry')
    result = {}
    for label in ORDERS:
        key = label[:2]
        s = plan['model_assets']['qwen_'+key]['stat']
        paths = sorted(remote.glob('observe-'+label+'-*.stderr'))
        check(len(paths) == 6, 'missing observation')
        issued = set()
        for path in paths:
            check(sha(path) == hashes[path.name], 'changed observation')
            observed = observations(path.read_text().splitlines())
            check(observed['view'] == [s['device'], s['inode'], ORIGINS[key], LENGTH],
                  'wrong view')
            for ticket in observed['decode']:
                for row in ticket['reads']:
                    offset = row['offset'] - ORIGINS[key]
                    issued.update((offset//4096, (offset+319)//4096))
        check(len(issued) == {'q2': 2095, 'q4': 1890}[key], 'decode union')
        # Shared logical prompt offsets are probes only. Never infer actual reads
        # on one model from a page mark on the other.
        result[key] = dict(origin=ORIGINS[key], length=LENGTH,
                           groups=dict(prompt=select(pages, 512), decode=select(issued, 1024)))
    return result
