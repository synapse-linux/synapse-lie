# SPDX-License-Identifier: MIT
"""Compare C byte gathering and actual job partitions with unchanged HostTable.gather."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np


class Pool:
    def __init__(self, files, workers):
        self.files, self.jobs, self.calls = files, [], 0
        self.executor = ThreadPoolExecutor(workers)

    def map(self, method, jobs):
        self.calls += 1
        jobs = list(jobs)
        self.jobs += [dict(group=next(i for i, f in enumerate(self.files) if f is mm),
                           at=at.tolist()) for mm, at in jobs]
        return self.executor.map(method, jobs)


def compare(method, namespace, record):
    files = [bytearray() for _ in range(record['groups'])]
    starts, groups, bases = [0], [], [[], [], []]
    for source in record['sources']:
        group = source['group']
        starts.append(starts[-1]+source['rows'])
        groups.append(group)
        for p, raw in enumerate(source['planes']):
            bases[p].append(len(files[group]))
            files[group].extend(bytes.fromhex(raw))
    files = [np.frombuffer(f, dtype=np.uint8) for f in files]
    pool = Pool(files, record['workers'])
    table = SimpleNamespace(starts=np.array(starts, dtype=np.int64),
                            fidx=np.array(groups, dtype=np.int64), files=files,
                            wbase=np.array(bases[0], dtype=np.int64),
                            sbase=np.array(bases[1], dtype=np.int64),
                            bbase=np.array(bases[2], dtype=np.int64),
                            wrow=16, grow=2, _pool=pool)
    namespace['GATHER_THREADS'] = record['workers']
    try:
        raw = b''.join(a.tobytes() for a in method(table, np.array(record['ids'], dtype=np.int64)))
    finally:
        pool.executor.shutdown(wait=True)
    assert raw.hex() == record['raw'] and len(raw) == record['source_bytes']
    assert pool.calls == record['dispatch_calls']
    if pool.calls:
        assert pool.jobs == record['jobs'] and len(pool.jobs) == record['dispatched_jobs']
    else:
        # The unchanged inline branch invokes copy directly. Byte output proves
        # it executes; verify its one per-file destination partition separately.
        ids = np.array(record['ids'], dtype=np.int64)
        where = table.fidx[np.searchsorted(table.starts, ids, side='right')-1]
        inline = [dict(group=int(g), at=np.nonzero(where == g)[0].tolist()) for g in np.unique(where)]
        assert inline == record['jobs'] and record['dispatched_jobs'] == 0
    return dict(count=record['count'], workers=record['workers'], groups=record['groups'],
                jobs=len(record['jobs']), complete_bytes=len(raw), equal=True,
                complete_duplicate_bytes=True, exact_destination_partitions=True,
                single_complete_dispatch=bool(pool.calls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=False)
    original = root/'third_party/tensorfold-v061-path'
    name = 'src/tensorfold/families/qwen4_exp/host_table.py'
    path = original/name
    manifest = json.loads((original/'manifest.json').read_text())
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    proof = dict(scope='Synthetic HOST bytes/jobs only; no model/GPU/performance',
                 source_pin=manifest['source_pin'], recipe_pin=manifest['recipe_pin'],
                 original_source_sha256={name: source_hash}, exit_code=1)
    try:
        assert manifest['files'][name] == source_hash
        source = ast.parse(path.read_text())
        methods = [m for c in source.body if isinstance(c, ast.ClassDef) and c.name == 'HostTable'
                   for m in c.body if isinstance(m, ast.FunctionDef) and m.name == 'gather']
        assert len(methods) == 1
        namespace = dict(np=np, GATHER_THREADS=16, GATHER_SPLIT=512)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
        result = subprocess.run([str(args.binary.resolve()), '--witness'], cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        (args.output/'native-stdout.log').write_bytes(result.stdout)
        (args.output/'native-stderr.log').write_bytes(result.stderr)
        proof['native_exit_code'] = result.returncode
        assert result.returncode == 0
        records = [json.loads(line) for line in result.stdout.decode().splitlines() if line.startswith('{')]
        assert len(records) == 8
        comparisons = [compare(namespace['gather'], namespace, r) for r in records]
        assert max(c['jobs'] for c in comparisons) > 64
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source_hash
        proof.update(exit_code=0, unchanged_original_body=True, cases=len(comparisons),
                     comparisons=comparisons)
    except BaseException as exc:
        proof['failure'] = repr(exc)
        if isinstance(exc, KeyboardInterrupt):
            proof['exit_code'] = 130
    (args.output/'comparison.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof.get(k) for k in ('scope', 'cases', 'exit_code', 'failure')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
