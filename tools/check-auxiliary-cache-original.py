# SPDX-License-Identifier: MIT
"""Compare partitioned byte storage against unchanged original State with its head.

HOST byte-array fixtures only; no model forward, GPU allocator, fit or timing.
The head has its original zero committed length while base layers retain rows.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cache_byte_reference', ROOT/'tools/check-cache-storage-original.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = ROOT/'third_party/tensorfold-v061-path'
    manifest = json.loads((base/'manifest.json').read_text())
    names = ['src/tensorfold/families/qwen4_exp/cuda/kvcache.py', 'src/tensorfold/families/qwen4_exp/cuda/state.py']
    hashes = {name: hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    proof = dict(scope=__doc__, exit_code=125, errors=[], cases=[],
        source_pin=manifest['source_pin'], recipe_pin=manifest['recipe_pin'],
        frozen_source_sha256=hashes, original_bodies_unchanged=True,
        python=sys.version, numpy=reference.np.__version__,
        retirement_policy='Observed CPython3.14 HOST K,KS,V,VS; separate from real Python3.12 CUDA policy',
        binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        reference_fixture_sha256=hashlib.sha256((ROOT/'tools/check-cache-storage-original.py').read_bytes()).hexdigest(),
        algorithmic_parity_accepted=False, performance_accepted=False)
    try:
        assert all(manifest['files'][name] == sha for name, sha in hashes.items())
        shapes = [('ensure',4,20,3,5,8), ('ensure',4,9,3,8,8), ('ensure',4,9,3,9,8),
                  ('resize',8,20,3,3,8), ('resize',8,20,3,8,8), ('ensure',8,20,3,4,8)]
        for dtype in ('kv8','bf16'):
            for layers in (1,2):
                for mode,initial,limit,keep,needed,step in shapes:
                    ordinal = len(proof['cases'])
                    prefix = args.output/f'case-{ordinal:02d}'
                    argv = [str(args.binary.resolve()), '--oracle-head-resize' if mode == 'resize' else '--oracle-head',
                            dtype,str(initial),str(limit),str(keep),str(needed),str(step),str(layers),str(prefix)+'.native.bin']
                    result = subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                    Path(str(prefix)+'.stdout').write_bytes(result.stdout)
                    Path(str(prefix)+'.stderr').write_bytes(result.stderr)
                    case = dict(argv=argv, exit_code=result.returncode, mode=mode, dtype=dtype,
                        initial=initial, limit=limit, base_frontier=keep, head_frontier=0,
                        needed=needed, step=step, base_layers=layers, actual_groups=layers+1)
                    proof['cases'].append(case)
                    assert result.returncode == 0
                    expected,payload,added = reference.original([base/n for n in names],dtype,initial,limit,keep,needed,step,layers,mode,auxiliary=True)
                    actual = json.loads(result.stdout)
                    native = Path(str(prefix)+'.native.bin').read_bytes()
                    Path(str(prefix)+'.original.bin').write_bytes(payload)
                    Path(str(prefix)+'.original.json').write_text(json.dumps(expected,indent=2)+'\n')
                    case.update(compared_bytes=len(payload), original_added_bytes=added,
                        metadata_and_operations_equal=actual == expected, bytes_equal=native == payload,
                        native_sha256=hashlib.sha256(native).hexdigest(), original_sha256=hashlib.sha256(payload).hexdigest())
                    assert actual == expected and native == payload
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append(dict(type=type(error).__name__, message=str(error)))
    (args.output/'result.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps({k:proof[k] for k in ('exit_code','errors')} | dict(cases=len(proof['cases']))))
    raise SystemExit(proof['exit_code'])

if __name__ == '__main__':
    main()
