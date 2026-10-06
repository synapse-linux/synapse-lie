# SPDX-License-Identifier: MIT
"""Execute unchanged original Scratch over inert tensor descriptors; HOST only."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    helper_path = args.source_root/'tools/check-qwen-buffers-original.py'
    spec = importlib.util.spec_from_file_location('original_tensor_metadata', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    source = args.source_root/'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/gdn_multi.py'
    constants_source = source.with_name('gdn.py')
    constants = {}
    for node in ast.parse(constants_source.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
            try:
                values = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            constants.update((target.id, value) for target, value in zip(node.targets[0].elts, values))
    assert constants['DK'] == constants['DV'] == 128
    cls, digest = helper.compile_original(source, 'Scratch', dict(torch=helper.Torch, **constants))
    original_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    result = subprocess.run([str(args.binary.resolve()), '--oracle'], capture_output=True, text=True)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'native.jsonl').write_text(result.stdout)
        (args.output/'native.stderr').write_text(result.stderr)
        (args.output/'command.json').write_text(json.dumps({'argv': result.args, 'exit_code': result.returncode}, indent=2)+'\n')
    assert result.returncode == 0, result.stderr
    reference = []
    for line in result.stdout.splitlines():
        case = json.loads(line)
        weights = SimpleNamespace(cfg=SimpleNamespace(nk=case['nk'], nv=case['nv']), device='cuda',
                                  layers=[SimpleNamespace(linear=True) for _ in range(case['layers'])])
        scratch = cls(weights, case['rows'])
        tensors = [getattr(scratch, name).record(name) for name in ('q', 'k', 'v', 'g', 'beta')]
        assert [tensor['bytes'] for tensor in tensors] == case['scratch_bytes'], case
        assert scratch.parity == 0 and scratch.lin == case['layers']
        assert case['transient_y_max_bytes'] == helper.Tensor((case['rows'], case['nv'], 128), 'bfloat16').record('y')['bytes']
        reference.append(dict(case=case, original_tensors=tensors, original_parity=scratch.parity))
    assert len(reference) == 32
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_sha
    proof = {'scope': 'HOST exact allocation geometry only; unchanged original constructor over inert shape/dtype endpoints',
             'original_source_sha256': original_sha, 'original_Scratch_constructor_ast_sha256': digest,
             'original_constants_source_sha256': hashlib.sha256(constants_source.read_bytes()).hexdigest(),
             'cases': len(reference), 'scratch_tensor_comparisons': len(reference)*5,
             'gpu_model_qualified': False, 'full_algorithm_parity_accepted': False,
             'matched_performance_accepted': False, 'exit_code': 0}
    if args.output:
        (args.output/'original.jsonl').write_text(''.join(json.dumps(case)+'\n' for case in reference))
        (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
