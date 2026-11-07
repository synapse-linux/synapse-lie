# SPDX-License-Identifier: MIT
"""Unlinked control: identical private source with only aux2 restored to aux0."""
import hashlib
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ssm_stream_candidate_source', Q / 'ssm-weight-stream-compose.py')
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
LOAD_EDITS = (('lie_ssm_weight_stream_scale<2>', 'lie_ssm_weight_stream_scale<0>', 1),
              ('lie_ssm_weight_stream_codes<2>', 'lie_ssm_weight_stream_codes<0>', 2))


def compose(*inputs):
    files, inherited = candidate.compose(*inputs)
    before = files['ssm-weight-stream-body.inc'].decode()
    text = before
    for old, new, count in LOAD_EDITS:
        if text.count(old) != count or new in text:
            raise ValueError('Private weight-policy control anchor changed')
        text = text.replace(old, new)
    reverse = text
    for old, new, _ in reversed(LOAD_EDITS):
        reverse = reverse.replace(new, old)
    if reverse != before:
        raise ValueError('Private native-policy control is not reversible')
    files['ssm-weight-stream-body.inc'] = text.encode()
    return files, dict(schema='synapse-lie.ssm-weight-stream-unlinked-sentinel.v1',
        only_difference_from_candidate='original native cache policy aux0',
        candidate_source=inherited, reverse_projection_exact=True,
        native_arithmetic_or_entry_changed=False, linked_into_fixture=False,
        HIP_compiled=False, GPU_tested=False,
        generated_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()})


if __name__ == '__main__':
    import sys
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    files, proof = compose(*candidate.isolation.inputs())
    files['composition.json'] = (json.dumps(proof, indent=2) + '\n').encode()
    for name, raw in files.items():
        target = out / name
        if target.exists() and (target.is_symlink() or target.read_bytes() != raw):
            raise ValueError('Existing SSM extraction sentinel differs: ' + name)
    for name, raw in files.items():
        target = out / name
        if not target.exists():
            with target.open('xb') as stream:
                stream.write(raw)
    print(json.dumps(dict(source_composed=True, unlinked_control_only=True, GPU_tested=False)))
