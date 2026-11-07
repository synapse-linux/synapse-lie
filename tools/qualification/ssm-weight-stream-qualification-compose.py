# SPDX-License-Identifier: MIT
"""Bind the original complete SSM oracle to the private weight-cache variant."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('retained_ssm_qualifier', Q / 'ssm-cu-mode-qualification-compose.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
SCHEMA = 'synapse-lie.ssm-weight-stream-component.v1'
EDITS = (
    ('ssm-cu-mode', 'ssm-weight-stream'),
    ('lie_qualify_ssm_cu_mode', 'lie_qualify_ssm_weight_stream'),
    ('CuMode', 'WeightStream'),
    ("'cu_mode'", "'weight_stream'"),
    ('"cu_mode"', '"weight_stream"'),
    ('LIE_SSM_CU_MODE_COMPARISON', 'LIE_SSM_WEIGHT_STREAM_COMPARISON'),
)


def coordinates(raw):
    text = raw.decode()
    for old, new in EDITS:
        if new in text:
            raise ValueError('Ambiguous private SSM qualifier identity: ' + new)
        text = text.replace(old, new)
    reverse = text
    for old, new in reversed(EDITS):
        reverse = reverse.replace(new, old)
    if reverse.encode() != raw:
        raise ValueError('Private SSM qualifier identity is not reversible')
    return text.encode()


def compose(inputs):
    retained, inherited = base.compose(inputs)
    files = {name.replace('ssm-cu-mode', 'ssm-weight-stream'): coordinates(raw)
             for name, raw in retained.items()}
    before = {node.name: ast.dump(node) for node in
              ast.parse(inputs['review-ssm-wave16.py']).body
              if isinstance(node, ast.FunctionDef)}
    after = {node.name: ast.dump(node) for node in
             ast.parse(files['review-ssm-wave16.py']).body
             if isinstance(node, ast.FunctionDef)}
    for name in inherited['unchanged_oracle_AST']:
        if before[name] != after[name]:
            raise ValueError('Original SSM numerical/timing oracle changed: ' + name)
    return files, dict(passed=True, schema=SCHEMA, source_coordinate_edits_reversible=True,
        reverse_projection_exact=True,
        numerical_values_or_event_scope_changed=False,
        unchanged_oracle_AST=inherited['unchanged_oracle_AST'], parent=inherited,
        candidate_entry='lie_qualify_ssm_weight_stream',
        unchanged_native_tail_controls_not_candidate_qualification=True,
        distinct_complete_loaded_images_required=True,
        GPU_tested=False, performance_measured=False, normal_default_changed=False,
        generated_sha256={name: hashlib.sha256(raw).hexdigest()
                          for name, raw in files.items()})


inputs = base.inputs
if __name__ == '__main__':
    import sys
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    files, proof = compose(inputs())
    files['qualification-composition.json'] = (json.dumps(proof, indent=2) + '\n').encode()
    for name, raw in files.items():
        target = out / name
        if target.exists() and (target.is_symlink() or target.read_bytes() != raw):
            raise ValueError('Existing generated SSM qualifier differs: ' + name)
    for name, raw in files.items():
        target = out / name
        if not target.exists():
            with target.open('xb') as stream:
                stream.write(raw)
    print(json.dumps(dict(source_composed=True, GPU_tested=False,
                         original_oracle_functions=len(proof['unchanged_oracle_AST']))))
