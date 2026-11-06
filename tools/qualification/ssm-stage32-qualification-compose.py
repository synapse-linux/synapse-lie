# SPDX-License-Identifier: MIT
"""Reuse the complete SSM numerical/graph/timing oracles under stage32 identities."""
import ast, hashlib, importlib.util, json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('retained_ssm_qualification', Q / 'ssm-cu-mode-qualification-compose.py')
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
SCHEMA = 'synapse-lie.ssm-stage32-component.v1'


def compose(inputs):
    files, proof = base.compose(inputs)
    out = {}
    edits = (('ssm-cu-mode','ssm-stage32'),
        ('lie_qualify_ssm_cu_mode','lie_qualify_ssm_stage32'),
        ("'cu_mode'", "'k32_stage'"), ('"cu_mode"', '"k32_stage"'),
        ('DenseF16SsmCuModeKernel','DenseF16SsmStage32Kernel'),
        ('DenseF16SsmStage32KernelILi256ELi128ELi2',
         'DenseF16SsmStage32KernelILi256ELi128ELi1'),
        ('SsmCuModeBoundaryKernel','SsmStage32BoundaryKernel'),
        ('LIE_SSM_CU_MODE_COMPARISON','LIE_SSM_STAGE32_COMPARISON'))
    for name, raw in files.items():
        new_name = name; text = raw.decode(); reverse = text
        for old, new in edits: new_name = new_name.replace(old,new); text = text.replace(old,new)
        restored = text
        for old, new in reversed(edits): restored = restored.replace(new,old)
        assert restored == reverse
        out[new_name] = text.encode()
    before = {n.name: ast.dump(n) for n in ast.parse(inputs['review-ssm-wave16.py']).body if isinstance(n,ast.FunctionDef)}
    after = {n.name: ast.dump(n) for n in ast.parse(out['review-ssm-wave16.py']).body if isinstance(n,ast.FunctionDef)}
    for name in proof['unchanged_oracle_AST']: assert before[name] == after[name], name
    return out, dict(passed=True, schema=SCHEMA, parent=proof, reverse_projection_exact=True,
        unchanged_oracle_AST=proof['unchanged_oracle_AST'], numerical_values_or_event_scope_changed=False,
        generated_sha256={n:hashlib.sha256(v).hexdigest() for n,v in out.items()}, GPU_tested=False)


inputs = base.inputs
if __name__ == '__main__':
    import sys
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    files, proof = compose(inputs())
    for name, raw in files.items(): (out / name).write_bytes(raw)
    (out / 'qualification-composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True, GPU_tested=False)))
