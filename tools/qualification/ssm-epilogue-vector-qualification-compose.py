# SPDX-License-Identifier: MIT
"""Reuse the complete SSM oracle, changing only private variant identities."""
import ast,hashlib,importlib.util,json
from pathlib import Path
Q=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('ssm_qualification',Q/'ssm-cu-mode-qualification-compose.py')
base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
SCHEMA='synapse-lie.ssm-epilogue-vector-component.v1'
EDITS=(('ssm-cu-mode','ssm-epilogue-vector'),
       ('lie_qualify_ssm_cu_mode','lie_qualify_ssm_epilogue_vector'),
       ('CuMode','EpilogueVector'),("'cu_mode'","'epilogue_vector'"),
       ('"cu_mode"','"epilogue_vector"'),
       ('LIE_SSM_CU_MODE_COMPARISON','LIE_SSM_EPILOGUE_VECTOR_COMPARISON'))


def coordinates(raw):
    text=raw.decode()
    for before,after in EDITS:
        if after in text:raise ValueError('Ambiguous SSM epilogue identity')
        text=text.replace(before,after)
    restored=text
    for before,after in reversed(EDITS):restored=restored.replace(after,before)
    if restored!=raw.decode():raise ValueError('SSM qualifier reverse identity projection differs')
    return text.encode()


def compose(inputs):
    files,parent=base.compose(inputs);out={}
    for name,raw in files.items():
        key=name.replace('ssm-cu-mode','ssm-epilogue-vector');out[key]=coordinates(raw)
    original={n.name:ast.dump(n)for n in ast.parse(inputs['review-ssm-wave16.py']).body if isinstance(n,ast.FunctionDef)}
    current={n.name:ast.dump(n)for n in ast.parse(out['review-ssm-wave16.py']).body if isinstance(n,ast.FunctionDef)}
    for name in parent['unchanged_oracle_AST']:
        if original[name]!=current[name]:raise ValueError('SSM numerical/timing/ownership oracle changed: '+name)
    return out,dict(passed=True,schema=SCHEMA,parent=parent,
        reverse_projection_exact=True,unchanged_oracle_AST=parent['unchanged_oracle_AST'],
        numerical_values_or_event_scope_changed=False,
        generated_sha256={n:hashlib.sha256(v).hexdigest()for n,v in out.items()},
        GPU_tested=False,performance_measured=False,normal_default_changed=False)


inputs=base.inputs
if __name__=='__main__':
    import sys
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
    files,proof=compose(inputs())
    for name,raw in files.items():(output/name).write_bytes(raw)
    (output/'qualification-composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_tested=False,unchanged_oracles=len(proof['unchanged_oracle_AST']))))
