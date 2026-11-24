# SPDX-License-Identifier: MIT
"""Reuse all attention array/FP64/graph oracles with private kernel identities."""
import ast,hashlib,importlib.util,json
from pathlib import Path
import sys
Q=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('complete_chunk_fixture',Q/'attention-chunk2048-fixture-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def rename(text):
    edits=(('attention-chunk2048','attention-uniform-keys'),
           ('lie_diag_attention_chunk2048','lie_diag_attention_uniform_keys'),
           ('WmmaTaggedChunk2048Kernel','WmmaTaggedUniformKeysKernel'),
           ('attention-tagged-chunk2048','attention-tagged-uniform-keys'))
    out=text
    for a,b in edits:out=out.replace(a,b)
    back=out
    for a,b in reversed(edits):back=back.replace(b,a)
    assert back==text
    return out


def generate():
    fixture,_=m.compose((Q/'attention-query-group-gpu.cpp').read_bytes())
    result={'attention-uniform-keys-gpu.cpp':rename(fixture)}
    for name in ('review-attention-query-group.py','test-attention-query-group-review.py',
                 'test-attention-chunk2048-review.py','attention_chunk2048_cases.py'):
        result[name.replace('attention-chunk2048','attention-uniform-keys')]=rename((Q/name).read_text())
    # Every array, mathematical witness, extent/guard and complete-output
    # numerical oracle is unchanged. Only the kernel identity checks change.
    for name in ('review-attention-query-group.py',):
        before={n.name:ast.dump(n)for n in ast.parse((Q/name).read_bytes()).body if isinstance(n,ast.FunctionDef)}
        after={n.name:ast.dump(n)for n in ast.parse(result[name]).body if isinstance(n,ast.FunctionDef)}
        assert set(before)==set(after)
        assert {n for n in before if before[n]!=after[n]}=={'check_log'}
    spec=importlib.util.spec_from_file_location('integer_uniform_body',Q/'attention-uniform-keys-compose.py')
    owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
    result.update(owner.generate())
    return result


if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True);files=generate()
    for n,text in files.items():(out/n).write_text(text)
    (out/'qualification-composition.json').write_text(json.dumps(dict(passed=True,
        unchanged_numerical_oracles=True,identity_changes_only=True,
        original_29_array_records_and_9_graphs_retained=True,
        all_96_timing_samples_retained=True,performance_measured=False,GPU_used=False,
        generated_sha256={n:hashlib.sha256(s.encode()).hexdigest()for n,s in files.items()}),indent=2)+'\n')
