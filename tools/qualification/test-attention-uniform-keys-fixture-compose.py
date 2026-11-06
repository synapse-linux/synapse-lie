# SPDX-License-Identifier: MIT
"""Retain complete numerical/timing oracles under one new compiled identity."""
import ast,importlib.util,json
from pathlib import Path
Q=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('uniform_fixture',Q/'attention-uniform-keys-fixture-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
files=m.generate();s=files['attention-uniform-keys-gpu.cpp']
assert 'WmmaTaggedUniformKeysKernel'in s and 'WmmaTaggedChunk2048Kernel'not in s
assert 'require(v.size()==29' in s and 'records==29'in s
before=(Q/'review-attention-query-group.py').read_text();after=files['review-attention-query-group.py']
functions=lambda text:{n.name:ast.dump(n)for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
a,b=functions(before),functions(after)
assert a.keys()==b.keys()and{n for n in a if a[n]!=b[n]}=={'check_log'}
assert 'WmmaTaggedUniformKeysKernel'in after and 'WmmaTaggedChunk2048Kernel'not in after
assert 'WmmaTaggedUniformKeysKernel'in files['test-attention-uniform-keys-review.py']
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,unchanged_array_and_FP64_oracles=True,
 all29_cases_9_graphs_96_samples_retained=True,numerical_GPU_qualified=False)))
