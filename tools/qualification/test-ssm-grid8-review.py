# SPDX-License-Identifier: MIT
"""Reuse every actual fixed-row parser/graph/timing mutant for the new identity."""
import importlib.util
from pathlib import Path
Q=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('blook_composer',Q/'ssm-grid8-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
raw=(Q/'test-ssm-grid4-fixed-review.py').read_bytes()
text=m.base.review_test(raw).decode()
text=text.replace('ssm-k32-loop','ssm-grid8').replace('SsmK32Loop','SsmGrid8').replace('k32_loop','grid8')
assert 'k32_loop'not in text and 'SsmK32Loop'not in text
exec(compile(text,str(Q/'test-ssm-grid8-review.py'), 'exec'))
