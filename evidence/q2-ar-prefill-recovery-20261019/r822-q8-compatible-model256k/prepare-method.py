# SPDX-License-Identifier: MIT
"""Rebind the unchanged R817 model method to the ABI-compatible R821 pair."""
from pathlib import Path
import ast

H = Path(__file__).resolve().parent
OLD = H.parent / 'r817-q8-selective-model256k'
assert not (H / 'prepare.py').exists()
text = (OLD / 'prepare.py').read_text()
changes = [
    ('Bind the R816 matched pair', 'Bind the ABI-compatible R821 matched pair'),
    ("BUILD = E / 'r816-q8-selective-model-build'", "BUILD = E / 'r821-q8-compatible-model-build'"),
    ('lie-q8-selective-model256k-20261106-r817', 'lie-q8-compatible-model256k-20261106-r822'),
    ('synapse-lie.q8-selective-model256k.v1', 'synapse-lie.q8-compatible-model256k.v1'),
    ("build['actual_CTests'] == 10", "build['actual_CTests'] == 13"),
    ("    pins = {name: sha(R / name) for name in sources}",
     "    sources = sorted(set(sources) | set(read(BUILD / 'preparation.json')['source_changes']))\n"
     "    assert result['legacy_helper_signatures_preserved']\n"
     "    assert result['retained_original_strong_executor_symbols'] == 61\n"
     "    assert result['compiled_executor_strong_symbols'] == 64\n"
     "    assert all(arm['all_original_strong_executor_symbols_preserved'] for arm in build['retained_executor_ABI'].values())\n"
     "    pins = {name: sha(R / name) for name in sources}"),
    ('control_is_matched_R816_over_R757', 'control_is_matched_R821_over_R757'),
    ('R816', 'R821'),
    ('links/10CTests/40full', 'links/13CTests/retained61ABI/40full'),
]
for old, new in changes:
    assert old in text, old
    text = text.replace(old, new)
(H / 'prepare.py').write_text(text)
for name in ('profile-method.py', 'prepare-tests.py'):
    (H / name).write_bytes((OLD / name).read_bytes())
text = (OLD / 'freeze-plan.py').read_text()
for old, new in [
    ("P = H.parent / 'r816-q8-selective-model-build'", "P = H.parent / 'r821-q8-compatible-model-build'"),
    ("review['actual_CTests'] == 10", "review['actual_CTests'] == 13"),
    ('== 7644', '== 7735'),
]:
    assert old in text, old
    text = text.replace(old, new)
(H / 'freeze-plan.py').write_text(text)
(H / 'test-freeze.py').write_text((OLD / 'test-freeze.py').read_text().replace('all7644_closed_hashes_verified', 'all7735_closed_hashes_verified'))
for f in H.glob('*.py'):
    ast.parse(f.read_bytes(), filename=str(f))
print('Prepared fresh R822 method; original profiles and full-walk gates retained; no remote activity.')
