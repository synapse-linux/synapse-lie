# SPDX-License-Identifier: MIT
"""Reuse the strict original1+18 retirement reader before a thinking comparison."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / 'tools/qualification'
PINS = {'mini_continuation_retirement.py': 'a87a1ec35d05f6a72191684adc2719c8be2856f3e28d0173a968a1df6a5a12af',
        'mini_executor_outcomes.py': '9b829ad3bfc27bf63f593b5909d4daf67c29af7e1a20f20f6413842f9a95eb2a'}
for name, expected in PINS.items():
    assert hashlib.sha256((SHARED/name).read_bytes()).hexdigest() == expected
sys.path.insert(0, str(SHARED))
import mini_continuation_retirement as shared

NotReady = shared.NotReady


def bind_collected(directory):
    value = shared.bind_collected(directory)
    assert value['combined_original_Mini']['unique_original_tasks'] == 19
    value['external_sha256'] = value['local_terminal_receipt_sha256']['external-check.json']
    return value
