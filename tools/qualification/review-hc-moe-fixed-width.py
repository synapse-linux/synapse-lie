# SPDX-License-Identifier: MIT
"""Same complete-array oracle, with an explicit fixed-width experiment identity."""
import importlib.util
from pathlib import Path

path = Path(__file__).with_name('review-hc-moe-register-even.py')
spec = importlib.util.spec_from_file_location('hc_register_even_review', path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
ROWS = base.ROWS


def protocol(records):
    return base.protocol(records, timing_field='fixed_width', invalid_bindings=34)


def check(root, expected):
    return base.check(root, expected, protocol_reader=protocol,
                      scope='Selected register-even HC MoE versus fixed hidden2560')
