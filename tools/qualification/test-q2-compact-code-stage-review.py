# SPDX-License-Identifier: MIT
"""Reuse complete protocol refusal controls;CPU records are not GPU evidence."""
import importlib.util,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
legacy=module('palette_protocol_controls',HERE/'test-q2-palette-stage-review.py')
review=module('compact_protocol_reader',HERE/'review-q2-compact-code-stage.py')
class CompactCodeReview(legacy.PaletteReview):
    reader=review
    schema='synapse-lie.q2-compact-code-stage.v1'
    operator='q2-compact-code-stage'
    reader_file='review-q2-compact-code-stage.py'
if __name__=='__main__':unittest.main()
