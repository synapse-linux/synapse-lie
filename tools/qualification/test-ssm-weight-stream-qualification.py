# SPDX-License-Identifier: MIT
"""Run the original separate-image/full-array checker controls with new IDs."""
import importlib.util
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ssm_stream_coordinates', Q / 'ssm-weight-stream-qualification-compose.py')
coordinate_owner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coordinate_owner)
original = (Q / 'test-ssm-cu-mode-qualification.py').read_bytes()
changed = coordinate_owner.coordinates(original)
# This runs the existing four checker tests, with their original graph,
# full-array dispatch, timing, changed-input and loaded-image refusal controls.
# Its small synthetic data is CPU-only and is not GPU numerical qualification.
exec(compile(changed, str(Q / 'test-ssm-cu-mode-qualification.py'), 'exec'), globals())
