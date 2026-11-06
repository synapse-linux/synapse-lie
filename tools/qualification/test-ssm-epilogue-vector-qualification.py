# SPDX-License-Identifier: MIT
"""Run the retained full SSM checker controls with reversible identity edits."""
import importlib.util
from pathlib import Path
Q=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('ssm_coordinates',Q/'ssm-epilogue-vector-qualification-compose.py')
coordinates_module=importlib.util.module_from_spec(s);s.loader.exec_module(coordinates_module)
original=(Q/'test-ssm-cu-mode-qualification.py').read_bytes()
changed=coordinates_module.coordinates(original)
# Same real checker tests, including malformed graphs/arrays/timing/loaded-image
# refusals. No copied numerical oracle and no success stubs are introduced.
exec(compile(changed,str(Q/'test-ssm-cu-mode-qualification.py'),'exec'),globals())
