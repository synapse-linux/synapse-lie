# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('hc_build',root/'tools/qualification/hc-down-panel-pair-build.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.build(root)
