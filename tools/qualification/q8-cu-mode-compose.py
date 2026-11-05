# SPDX-License-Identifier: MIT
"""Extract the exact shared rounding helper; never duplicate the numerical body."""
import hashlib
import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('canonical_q8_materializer',
    Path(__file__).with_name('q8-subwave-pairs-compose.py'))
SOURCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOURCE)


def extract(raw):
    text=raw.decode('utf-8')
    if text.count(SOURCE.MATERIALIZE)!=1:
        raise ValueError('Native materializer anchor changed')
    return SOURCE.MATERIALIZE.encode()+b'\n'


if __name__=='__main__':
    import sys
    vector,body,directory=map(Path,sys.argv[1:])
    helper=extract(vector.read_bytes())
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'q8-native-materialize.inc').write_bytes(helper)
    (directory/'q8-cu-mode-composition.json').write_text(json.dumps(dict(
        native_body_sha256=hashlib.sha256(body.read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(helper).hexdigest(),
        vector_sha256=hashlib.sha256(vector.read_bytes()).hexdigest(),
        numerical_body_included_without_transformation=True,
        explicit_compiler_flag='-mcumode',
        GPU_numerics_verified=False,performance_measured=False),indent=2)+'\n')
