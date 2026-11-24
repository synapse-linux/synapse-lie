# SPDX-License-Identifier: MIT
"""Read-only post-release storage checks from the frozen ordered case list."""
import json
from pathlib import Path
import re


def check_closed_case_storage(root, plan, current):
    """Require every case, independent of historical profile names/positions.

    The caller obtains ``current`` from the existing read-only storage inspector.
    Missing, reordered, duplicate or changed case evidence cannot become PASS.
    This validates saved metadata, never runs inference or mutates the model.
    """
    root = Path(root)
    cases = plan.get('cases')
    if (not isinstance(cases, list) or not 1 <= len(cases) <= 128 or
            any(not isinstance(name, str) or len(name) > 128 or
                not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name)
                for name in cases) or len(set(cases)) != len(cases)):
        raise ValueError('Invalid frozen storage case inventory')
    specs = plan.get('case_specs')
    if specs is not None and (
            not isinstance(specs, list) or
            any(not isinstance(item, dict) for item in specs) or
            [item.get('name') for item in specs] != cases):
        raise ValueError('Frozen case descriptors disagree with ordered cases')
    if (not isinstance(current, dict) or current.get('passed') is not True or
            current != plan.get('expected_source_storage')):
        raise ValueError('Current original storage differs from frozen state')
    names = []
    for index, case in enumerate(cases):
        name = f'{index}-{case}-storage.json'
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing original storage evidence: ' + name)
        saved = json.loads(path.read_text())
        if saved != current:
            raise ValueError('Original storage differs for case: ' + name)
        names.append(name)
    return dict(automatic_backing_unchanged=True,
                backing_inspection_cases=len(names), backing_case_files=names)
