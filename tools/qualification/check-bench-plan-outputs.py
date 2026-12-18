# SPDX-License-Identifier: MIT
"""Check that frozen benchmark and rocprof outputs stay in their own stage."""

import argparse
import json
from pathlib import Path, PurePosixPath


def destinations(argv, option):
    for index, value in enumerate(argv):
        if value == option:
            if index + 1 == len(argv) or argv[index + 1].startswith('-'):
                raise ValueError(f'{option} requires a destination')
            yield argv[index + 1]
        elif value.startswith(option + '='):
            yield value.split('=', 1)[1]


def check(plan):
    stage = PurePosixPath(plan['assets']['bench']['path']).parent
    if not stage.is_absolute() or stage.name != plan['label'] or '..' in stage.parts:
        raise ValueError(f'Bench path does not identify the planned stage: {stage}')

    used = set()
    for phase in plan['work']:
        name, argv = phase['name'], phase['argv']
        for option in ('--output', '--output-directory', '--output-file'):
            for value in destinations(argv, option):
                path = PurePosixPath(value)
                if option == '--output-directory':
                    if path != stage:
                        raise ValueError(f'{name} writes profiler output outside {stage}: {path}')
                    continue
                if option == '--output-file':
                    if not path.name or path.name != value or value in {'.', '..'}:
                        raise ValueError(f'{name} must use a profiler basename: {value}')
                    path = stage / path
                if path.parent != stage:
                    raise ValueError(f'{name} writes output outside {stage}: {path}')
                if path in used:
                    raise ValueError(f'{name} reuses a planned output: {path}')
                used.add(path)
    return len(used)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    args = parser.parse_args()
    try:
        count = check(json.loads(args.plan.read_text()))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(f'{count} output names are unique within the planned stage')
