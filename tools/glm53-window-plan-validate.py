#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate staged executable references in a frozen GLM window plan."""

from pathlib import PurePosixPath


def validate_plan(plan):
    binaries = plan.get("binaries")
    if not isinstance(binaries, dict) or not binaries:
        raise ValueError("plan must declare at least one binary")

    staged = set()
    for name, spec in binaries.items():
        path = spec.get("staged_path")
        if not isinstance(path, str) or not path:
            raise ValueError(f"binary {name!r} has no staged_path")
        candidate = PurePosixPath(path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"binary {name!r} has unsafe staged_path {path!r}")
        if path in staged:
            raise ValueError(f"duplicate binary staged_path {path!r}")
        staged.add(path)

    groups = ("input_preflights", "commands")
    seen = 0
    for group in groups:
        commands = plan.get(group)
        if not isinstance(commands, list):
            raise ValueError(f"{group} must be a list")
        for index, command in enumerate(commands):
            argv = command.get("argv")
            tag = command.get("tag", f"{group}[{index}]")
            if not isinstance(argv, list) or not argv or not isinstance(argv[0], str):
                raise ValueError(f"{tag}: argv must begin with a staged executable")
            if argv[0] not in staged:
                raise ValueError(
                    f"{tag}: executable {argv[0]!r} is not any declared staged_path "
                    f"({', '.join(sorted(staged))})"
                )
            seen += 1
    if not seen:
        raise ValueError("plan has no executable commands")
    return True


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    if len(sys.argv) != 2:
        raise SystemExit("usage: glm53-window-plan-validate.py PLAN.json")
    try:
        document = json.loads(Path(sys.argv[1]).read_text())
        validate_plan(document)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"invalid plan: {error}", file=sys.stderr)
        raise SystemExit(1)
    print("window plan staged executable paths: valid")
