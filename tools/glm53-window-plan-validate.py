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
            executable = argv[0]
            if (group == "commands" and
                    plan.get("schema") == "synapse-lie.glm53-counter-calibration-plan.v1" and
                    executable == "/opt/rocm/bin/rocprofv3"):
                if argv.count("--") != 1:
                    raise ValueError(f"{tag}: profiler needs one application separator")
                separator = argv.index("--")
                if separator + 1 >= len(argv) or argv[separator + 1] not in staged:
                    raise ValueError(f"{tag}: profiler target must be a staged executable")
                executable = argv[separator + 1]
            if (group == "commands" and
                    plan.get("schema") == "synapse-lie.glm53-phase-e-integrated.v1" and
                    executable == "python3"):
                probe = plan.get("inputs", {}).get("http_probe", {}).get("staged_path")
                if argv[:3] != ["python3", "-B", "candidate/http-probe.py"] or probe != argv[2]:
                    raise ValueError(f"{tag}: HTTP probe must be the declared staged script")
                executable = argv[2]
                staged.add(probe)
            if executable not in staged:
                raise ValueError(
                    f"{tag}: executable {executable!r} is not any declared staged_path "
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
