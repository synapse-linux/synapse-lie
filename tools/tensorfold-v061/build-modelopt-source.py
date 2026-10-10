# SPDX-License-Identifier: MIT
"""Configure and link the complete C17/CUDA ModelOpt bench in one leased job.

Run through tools/spark-run.py on the dedicated Spark. This only builds the
native executable; it does not load a checkpoint or execute inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", args.label):
        parser.error("label must be 1..64 ASCII letters, digits, dots, underscores or hyphens")

    root = Path(__file__).resolve().parents[2]
    build = root / "build" / f"modelopt-source-{args.label}"
    if build.exists():
        parser.error(f"fresh build directory already exists: {build}")
    configure = [
        "cmake", "-S", str(root), "-B", str(build), "-G", "Unix Makefiles",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc",
        "-DLIE_TARGET_PLATFORM=dgx-spark",
        "-DLIE_CUDA_KERNELS=ON", "-DLIE_CORE_ONLY=ON",
        "-DLIE_GUFO_RUNTIME=OFF", "-DLIE_TENSORFOLD_PATH=OFF",
        "-DBUILD_TESTING=OFF", f"-DLIE_BUILD_ID=modelopt-{args.label}",
    ]
    print("Configuring complete ModelOpt C17/CUDA target", flush=True)
    result = subprocess.run(configure, cwd=root, check=False)
    if result.returncode:
        return result.returncode
    print("Linking synapse-lie-bench without running it", flush=True)
    return subprocess.run(
        ["cmake", "--build", str(build), "--target", "synapse-lie-bench", "--parallel", "2"],
        cwd=root, check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
