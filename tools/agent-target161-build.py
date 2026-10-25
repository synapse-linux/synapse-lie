#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Device-free build child of the exclusive, bounded target-161 GPU runner.

This is not an independent remote-build authorization or an installation tool.
The parent retains both host leases and restores the authorized named service.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    grant = json.loads((ROOT / "GPU-WINDOW.json").read_text())
    if (os.environ.get("LIE_AGENT_GPU_WINDOW") != grant["nonce"] or
            grant["target"] != "pop@192.168.5.161" or
            grant["authorization"] != "Autorizzo stop temporaneo e ripristino" or
            time.time() >= grant["build_deadline_epoch"] or Path("/dev/kfd").exists()):
        raise SystemExit("An admitted device-free build child is required")
    out = ROOT / "evidence/agent161-build"
    out.mkdir(parents=True, exist_ok=False)
    result = {"state": "BUILDING", "commands": [], "installation": False,
              "gpu_execution": False, "hip_architecture": "gfx1150"}

    def save():
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")

    def run(label, argv):
        row = {"label": label, "argv": argv}
        result["commands"].append(row)
        save()
        remaining = grant["build_deadline_epoch"] - time.time()
        if remaining <= 0:
            raise RuntimeError("Build deadline reached")
        with (out / (label + ".log")).open("xb") as log:
            p = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               timeout=remaining)
        row["exit_code"] = p.returncode
        save()
        if p.returncode:
            raise RuntimeError(f"{label} exit {p.returncode}")

    save()
    try:
        run("provider", ["cmake", "-DLABEL=agent161-provider",
            "-DLIE_HIP_ARCHITECTURE=gfx1150", "-DLIE_GUFO_STATE_ACCESS=ON",
            "-DLIE_DS4_RUNTIME_CACHE=ON", "-P", str(ROOT / "cmake/provider/Build.cmake")])
        dev = ROOT / "third_party/agent161-build-headers"
        build = ROOT / "build/agent161-runtime"
        run("configure", ["cmake", "-S", str(ROOT), "-B", str(build), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF", "-DLIE_BUILD_AGENT=ON",
            "-DLIE_GUFO_RUNTIME=ON", "-DLIE_GUFO_STATE_ACCESS=ON",
            "-DLIE_GUFO_REFERENCE_BENCH=OFF", "-DLIE_HIP_ARCHITECTURE=gfx1150",
            "-DLIE_BUILD_ID=agent161-alpha-native-http", "-DLIE_MTP=OFF", "-DLIE_VISION=OFF",
            "-DZSTD_INCLUDE_DIR=" + str(dev), "-DZSTD_LIBRARY=/usr/lib64/libzstd.so.1",
            "-DGUFO_SOURCE=" + str(ROOT / ".deps/gufo-state-access-agent161-provider"),
            "-DGUFO_BUILD=" + str(ROOT / "build/agent161-provider")])
        run("link", ["cmake", "--build", str(build), "--parallel", "2", "--target",
                     "lie-agent", "lie-agent-child", "synapse-lie-server", "lie-hip-probe"])
        result["binaries"] = {}
        for name in ("src/agent/lie-agent", "src/agent/lie-agent-child",
                     "synapse-lie-server", "lie-hip-probe"):
            path = build / name
            result["binaries"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["state"] = "BUILT_NOT_GPU_QUALIFIED"
        result["exit_code"] = 0
    except BaseException as error:
        result.update(state="FAILED", exit_code=1, error=repr(error))
        raise
    finally:
        save()
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
