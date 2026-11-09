#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Transmit one frozen GPU-masked build scope to its bounded keeper."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLAN = HERE / "window-plan.json"
RUNNER = HERE / "window-runner.py"
HOST = "paperboy@192.168.5.157"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    plan_bytes = PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    assert hashlib.sha256(plan_bytes).hexdigest() == (HERE / "window-plan.sha256").read_text().strip()
    checks = json.loads((HERE / "scope-method-checks.json").read_bytes())
    assert checks["passed"] and checks["CPU_only"] and checks["new_GPU_work"] is False
    for name, digest in checks["source_sha256"].items():
        assert sha256(HERE / name) == digest, name
    if plan["staged_sha256"]["window-runner.py"] != sha256(RUNNER):
        raise ValueError("runner source differs from frozen plan")
    files = {name: ROOT / path for name, path in plan["local_inputs"].items()}
    for name, path in files.items():
        if not path.is_file() or path.is_symlink() or sha256(path) != plan["staged_sha256"][name]:
            raise ValueError("staged input differs: " + name)
    source = RUNNER.read_text()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    command = ["ssh", "-C", "-F", "/dev/null", "-o", "BatchMode=yes", "-o",
               "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", HOST,
               "python3 -B -c 'import base64;exec(compile(base64.b64decode(\"" +
               base64.b64encode(source.encode()).decode() + "\"),\"frozen-build-controller\",\"exec\"))' " + plan_sha]
    if len(command[-1].encode()) >= 96 * 1024:
        raise ValueError('Frozen SSH controller exceeds the local argument bound')
    output = HERE / (plan["label"] + "-stdout.jsonl")
    with output.open("xb") as transcript, (HERE / (plan["label"] + "-stderr.log")).open("xb") as error_file:
        process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                   stdout=transcript, stderr=error_file)
        assert process.stdin is not None
        transfer_error = None
        try:
            process.stdin.write(len(plan_bytes).to_bytes(8, "big"))
            process.stdin.write(plan_bytes)
            with tarfile.open(fileobj=process.stdin, mode="w|") as archive:
                for name, path in files.items():
                    info = tarfile.TarInfo(name)
                    info.size = path.stat().st_size
                    info.mode = 0o400 if name == "tokens.json" else 0o500
                    with path.open("rb") as source_file:
                        archive.addfile(info, source_file)
            process.stdin.close()
        except Exception as exc:
            transfer_error = repr(exc)
        finally:
            try:
                if not process.stdin.closed:
                    process.stdin.close()
            except BrokenPipeError as exc:
                if transfer_error is None:
                    transfer_error = repr(exc)
        # Preserve the real SSH/keeper status even if the tar writer failed.
        # The remote keeper owns its bounded workload and automatic closure.
        process.wait()
        error_file.flush()
    stderr = (HERE / (plan["label"] + "-stderr.log")).read_text(errors="replace")
    receipt = {"schema": "synapse-lie.masked-build-launch.v1",
               "plan_sha256": plan_sha, "runner_source_sha256": sha256(RUNNER),
               "actual_exit_code": process.returncode, "stdout_path": str(output),
               "stderr": stderr, "transfer_error": transfer_error, "GPU_masked": False, "model_inference": True, "future_grant": False}
    with (HERE / (plan["label"] + "-launch.json")).open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))
    return process.returncode if process.returncode else (1 if transfer_error else 0)


if __name__ == "__main__":
    sys.exit(run())
