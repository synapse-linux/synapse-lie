#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Transmit one frozen matched-client plan and archive to the bounded keeper."""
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
    if plan["runner_source_sha256"] != sha256(RUNNER):
        raise ValueError("runner source differs from frozen plan")
    files = {name: ROOT / path for name, path in plan["local_inputs"].items()}
    for name, path in files.items():
        if not path.is_file() or path.is_symlink() or sha256(path) != plan["staged_sha256"][name]:
            raise ValueError("staged input differs: " + name)
    source = RUNNER.read_text()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    bootstrap = 'import hashlib,sys;n=int.from_bytes(sys.stdin.buffer.read(8),"big");assert 0<n<=1048576;raw=sys.stdin.buffer.read(n);assert len(raw)==n and hashlib.sha256(raw).hexdigest()==sys.argv[1];sys.argv=[sys.argv[0],sys.argv[2]];exec(compile(raw,"frozen-window.py","exec"),{"__name__":"__main__"})'
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o",
               "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", HOST,
               "python3 -B -c '" + bootstrap + "' " + sha256(RUNNER) + " " + plan_sha]

    output = HERE / (plan["label"] + "-stdout.jsonl")
    with output.open("xb") as transcript, (HERE / (plan["label"] + "-stderr.log")).open("xb") as error_file:
        process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                   stdout=transcript, stderr=error_file)
        assert process.stdin is not None
        transfer_error = None
        try:
            runner_bytes = RUNNER.read_bytes()
            process.stdin.write(len(runner_bytes).to_bytes(8, "big"))
            process.stdin.write(runner_bytes)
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
    receipt = {"schema": "synapse-lie.matched-clients-launch.v1",
               "plan_sha256": plan_sha, "runner_source_sha256": sha256(RUNNER),
               "actual_exit_code": process.returncode, "stdout_path": str(output),
               "stderr": stderr, "transfer_error": transfer_error, "future_grant": False}
    with (HERE / (plan["label"] + "-launch.json")).open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))
    return process.returncode if process.returncode else (1 if transfer_error else 0)


if __name__ == "__main__":
    sys.exit(run())
