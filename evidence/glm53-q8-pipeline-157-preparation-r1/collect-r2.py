#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Collect this finished window and verify external closure; no inference."""
import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[2]
prep = Path(__file__).resolve().parent
run = "glm53-q8-pipeline-157-20261010-r1"
local = root / "evidence" / run
plan = json.loads((root / "config" / (run + "-plan.json")).read_text())
source = (prep / "external-closure-source-r2.py").read_text()
assert json.loads((local / "ssh-result.json").read_text())["exit_code"] == 0
command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o",
           "ConnectTimeout=5", "paperboy@192.168.5.157",
           "python3 -c " + shlex.quote(source)]
result = subprocess.run(command, capture_output=True, timeout=90)
for suffix, data in (("stdout", result.stdout), ("stderr", result.stderr)):
    with (local / ("external-collection-r2." + suffix)).open("xb") as stream:
        stream.write(data)
with (local / "external-collection-r2-result.json").open("x") as stream:
    json.dump({"at": dt.datetime.now(dt.timezone.utc).isoformat(),
               "exit_code": result.returncode,
               "source_sha256": hashlib.sha256(source.encode()).hexdigest()},
              stream, indent=2)
    stream.write("\n")
assert result.returncode == 0, result.stderr.decode(errors="replace")
bundle = json.loads(result.stdout)
assert bundle["closure"]["passed"]
remote = local / "remote"
remote.mkdir(exist_ok=False)
for name, encoded in bundle["files"].items():
    path = Path(name)
    assert path.parts[0] == "evidence" and not path.is_absolute()
    assert ".." not in path.parts
    target = remote / path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(base64.b64decode(encoded, validate=True))
collection = json.loads((remote / "evidence/collection.json").read_text())
saved = {x["staged_path"]: root / x["path"]
         for x in list(plan["binaries"].values()) + list(plan["inputs"].values())}
for name, expected in collection["artifacts"].items():
    path = saved.get(name, remote / name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
closure = bundle["closure"]
closure["verified_local_artifacts"] = len(collection["artifacts"])
closure["local_verified_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
with (local / "external-closure.json").open("x") as stream:
    json.dump(closure, stream, indent=2)
    stream.write("\n")
print(json.dumps({"passed": True, "artifacts": len(collection["artifacts"]),
                  "strong_sha256": closure["strong_closure_sha256"],
                  "release_sha256": closure["release_sha256"]}))
