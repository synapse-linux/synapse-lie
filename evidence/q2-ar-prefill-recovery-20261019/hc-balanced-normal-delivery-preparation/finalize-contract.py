# SPDX-License-Identifier: MIT
"""Check the prospective existing build contract, reusing qualified host bodies."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
BUILD = ROOT / "build/q2-hc-balanced-delivery-prospective-attempt1"
PROSPECTIVE = BUILD / "prospective"
OUT = HOME / "existing-contract"
OUT.mkdir(exist_ok=False)
old_proof = json.loads((HOME / "source-proof.json").read_bytes())
old_result = json.loads((HOME / "result.json").read_bytes())
(OUT / "prior-source-proof.json").write_bytes((HOME / "source-proof.json").read_bytes())
(OUT / "prior-host-result.json").write_bytes((HOME / "result.json").read_bytes())
assert old_result["passed"] and old_result["accepted_distinct_CTests"] == 32
commands = [
    ("prepare-contract", [sys.executable, "-B", "tools/qualification/prepare-hc-balanced-delivery.py", str(PROSPECTIVE)]),
    ("existing-build-contract", ["cmake", "-DREPOSITORY=" + str(PROSPECTIVE / "contract-repository"),
                                 "-DOUTPUT=" + str(BUILD / "existing-contract"), "-P",
                                 str(PROSPECTIVE / "contract-repository/tests/qwen_hc_moe_balanced_build_contract.cmake")]),
    ("patch-check", ["git", "apply", "--check", str(PROSPECTIVE / "prospective.patch")]),
]
records = []
for label, command in commands:
    with (OUT / (label + ".log")).open("xb") as output:
        code = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
    records.append(dict(label=label, argv=command, actual_exit_code=code))
    (OUT / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records[-1]), flush=True)
    if code:
        raise SystemExit(code)
new_proof = json.loads((PROSPECTIVE / "source-proof.json").read_bytes())
assert len(old_proof["proposed_sha256"]) == 5 and len(new_proof["proposed_sha256"]) == 6
for field in ["original_sha256", "proposed_sha256"]:
    for path, expected in old_proof[field].items():
        assert new_proof[field][path] == expected, path
for path, expected in new_proof["original_sha256"].items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
for path, expected in old_result["original_C17_and_numerical_source_sha256"].items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
for leaf in ["source-proof.json", "prospective-sources.raw.json"]:
    (HOME / leaf).write_bytes((PROSPECTIVE / leaf).read_bytes())
raw = json.loads((HOME / "logs.raw.json").read_bytes())
for path in OUT.glob("*.log"):
    data = path.read_bytes()
    raw[str(path.relative_to(HOME))] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                                          base64=base64.b64encode(data).decode())
(HOME / "logs.raw.json").write_text(json.dumps(raw, indent=2) + "\n")
patch = (PROSPECTIVE / "prospective.patch").read_bytes()
(HOME / "prospective-patch.raw.json").write_text(json.dumps(dict(sha256=hashlib.sha256(patch).hexdigest(),
    bytes=len(patch), base64=base64.b64encode(patch).decode()), indent=2) + "\n")
old_result.update(existing_updated_build_contract_exit=0, existing_build_configurations=6,
                  existing_contract_added_without_host_body_changes=True,
                  prospective_patch_sha256=hashlib.sha256(patch).hexdigest(),
                  source_proof_sha256=hashlib.sha256((HOME / "source-proof.json").read_bytes()).hexdigest(),
                  finalization_commands=records)
(HOME / "result.json").write_text(json.dumps(old_result, indent=2) + "\n")
print(json.dumps(dict(passed=True, old_host_bodies_reused=True, existing_build_contract=True,
                      GPU_used=False, patch_applied=False)), flush=True)
