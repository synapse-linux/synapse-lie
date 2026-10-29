# SPDX-License-Identifier: MIT
"""Compile contradictory prospective policies; no generated code is run."""
import json
from pathlib import Path
import subprocess
import sys

compiler, root, prospective, output = sys.argv[1:]
cases = [
    (1, 1, 0, "HC balanced normal and diagnostic policies are mutually exclusive"),
    (0, 0, 0, "HC balanced qualification requires the selected issue-fence parent"),
    (1, 0, 1, "HC balanced and register-even diagnostic policies are mutually exclusive"),
]
results = []
for issue, diagnostic, register, message in cases:
    command = [compiler, "-std=c++20", "-fsyntax-only", "-I" + root + "/include", "-I" + prospective,
               "-DLIE_QWEN_HC_REGISTER_EVEN_ENABLED=1", "-DLIE_QWEN_HC_MOE_BALANCED_ENABLED=1",
               "-DLIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC=0",
               "-DLIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=" + str(issue),
               "-DLIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=" + str(diagnostic),
               "-DLIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC=" + str(register),
               str(Path(prospective) / "prospective-entry-test.cpp")]
    result = subprocess.run(command, text=True, capture_output=True)
    passed = result.returncode == 1 and message in result.stderr
    results.append(dict(argv=command, actual_exit_code=result.returncode, stdout=result.stdout,
                        stderr=result.stderr, expected_refusal=message, passed=passed))
    Path(output).write_text(json.dumps(results, indent=2) + "\n")
    assert passed, message
print(json.dumps(dict(passed=True, actual_compiler_refusals=3, GPU_used=False)))
