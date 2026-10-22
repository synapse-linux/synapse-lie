# SPDX-License-Identifier: MIT
"""Exercise real CLI refusal before any attachment, not model inference."""
import argparse
import json
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", required=True)
    args = parser.parse_args()
    valid = ["--object", "/nonexistent-lie-qualification-object", "--seconds", "1",
             "--max-events", "10", "--inode", "7", "--device", "34", "--begin", "0",
             "--end", "4096", "--cookie", "239", "--uid", "1000", "--gid", "1000", "--root-id", "257"]
    cases = [[], ["--seconds"], valid + ["--seconds", "1"], valid + ["--unknown", "1"]]
    for option, bad in (("--seconds", "0"), ("--seconds", "1801"),
                        ("--max-events", "4000001"), ("--inode", "-1"),
                        ("--device", "4294967296"), ("--uid", "0"),
                        ("--gid", "0"), ("--end", "0"), ("--cookie", "0"), ("--root-id", "0")):
        mutation = valid.copy()
        mutation[mutation.index(option) + 1] = bad
        cases.append(mutation)
    for command in cases:
        result = subprocess.run([args.helper] + command, capture_output=True, text=True, timeout=10)
        assert result.returncode == 2 and not result.stdout and "Usage:" in result.stderr, result
        assert '"ready":true' not in result.stderr
    print(json.dumps(dict(actual_cli_refusals=len(cases), probe_attached=False, GPU_used=False)))


if __name__ == "__main__":
    main()
