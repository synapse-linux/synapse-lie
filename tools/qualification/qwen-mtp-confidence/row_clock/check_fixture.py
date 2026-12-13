# SPDX-License-Identifier: MIT
"""CPU-only test of the clock joins on a real eight-worker reader."""
import subprocess
import sys

from spans import clocks, require, union


def reject(lines):
    try:
        clocks(lines)
    except ValueError:
        return
    raise AssertionError("corrupt trace was accepted")


if __name__ == "__main__":
    result = subprocess.run([sys.argv[1]], capture_output=True, text=True)
    if result.returncode:
        print(result.stderr[-2000:], file=sys.stderr)
        sys.exit(result.returncode)
    lines = result.stderr.splitlines()
    data = clocks(lines)
    require(len(data) == 129 and data[0]["calls"] == 32055 and data[0]["copies"] == 713
            and all(r["calls"] == 16 and r["copies"] == 0 for r in data[1:]), "request geometry")
    require(union([(3, 5), (1, 4), (2, 4), (6, 8)]) == 6, "overlap counted twice")
    reject(lines[:-1])
    reject(lines[1:])
    reject(lines + lines[-1:])
    reject(lines + ["G01_BATCH [500,1,1,1,1,1,1,1,0,0,0,0,0]"])
    cached = clocks(["G01_TICKET [1,16,0,2,1,2,3,4,5,6]"])[0]
    require(cached["harvested"] == 14 and not cached["calls"] and
            cached["parts_ns"]["worker_union"] == 0, "cached ticket")
    reject(["G01_TICKET [1,32768,0,713,1,2,3,4,5,6]"])
    reject(["G01_TICKET [1,16,0,17,1,2,3,4,5,6]"])
    print("Validated 129 tickets, 34,103 BF16 reads, a cached ticket and six corruptions")
