#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile each C8 MTP decode end with its submitted target width."""
import argparse
from collections import Counter
import json
from pathlib import Path

import c8_gufo_q8 as screen
from report import check, read


def account(calls, widths):
    """The host exposes target width only on vector calls. Infer single drafts by conservation."""
    result = {key: Counter() for key in ("8", "2–7", "1")}
    targets = iter(widths)
    for n, ids in calls:
        check(1 <= n <= 8 and n <= ids <= n*2, "wrong advance")
        row = result["8" if n == 8 else "1" if n == 1 else "2–7"]
        row.update(calls=1, anchors=n, accepted=ids-n, produced=ids)
        if n > 1:
            t = next(targets, 0)
            check(ids <= t <= n*2, "wrong vector target")
            row.update(proposed=t-n, rejected=t-ids)
    check(next(targets, None) is None, "extra vector target")
    tail = result["1"]
    tail["proposed"] = 686-result["8"]["proposed"]-result["2–7"]["proposed"]
    tail["rejected"] = tail["proposed"]-tail["accepted"]
    check(0 <= tail["accepted"] <= tail["proposed"] <= tail["calls"], "single balance")
    check(sum(result.values(), Counter()) ==
          Counter(calls=99, anchors=694, produced=1024, proposed=686, accepted=330, rejected=356),
          "changed work")
    return result


def by_width(remote, arm, probe):
    lines = (remote/f"q2-{arm}-0-probe.stderr").read_text().splitlines()
    events = [list(map(int, line.split()[2:])) for line in lines if line.startswith("G01_HTTP trace ")]
    calls = [(r[3], sum(r[6::4])) for r in events if r[1] == 4]
    check([n for n, _ in calls] == probe["widths"], "unmatched batch completion")
    return account(calls, probe["target_widths"])


def report(evidence):
    screen.report(evidence)
    remote = evidence/screen.RUN/"remote"
    probes = read(remote/"review.stdout")["probes"]
    a, b = [by_width(remote, arm, probes[arm]) for arm in (screen.A, screen.B)]
    check(a == b, "proposal distribution changed")
    return a


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), indent=2))
