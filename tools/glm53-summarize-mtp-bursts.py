#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rank opt-in GLM MTP burst costs from raw stderr; never report PP/TG speed."""

import argparse
import hashlib
import json
from pathlib import Path


STAGES = ("draft_begin", "draft", "verify", "match", "commit",
          "correction", "reconcile", "publish")


def nonnegative(row, field):
    value = row.get(field)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid {field} in MTP burst event")
    return value


def summarize(raw):
    totals = {stage: 0 for stage in STAGES}
    bursts = failures = drafted = accepted = emitted = total_ns = 0
    failure_stages = {}
    for number, line in enumerate(raw.splitlines(), 1):
        if b"glm53_mtp_burst_" not in line:
            continue
        try:
            row = json.loads(line)
            event = row.get("event")
            if event == "glm53_mtp_burst_timing":
                for field in ("position", "limit", "drafted", "accepted",
                              "emitted", "stop", "total_ns"):
                    nonnegative(row, field)
                if (not 1 <= row["limit"] <= 4 or row["stop"] > 1 or
                        row["accepted"] > row["drafted"] or
                        row["emitted"] > row["accepted"] + 1):
                    raise ValueError("Invalid MTP token accounting")
                stages = {stage: nonnegative(row, stage + "_ns")
                          for stage in STAGES}
                if sum(stages.values()) != row["total_ns"]:
                    raise ValueError("MTP phase durations do not add to total")
                bursts += 1
                drafted += row["drafted"]
                accepted += row["accepted"]
                emitted += row["emitted"]
                total_ns += row["total_ns"]
                for stage in STAGES:
                    totals[stage] += stages[stage]
            elif event == "glm53_mtp_burst_failure":
                for field in ("position", "limit", "elapsed_ns"):
                    nonnegative(row, field)
                if (not 1 <= row["limit"] <= 4 or
                        type(row.get("status")) is not int or
                        row.get("stage") not in STAGES):
                    raise ValueError("Invalid MTP failure record")
                failures += 1
                stage = row["stage"]
                failure_stages[stage] = failure_stages.get(stage, 0) + 1
            else:
                raise ValueError("Unknown MTP burst event")
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid MTP event at line {number}: {exc}") from exc
    if not bursts and not failures:
        raise ValueError("No MTP burst events found")
    ranking = sorted(({
        "stage": stage, "total_ns": totals[stage],
        "share_of_success_ns": totals[stage] / total_ns if total_ns else 0.0,
        "ns_per_emitted_token": totals[stage] / emitted if emitted else None,
    } for stage in STAGES), key=lambda row: -row["total_ns"])
    return {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-mtp-burst-summary.v1",
        "source_stderr_sha256": hashlib.sha256(raw).hexdigest(),
        "complete": failures == 0 and bursts > 0,
        "successful_bursts": bursts, "failed_bursts": failures,
        "failure_stages": failure_stages,
        "drafted": drafted, "accepted": accepted, "emitted": emitted,
        "accepted_per_draft": accepted / drafted if drafted else None,
        "emitted_per_successful_burst": emitted / bursts if bursts else None,
        "successful_burst_ns": total_ns,
        "stage_ranking": ranking,
        "scope": "Host-observed opt-in diagnostic intervals; GPU work may complete in a later stage. No canonical PP/TG or quality claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    result = summarize(args.stderr.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
