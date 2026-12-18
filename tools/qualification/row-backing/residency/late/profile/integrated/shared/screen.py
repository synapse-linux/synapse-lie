# SPDX-License-Identifier: MIT
"""Freeze a paired 10K Q4 MTP prefill screen with an unchanged AR control."""
from pathlib import Path
import hashlib
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
LABEL = "g01-q4-mtp-share-10k-20261217-r1"
BUILD = "170342c0c79bd8e4c1351de22c1714d57807be68"
CROSS = ("ar-ref", "mtp-wide", "mtp-panel", "mtp-hc", "mtp-both")
TASKS = ("ar-ref", "mtp-wide", "mtp-both")
SHARE = "LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL"
PANEL = "LIE_DIAG_QWEN_LATE_GDN_PANEL16"
HC = "LIE_DIAG_QWEN_Q4_LATE_RESIDUAL"
OPTIONS = dict(ref={}, wide={}, panel={SHARE: "1", HC: "0"},
               hc={SHARE: "1", PANEL: "0"}, both={SHARE: "1"})


def template(filename, expected):
    data = (ROOT / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"review historical {filename} before reuse")
    return data.decode("utf-8")


def reviewer():
    """Package one standalone reviewer without changing the historical replay."""
    src = template("integrated_review.py",
                   "b34f5c677bebe11a7ad1cef7e7d3fc244b48615a8cb0f87fbb5fbadec0eade63")
    src = src.replace('BUILD = "d4b7a1403c06afbb8e5f99405312c02d4699de9d"', f'BUILD = "{BUILD}"')
    src = src.replace('CROSS = ("ar-base", "ar-trial", "mtp-trial", "mtp-base")',
                      f"CROSS = {CROSS!r}\nTASKS = {TASKS!r}\nOPTIONS = {OPTIONS!r}")
    return (src.replace('exact_recall-{arm}" for arm in CROSS', 'exact_recall-{arm}" for arm in TASKS')
            .replace('structured_math-{arm}" for arm in reversed(CROSS)',
                     'structured_math-{arm}" for arm in reversed(TASKS)')
            .replace('ar-base', 'ar-ref')
            .replace('env={SWITCH: "1"} if arm == "trial" else {}',
                     'env={SWITCH: "1", **OPTIONS[arm]}')
            .replace('row["dispatch"] = counters(lines, arm)', 'row["dispatch"] = counters(lines, "trial")'))


def stage():
    src = template("native_stage.py",
                   "4d38b19e3c7dc6b329c8a83d8fd4d21d2cb6d17d62f41e0491b8c05c0372f014")
    return (src.replace("g01-q4-integrated-10k-20261217-r2", LABEL)
            .replace("30064749077", "30064767997")
            .replace("21 << 10", "3 << 10"))


def load(source):
    """Use only the two local pinned templates. Never execute collected code."""
    module = ModuleType("screen_template")
    exec(compile(source(), source.__name__, "exec"), module.__dict__)
    return module


def bind_details(summary, data):
    if hashlib.sha256(data).hexdigest() != summary["details_sha256"]:
        raise ValueError("unbound closure details")
    import json
    details = json.loads(data)
    if {k: v for k, v in details.items() if k not in (
            "phases", "owned_identities", "scans", "artifact_hashes")} != {
            k: v for k, v in summary.items() if k != "details_sha256"}:
        raise ValueError("inconsistent closure")
    if "closure-details.json" in details["artifact_hashes"]:
        raise ValueError("recursive receipt")
    return details
