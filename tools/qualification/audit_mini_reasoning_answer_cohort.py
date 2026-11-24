# SPDX-License-Identifier: MIT
"""Replay archived physical output through the selected Qwen sampler on the host."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from audit_mini_early_reasoning_budget import REPORTS, ROOT, archived_tools, load_cohort, require, sha

CATALOG = ROOT / "evidence/mini-native-capture-audit-20261112-r919/original-catalog.bin"
PREVIOUS = REPORTS / "mini-nginx-http-format-r1325-2026-11-21.json"


def audit(probe):
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d", "original tokenizer catalog")
    cohort = load_cohort(*archived_tools())
    prior_plan = ROOT / "evidence/mini-nginx-json-response-20261121-r1325/window-plan.json"
    require(sha(prior_plan) == json.loads(PREVIOUS.read_bytes())["plan_sha256"], "model identity")
    model_bytes = json.loads(prior_plan.read_bytes())["model_assets"]["qwen"]["stat"]["bytes"]
    records = "".join(" ".join(map(str, (len(ids), *ids))) + "\n" for _, _, _, ids, _ in cohort)
    replay = subprocess.run([probe, CATALOG, str(model_bytes)], input=records, capture_output=True,
                            text=True, check=True, timeout=180)
    diagnostics = replay.stderr.split()
    require(diagnostics[:3] == ["vocab", "248320", "stop_ids"] and
            diagnostics[3:7] == ["248044", "248046", "empty_nonstop", "0"] and
            diagnostics[7] == "checked_masks" and diagnostics[9] == "tokens", "Qwen vocabulary")
    held = []
    categories = {}
    total = 0
    for i, ((task, turn, category, ids, _), line) in enumerate(zip(cohort, replay.stdout.splitlines(), strict=True)):
        index, n, stop, first = map(int, line.split())
        require(i == index and n == len(ids) and stop in (0, 1) and 0 <= first <= n
                and bool(stop) == bool(first), "replay joined to original turn")
        total += n
        counts = categories.setdefault(category, Counter())
        counts["eligible" if stop else "held"] += 1
        if not stop:
            held.append(dict(task=task, agent_turn=turn, output_tokens=n, original_parser=category))
    require(total == int(diagnostics[10]), "physical token inventory")
    return dict(source_cohort_sha256=sha(REPORTS / "mini-selected-medium-core19-2026-11-19.json"),
                probe_source_sha256=sha(Path(__file__).with_name("mini-reasoning-stop-cohort.cpp")),
                logical_model_bytes=model_bytes, tokenizer_catalog_sha256=sha(CATALOG),
                replies=len(cohort), physical_output_tokens=total, vocabulary_ids=int(diagnostics[1]),
                model_stop_ids=list(map(int, diagnostics[3:5])), empty_nonstop_pieces=int(diagnostics[6]),
                mask_snapshots_checked_across_the_entire_vocabulary=int(diagnostics[8]),
                original_nonterminal_ids_all_allowed=True, stop_at_original_end_by_parser=categories,
                held=held, classification="HOST_REPLAY_OF_RECORDED_TOKEN_IDS", new_generation=False,
                measures_task_reward=False, measures_GPU_performance=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="built mini-reasoning-stop-cohort executable")
    print(json.dumps(audit(parser.parse_args().probe.resolve()), indent=2))
