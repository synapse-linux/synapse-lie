# SPDX-License-Identifier: MIT
"""Join the original SQLite turn's state and next-token evidence at five checkpoints."""
import hashlib
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from gdn_boundary_review import read_f32, review_checkpoints

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "evidence"
SOURCES = (
    ("mini-sqlite-gdn-frontiers-20261121-r1306", "1b3dde259531646f0fd9ae479d4659e2e82a4a92d60042a26533d200a09804b3", False, (("prefill", 0),)),
    ("mini-sqlite-gdn-frontiers-20261121-r1307", "14652f469ad47f787b6a8c572b35c38b7da739f74efbfe91dad158ac1f4eb428", True, (("first", 1), ("after64", 64))),
    ("mini-sqlite-gdn-history-20261121-r1296", None, True, (("earlier", 191), ("terminal", 192))),
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verified_receipts(folder, plan_hash, *, strong_passed, workload_passed):
    root, = (EV / folder).glob("collected-*")
    plan, strong, release, external, session = [read(root / n) for n in (
        "plan.json", "strong-closure.json", "release.json", "external-check.json", "capture-session.json")]
    if plan_hash is None:
        require(sha(root/"strong-closure.json") == "750804016e85380d709a131e01af8ef76e391a4a1a0f67c81e8b7360cf2f448e", "historical control")
        plan_hash = strong["plan_sha256"]
    require(sha(root/"plan.json") == plan_hash == strong["plan_sha256"] == session["plan_sha256"] == release["plan_sha256"], "plan binding")
    require(strong["passed"] is strong_passed and release["passed"] is strong_passed and session["passed"] is workload_passed, "original outcome")
    require(external["passed"] and external["release_sha256"] == sha(root/"release.json") and
            external["registry_tail"]["strong_closure_sha256"] == release["strong_closure_sha256"] == sha(root/"strong-closure.json") and
            read(root/"external-check-exit.json")["actual_exit_code"] == 0 and len(external["scans"]) == 2 and
            all(not s["kfd"] and not s["owned_pids"] and not any(s["groups"].values()) for s in external["scans"]), "retirement")
    for name, expected in strong["artifact_hashes"].items():
        require(sha(root/name) == expected, name)
    return root, plan, session, dict(scope=plan["label"], plan_sha256=plan_hash, strong_sha256=sha(root/"strong-closure.json"),
                                    release_sha256=sha(root/"release.json"),
                                    verified_artifacts=len(strong["artifact_hashes"]), external_exit=0)


def check_window(folder, plan_hash, success):
    root, plan, session, receipt = verified_receipts(folder, plan_hash, strong_passed=success, workload_passed=success)
    plan_hash = receipt["plan_sha256"]
    strong = read(root/"strong-closure.json")
    review = read(root/"independent-review.json")
    require(review["passed"] is success, "original review")
    if success:
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp)/"review.json"
            subprocess.run([sys.executable, "-B", str(root/"review_capture.py"), str(root), plan_hash, str(replay)],
                           check=True, capture_output=True)
            require(read(replay) == review, "independent review replay")
    else:
        require(strong["commands"] == [{"role":"preflight","actual_exit_code":0},{"role":"workload","actual_exit_code":1}]
                and strong["failure_review_actual_exit_code"] == 1 and
                "ValueError: GPU client remains between cases" in (root/"workload.log.stderr").read_text(), "preserved failed attempt")
    return root, plan, session, dict(scope=receipt["scope"], plan_sha256=plan_hash, strong_sha256=receipt["strong_sha256"],
                                    release_sha256=receipt["release_sha256"], original_review_passed=success,
                                    verified_artifacts=receipt["verified_artifacts"], external_exit=receipt["external_exit"])


def main():
    sampler_path = EV/"mini-headless-paired-stop-20261119-r1245/interpret.py"
    require(sha(sampler_path) == "d0be535bb5a6e55816c976b93fd358469eda1afd5b3246ae1f3968e4db32857e", "sampler replay source")
    sampler, breakers = runpy.run_path(str(sampler_path))["sampler"]()
    orig, = (EV/SOURCES[-1][0]).glob("collected-*/terminal.case.json")
    require(sha(orig) == "ace2d2c5e9df52cafc6ba0b9739ee4a12f0b5b187c0975a47df300115d3aac5a", "original physical history")
    turn = read(orig)
    frames, rows, receipts = [], [], []
    for folder, digest, success, checkpoints in SOURCES:
        root, plan, session, receipt = check_window(folder, digest, success)
        if folder == SOURCES[1][0]:
            require((plan["previous_strong_sha256"], plan["previous_release_sha256"]) ==
                    (receipts[0]["strong_sha256"], receipts[0]["release_sha256"]), "continuation predecessor")
        require(plan["generation_controls"] == dict(temperature=1.0, top_k=20, top_p=0.95,
                frequency_penalty=0, presence_penalty=0, repeat_penalty=1, repeat_last_n=64,
                dry_allowed_length=11, dry_base=1.75, dry_multiplier=5.359375,
                dry_penalty_last_n=64, dry_sequence_breakers=[":", "*", '"']), "original sampler settings")
        receipts.append(receipt)
        servers = {s["name"]: s for s in session["servers"]}
        observed = {(k["pid"], k["start_ticks"], k["group"]) for s in read(root/"workload.observations.json")
                    for k in s["kfd_identities"] if k["ownership"] == "live-current-group"}
        require(len(servers) == len(session["servers"]) == 2*len(checkpoints), "actual calls")
        for label, n in checkpoints:
            case = read(root/(label+".case.json"))
            require(case == dict(turn, prefix_ids=turn["prefix_ids"][:n]), "same original history")
            history = (case["prompt_ids"] + case["prefix_ids"])[-64:]
            next_id = turn["prefix_ids"][n] if n < len(turn["prefix_ids"]) else 248046
            pins, dist, summary = {}, {}, {}
            for engine in ("lie", "reference"):
                name = engine+"-"+label
                dst = root/"capture"/name
                server = servers[name]
                require(server["actual_exit_code"] == 0 and server["mapped_runtime_observed"] and
                        (server["server_pid"], server["server_start_ticks"], server["process_group"]) in observed and
                        read(root/(name+"-runtime.json"))["passed"], "observed model process")
                if engine == "lie":
                    info = read(dst/"capture.json")
                    require(info["capture_valid"] and info["typed_state_and_frontier_match"] and
                            info["restored_prompt_tokens"] == 2048 and info["case_sha256"] == sha(root/(label+".case.json"))
                            and info["generation_controls"] == plan["generation_controls"], "native row")
                    logit_file = dst/"forced-frontier.f32"
                    hashes = {k:v["sha256"] for k,v in info["artifacts"].items()}
                    logit_pin = hashes[logit_file.name]
                else:
                    info = read(dst/"result.json")
                    blas = read(dst/"blas-call.json")
                    trace = info["activation_trace"]
                    require(info["status"] == "COMPLETED" and info["actual_exit_code"] == 0 and
                            info["CPU_backends_guarded"] and info["CPU_graphs_refused"] == 0 and
                            blas["complete"] and blas["original_client_exit"] == 0 and blas["forward_calls"] == 3 + n and
                            blas["actual_BLAS_call"]["compute_type"] == 2 and trace["complete"] and trace["rows"] == 96
                            and trace["position"] == 5175+n, "reference F32 row")
                    logit_file, logit_pin = dst/"target-logits.f32", info["logits_sha256"]
                    hashes = {"gdn46-state.f32":info["gdn46_state_sha256"], "gdn46-conv.f32":info["gdn46_conv_sha256"]}
                require((info["prompt_count"],info["forced_prefix_count"]) == (5176,n), "position")
                pins[engine] = (dst, hashes)
                raw = read_f32(logit_file, 248320, logit_pin)
                opts = sampler["opts"](allowed=11, mult=5.359375)
                logits, args = sampler["adjust"](sampler["f32"](logit_file.read_bytes()), None,
                                                 sampler["u32"](history), opts, breakers, len(raw))
                ranked, count = sampler["distributions"](logits, args, len(raw))
                probs = {entry.token:entry.value for entry in ranked[:count]}
                require(math.isclose(sum(probs.values()), 1, abs_tol=1e-12, rel_tol=0), "distribution")
                dist[engine] = probs
                summary[engine] = dict(eligible=count, recorded_next_probability=probs.get(next_id, 0),
                                       end_turn_probability=probs.get(248046, 0), logits_sha256=logit_pin)
            frames.append((n, pins))
            keys = dist["lie"].keys() | dist["reference"].keys()
            rows.append(dict(generated_tokens=n, engines=summary, recorded_next_is_eot=next_id == 248046,
                             total_variation=0.5*sum(abs(dist["lie"].get(k,0)-dist["reference"].get(k,0)) for k in sorted(keys))))
    for measured, row in zip(review_checkpoints(ROOT, frames), rows, strict=True):
        require(measured["generated_tokens"] == row["generated_tokens"], "state order")
        row["state_rms"] = measured["state_rms"]
        row["state_relative_l2"] = measured["relative_to_reference_l2"]
        row["convolution_lag_rms"] = measured["convolution_lag_rms"]
        row["overlapping_lags_verified"] = measured["overlapping_lags_checked"]
    return dict(original_task="sqlite-with-gcov", original_turn=8, prompt_tokens=5176, block=46,
                checkpoints=rows, windows=receipts, original_task_attempts_added=0,
                causal_effect_of_state_on_next_draw_measured=False)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
