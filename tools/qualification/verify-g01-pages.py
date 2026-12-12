#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify release and matched development datasets across docs and Pages."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
from statistics import median


class MatchedTable(HTMLParser):
    def __init__(self, table_id):
        super().__init__()
        self.table_id = table_id
        self.in_table = False
        self.cell = None
        self.row = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.in_table = dict(attrs).get("id") == self.table_id
        elif self.in_table and tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if not self.in_table:
            return
        if tag in {"td", "th"}:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr":
            self.rows.append(self.row)
            self.row = []
        elif tag == "table":
            self.in_table = False


def verify_vector(validation, pages, bench_html, report, readme):
    """Keep diagnostic counts separate from phase totals on the same prompt matrix."""
    def archived(stem):
        path = validation / f"g01-halo-c8-{stem}-2026-12-12.json"
        if (path.read_bytes() != (pages / "data" / path.name).read_bytes()
                or any(path.name not in source for source in (bench_html, report, readme))):
            raise SystemExit("C8 vector data or links differ")
        return json.loads(path.read_bytes())

    trace, timed = archived("vector-trace"), archived("vector-cost")
    if (not trace["diagnostic_only"] or timed["diagnostic_only"] or timed["promoted"]
            or trace["exact_ids"] != 2048 or timed["exact_ids"] != 12288
            or trace["parent_sha256"] != timed["bench_sha256"]
            or trace["object_sha256"] != timed["object_sha256"]
            or trace["hip_image_sha256"] != timed["hip_image_sha256"]
            or trace["physical_prompt_matrix_sha256"]["q2"] != timed["physical_prompt_matrix_sha256"]["dec11"]
            or timed["physical_prompt_matrix_sha256"]["dec11"] == timed["physical_prompt_matrix_sha256"]["dec04"]):
        raise SystemExit("C8 vector identity or sample scope")
    for trial in trace["runs"].values():
        if ("tg" in trial or "pp" in trial or trial["correction_replays"]
                or trial["advances"]+trial["accepted"] != 1024
                or trial["target_positions"] != 1024+trial["rejected"]
                or trial["offered"] != trial["host_drafts"]+trial["gpu_drafts"]):
            raise SystemExit("C8 vector diagnostic counts")
    modes = [("ar", "AR"), ("fixed", "Fixed MTP"), ("priced", "Adaptive MTP")]
    verify_vector_table(timed, modes, "vector", bench_html, report, readme)
    maintenance = archived("kv-cost")
    if (maintenance["diagnostic_only"] or maintenance["promoted"]
            or maintenance["exact_ids"] != 16384
            or maintenance["physical_prompt_matrix_sha256"] != timed["physical_prompt_matrix_sha256"]
            or maintenance["source"] != "25eb42d456ea6aa12d52d6057011d003ac527682"
            or maintenance["bench_sha256"] != "02f259d17b21b11a8005e7ce399f76c0ec989bd7222347e5292a8bfa9693aaed"):
        raise SystemExit("C8 KV timing identity or sample scope")
    verify_vector_table(maintenance, modes + [("compact", "Adaptive KV-only")], "kv",
                        bench_html, report, readme)
    filtered = archived("filter-cost")
    if (filtered["diagnostic_only"] or filtered["promoted"] or filtered["exact_ids"] != 16384
            or filtered["physical_prompt_matrix_sha256"] != timed["physical_prompt_matrix_sha256"]
            or filtered["source"] != "77b40bd854b4d06f537202d7c15c8c7d3b6f5641"
            or filtered["bench_sha256"] != "25a1043803e89b2aae39169c44c61767ebb2618e4d38cb43d98553bd8a71477a"):
        raise SystemExit("C8 filter timing identity or sample scope")
    verify_vector_table(filtered, modes + [("filtered", "Filtered MTP")], "filter",
                        bench_html, report, readme)
    # Only the mixed inputs have separate instrumented fixed/filter witnesses.
    for arm, stem in (("fixed", "confidence"), ("filtered", "filter")):
        witness = json.loads((validation / f"g01-halo-c8-{stem}-2026-12-12.json").read_bytes())
        q2 = witness["trials"]["q2"]
        counts = ("calls", "advances", "offered", "accepted", "target_positions", "exact_output_ids")
        if (not witness["diagnostic_only"] or q2["replayed_corrections"]
                or any(filtered["runs"][f"mtp-dec11-{arm}{order}"][field] != q2[field]
                       for field in counts for order in "ab")):
            raise SystemExit("C8 mixed timing counters differ from diagnostic witnesses")
    for key in ("dec11", "dec04"):
        cohort = filtered["pooled"][key]
        candidate = cohort["filtered"]
        rows = filtered["runs"]
        pp_delta = 100*(candidate["pp"]/cohort["fixed"]["pp"]-1)
        pp = [rows[f"mtp-{key}-fixed{o}"]["pp"] for o in "ab"]
        pp_ok = pp_delta >= -100*(max(pp)/min(pp)-1)
        beats = {}
        for control, _ in modes:
            prefix = f"ar-{key}-" if control == "ar" else f"mtp-{key}-{control}"
            tg = [rows[prefix+o]["tg"] for o in "ab"]
            gains = [100*(rows[f"mtp-{key}-filtered{o}"]["tg"]/speed-1)
                     for o, speed in zip("ab", tg, strict=True)]
            beats[control] = min(gains) > 100*(max(tg)/min(tg)-1)
        if (not 0 < candidate["offered"] < cohort["fixed"]["offered"]
                or candidate["pp_vs_fixed_pct"] != pp_delta or candidate["pp_within_spread"] != pp_ok
                or candidate["tg_beats_spread"] != beats
                or candidate["passes_timing"] != (pp_ok and all(beats.values()))):
            raise SystemExit("C8 filter gate differs from paired controls")


def verify_vector_table(timed, modes, table_id, bench_html, report, readme):
    expected = [["Cohort", "Mode", "PP", "TG A", "TG B", "Pooled TG", "TG vs AR", "Accepted/drafted"]]
    for key, label in (("dec11", "Mixed"), ("dec04", "Repetitive")):
        for mode, title in modes:
            prefix = f"ar-{key}-" if mode == "ar" else f"mtp-{key}-{mode}"
            samples = [timed["runs"][prefix+order] for order in "ab"]
            if any(r["exact_output_ids"] != 1024
                   or r["period_two_users"] != ([1, 5, 6] if key == "dec04" else [])
                   or r["unique_ids"].count(2) != (4 if key == "dec04" else 0)
                   or r["advances"]+r["accepted"] != 1024
                   or r["target_positions"] != 1024+r["offered"]-r["accepted"] for r in samples):
                raise SystemExit("C8 vector output check")
            rates = timed["pooled"][key][mode]
            for metric, tokens, ns in (("pp", 65536, "prefill_ns"), ("tg", 1024, "decode_ns")):
                if (rates[metric] != tokens*2e9/sum(r[ns] for r in samples)
                        or any(r[metric] != tokens*1e9/r[ns] for r in samples)):
                    raise SystemExit("C8 vector phase timer or denominator")
            delta = 100*(rates["tg"]/timed["pooled"][key]["ar"]["tg"]-1)
            if delta != rates.get("tg_vs_ar_pct", 0) or f'{rates["tg"]:.2f}' not in readme:
                raise SystemExit("C8 vector relative change or README")
            counts = [sum(r[field] for r in samples) for field in ("accepted", "offered")]
            if counts != [rates["accepted"], rates["offered"]]:
                raise SystemExit("C8 vector proposal count differs from trials")
            expected.append([label, title, f'{rates["pp"]:,.2f}', *[f'{r["tg"]:.2f}' for r in samples],
                             f'{rates["tg"]:.2f}', f"{delta:+.2f}%" if mode != "ar" else "Control",
                             f"{counts[0]}/{counts[1]}" if mode != "ar" else "None"])
    table = MatchedTable(f"g01-halo-c8-{table_id}-table")
    table.feed(bench_html)
    if table.rows != expected or any("| " + " | ".join(row) + " |" not in report for row in expected):
        raise SystemExit("C8 vector table differs from measured timings")


def verify_plain_q4(validation, pages, bench_html, report, readme):
    """Rebuild the four rows and ABBA gates from the unprofiled phase clocks."""
    path = validation / "g01-halo-c8-plain-q4-cost-2026-12-12.json"
    if (path.read_bytes() != (pages / "data" / path.name).read_bytes()
            or path.name not in bench_html or path.name not in report):
        raise SystemExit("Q4 C8 data or links differ")
    timed = json.loads(path.read_bytes())
    diag = json.loads((validation / "g01-halo-c8-plain-q4-2026-12-12.json").read_bytes())
    if (timed["source"] != diag["source"] or timed["hip_image_sha256"] != diag["hip_image_sha256"]
            or timed["bench_sha256"] == diag["bench_sha256"] or timed["diagnostic_only"]
            or timed["promoted"] or timed["exact_ids"] != 4096 or not diag["diagnostic_only"]
            or diag["exact_ids"] != 3072 or diag["trials"]["q2-mtp-a"]["plain_calls"]
            or diag["trials"]["q4-mtp-a"]["plain_calls"]
            or diag["trials"]["q4-mtp-b"]["plain_layers"] != 432):
        raise SystemExit("Q4 C8 scope differs")
    trials = [timed["trials"]["q4-mtp-"+s] for s in "abcd"]
    expected = [["Trial", "Grouped experts", "PP", "TG", "Accepted/drafted", "Calls"]]
    for i, row in enumerate(trials):
        on = i in (1, 2)
        reference = diag["trials"]["q4-mtp-b" if on else "q4-mtp-a"]
        if (row["pp"] != 65536e9/row["prefill_ns"] or row["tg"] != 1024e9/row["decode_ns"]
                or any(row[k] != reference[k] for k in
                       ("accepted", "offered", "per_user", "exact_output_ids", "calls"))):
            raise SystemExit("Q4 C8 timing or proposal mismatch")
        expected.append([str(i+1), "On" if on else "Off", f'{row["pp"]:,.2f}', f'{row["tg"]:.2f}',
                         f'{row["accepted"]}/{row["offered"]}', str(row["calls"])])
    table = MatchedTable("g01-halo-c8-plain-table")
    table.feed(bench_html)
    if table.rows != expected or any("| " + " | ".join(row) + " |" not in report for row in expected):
        raise SystemExit("Q4 C8 table differs from measured timings")
    gates = timed["gates"]
    for key in ("pp", "tg"):
        a, b, c, d = (r[key] for r in trials)
        spread = max(a, d)/min(a, d)-1
        gains = [b/a-1, c/d-1]
        passed = min(gains) > spread if key == "tg" else min(gains) >= -spread
        if gates[key] != dict(control_spread_pct=100*spread, paired_pct=[100*x for x in gains], passed=passed):
            raise SystemExit("Q4 C8 paired gate differs")
    if gates["follow_up"] != (gates["tg"]["passed"] and gates["pp"]["passed"]):
        raise SystemExit("Q4 C8 overall gate differs")
    for group in (trials[::3], trials[1:3]):
        rate = 2048e9/sum(r["decode_ns"] for r in group)
        if any(f"{rate:.2f}" not in source for source in (bench_html, report, readme)):
            raise SystemExit("Q4 C8 pooled TG differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path, help="Local Pages preview worktree")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[2]
    release = (base / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo"
               / "release-2026-12-05")
    for source, target in (
        ("matched-first2k.json", "matched-first2k.json"),
        ("corpus-walk-256k.csv", "corpus-walk-256k.csv"),
    ):
        left = (release / source).read_bytes()
        right = (args.pages / "data" / f"qwen-q2-q4-release-20261205-{target}").read_bytes()
        if left != right:
            raise SystemExit(f"Pages data differs from source: {source}")

    receipt = json.loads((release / "matched-first2k.json").read_text())
    rows = []
    for case, values in receipt["runs"].items():
        row = [case.upper().replace("-", " ")]
        for label in ("historical", "alpha", "current"):
            sample = values[label]
            row.append(f'{sample["prefill_tps"]:,.2f} / {sample["decode_tps"]:,.2f}')
        rows.append(row)

    section = ((release / "README.md").read_text()
               .split("## Separate matched 2K replay\n", 1)[1]
               .split("\n## ", 1)[0])
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2", "| Q4"))]
    if markdown_rows != rows:
        raise SystemExit("Matched replay table differs from source: release README")
    page = args.pages / "qwen-q2-q4-release-20261205.html"
    table = MatchedTable("g01-matched-first2k")
    table.feed(page.read_text())
    if table.rows[1:] != rows:
        raise SystemExit("Matched replay table differs from source: Pages")
    if f'{page.name}#matched-first2k' not in (args.pages / "index.html").read_text():
        raise SystemExit("Homepage is missing the matched replay link")
    validation = base / "docs/development/validation"
    data = validation / "g01-fixed2048-checkpoints-2026-12-10.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Pages development data differs from source")
    checks = json.loads(data.read_bytes())
    wanted = []
    for run in checks["rows"]:
        row = [run["case"], str(run["tg_tokens"])]
        row.extend(f"{pp:,.2f} / {tg:.3f}" for pp, tg in (run["control"], run["candidate"]))
        wanted.append(row)
    summary = (base / "README.md").read_text().split("## G01 development checkpoints\n", 1)[1]
    summary = summary.split("\n## ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in summary.splitlines() if line.startswith(("| Halo", "| Spark"))]
    table = MatchedTable("g01-fixed2048")
    bench_html = (args.pages / "bench.html").read_text()
    table.feed(bench_html)
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Fixed2048 development table differs from source")
    spark = checks["runtime_checks"]["spark_q2_c1_combined"]
    spark_rates = f'{spark["executor_pp"]["median"]:,.2f}/{spark["executor_tg"]["median"]:.2f} tok/s'
    if spark_rates not in summary or spark_rates not in bench_html:
        raise SystemExit("Combined Spark C1 summary differs from source")
    halo = checks["runtime_checks"]["halo_q2_mtp_first_chunk_repeat"]
    halo_rates = f'{halo["first_pp_control"]:,.2f} to {halo["first_pp_candidate"]:,.2f} tok/s'
    if halo_rates not in page.read_text():
        raise SystemExit("Halo same-binary first-chunk summary differs from source")
    dpp = checks["runtime_checks"]["halo_short_mtp_dpp"]
    cases = {f"trace-{model}-{mode}-{capacity}": (12 if mode == "mtp" and capacity == 4096 else 0)
             for model in ("q2", "q4") for mode, capacity in (("ar", 4096), ("mtp", 4096), ("mtp", 262273))}
    if (not dpp["output_and_speculation_exact"] or dpp["exact_fixture_words"] != 37748736
            or {key: value["dpp_calls"] for key, value in dpp["cases"].items()} != cases):
        raise SystemExit("Halo DPP parity or automatic dispatch differs from source")
    for model in ("q2", "q4"):
        dpp_rates = " → ".join(f"{rate:,.2f}" for rate in dpp[model]["pp_tps"])
        if any(f"{dpp_rates} tok/s PP on {model.upper()}" not in text for text in (summary, page.read_text())):
            raise SystemExit("Halo DPP summary differs from source")
    shared = checks["runtime_checks"]["halo_shared_short_prefill"]
    scope = {"input_tokens": 2048, "prefill_chunk": 2048, "output_tokens": 128,
             "context_capacity": 4096, "concurrency": 1, "cache": "off"}
    if not shared["exact_ar_logits_and_tokens"] or any(shared[key] != value for key, value in scope.items()):
        raise SystemExit("Halo shared short-prefill scope or numeric gate differs from source")
    wanted = []
    for model in ("q2", "q4"):
        result = shared["cases"][model]
        row = [model.upper()]
        for arm in ("control", "candidate", "mtp"):
            samples = result["arms"][arm]
            if len(samples) != 2 or not all(sample["token_ids_match"] for sample in samples):
                raise SystemExit(f"Incomplete paired Halo timing evidence for {model}/{arm}")
            rates = {phase: median(sample[phase] for sample in samples) for phase in ("pp", "tg")}
            if result["median"][arm] != rates:
                raise SystemExit(f"Halo shared short-prefill median differs for {model}/{arm}")
            row.append(f'{rates["pp"]:,.2f} / {rates["tg"]:.2f}')
        wanted.append(row)
    readme = summary.split("### Halo shared short prefill\n", 1)[1]
    report_path = validation / "G01-RETAINED-BASELINES-2026-12-10.md"
    short_report = report_path.read_text().split("#### Why short AR prefill trails MTP\n", 1)[1].split("\n## ", 1)[0]
    for text in (readme, short_report):
        rows = [[cell.strip() for cell in line.strip("|").split("|")]
                for line in text.splitlines() if line.startswith(("| Q2 |", "| Q4 |"))]
        if [row for row in rows if len(row) == 4] != wanted:
            raise SystemExit("Halo shared short-prefill documentation table differs from source")
    table = MatchedTable("g01-halo-shared-short-table")
    table.feed(bench_html)
    if table.rows[1:] != wanted:
        raise SystemExit("Halo shared short-prefill Pages table differs from source")
    data = validation / "g01-halo-c1-integrated-walk256k-2026-12-10.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Matched 256K development data differs from source")
    walk = json.loads(data.read_bytes())
    wanted = []
    for mode, cell in walk["release_and_current"].items():
        rates = {row["frontier"]: row for row in cell["rows"]}
        if sorted(rates) != list(range(2048, 262145, 2048)) or len(cell["rows"]) != 128:
            raise SystemExit(f"Incomplete 256K curve: {mode}")
        row = [mode.replace("-walk-", " ").upper()]
        for frontier in (2048, 8192, 65536, 262144):
            sample = rates[frontier]
            row.append(f'{sample["released_pp"]:,.2f} → {sample["current_pp"]:,.2f}')
        row.append(f'{sample["released_tg"]:.2f} → {sample["current_tg"]:.2f}')
        row.append(f'{cell["median_frontier_pp_change"]:+.2f}%')
        wanted.append(row)
    report = (validation / "G01-RETAINED-BASELINES-2026-12-10.md").read_text()
    summary = report.split("### Matched Halo C1 release walk through 256K\n", 1)[1]
    summary = summary.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in summary.splitlines() if line.startswith(("| Q2", "| Q4"))]
    table = MatchedTable("g01-c1-walk256k-table")
    table.feed(page.read_text())
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Matched 256K tables differ from source")
    repeat = walk["q4_mtp_paired_repeat"]
    first = repeat["pair_summary"][0]
    warmed = [f'{first["pp"][arm]:,.2f}' for arm in ("baseline", "integrated")]
    if first["frontier"] != 2048 or not repeat["exact_output_and_speculation"]:
        raise SystemExit("Paired Q4 MTP scope or output parity differs from source")
    for version in (summary, page.read_text(), (base / "README.md").read_text()):
        if not all(rate in version for rate in warmed):
            raise SystemExit("Warmed Q4 MTP summary differs from source")
    resident = walk["q4_ar_resident_repeat"]
    resident_rates = " → ".join(f'{resident["steady_medians"][arm]["pp"]:,.2f}'
                               for arm in ("alpha", "integrated"))
    if (resident["timing_scope"] != "prepared_phase_elapsed" or not resident["output_ids_exact"]
            or any(len(row["pp"]["steady"]) != 6 for row in resident["sorted_rates"].values())
            or any(resident_rates not in version for version in (
                page.read_text(), (base / "README.md").read_text()))):
        raise SystemExit("Resident Q4 AR summary differs from source")
    if f'{page.name}#g01-c1-walk256k' not in bench_html:
        raise SystemExit("Benchmark manual is missing the 256K replay link")
    halo_c8_data = validation / "g01-halo-q4-c8-matched-2026-12-11.json"
    if halo_c8_data.read_bytes() != (args.pages / "data" / halo_c8_data.name).read_bytes():
        raise SystemExit("Halo Q4 C8 confirmation data differs between project and Pages")
    halo_c8 = json.loads(halo_c8_data.read_bytes())
    if (halo_c8["users"] != 8 or halo_c8["physical_prompt_tokens_per_user"] != 8192
            or halo_c8["chunk"] != 2048 or halo_c8["output_tokens_per_user"] != 128
            or halo_c8["samples_per_arm_mode"] != 2 or halo_c8["exact_archived_output_streams"] != 64):
        raise SystemExit("Halo Q4 C8 geometry or output parity differs from source")
    wanted = []
    for mode in ("ar", "mtp"):
        timing = halo_c8["modes"][mode]["timing"]
        wanted.append([
            mode.upper(),
            *(f'{timing["prefill_tps"][arm]:,.2f} / {timing["decode_tps"][arm]:.2f}'
              for arm in ("release", "integrated")),
            *(f'{timing[k]["delta_pct"]:+.2f}%'.replace("-", "−")
              for k in ("prefill_tps", "decode_tps")),
        ])
    section = report.split("#### Same-window Q4 C8 confirmation\n", 1)[1]
    section = section.split("\n### ", 1)[0].split("\n#### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| AR", "| MTP"))]
    table = MatchedTable("g01-halo-q4-c8-table")
    table.feed(bench_html)
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Halo Q4 C8 confirmation tables differ from source")
    ar_tg = halo_c8["modes"]["ar"]["timing"]["decode_tps"]
    mtp_pp = halo_c8["modes"]["mtp"]["timing"]["prefill_tps"]
    readme = (base / "README.md").read_text()
    if any(f'{row["release"]:,.2f} → {row["integrated"]:,.2f}' not in readme for row in (ar_tg, mtp_pp)):
        raise SystemExit("Halo Q4 C8 confirmation summary differs from source")
    data = validation / "g01-spark-qualification-2026-12-10.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Spark qualification data differs between project and Pages")
    spark = json.loads(data.read_bytes())
    spark_walk = spark["walk"]
    frontiers = [row["frontier"] for row in spark_walk["samples"]]
    if (frontiers != [8192, 16384, 32768, 65536, 131072, 262015]
            or not spark_walk["same_physical_ids"]
            or any(row["historical_output_id_matches"] != 128 for row in spark_walk["samples"])):
        raise SystemExit("Spark replay frontiers or output matches differ from source")
    wanted = [[f'{row["frontier"]:,}', f'{row["new_tokens"]:,}',
               f'{row["historical_pp"]:,.2f} / {row["historical_tg"]:.2f}',
               f'{row["current_pp"]:,.2f} / {row["current_tg"]:.2f}']
              for row in spark_walk["samples"]]
    section = report.split("### Spark original Q2 C1 long replay\n", 1)[1]
    section = section.split("\n##",1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    table = MatchedTable("g01-spark-long-c1")
    table.feed(bench_html)
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Spark long replay tables differ from source")
    combined_data = validation / "g01-spark-native-combined-q8-walk256k-2026-12-11.json"
    if combined_data.read_bytes() != (args.pages / "data" / combined_data.name).read_bytes():
        raise SystemExit("Matched Spark native versus combined walk data differs from source")
    combined = json.loads(combined_data.read_bytes())
    combined_rows = combined["frontiers"]
    if ([row["frontier"] for row in combined_rows] != frontiers
            or combined["samples_per_arm"] != 1 or combined["output_ids_matched"] != 768
            or not all(row["output_ids_matched"] == 128 and row["logits_sha256_equal"]
                       for row in combined_rows)):
        raise SystemExit("Matched Spark walk geometry or output parity differs from source")
    wanted = []
    for row in combined_rows:
        native, candidate = row["reference"], row["candidate"]
        wanted.append([
            f'{row["frontier"]:,}', f'{row["new_tokens"]:,}',
            f'{native["prefill_tps"]:,.2f} → {candidate["prefill_tps"]:,.2f}',
            f'{native["decode_tps"]:.2f} → {candidate["decode_tps"]:.2f}',
            f'{row["prefill_delta_percent"]:+.2f}%',
        ])
    section = report.split("### Spark combined Q8 versus native through 256K\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    table = MatchedTable("g01-spark-native-long-table")
    table.feed(bench_html)
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Matched Spark native versus combined walk tables differ from source")
    refine_data = validation / "g01-spark-deep-qsa-refine-walk256k-2026-12-11.json"
    if refine_data.read_bytes() != (args.pages / "data" / refine_data.name).read_bytes():
        raise SystemExit("Spark deep QSA data differs between project and Pages")
    refine = json.loads(refine_data.read_bytes())
    if (refine["samples_per_arm"] != 2 or refine["native_samples"] != 1
            or refine["output_ids_matched_per_pair"] != 768
            or refine["prefill_logit_hashes_matched_per_pair"] != 6
            or [row["frontier"] for row in refine["frontiers"]] != frontiers):
        raise SystemExit("Spark deep QSA scope or output parity differs from source")
    wanted = [[f'{row["frontier"]:,}', f'{row["new_tokens"]:,}',
               f'{row["native_pp"]:,.2f} / {row["native_tg"]:.2f}',
               *(f'{row[arm]["prefill_tps"]:,.2f} / {row[arm]["decode_tps"]:.2f}'
                 for arm in ("control", "refine"))] for row in refine["frontiers"]]
    section = report.split("### Spark deep QSA refinement through 256K\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    table = MatchedTable("g01-spark-qsa-long-table")
    table.feed(bench_html)
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Spark deep QSA tables differ from source")
    preset = refine["release_preset_confirmation"]
    preset_rates = " → ".join(f'{preset[arm]["prefill_tps"]:,.2f}' for arm in ("control", "candidate"))
    if (preset["frontier"] != frontiers[-1] or preset["samples_per_arm"] != 2
            or not preset["exact_output_and_prefill_logits"]
            or any(preset_rates not in version for version in (readme, bench_html))):
        raise SystemExit("Spark release preset summary differs from source")
    mid = refine["mid_context_confirmation"]
    mid_rows = mid["comparisons"]["combined"]
    mid_rates = f'{mid_rows["control_pp_median"]:,.2f} → {mid_rows["pp_median"]:,.2f}'
    trace = mid["candidate_trace"]
    if (mid["frontier"] != 131072 or mid["new_tokens"] != 65536
            or mid["exact_output_ids"] != 2048 or mid["exact_prefill_logit_hashes"] != 16
            or not mid_rows["performance_gate"]
            or (trace["native_score_qt16_calls"], trace["native_score_qt32_calls"],
                trace["native_register_selector_calls"]) != (1524, 1548, 3072)
            or trace["exact_output_ids"] != 256 or trace["exact_prefill_logit_hashes"] != 2
            or any(mid_rates not in version for version in (readme, bench_html))):
        raise SystemExit("Spark 128K candidate summary differs from source")
    final = refine["combined_native_confirmation"]
    rows = final["frontiers"]
    if (final["samples_per_arm"] != 2 or final["output_ids_matched"] != 3072
            or final["prefill_logit_hashes_matched"] != 24
            or [row["frontier"] for row in rows] != frontiers
            or not final["qualification_gate_passed"]
            or not all(row["passes"] and row["exact_pair"] and row["same_checkpoint_policy"] for row in rows)):
        raise SystemExit("Spark combined preset scope or parity differs from source")
    wanted = [[f'{row["frontier"]:,}',
               *(f'{row["medians"][arm]["prefill_tps"]:,.2f} / {row["medians"][arm]["decode_tps"]:.2f}'
                 for arm in ("reference", "candidate")), f'{row["pp_median_delta"]:+.2f}%'] for row in rows]
    section = report.split("### Spark combined preset versus native through 256K\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    table = MatchedTable("g01-spark-combined-preset-table")
    table.feed(bench_html)
    wall = " → ".join(f'{final["walk_timing_medians"][arm]["wall_seconds"]:.2f}'
                      for arm in ("reference", "candidate"))
    if (markdown_rows != wanted or table.rows[1:] != wanted
            or any(wall not in surface for surface in (readme, section, bench_html))):
        raise SystemExit("Spark combined preset tables or whole-walk time differs from source")
    auto_data = validation / "g01-spark-auto-checkpoint-walk256k-2026-12-11.json"
    if auto_data.read_bytes() != (args.pages / "data" / auto_data.name).read_bytes():
        raise SystemExit("Spark automatic checkpoint data differs between project and Pages")
    auto = json.loads(auto_data.read_bytes())
    rows = auto["paired_frontier_rates"]
    if (not auto["qualified"] or auto["protocol"]["capture_override"] is not None
            or auto["protocol"]["snapshot_frontiers"] != [8192, 16384, 32768]
            or auto["protocol"]["repetitions_per_arm"] != 2
            or auto["exact_output_ids"] != 3072 or auto["exact_prefill_logits"] != 24
            or [row["frontier"] for row in rows] != frontiers
            or not all(row["passes"] and row["exact_pair"] and row["same_checkpoint_policy"] for row in rows)):
        raise SystemExit("Spark automatic checkpoint scope or parity differs from source")
    wanted = [[f'{row["frontier"]:,}',
               *(f'{row["medians"][arm]["prefill_tps"]:,.2f} / {row["medians"][arm]["decode_tps"]:.2f}'
                 for arm in ("reference", "candidate")), f'{row["pp_median_delta"]:+.2f}%'] for row in rows]
    section = report.split("### Spark automatic checkpoint capture through 256K\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    table = MatchedTable("g01-spark-auto-capture-table")
    table.feed(bench_html)
    timings = auto["timing_medians_ns"]
    for metric in ("wall_ns", "capture_ns"):
        times = " → ".join(f'{timings[arm][metric] / 1e9:.2f}' for arm in ("control", "candidate"))
        if any(times not in surface for surface in (readme, section, bench_html)):
            raise SystemExit("Spark automatic checkpoint timing differs from source")
    if markdown_rows != wanted or table.rows[1:] != wanted:
        raise SystemExit("Spark automatic checkpoint tables differ from source")
    cohorts = spark["cohort"]["widths"]
    exact = sum(row["exact_streams"] for row in cohorts.values())
    c1 = cohorts["c1"]
    c1_rates = f'{c1["pp_tok_s"]["median"]:,.2f}/{c1["tg_per_user_tok_s"]["median"]:.2f} tok/s'
    if (exact != 45 or spark["cancellation"]["cancelled_delta"] != 1
            or any(c1_rates not in text or f"all {exact} output" not in text.lower()
                   for text in ((base / "README.md").read_text(), bench_html))):
        raise SystemExit("Spark cohort summary differs from source")
    examples = bench_html.split('id="examples"', 1)[1].split("</section>", 1)[0]
    if "--suite corpus-walk " not in examples or "--ctx-max 8192" not in examples:
        raise SystemExit("Benchmark example disagrees with the alpha walk interface")
    data = validation / "g01-spark-fixed2048-cohorts-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Spark fixed-2K cohort data differs from source")
    cohort = json.loads(data.read_bytes())
    expected_scope = dict(inputs=2048, chunk=2048, output_per_user=32, context_capacity=4096,
                          mode="AR", cache="off", samples_per_width=2)
    if any(cohort.get(key) != value for key, value in expected_scope.items()):
        raise SystemExit("Spark fixed-2K cohort measurement scope differs from source")
    rows = []
    for model in ("q2", "q4"):
        for width in (1, 2, 4, 8):
            run = cohort["metrics"][f"{model}-c{width}"]
            if run["exact"] != 2 * width or run["exact_archived"] != run["exact"]:
                raise SystemExit("Spark fixed-2K cohort output coverage differs from source")
            keys = ("per_user_pp", "per_user_tg", "overall_output_tps", "ttft_median_ms")
            rows.append([model.upper(), str(width), *(f"{run[key]:,.2f}" for key in keys),
                         f'{run["exact"]}/{run["expected"]}'])
    table = MatchedTable("g01-spark-fixed2048-cohort-table")
    table.feed(bench_html)
    section = report.split("#### Current Spark Q2/Q4 fixed-2K cohorts\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2 ", "| Q4 "))]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (readme, section, bench_html))):
        raise SystemExit("Spark fixed-2K cohort table or evidence link differs from source")
    for row in (rows[0], rows[4]):
        if f"{row[2]} / {row[3]}" not in readme:
            raise SystemExit("Spark fixed-2K cohort C1 summary differs from source")
    for row in (rows[3], rows[7]):
        if f"{row[4]} tok/s" not in readme:
            raise SystemExit("Spark fixed-2K cohort C8 summary differs from source")

    data = validation / "g01-spark-fixed2048-decode-service-2026-12-12.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Spark decode-service data differs from source")
    service_source = json.loads(data.read_bytes())
    measurements = service_source["rows"]
    if (service_source["proto"] != expected_scope or
            [(row["model"], row["width"]) for row in measurements] != [("Q2", 1), ("Q2", 8), ("Q4", 1), ("Q4", 8)]):
        raise SystemExit("Spark decode service lost its fixed-2K measurement scope")
    service_rows = []
    for measurement in measurements:
        width = measurement["width"]
        samples = measurement["samples"]
        if len(samples) != 2 or measurement["exact_streams"] != 2 * width:
            raise SystemExit("Spark decode service lost its output witnesses")
        rates = []
        for sample in samples:
            service = sample["decode_service"]
            tokens = service["tokens"]
            duration_ns = service["duration_ns"]
            if (service["scope"] != "completed_executor_calls" or
                    service["calls"] != sample["decode_batches"] + sample["decode_single_calls"] or
                    tokens != sample["decode_batch_rows"] + sample["decode_single_calls"] or
                    tokens != 32 * width or not 0 < duration_ns <= sample["wall_ns"]):
                raise SystemExit("Spark decode-service denominator or token count differs from source")
            rate = tokens * 1e9 / duration_ns
            if abs(service["tokens_per_second"] - rate) > 1e-9:
                raise SystemExit("Spark decode-service rate differs from raw timing")
            rates.append((rate, tokens * 1e9 / sample["wall_ns"]))
        service_rows.append([measurement["model"], str(width),
                             f'{measurement["per_user_pp"]:,.2f}', f'{measurement["per_user_tg"]:.2f}',
                             f'{median(pair[0] for pair in rates):.2f}', f'{median(pair[1] for pair in rates):.2f}'])
    service_table = MatchedTable("g01-spark-decode-service-table")
    service_table.feed(bench_html)
    service_section = report.split("### Spark fixed-2K decode-service validation\n", 1)[1].split("\n### ", 1)[0]
    markdown_service = [[value.strip() for value in line.strip("|").split("|")]
                        for line in service_section.splitlines() if line.startswith(("| Q2 ", "| Q4 "))]
    if (service_table.rows[1:] != service_rows or markdown_service != service_rows or
            any(data.name not in surface for surface in (readme, service_section, bench_html)) or
            any(row[4] not in readme or row[5] not in readme for row in service_rows[1::2])):
        raise SystemExit("Spark decode-service table or evidence link differs from source")

    data = validation / "g01-spark-q4-context-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Spark Q4 context data differs between project and Pages")
    context = json.loads(data.read_bytes())
    marks = [(row["frontier"], row["input_timed"], row["kind"]) for row in context["rows"]]
    walk = "incremental-walk"
    cold = "cold-prefill"
    if (marks != [(8192, 8192, walk), (16384, 8192, walk), (32768, 16384, walk),
                  (65536, 32768, walk), (131072, 131072, cold)]
            or context["walk"]["exit_code"] != 125 or context["cold"]["exit_code"] != 0
            or context["chunk"] != 2048 or context["output"] != 128):
        raise SystemExit("Spark Q4 timings mix incomplete or incompatible scopes")
    q4_rows = [[f'{row["frontier"]:,}', f'{row["input_timed"]:,}',
                "Corpus walk" if row["kind"] == walk else "Cold prefill",
                f'{row["prefill_tps"]:.2f}', f'{row["decode_tps"]:.2f}'] for row in context["rows"]]
    q4_table = MatchedTable("g01-spark-q4-context-table")
    q4_table.feed(bench_html)
    section = report.split("### Spark original Q4 long-context admission\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[cell.strip() for cell in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    if (q4_table.rows[1:] != q4_rows or markdown_rows != q4_rows
            or any(data.name not in surface for surface in (readme, section, bench_html))
            or any(f"{row[3]} / {row[4]} tok/s" not in readme for row in q4_rows[-2:])):
        raise SystemExit("Spark Q4 context table, README or evidence links differ from source")

    data = validation / "g01-spark-q4-paced-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Paced Spark Q4 data differs between project and Pages")
    paced = json.loads(data.read_bytes())
    frontiers = [65536, 131072, 196608, 262015]
    samples = paced["rows"]
    if ([row["frontier"] for row in samples] != frontiers
            or [row["reused_tokens"] for row in samples] != [0, *frontiers[:-1]]
            or [row["input_timed"] for row in samples] != [65536, 65536, 65536, 65407]
            or any(row["replayed_tokens"] for row in samples)
            or (paced["mode"], paced["users"], paced["chunk"], paced["output"]) != ("AR", 1, 2048, 128)
            or len(paced["cooling"]) != 3
            or not 360 <= paced["pause_seconds"] < paced["wall_seconds"]
            or paced["peak_platform_c"] >= 85
            or paced["reference_checks"] != {str(n): {"exact": True, "first_difference": None}
                                             for n in frontiers[:2]}):
        raise SystemExit("Paced Spark Q4 receipt differs from the qualified scope")
    rows = [[f'{row["frontier"]:,}', f'{row["input_timed"]:,}', f'{row["reused_tokens"]:,}',
             f'{row["pp"]:.2f}', f'{row["tg"]:.2f}', f'{row["first_token_ms"]/1000:.2f}',
             f'{row["restore_ms"]:.2f}'] for row in samples]
    table = MatchedTable("g01-spark-q4-paced-table")
    table.feed(bench_html)
    section = report.split("### Spark original Q4 paced walk through 256K\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[cell.strip() for cell in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (readme, section, bench_html))
            or f"{rows[-1][3]} / {rows[-1][4]} tok/s" not in readme
            or any(f'{paced[field]:.2f} s' not in surface
                   for surface in (readme, section, bench_html)
                   for field in ("wall_seconds", "pause_seconds"))):
        raise SystemExit("Paced Spark Q4 table, timing summary or evidence link differs from source")

    comparison = paced["matched_decode_comparison"]
    compared = comparison["rows"]
    builds = comparison["builds"]
    protocol = comparison["protocol"]
    if ([row["frontier"] for row in compared] != frontiers or len(builds) != 3
            or len({build["build"] for build in builds}) != 3 or builds[0]["build"] != paced["build"]
            or comparison["samples_per_build_per_frontier"] != 1 or comparison["output_ids_identical"] != 512
            or protocol["tokens_sha256"] != paced["input_sha256"] or not protocol["zero_replay"]
            or (protocol["mode"], protocol["users"], protocol["chunk"], protocol["output"]) != ("AR", 1, 2048, 128)
            or any(build["peak_platform_c"] >= protocol["thermal_limit_c"] for build in builds)):
        raise SystemExit("Restored Spark Q4 paced scope differs from the original history")
    rows = []
    for row, original in zip(compared, samples, strict=True):
        rates = list(zip(row["pp"], row["tg"], strict=True))
        if len(rates) != len(builds) or rates[0] != (original["pp"], original["tg"]):
            raise SystemExit("Restored Spark Q4 paced comparison loses its earlier sample")
        rows.append([f'{row["frontier"]:,}', *(f'{pp:.2f} / {tg:.2f}' for pp, tg in rates)])
    table = MatchedTable("g01-spark-q4-paced-decode-table")
    table.feed(bench_html)
    section = report.split("### Spark restored single-row decode through 256K\n", 1)[1].split("\n### ", 1)[0]
    markdown_rows = [[cell.strip() for cell in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    if (table.rows[1:] != rows or markdown_rows != rows or f'{rows[-1][-1]} tok/s' not in readme
            or builds[-1]["build"][:9] not in readme or data.name not in section):
        raise SystemExit("Restored Spark Q4 paced comparison differs between the report, README and Pages")

    data = validation / "g01-spark-long-cohorts-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Spark long cohort data differs between project and Pages")
    cohorts = json.loads(data.read_bytes())
    samples = sorted(cohorts["rows"], key=lambda row: row["name"])
    expected = [("q2-c2", 131072), ("q2-c4", 65536), ("q2-c8", 32768),
                ("q4-c2", 32768), ("q4-c4", 16384), ("q4-c8", 8192)]
    if ([(row["name"], row["prompt"]) for row in samples] != expected
            or cohorts["exit"] != 1
            or any(row["minimum_peak_width"] != row["width"] for row in samples)
            or samples[4]["peer_first_differences"] != [None, 81, 81, 81]
            or samples[5]["c1_first_differences"] != [99] * 8):
        raise SystemExit("Spark long cohort source lost its measurement or failure scope")
    rows = []
    for row in samples:
        model, users = row["name"].upper().split("-")
        matches = [sum(index is None for index in row[field])
                   for field in ("peer_first_differences", "c1_first_differences")]
        first = row["first_token_ms"]
        rows.append([model, users, f'{row["prompt"]:,}', f'{row["median_pp"]:,.2f}',
                     f'{row["median_tg"]:.2f}', f'{row["aggregate_end_to_end_tg"]:.2f}',
                     f'{min(first)/1000:.2f}–{max(first)/1000:.2f}',
                     f'{row["peak_compute_mib"]:,}', *(f'{n}/{row["width"]}' for n in matches)])
    table = MatchedTable("g01-spark-long-cohorts-table")
    table.feed(bench_html)
    section = report.split("### Spark original Q2 and Q4 long cohorts\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2 ", "| Q4 "))]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (readme, section, bench_html))
            or "SP18" not in section or "review exits 1" not in section):
        raise SystemExit("Spark long cohort table, failure or evidence links differ from source")

    data = validation / "g01-spark-gdn-cohort-parity-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Corrected Spark cohort data differs between project and Pages")
    corrected = json.loads(data.read_bytes())
    samples = corrected["rows"]
    expected = [("q2-c2", 131072), ("q2-c4", 65536), ("q2-c8", 32768),
                ("q4-c2", 32768), ("q4-c4", 16384), ("q4-c8", 8192)]
    if ([(row["name"], row["physical_prompt"]) for row in samples] != expected
            or corrected["protocol"] != dict(suite="core", mode="ar", chunk=2048, output_per_user=128,
                                             rope_scaling="native", cache="off", samples_per_case=1)
            or sum(row["output_ids"] for row in samples) != 3584):
        raise SystemExit("Corrected Spark cohort data has unexpected workload geometry")
    rows = []
    for row in samples:
        model, users = row["name"].upper().split("-")
        count = int(users[1:])
        if (row["scope"] not in corrected["receipts"] or row["reached_width"] != count
                or row["output_ids"] != count * 128 or row["peak_compute_mib"] <= 0
                or row["same_build_c1_differences"] != [None] * count
                or row["archived_c1_differences"] != [None] * count):
            raise SystemExit(f"Corrected Spark cohort {row['name']} lost its parity witness")
        first = row["first_token_ms"]
        rows.append([model, users, f'{row["physical_prompt"]:,}', f'{row["median_pp"]:,.2f}',
                     f'{row["median_tg"]:.2f}', f'{row["aggregate_end_to_end_tg"]:.2f}',
                     f'{min(first)/1000:.2f}–{max(first)/1000:.2f}', f'{row["peak_compute_mib"]:,}',
                     f'{row["output_ids"]:,}/{row["output_ids"]:,}'])
    table = MatchedTable("g01-spark-gdn-cohort-table")
    table.feed(bench_html)
    section = report.split("### Spark corrected long-cohort replay\n", 1)[1].split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2 ", "| Q4 "))]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (readme, section, bench_html))
            or "SP18 remains open" not in section):
        raise SystemExit("Corrected Spark cohort table, scope or evidence links differ from source")
    deep_q2 = corrected["deep_q2"]
    if len(set(deep_q2["c1_witness_sha256"])) != 2 or deep_q2["build"] == deep_q2["retained_c1_build"]:
        raise SystemExit("Deep Spark Q2 cohort release or independent C1 witnesses are missing")
    final_q4 = corrected["final_q4"]
    witnesses = final_q4["c1_witnesses"]
    if (set(witnesses) != {"q4-16k-c4", "q4-64k-c2"}
            or witnesses["q4-16k-c4"]["build"] == final_q4["build"]
            or witnesses["q4-64k-c2"]["build"] != final_q4["build"]
            or len({row["sha256"] for row in witnesses.values()}) != 2
            or any(len(row["sha256"]) != 64 or len(row["input_sha256"]) != 64 for row in witnesses.values())):
        raise SystemExit("Normal Spark Q4 cohort C1 witnesses are missing")
    matched_16k = corrected["q4_matched_16k"]
    historic_c1 = witnesses["q4-16k-c4"]
    if (not matched_16k["same_build_exact_c1"] or matched_16k["build"] != final_q4["build"]
            or matched_16k["physical_input_sha256"] != historic_c1["input_sha256"]
            or matched_16k["archived_c1"] != {key: historic_c1[key] for key in ("build", "scope", "sha256")}
            or set(matched_16k["raw_sha256"]) != {"q4-16k-c1", "q4-16k-c8"}
            or len(set(matched_16k["raw_sha256"].values())) != 2):
        raise SystemExit("Matched Spark Q4 C1/C8 witnesses differ from source")
    q4_128k_c2 = corrected["q4_128k_c2"]
    q4_256k_c2 = corrected["q4_256k_c2"]
    for label, cohort in (("128K", q4_128k_c2), ("256K", q4_256k_c2)):
        paced_c1 = cohort["archived_c1"]
        if (not cohort["same_build_exact_c1"] or cohort["build"] != final_q4["build"]
                or paced_c1["build"] != cohort["build"]
                or paced_c1["protocol"] != "paced-incremental-corpus-walk"
                or (cohort["decode_batches"], cohort["decode_batch_rows"],
                    cohort["decode_single_calls"]) != (127, 254, 2)
                or any(len(value) != 64 for value in (
                    paced_c1["sha256"], cohort["raw_sha256"], cohort["physical_input_sha256"]))):
            raise SystemExit(f"Spark Q4 {label} C2 lost its same-build output and decode-width evidence")
    if (q4_128k_c2["archived_c1"] != q4_256k_c2["archived_c1"]
            or q4_128k_c2["physical_input_sha256"] == q4_256k_c2["physical_input_sha256"]
            or q4_128k_c2["raw_sha256"] == q4_256k_c2["raw_sha256"]):
        raise SystemExit("Spark Q4 deep cohorts need distinct physical inputs and receipts on one paced C1 witness")
    firmware_cohorts = {}
    for key, width, reference in (("q4-128k-c4", 4, q4_128k_c2), ("q4-256k-c1", 1, q4_256k_c2)):
        data_file = validation / f"g01-spark-{key}-2026-12-12.json"
        if data_file.read_bytes() != (args.pages / "data" / data_file.name).read_bytes():
            raise SystemExit(f"Spark {key} data differs between project and Pages")
        cohort = json.loads(data_file.read_bytes())
        cell = cohort["cases"][key]
        if (cohort["build"] != reference["build"]
                or cohort["physical_input_sha256"] != reference["physical_input_sha256"]
                or not cohort["same_build_exact_c1"]
                or (cohort["mode"], cohort["chunk"], cohort["output"], cohort["rope"],
                    cohort["cache_policy"]) != ("AR", 2048, 128, "native", "off")
                or cohort["thermal"] != {"profile": "service-acpi-100-gpu-firmware-margin",
                                         "acpi_limit_c": 100, "gpu_margin_c": 5}
                or cell["min_gpu_firmware_margin_c"] <= cohort["thermal"]["gpu_margin_c"]
                or cell["decode_batch_rows"] + cell["decode_single_calls"] != width*128
                or abs(width*128e9 / cell["wall_ns"] - cell["aggregate_total_tg"]) > 1e-9
                or data_file.name not in readme or data_file.name not in bench_html):
            raise SystemExit(f"Spark {key} lost its protocol, timer, thermal or same-build witness")
        firmware_cohorts[key] = (cohort, data_file)
    q4_128k_c4, _ = firmware_cohorts["q4-128k-c4"]
    q4_256k_c1, _ = firmware_cohorts["q4-256k-c1"]
    detailed_tables = (
        (deep_q2, "g01-spark-q2-deep-cohorts-table", "Spark original Q2 deep C4 and C2 cohorts",
         (("q2-128k-c4", 4, 131072), ("q2-256k-c2", 2, 262015))),
        (final_q4, "g01-spark-q4-final-cohorts-table", "Spark normal original Q4 16K C4 and 64K C2",
         (("q4-16k-c4", 4, 16384), ("q4-64k-c2", 2, 65536))),
        (matched_16k, "g01-spark-q4-matched-16k-table", "Spark original Q4 matched C1 and C8 at 16K",
         (("q4-16k-c1", 1, 16384), ("q4-16k-c8", 8, 16384))),
        (q4_128k_c2, "g01-spark-q4-128k-c2-table", "Spark original Q4 C2 at 128K",
         (("q4-128k-c2", 2, 131072),)),
        (q4_128k_c4, "g01-spark-q4-128k-c4-table", "Spark original Q4 C4 at 128K",
         (("q4-128k-c4", 4, 131072),)),
        (q4_256k_c1, "g01-spark-q4-256k-c1-table", "Spark original Q4 continuous C1 at 256K",
         (("q4-256k-c1", 1, 262015),)),
        (q4_256k_c2, "g01-spark-q4-256k-c2-table", "Spark original Q4 C2 at 256K",
         (("q4-256k-c2", 2, 262015),)),
    )
    for cohort, table_id, heading, cases in detailed_tables:
        cohort_data = next((path for value, path in firmware_cohorts.values() if value is cohort), data)
        platform_limit = cohort.get("thermal", {}).get("acpi_limit_c", 85)
        if cohort["exit"] != 0 or not cohort["complete"] or not cohort["exact_c1"]:
            raise SystemExit(f"{heading} lacks a complete accepted observation")
        rows = []
        for name, width, prompt in cases:
            cell = cohort["cases"][name]
            exact = cell["exact_ids"]
            if ((cell["width"], cell["prompt"]) != (width, prompt) or exact != width*128
                    or not cell["exact_c1"] or cell["first_differences"] != [None]*width
                    or cell["platform_peak_c"] >= platform_limit or cell["peak_cuda_mib"] <= 0
                    or ("thermal" not in cohort and cell["gpu_peak_c"] >= 85)):
                raise SystemExit(f"Spark cohort {name} lost its geometry, parity or thermal evidence")
            first = cell["ttft_ms"]
            if len(first) != width or any(value <= 0 for value in first):
                raise SystemExit(f"Spark cohort {name} has incomplete first-token timing")
            ttft = f'{min(first)/1000:,.2f}–{max(first)/1000:,.2f}' if width > 1 else f'{first[0]/1000:,.2f}'
            rows.append([f"C{width}", f"{prompt:,}", f'{cell["pp"]:,.2f}', f'{cell["tg"]:.2f}',
                         f'{cell["aggregate_total_tg"]:.2f}', ttft,
                         f'{cell["peak_cuda_mib"]:,}', f"{exact:,}/{exact:,}"])
        table = MatchedTable(table_id)
        table.feed(bench_html)
        section = report.split(f"### {heading}\n", 1)[1].split("\n### ", 1)[0]
        case_prefixes = tuple(f"| C{width} " for _, width, _ in cases)
        markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                         for line in section.splitlines() if line.startswith(case_prefixes)]
        if (table.rows[1:] != rows or markdown_rows != rows or cohort_data.name not in section
                or any(f"{row[2]} / {row[3]}" not in readme for row in rows)):
            raise SystemExit(f"{heading} differs between the report, README and Pages")

    q2_cohort_reports = (
        ("128k", 131072, (1, 8), "c1-c8", "matched-128k",
         "Spark original Q2 matched C1 and C8 at 128K", False),
        ("256k", 262015, (1, 4), "c1-c4", "matched-256k",
         "Spark original Q2 matched C1 and C4 at 256K", False),
        ("128k", 131072, (1, 2, 4), "unified-c1-c2-c4", "unified-128k",
         "Spark unified original Q2 at 128K C1, C2 and C4", True),
    )
    for depth, prompt, widths, suffix, table_id, heading, firmware_guard in q2_cohort_reports:
        data = validation / f"g01-spark-q2-{depth}-{suffix}-2026-12-12.json"
        if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
            raise SystemExit(f"{heading} data differs between project and Pages")
        matched_q2 = json.loads(data.read_bytes())
        if (matched_q2["chunk"], matched_q2["output"], matched_q2["mode"],
                matched_q2["cache_policy"], matched_q2["rope"],
                matched_q2["observations_per_width"]) != (2048, 128, "AR", "off", "native", 1):
            raise SystemExit(f"{heading} protocol differs from source")
        platform_limit = 100 if firmware_guard else 85
        if firmware_guard and matched_q2["thermal"] != {
                "policy": "service-acpi-100-gpu-firmware-margin", "acpi_limit_c": 100, "gpu_margin_c": 5}:
            raise SystemExit(f"{heading} thermal profile differs from source")
        rows = []
        for users in widths:
            cell = matched_q2["cases"][f"q2-{depth}-c{users}"]
            service = cell["decode_service"]
            expected_tokens = users * 128
            gpu_ok = (cell["minimum_gpu_firmware_margin_c"] > 5 and cell["thermal_observations"] > 0
                      if firmware_guard else cell["gpu_peak_c"] < 85)
            if ((cell["width"], cell["prompt"], cell["exact_ids"]) != (users, prompt, expected_tokens)
                    or not cell["same_build_exact_c1"] or not cell["exact_c1"]
                    or cell["first_differences"] != [None] * users
                    or cell["platform_peak_c"] >= platform_limit or not gpu_ok
                    or len(cell["ttft_ms"]) != users or cell["peak_cuda_mib"] <= 0):
                raise SystemExit(f"{heading}, C{users} is missing the parity, cohort or resource witness")
            if (service["scope"] != "completed_executor_calls" or service["tokens"] != expected_tokens
                    or service["calls"] != cell["decode_batches"] + cell["decode_single_calls"]
                    or expected_tokens != cell["decode_batch_rows"] + cell["decode_single_calls"]
                    or service["duration_ns"] <= 0 or cell["wall_ns"] <= 0
                    or abs(expected_tokens * 1e9 / service["duration_ns"] - cell["aggregate_decode_service_tg"]) > 1e-9
                    or abs(expected_tokens * 1e9 / cell["wall_ns"] - cell["aggregate_total_tg"]) > 1e-9):
                raise SystemExit(f"{heading}, C{users} has inconsistent decode or end-to-end denominators")
            first = cell["ttft_ms"]
            ttft = f'{min(first)/1000:,.2f}–{max(first)/1000:,.2f}' if users > 1 else f'{first[0]/1000:,.2f}'
            rows.append([f"C{users}", f"{prompt:,}", f'{cell["pp"]:,.2f}', f'{cell["tg"]:.2f}',
                         f'{cell["aggregate_decode_service_tg"]:.2f}', f'{cell["aggregate_total_tg"]:.2f}',
                         ttft, f'{cell["peak_cuda_mib"]:,}', f"{expected_tokens:,}/{expected_tokens:,}"])
        table = MatchedTable(f"g01-spark-q2-{table_id}-table")
        table.feed(bench_html)
        section = report.split(f"### {heading}\n", 1)[1].split("\n### ", 1)[0]
        case_prefixes = tuple(f"| C{users} " for users in widths)
        markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                         for line in section.splitlines() if line.startswith(case_prefixes)]
        if (table.rows[1:] != rows or markdown_rows != rows
                or any(data.name not in surface for surface in (readme, section, bench_html))
                or any(f"{row[2]} / {row[3]}" not in readme for row in rows)
                or any(f"{value} tok/s" not in readme for value in rows[-1][4:6])):
            raise SystemExit(f"{heading} differs between the report, README and Pages")

    data = validation / "g01-paired-prefill-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Paired prefill data differs between project and Pages")
    paired = json.loads(data.read_bytes())
    if (paired["chunk"], paired["concurrency"], paired["mode"]) != (2048, 1, "AR"):
        raise SystemExit("Paired prefill protocol differs from source")
    rows = []
    for sample in paired["rows"]:
        if not sample["output_ids_exact"] or min(sample["paired_pp_pct"]) <= 0:
            raise SystemExit("Unqualified result in paired prefill table")
        rows.append([f'{sample["platform"]} {sample["model"]}', f'{sample["frontier"]:,}',
                     f'{sample["control_pp"]:,.2f} → {sample["candidate_pp"]:,.2f}',
                     f'{sample["control_tg"]:,.2f} → {sample["candidate_tg"]:,.2f}'])
    table = MatchedTable("g01-paired-prefill-table")
    table.feed(bench_html)
    if (table.rows[1:] != rows or any(row[2] not in readme for row in rows)
            or any(data.name not in surface for surface in (readme, bench_html))):
        raise SystemExit("Paired prefill table, README or evidence links differ from source")
    data = validation / "g01-halo-q2-mtp-continuation-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Halo Q2 MTP continuation data differs between project and Pages")
    continuation = json.loads(data.read_bytes())
    protocol = continuation["protocol"]
    if (protocol != dict(suite="corpus-walk-core", context_capacity=262273, chunk=2048, output=128,
                         users=1, repeats_per_arm=2, rope_scaling="yarn2", prefix_cache="off",
                         benchmark_restore="snapshot", prefix_replayed_tokens=0, restore_inside_pp=False)
            or continuation["output_ids_exact"] != 3072
            or [row["frontier"] for row in continuation["rows"]] != [2048, 4096, 6144, 8192]):
        raise SystemExit("Halo Q2 MTP continuation workload or parity scope differs from source")
    rows = []
    for row in continuation["rows"]:
        frontier = row["frontier"]
        if (row["new_prompt_tokens"] != 2048 or not row["all_ids_exact"] or not row["mtp_counters_exact"]):
            raise SystemExit(f"Halo Q2 continuation at {frontier} lost its parity witness")
        formatted = [f"{frontier:,}"]
        for arm in ("ar", "mtp-off", "mtp-on"):
            samples = row["samples"][arm]
            if len(samples) != 2:
                raise SystemExit(f"Halo Q2 continuation at {frontier} is missing paired samples")
            pp, tg = (median(sample[phase] for sample in samples) for phase in ("pp", "tg"))
            if (pp, tg) != tuple(row["rates"][phase]["medians"][arm] for phase in ("pp", "tg")):
                raise SystemExit(f"Halo Q2 continuation at {frontier} has inconsistent medians")
            formatted.append(f"{pp:,.2f} / {tg:.3f}")
        for phase in ("pp", "tg"):
            changes = [100 * (candidate[phase] / control[phase] - 1) for candidate, control in
                       zip(row["samples"]["mtp-on"], row["samples"]["mtp-off"], strict=True)]
            bound = continuation["thresholds"][phase]
            minimum = bound[str(frontier)] if phase == "pp" else bound
            if changes != row["rates"][phase]["mtp_pair_percent"] or min(changes) < minimum:
                raise SystemExit(f"Halo Q2 continuation at {frontier} did not pass the rate guard")
        rows.append(formatted)
    table = MatchedTable("g01-halo-q2-mtp-continuation-table")
    table.feed(bench_html)
    section = report.split("#### Halo Q2 automatic MTP continuation comparison\n", 1)[1]
    section = section.split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith("| ") and line[2].isdigit()]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (readme, section, bench_html))
            or any(row[3] not in readme for row in rows[-2:])):
        raise SystemExit("Halo Q2 MTP continuation table, README or evidence links differ from source")

    data = validation / "g01-halo-mtp-c1-8k-verifier-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Halo 8K MTP verifier data differs between project and Pages")
    verifier = json.loads(data.read_bytes())
    if (verifier["protocol"] != dict(input_tokens=8192, chunk=2048, output_tokens=96,
                                    context_capacity=16384, users=1, mode="MTP", order="ABBA",
                                    warmups_per_process=1, measured_per_process=2, cache="off",
                                    pp_scope="full prompt")
            or [row["model"] for row in verifier["rows"]] != ["Q2", "Q4"]):
        raise SystemExit("Halo 8K MTP verifier uses unexpected timing or workload geometry")

    rows = []
    for row in verifier["rows"]:
        model = row["model"]
        if not (row["output_ids_exact"] and row["mtp_counters_exact"] and row["grouped_device_dispatch"]):
            raise SystemExit(f"Halo {model} 8K MTP verifier lost its correctness or device witness")
        for field in ("pp", "tg"):
            rate = row["rates"][field]
            control, default = (rate[arm + "_samples"] for arm in ("control", "default"))
            if len(control) != 4 or len(default) != 4 or min(control + default) <= 0:
                raise SystemExit(f"Halo {model} 8K MTP verifier has incomplete {field} samples")
            changes = [100 * (median(default[i:i+2]) / median(control[i:i+2]) - 1) for i in (0, 2)]
            if (rate["control_median"] != median(control) or rate["default_median"] != median(default)
                    or changes != rate["paired_change_pct"] or (field == "tg" and min(changes) <= 0)):
                raise SystemExit(f"Halo {model} 8K MTP verifier has inconsistent {field} statistics")
        pp, tg = (row["rates"][field] for field in ("pp", "tg"))
        work = row["decode_work"]
        output_tokens = verifier["protocol"]["output_tokens"]
        if (work["decode_calls"] <= 0 or work["accepted"] <= 0 or work["accepted"] > work["drafted"]
                or work["decode_calls"] + work["accepted"] != output_tokens):
            raise SystemExit(f"Halo {model} 8K MTP verifier has inconsistent token accounting")
        for arm in ("control", "default"):
            elapsed = work[arm + "_decode_ns"]
            samples = tg[arm + "_samples"]
            if (len(elapsed) != len(samples) or min(elapsed) <= 0
                    or any(abs(output_tokens * 1e9 / ns - rate) > 1e-10 for ns, rate in zip(elapsed, samples))):
                raise SystemExit(f"Halo {model} 8K MTP verifier has inconsistent {arm} decode durations")
        rows.append([model, f'{pp["control_median"]:,.2f} / {tg["control_median"]:.3f}',
                     f'{pp["default_median"]:,.2f} / {tg["default_median"]:.3f}',
                     " / ".join(f"{change:+.2f}%" for change in tg["paired_change_pct"])])
    table = MatchedTable("g01-halo-mtp-c1-8k-table")
    table.feed(bench_html)
    section = readme.split("On Halo original Q2 and Q4 C1 adaptive MTP,", 1)[1]
    section = section.split("In the same-window Halo Q4 C8 repeat", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2 |", "| Q4 |"))]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (section, report, bench_html))):
        raise SystemExit("Halo 8K MTP verifier table, README, report or Pages links differ from source")

    data = validation / "g01-halo-c1-current-walk256k-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Current 256K data differs between project and Pages")
    current = json.loads(data.read_bytes())
    earlier_walk = json.loads((validation / "g01-halo-c1-integrated-walk256k-2026-12-10.json").read_bytes())
    if (current["earlier_plan_sha256"] != earlier_walk["plan_sha256"]
            or current["earlier_source"] != earlier_walk["build_id"]
            or current["protocol"] != earlier_walk["protocol"]
            or current["exact_ar_mtp_frontiers"] != {"q2": 128, "q4": 128}
            or current["points"].keys() != earlier_walk["release_and_current"].keys()):
        raise SystemExit("Current 256K protocol or identities differ from the retained comparison")
    rows = []
    for mode, cell in current["points"].items():
        earlier = earlier_walk["release_and_current"][mode]["rows"]
        samples = cell["rows"]
        rates = {row["frontier"]: row for row in samples}
        if [row["frontier"] for row in samples] != list(range(2048, 262145, 2048)):
            raise SystemExit(f"Incomplete current 256K curve for {mode}")
        for sample, prior in zip(samples, earlier, strict=True):
            if (sample["frontier"] != prior["frontier"] or not sample["exact_current_vs_earlier"]
                    or sample["current_vs_published_id_matches"] != 128
                    or sample["current_vs_earlier_id_matches"] != 128
                    or any(sample["earlier_" + field] != sample["current_" + field]
                           for field in ("accepted", "drafted"))):
                raise SystemExit(f"Current 256K output and acceptance scope differs for {mode}")
            for phase in ("pp", "tg"):
                if (sample["published_" + phase] != prior["released_" + phase]
                        or sample["earlier_" + phase] != prior["current_" + phase]
                        or sample["change_from_earlier_" + phase] !=
                        100 * (sample["current_" + phase] / sample["earlier_" + phase] - 1)):
                    raise SystemExit(f"Current 256K rates disagree with earlier evidence for {mode}/{phase}")
        summary_rates = []
        for phase in ("pp", "tg"):
            change = median(sample["change_from_earlier_" + phase] for sample in samples)
            if change != cell[f"median_{phase}_change_from_earlier"]:
                raise SystemExit(f"Current 256K median differs for {mode}/{phase}")
            summary_rates.append(f"{change:+.2f}%")
        row = [mode.replace("-walk-", " ").upper()]
        for phase, frontier in (("pp", 2048), ("pp", 65536), ("pp", 262144), ("tg", 262144)):
            row.append(" → ".join(f"{rates[frontier][build + '_' + phase]:,.2f}"
                                  for build in ("published", "earlier", "current")))
        rows.append(row + [" / ".join(summary_rates)])
    table = MatchedTable("g01-halo-c1-current-walk-table")
    table.feed(bench_html)
    section = report.split("### Current Halo C1 release walk through 256K\n", 1)[1].split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2 ", "| Q4 "))]
    if (table.rows[1:] != rows or markdown_rows != rows
            or any(data.name not in surface for surface in (readme, section, bench_html))):
        raise SystemExit("Current 256K table, README, report or Pages links differ from source")

    data = validation / "g01-current-c8-qualification-2026-12-11.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Current C8 data differs between project and Pages")
    c8 = json.loads(data.read_bytes())
    if c8["protocol"] != dict(physical_prompt_per_user=8192, chunk=2048, output_per_user=128,
                              users=8, rope="native", cache="off", order="ABBA"):
        raise SystemExit("Current C8 data uses unexpected geometry")
    rows = []
    for model, case in c8["halo"].items():
        if (len(set(case["input_hashes"])) != 8 or case["output_ids_match"] != 4096
                or not case["exact_ar_mtp"] or set(case["cells"]) != {"ar", "mtp"}):
            raise SystemExit(f"Current Halo C8 parity differs for {model}")
        for mode, cell in case["cells"].items():
            timing = cell["timing"]
            if cell["exact_release_streams_per_arm"] != {mode + "-a": 8, mode + "-b": 8}:
                raise SystemExit(f"Current Halo C8 release witnesses differ for {model}/{mode}")
            for phase in ("prefill_tps", "decode_tps", "wall_tps"):
                for arm in ("release", "integrated"):
                    samples = timing[phase][arm + "_samples"]
                    if len(samples) != 2 or abs(timing[phase][arm] - 2 / sum(1 / rate for rate in samples)) > 1e-10:
                        raise SystemExit(f"Current Halo C8 aggregation differs for {model}/{mode}/{phase}")
            rows.append([f"{model.upper()} {mode.upper()}",
                         *(f'{timing["prefill_tps"][arm]:,.2f} / {timing["decode_tps"][arm]:.2f}'
                           for arm in ("release", "integrated"))])
    table = MatchedTable("g01-current-halo-c8-table")
    table.feed(bench_html)
    if table.rows[1:] != rows or len(rows) != 4:
        raise SystemExit("Current Halo C8 table differs from source")
    crossover = validation / "g01-halo-c8-inputs-2026-12-12.json"
    if crossover.read_bytes() != (args.pages / "data" / crossover.name).read_bytes():
        raise SystemExit("Halo C8 input evidence differs between project and Pages")
    study = json.loads(crossover.read_bytes())
    if (study["users"], study["prompt_tokens_per_user"], study["chunk"], study["tg_per_user"]) != (8, 8192, 2048, 128):
        raise SystemExit("Invalid Halo C8 input geometry")
    cases = study["cases"]
    if cases["dec04"]["input_sha256"] == cases["dec11"]["input_sha256"]:
        raise SystemExit("The Halo crossover requires two different physical cohorts")
    rows = []
    for key, label in (("dec04", "Dec 4"), ("dec11", "Dec 11")):
        ar, = cases[key]["ar"]
        first, second = cases[key]["mtp"]
        for item in (ar, first, second):
            if (item["exact_output_ids"] != 1024 or len(item["unique_ids"]) != 8
                    or item["unique_ids"] != ar["unique_ids"] or item["calls"] < 1
                    or min(item["prefill_ns"], item["decode_ns"]) <= 0):
                raise SystemExit("Invalid Halo C8 output or phase timing")
        if (ar["accepted"] or ar["offered"] or not 0 <= first["accepted"] <= first["offered"]
                or any(first[k] != second[k] for k in ("offered", "accepted", "calls"))):
            raise SystemExit("Different speculative counts inside a Halo C8 cohort")
        for item in (ar, first, second):
            users = item["per_user"]
            if (len(users) != 8 or any(u["calls"] + u["accepted"] != 128
                                      or not 0 <= u["accepted"] <= u["offered"] <= u["calls"]
                                      for u in users)
                    or sum(u["calls"] for u in users) != item["batch_rows"] + item["single_calls"]
                    or any(sum(u[k] for u in users) != item[k] for k in ("offered", "accepted"))):
                raise SystemExit("Halo Q2 C8 user token accounting changed")
        if first["per_user"] != second["per_user"]:
            raise SystemExit("Unstable per-user counters in C8 input comparison")
        repeats = [u for u, n in zip(first["per_user"], first["unique_ids"], strict=True) if n == 2]
        if key == "dec04":
            if (sum(u["accepted"] for u in repeats), sum(u["offered"] for u in repeats)) != (255, 256):
                raise SystemExit("Repetitive stream counts differ from the C8 explanation")
        elif first["batch_rows"] + first["single_calls"] != 694:
            raise SystemExit("Unexpected December 11 MTP row count")
        rows.append([label, f'{1024e9 / ar["decode_ns"]:.2f}',
                     f'{2048e9 / (first["decode_ns"] + second["decode_ns"]):.2f}',
                     f'{first["accepted"]}/{first["offered"]}', str(first["calls"]),
                     str(sum(n == 2 for n in ar["unique_ids"]))])
    section = report.split("#### Halo Q2 C8 input crossover\n", 1)[1].split("\n#### ", 1)[0]
    markdown = [[v.strip() for v in line.strip("|").split("|")]
                for line in section.splitlines() if line.startswith("| Dec ")]
    table = MatchedTable("g01-halo-c8-inputs-table")
    table.feed(bench_html)
    if (table.rows[1:] != rows or markdown != rows or crossover.name not in bench_html
            or crossover.name not in readme):
        raise SystemExit("Halo Q2 C8 input comparison differs from evidence")
    verify_rows = []
    for key, label, knob in (("views", "Recurrent views", "FIRST_VIEW"), ("hc", "HC up", "HC_UP"),
                             ("q8", "Q8 output", "Q8_OUTPUT"),
                             ("fixed", "Fixed Q2 down", "FIXED_DOWN"),
                             ("short", "Short IQ2 groups", "SHORT_IQ2")):
        path = validation / f"g01-halo-c8-{key}-2026-12-12.json"
        if (path.read_bytes() != (args.pages / "data" / path.name).read_bytes()
                or path.name not in bench_html or path.name not in report):
            raise SystemExit(f"Q2 C8 verifier evidence mismatch for {label}")
        verifier = json.loads(path.read_bytes())
        arms = verifier["results"]
        if (verifier["input_sha256"] != study["cases"]["dec11"]["input_sha256"]
                or verifier["selector"] != "LIE_DIAG_QWEN_BATCH_" + knob
                or not verifier["witness_timing_excluded"] or not verifier["witness_markers"]
                or set(arms) != {"control", "off1", "on1", "on2", "off2"}):
            raise SystemExit("Unmatched input, selector or diagnostic in C8 verifier study")
        if key in ("fixed", "short"):
            source = "down" if key == "fixed" else "short-screen"
            screen = json.loads((validation / f"g01-halo-c8-{source}-2026-12-12.json").read_bytes())
            proof = screen["trials"]["layout-20261212-r1" if key == "fixed" else "short-20261212-r1"]
            witness = screen["target_witness"]
            if (not screen["synthetic"] or verifier["layout_plan"] != proof["plan_sha256"]
                    or verifier["recipe_sha256"] != proof["probe_sha256"]
                    or verifier["input_sha256"] != witness["input_sha256"]
                    or verifier["hip_image_sha256"] == verifier["parent_image"]
                    or verifier["both_pairs_lower_decode_ns"] != all(
                        arms["on"+n]["decode_ns"] < arms["off"+n]["decode_ns"] for n in "12")):
                raise SystemExit(f"{label} pairing or layout differs from the original run")
            if key == "fixed":
                slices = witness["shared"]["mtp"]["full_eight_position_slices"]
                if sum(verifier["witness_markers"].values()) != slices * 48:
                    raise SystemExit("Incorrect fixed down coverage")
            else:
                widths = {9: 1, 10: 2, 11: 1, 12: 3, 14: 2, 15: 1, 16: 76}
                markers = {f"G01_SHORT_IQ2 width={w} status=0": n * 48 for w, n in widths.items()}
                if verifier["witness_markers"] != markers or verifier["probe_object"] != proof["probe_object"]:
                    raise SystemExit("IQ2 gate witness or kernel changed")
        if key == "q8" and (sum(verifier["witness_markers"].values()) != 4128
                            or verifier["both_pairs_lower_decode_ns"]
                            or arms["on1"]["decode_ns"] <= arms["off1"]["decode_ns"]
                            or arms["on2"]["decode_ns"] >= arms["off2"]["decode_ns"]):
            raise SystemExit("Q8 tile coverage or paired direction disagrees with the model report")
        row = [label]
        for arm in ("control", "off1", "on1", "on2", "off2"):
            item = arms[arm]
            required = ("ar", 135, 0, 0) if arm == "control" else ("mtp", 99, 330, 686)
            if (tuple(item[k] for k in ("mode", "calls", "accepted", "offered")) != required
                    or item["exact_output_ids"] != 1024
                    or item["pp"] != round(65536e9 / item["prefill_ns"], 5)
                    or item["tg"] != round(1024e9 / item["decode_ns"], 5)):
                raise SystemExit("Invalid verifier output, phase timing or draft counts")
            row.append(f'{1024e9 / item["decode_ns"]:.2f}')
        verify_rows.append(row)
    table = MatchedTable("g01-halo-c8-verifier-table")
    table.feed(bench_html)
    if (table.rows[1:] != verify_rows or "#halo-q2-c8-target-hc-projection" not in readme
            or "#halo-q2-c8-target-q8-output" not in readme
            or "#halo-q2-c8-down-specialization" not in readme
            or "#halo-q2-c8-short-iq2-groups" not in readme):
        raise SystemExit("Halo C8 verifier table or README link differs from source")
    path = validation / "g01-halo-c8-order-2026-12-12.json"
    order_data = json.loads(path.read_bytes())
    short = json.loads((validation / "g01-halo-c8-short-2026-12-12.json").read_bytes())
    if (path.read_bytes() != (args.pages / "data" / path.name).read_bytes()
            or any(path.name not in source for source in (bench_html, report, readme))
            or any(order_data[key] != short[key] for key in ("bench_sha256", "input_sha256", "witness_markers"))
            or order_data["timed_mtp_selector"] != "0" or not order_data["witness_timing_excluded"]):
        raise SystemExit("C8 order control identity or links differ")
    order_rows = [["Phase", "AR", "Off 1", "Off 2", "Off 3", "Off 4"], ["Prefill"], ["Decode"]]
    if (order_data["qualified"] or not order_data["diagnostic_only"] or order_data["review_exit"] != 1
            or order_data["rejected_arms"] != ["off1"] or "rejected timing control" not in bench_html
            or "329 of 687" not in bench_html or "330 of 686" not in bench_html):
        raise SystemExit("Missing C8 control rejection")
    for role in ("control", "off1", "off2", "off3", "off4"):
        sample = order_data["results"][role]
        expected = ("ar", 135, 0, 0) if role == "control" else ("mtp", 99, 330, 686)
        if role == "off1":
            expected = ("mtp", 99, 329, 687)
        if (tuple(sample[k] for k in ("mode", "calls", "accepted", "offered")) != expected
                or sample["exact_output_ids"] != 1024):
            raise SystemExit("C8 order control quality or counts differ")
        for i, (n, field) in enumerate(((65536, "prefill_ns"), (1024, "decode_ns")), 1):
            order_rows[i].append(f"{n*1e9/sample[field]:.2f}")
    table = MatchedTable("g01-halo-c8-control-table")
    table.feed(bench_html)
    if table.rows != order_rows or any("| " + " | ".join(row) + " |" not in report for row in order_rows):
        raise SystemExit("C8 order control table differs from measured timings")
    path = validation / "g01-halo-c8-clean-2026-12-12.json"
    clean = json.loads(path.read_bytes())
    if (path.read_bytes() != (args.pages / "data" / path.name).read_bytes()
            or any(path.name not in source for source in (bench_html, report, readme))
            or len(clean["runs"]) != 8 or clean["build_id"][:9] != "37cad5b94"):
        raise SystemExit("C8 clean build identity or links differ")
    clean_rows = [["Model", "AR PP", "MTP PP", "AR TG", "MTP TG", "TG change", "Accepted/drafted"]]
    for model in ("q4", "q2"):
        row = [model.upper()]
        rates = clean["rates"][model]
        for metric, tokens, ns in (("pp", 65536, "prefill_ns"), ("tg", 1024, "decode_ns")):
            for mode in ("ar", "mtp"):
                pair = [clean["runs"][f"{model}-{mode}-{index}"] for index in ("a", "b")]
                if (any(item["exact_output_ids"] != 1024 for item in pair)
                        or pair[0]["per_user"] != pair[1]["per_user"]):
                    raise SystemExit("C8 clean build output or per-user drift")
                pooled = 2*tokens*1e9/sum(item[ns] for item in pair)
                if (rates[mode][metric]["pooled"] != pooled or
                        rates[mode][metric]["trials"] != [tokens*1e9/item[ns] for item in pair]):
                    raise SystemExit("C8 clean build timer or denominator")
                row.append(f"{pooled:,.2f}")
        change = 100 * (rates["mtp"]["tg"]["pooled"]/rates["ar"]["tg"]["pooled"] - 1)
        trial = clean["runs"][f"{model}-mtp-a"]
        if (change != rates["tg_mtp_vs_ar_pct"] or
                f"{row[3]} AR and {row[4]} MTP for {model.upper()}" not in readme):
            raise SystemExit("C8 clean build README or change differs")
        row.extend([f"{change:+.2f}%", f"{trial['accepted']}/{trial['offered']}"])
        clean_rows.append(row)
    table = MatchedTable("g01-halo-c8-clean-table")
    table.feed(bench_html)
    if table.rows != clean_rows or any("| " + " | ".join(row) + " |" not in report for row in clean_rows):
        raise SystemExit("C8 clean build table differs from measured timings")
    verify_vector(validation, args.pages, bench_html, report, readme)
    verify_plain_q4(validation, args.pages, bench_html, report, readme)
    spark_c8 = c8["spark"]
    if (spark_c8["id_matches"] != 4096 or not spark_c8["decode_counts_match"]
            or [arm["aligned_gate_up"] for arm in spark_c8["arms"]] != [False, True, True, False]
            or {arm["build"] for arm in spark_c8["arms"]} != {spark_c8["build_id"]}):
        raise SystemExit("Current Spark Q4 C8 identity or parity differs from source")
    rows = []
    for field, label, places in (("median_per_user_pp", "Prefill per user", 2),
                                 ("median_per_user_tg", "Decode per user", 3),
                                 ("aggregate_end_to_end_tg", "Output over full request", 3)):
        a0, b1, b2, a3 = [arm[field] for arm in spark_c8["arms"]]
        metric = spark_c8["metrics"][field]
        if (metric["control_median"] != median((a0, a3)) or metric["candidate_median"] != median((b1, b2))
                or metric["paired_percent"] != [100 * (b1/a0 - 1), 100 * (b2/a3 - 1)]):
            raise SystemExit(f"Current Spark Q4 C8 aggregation differs for {field}")
        rows.append([label, f'{metric["control_median"]:.{places}f}', f'{metric["candidate_median"]:.{places}f}'])
    table = MatchedTable("g01-current-spark-q4-c8-table")
    table.feed(bench_html)
    if table.rows[1:] != rows or any(data.name not in surface for surface in (readme, bench_html)):
        raise SystemExit("Current Spark Q4 C8 table, README or Pages links differ from source")
    restored = c8["spark_restored_c1_code"]
    arms = restored["arms"]
    earlier = restored["builds"]["control"]
    candidate = restored["builds"]["candidate"]
    if (restored["input_hash"] != spark_c8["input_hash"] or restored["id_matches"] != 4096
            or earlier != spark_c8["build_id"] or earlier == candidate
            or [arm["name"] for arm in arms] != ["a0", "b1", "b2", "a3"]
            or [arm["build"] for arm in arms] != [earlier, candidate, candidate, earlier]
            or any(arm["width"] != 8 or arm["ids_match"] != 1024 for arm in arms)):
        raise SystemExit("Restored Spark C1 code C8 control differs from source")
    rows = []
    for field, label in (("median_per_user_pp", "Prefill per user"),
                         ("median_per_user_tg", "Decode per user"),
                         ("aggregate_end_to_end_tg", "Output over full request")):
        a0, b1, b2, a3 = [arm[field] for arm in arms]
        metric = restored["metrics"][field]
        if (metric["control_median"] != median((a0, a3)) or metric["candidate_median"] != median((b1, b2))
                or metric["paired_percent"] != [100 * (b1/a0 - 1), 100 * (b2/a3 - 1)]):
            raise SystemExit(f"Restored Spark C1 code C8 aggregation differs for {field}")
        rows.append([label, f'{metric["control_median"]:.3f}', f'{metric["candidate_median"]:.3f}'])
    table = MatchedTable("g01-spark-restored-c1-c8-table")
    table.feed(bench_html)
    section = report.split("#### Spark restored Q4 C1 kernel build at C8\n", 1)[1].split("\n#### ", 1)[0]
    if (table.rows[1:] != rows or any(rate not in section for row in rows for rate in row[1:])
            or any(rate not in readme for row in rows[:2] for rate in row[1:])):
        raise SystemExit("Restored Spark C1 code C8 table differs between the report, README and Pages")

    data = validation / "g01-spark-q4-grouped-tail-default-2026-12-12.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Spark Q4 grouped-tail receipts differ between project and Pages")
    partial = json.loads(data.read_bytes())
    protocol = partial["protocol"]
    if (not partial["passed"] or partial["verified_hashes"] != 53
            or tuple(protocol[key] for key in ("mode", "users", "chunk", "output", "cache", "measured_per_arm"))
            != ("AR", 1, 2048, 128, "off", 2)):
        raise SystemExit("Spark Q4 grouped-tail comparison scope differs")
    rows = []
    for prompt in ("1024", "7676"):
        case = partial["cases"][prompt]
        if case["exact_measured_ids"] != 1024:
            raise SystemExit(f"Spark Q4 grouped-tail output count differs for {prompt}")
        for pair in ("a", "b"):
            off, on = (case["paired_rates"][f"{arm}-{pair}"] for arm in ("control", "tail"))
            changes = {metric: 100 * (on[metric] / off[metric] - 1) for metric in ("pp", "tg")}
            if changes != case["paired_changes_pct"][pair] or changes["pp"] < 10 or changes["tg"] < -2:
                raise SystemExit(f"Spark Q4 grouped-tail speed gate differs for {prompt}/{pair}")
            rows.append([f"{int(prompt):,}", pair.upper(),
                         *(f"{off[metric]:.2f} → {on[metric]:.2f}" for metric in ("pp", "tg"))])
    table = MatchedTable("g01-spark-q4-partial-prefill-table")
    table.feed(bench_html)
    section = report.split("#### Spark original Q4 grouped prefill at partial chunks\n", 1)[1].split("\n#### ", 1)[0]
    if (table.rows[1:] != rows or any(rate not in section for row in rows for rate in row[2:])
            or any(data.name not in surface for surface in (readme, section, bench_html))):
        raise SystemExit("Spark Q4 grouped-tail table or evidence links differ from source")

    data = validation / "g01-halo-unified-walk256k-2026-12-12.json"
    if data.read_bytes() != (args.pages / "data" / data.name).read_bytes():
        raise SystemExit("Unified Halo 256K data differs between project and Pages")
    unified = json.loads(data.read_bytes())
    protocol = unified["protocol"]
    if (not unified["same_arm_ar_mtp_ids"] or not unified["equivalent_current_arms"]
            or tuple(protocol[key] for key in ("chunk", "output", "concurrency", "allocated", "max_frontier", "rope"))
            != (2048, 128, 1, 262273, 262144, "YaRN2")):
        raise SystemExit("Unified Halo 256K protocol or parity differs from source")
    rows = []
    for label in ("q2-ar", "q2-mtp", "q4-ar", "q4-mtp"):
        case = unified["cases"][label]
        series = case["rows"]
        if [row["frontier"] for row in series] != list(range(2048, 262145, 2048)):
            raise SystemExit(f"Unified Halo 256K trace is incomplete for {label}")
        for row in series:
            if (row["unified_matches_published"] != 128 or row["unified_matches_retained"] != 128
                    or any(row["unified"][key] != row["retained"][key] for key in ("drafted", "accepted"))):
                raise SystemExit(f"Unified Halo 256K output receipts differ for {label}")
        medians = []
        for metric in ("pp", "tg"):
            changes = [100 * (row["unified"][metric] / row["published"][metric] - 1) for row in series]
            measured = case["unified_against_published"][metric]
            if measured != dict(median_pct=median(changes), minimum_pct=min(changes), maximum_pct=max(changes),
                                below_minus_three=sum(x < -3 for x in changes)):
                raise SystemExit(f"Unified Halo 256K statistics differ for {label}/{metric}")
            medians.append(f'{measured["median_pct"]:+.2f}%')
        rates = [" → ".join(f"{row[build][metric]:,.2f}" for build in ("published", "retained", "unified"))
                 for row, metric in ((series[0], "pp"), (series[-1], "pp"), (series[-1], "tg"))]
        rows.append([label.replace("-", " ").upper(), *rates, " / ".join(medians)])
    table = MatchedTable("g01-halo-c1-unified-walk-table")
    table.feed(bench_html)
    section = report.split("### Unified Halo C1 release walk through 256K\n", 1)[1].split("\n### ", 1)[0]
    markdown_rows = [[value.strip() for value in line.strip("|").split("|")]
                     for line in section.splitlines() if line.startswith(("| Q2 ", "| Q4 "))]
    if (rows != table.rows[1:] or rows != markdown_rows
            or any(data.name not in surface for surface in (readme, section, bench_html))):
        raise SystemExit("Unified Halo 256K table or evidence links differ from source")
    print("Release and development data, README, Pages tables and links agree")


if __name__ == "__main__":
    main()
