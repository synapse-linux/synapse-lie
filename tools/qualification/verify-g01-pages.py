#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify release and fixed2048 development datasets across docs and Pages."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path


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
    examples = bench_html.split('id="examples"', 1)[1].split("</section>", 1)[0]
    if "--suite corpus-walk " not in examples or "--ctx-max 8192" not in examples:
        raise SystemExit("Benchmark example disagrees with the alpha walk interface")
    print("Release and development data, README, Pages tables and links agree")


if __name__ == "__main__":
    main()
