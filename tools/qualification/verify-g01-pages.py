#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the preserved Halo release corpus and matched replay across docs and Pages."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path


class MatchedTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_table = False
        self.cell = None
        self.row = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.in_table = dict(attrs).get("id") == "g01-matched-first2k"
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
    table = MatchedTable()
    table.feed(page.read_text())
    if table.rows[1:] != rows:
        raise SystemExit("Matched replay table differs from source: Pages")
    if f'{page.name}#matched-first2k' not in (args.pages / "index.html").read_text():
        raise SystemExit("Homepage is missing the matched replay link")
    print("Release corpus, matched replay data, tables and homepage link agree")


if __name__ == "__main__":
    main()
