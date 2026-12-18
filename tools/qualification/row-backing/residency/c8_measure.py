# SPDX-License-Identifier: MIT
"""Verify the sorted jobs and pages still required after worker cache lookup."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c8_instrument import instrument
import c8_read_cost as cost
import c8_q4_cross_result as cross
import c8_q4_survey as survey
from c8_q4_prompt import digest, read, require, PARENT

PLAN = "6f878217dca972af738c8db19f495587820ba2b10c832506942619403dba6a24"
HERE = Path(__file__).resolve().parent


def extent_map(root):
    """Join the read-only logical FIEMAP runs to a sealed view of this inode."""
    earlier = root.parents[1]/"g01-q4-mtp-walk-waits-20261217-r1/remote"
    old, new = (read(p/"plan.json") for p in (earlier, root))
    asset = new["model_assets"]["qwen_q4"]
    require(old["model_assets"]["qwen_q4"] == asset and old["boot_id"] == new["boot_id"],
            "changed model or host")
    views = [json.loads(line.split(" ", 1)[1]) for p in earlier.glob("*.stderr")
             for line in p.read_text().splitlines() if line.startswith("G01_VIEW ")]
    stat = asset["stat"]
    require(views == [[stat["device"], stat["inode"], 74879795200, 102400491520]]*8,
            "different row tensor")
    path = root.parent/"extents.log"
    require(digest(path) == "dfaf90bce618f5ad78db08d0f11a37bde7add573def3a986509d2cb378616f6b"
            and (path.with_suffix(".exit")).read_text().strip() == "0", "metadata receipt")
    info = read(path)
    require(info["plan"] == PLAN and info["start"] == -5872 and
            info["runs"] == [[16512, 0, 1], [32, 8, 780921], [8, 9, 1]], "layout changed")
    return dict(relative_start=info["start"], page_bytes=cost.g.PAGE,
                tensor_pages=views[0][3]//cost.g.PAGE, runs=info["runs"], receipt=digest(path))


def extent_counts(pages, layout):
    """Count distinct ENCODED extents intersected. Lengths describe logical bytes only."""
    start = layout["relative_start"]
    encoded = set()
    encoded_pages = 0
    require(all(0 <= p < layout["tensor_pages"] for p in pages), "outside tensor")
    for width, flags, count in layout["runs"]:
        stop = start + width*count
        if flags & 8:
            for p in pages:
                if start <= p < stop:
                    encoded.add((start + (p-start)//width*width, width))
                    encoded_pages += 1
        start = stop
    require(start == layout["tensor_pages"], "incomplete extent map")
    return dict(encoded_missing=encoded_pages, encoded_extents=len(encoded),
                encoded_logical_bytes=sum(w for _, w in encoded)*layout["page_bytes"])


def remaining(rows, pages, cached, absent, layout=None):
    """Indices address the original sorted sets, including rows crossing a page."""
    jobs = sorted(rows)
    addresses = sorted(pages)
    require(all(0 <= i < len(jobs) for i in cached) and
            all(0 <= i < len(addresses) for i in absent), "invalid index")
    requested = [job for i, job in enumerate(jobs) if i not in cached]
    required = cost.g.pages(requested)
    missing = {addresses[i] for i in absent}
    require(required <= pages, "page set changed")
    footprint = extent_counts(required & missing, layout) if layout else {}
    return dict(**footprint, issued_pages=len(required), issued_missing=len(required & missing),
                spared_pages=len(pages-required), spared_missing=len(missing-required),
                issued_signature=cost.g.signature(sorted(required)))


def enrich(root, name, run, layouts, extent):
    lines = (root/(name+".stderr")).read_text().splitlines()
    masks = [json.loads(row.split(" ", 1)[1]) for row in lines if row.startswith("G01_C8_READ ")]
    for i, ((rows, pages), record, sample, chunk) in enumerate(zip(
            layouts, masks, run["survey"], run["chunks"], strict=True)):
        require((len(rows), cost.g.signature(sorted(rows)), len(pages), cost.g.signature(sorted(pages)))
                == survey.PREDICTED[i], "geometry mismatch")
        hit = survey.indices(record[7], len(rows))
        missing = survey.indices(record[8], len(pages))
        sample.update(remaining(rows, pages, hit, missing, extent))
        sample["worker_bytes_match"] = sample["worker_blocks"] * 512 == chunk["read_bytes"]
        require(chunk["reader_ns"] >= sample["survey_ns"] and
                chunk["pending_ns"] <= chunk["reader_ns"]-sample["survey_ns"], "reader clock")
        sample["service_ns"] = chunk["reader_ns"]-sample["survey_ns"]


def report(evidence):
    original = cross.report(evidence)
    data = cross.native.window(evidence, survey.reviewer(), PLAN, original["label"],
                               survey.source().encode(), phase_scores=False)
    root = evidence/data["label"]/"remote"
    proof = data["binaries"]
    require(proof["predecessor"] == original["binaries"]["bench"] and
            all(proof[k] == original["binaries"][k] for k in ("native", "probe", "ple")) and
            all(data[k] == original[k] for k in ("source", "inputs", "hip")), "diagnostic identity")
    for key, path in (("generator", "c8_instrument.py"), ("extra", "c8_survey.inc"),
                      ("survey", "survey.inc")):
        require(proof[key] == digest(HERE/path), "survey input")
    source = instrument((HERE.parents[3]/"src/row_reader.c").read_bytes())
    require(sha256(source.encode()).hexdigest() == proof["reader"], "reader source")
    layouts = list(cost.slices(read(evidence/PARENT/"remote/tokens.json")[:8*cost.g.CHUNK]))
    data["extent_map"] = extent_map(root)
    for name, run in data["runs"].items():
        enrich(root, name, run, layouts, data["extent_map"])
        prior = original["runs"][name]
        run["matches"] = sum(x == y for x, y in zip(prior["outputs"], run["outputs"], strict=True))
        run["same_counts"] = all(run[k] == prior[k] for k in ("batches", "singles", "counts"))
    data["pairs"] = {mode: cross.paired(*(data["runs"][f"{mode}-on-{arm}"]["chunks"]
                                          for arm in "ab")) for mode in ("ar", "mtp")}
    data.update(schema="g01.q4.c8.residency.v1", promoted=False, diagnostic=True,
                reference=original["receipt"]["plan"])
    return data


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
