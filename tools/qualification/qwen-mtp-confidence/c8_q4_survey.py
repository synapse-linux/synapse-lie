# SPDX-License-Identifier: MIT
"""Reconcile initial C8 job and page sets, worker cache hits and completed bytes."""
import json
from pathlib import Path

import c8_q4_cross as cross
from c8_q4_cross import extract as crossed_extract
from c8_q4_prompt import require


def source():
    before, main = cross.source().split('if __name__ == "__main__":')
    return (before + "crossed_extract = extract\n" + Path(__file__).read_text().split("# Read survey\n")[1]
            + '\nif __name__ == "__main__":' + main)


def reviewer():
    module = cross.reviewer()
    module.LABEL, module.extract = LABEL, extract
    return module


# Read survey
LABEL = "g01-q4-c8-residency-20261217-r1"
# Generated from each independent physical slice. Rechecked by the offline report.
PREDICTED = (
    (32055, 17786914149688562848, 34002, 2870658955272270130),
    (32099, 12651277387173619190, 34063, 1722003955344619447),
    (31919, 9203418535706824268, 33860, 1412505213886113375),
    (31999, 3225694338213618105, 33972, 3563608291895160191),
    (31951, 2072166861355110691, 34022, 16176529745028772099),
    (32037, 6982139284875154587, 33916, 10383111244223283499),
    (32102, 11732867145877781961, 34047, 15375765813223130716),
    (31840, 8651861815922164743, 33815, 9857501192295261147),
)


def indices(encoded, count):
    require(len(encoded) == (count+3)//4, "bitmap length")
    values = {4*i+j for i, digit in enumerate(encoded) for j in range(4) if int(digit, 16) & (1 << j)}
    require(max(values, default=-1) < count, "bitmap padding")
    return values


def check_sample(user, ple, page, jobs):
    tag, start, finish, pages, missing, page_sig, blocks, batches = page
    seq, rows, issued, hits, calls, size, row_sig, cached, absent = jobs
    require(user+1 == tag == seq == ple[1] and user == ple[0], "survey owner")
    require((rows, row_sig, pages, page_sig) == PREDICTED[user], "independent prompt signature")
    require(ple[4] <= start <= finish <= ple[5] and finish <= ple[6], "survey order")
    require(rows == issued and batches == (issued+7)//8 and blocks >= 0 and
            calls >= issued-hits and size == 320*(issued-hits), "worker accounting")
    require(len(indices(cached, issued)) == hits and len(indices(absent, pages)) == missing,
            "bitmap population")
    return dict(pages=pages, missing=missing, rows=rows, hits=hits, calls=calls, bytes=size,
                worker_blocks=blocks, batches=batches, survey_ns=finish-start)


def extract(root, name, corpus):
    data = crossed_extract(root, name, corpus)
    lines = (root/(name+".stderr")).read_text().splitlines()
    def markers(key):
        return [json.loads(row[len(key):]) for row in lines if row.startswith(key)]
    samples = zip(markers("G01_PLE "), markers("G01_PREFILL_PAGES "), markers("G01_C8_READ "), strict=True)
    data["survey"] = [check_sample(i, *records) for i, records in enumerate(samples)]
    require(len(data["survey"]) == 8, "eight samples")
    return data
