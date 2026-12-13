# SPDX-License-Identifier: MIT
"""Fixed tasks for two eight-way text cohorts. No model output is executed."""
from concurrent.futures import ThreadPoolExecutor
import threading


INSTRUCTION = "Respond only with a JSON array, without markdown or an explanation."
TASKS = (
    ("sort", "Sort these integers in ascending order, preserving duplicates. "
     "17, -4, 6, 12, 0, 17, -9, 3, 5, -4, 10, 8.",
     "Correction: replace only the first 17 with -2. Sort in descending order instead."),
    ("filter", "For each two-letter airport code in order, keep the code if the flag is 1. "
     "AB=1 CD=0 EF=1 GH=1 IJ=0 KL=1 MN=1 OP=0 QR=1 ST=1 UV=0 WX=1 YZ=1.",
     "Correction: CD and UV are now 1. GH and QR are now 0. Keep the original order."),
    ("deduplicate", "Remove duplicate words, keeping each word at its first occurrence. "
     "red blue red gold white blue plum jade gold gray tan jade navy pink tan.",
     "Change the rule. Keep each word at its LAST occurrence, ordering by last occurrence."),
    ("join", "Translate all these IDs into their lowercase colors, preserving order and repeats. "
     "1=red 2=blue 3=plum 4=gray 5=teal. IDs: 5 1 4 2 5 3 2 1 4 3.",
     "Update the mapping: 5 now means gold and 2 now means pink. Use the same ID list."),
    ("prefix", "Starting at zero, add these values in order. Return the ten running totals, "
     "one after each addition. 2, 4, -1, 7, -5, 3, 1, -2, 3, 4.",
     "Start at 10 instead of zero. Use the same increments and return ten running totals."),
    ("trace", "Compute the Python list result without running code. "
     "result = [i*i - 1 for i in range(1, 12)]",
     "Change the formula to i*i + 1 and keep the same range."),
    ("paths", "Extract just the final filename, preserving its extension and input order. "
     "/a/a.py /b/lib.h /tmp/log.csv /x/pkg/foo.c /z/TEST.md /a/b/file.txt /share/bin/p.sh",
     "Correction: the third path is /etc/net.ini and the sixth is /a/b/run.rs. Preserve case."),
    ("order", "Return the names of the runners from fastest to slowest, breaking ties alphabetically. "
     "Times in seconds: Ana 42, Bev 39, Cal 49, Dan 37, Eve 41, Fin 39, Gus 40, Hal 44.",
     "Change Dan's time to 46 and Hal's to 39. Use the same ranking and tie rule."),
)


def cases(turn):
    for key, task, correction in TASKS:
        messages = [dict(role="user", content=task)]
        if turn:
            messages += [dict(role="assistant", content="I have noted the initial task."),
                         dict(role="user", content=correction)]
        messages[-1]["content"] += " " + INSTRUCTION
        yield key + ("-corrected" if turn else "-direct"), messages


def exercise(request, drain):
    groups = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for turn in (0, 1):
            pending = [pool.submit(request, name, threading.Event(), messages=msgs, budget=128)
                       for name, msgs in cases(turn)]
            groups.append(dict(replies=[f.result() for f in pending], state=drain(8*(turn+1))))
    return dict(groups=groups)
