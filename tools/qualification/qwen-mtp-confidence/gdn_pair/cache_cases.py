# SPDX-License-Identifier: MIT
"""Generate eight distinct assistant prefixes and continue each after retirement."""
import concurrent.futures
import threading
import time


def exercise(request, prompt, drain, *, finish_dir=None):
    # C8 first reached at positions 76,73,69,65,61,57,53,49 in both
    # original SSD arms. Allow ten more pairs on every row. The independent
    # trace must prove co-occurrence even when the disk completion order varies.
    limits = (49, 46, 42, 38, 34, 30, 26, 22) if finish_dir else (96,) * 8
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        cases = [f"survivor-{i}" for i in range(8)]
        jobs = []
        for i, name in enumerate(cases):
            jobs.append(pool.submit(request, name, threading.Event(), budget=limits[i]))
            if finish_dir:
                # Wait for parse only. Waiting for the first output here would
                # change admission during cold prefill.
                deadline = time.monotonic() + 5
                while len(list(finish_dir.glob("*.request.json"))) != i + 1:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Missing request witness for " + name)
                    time.sleep(.0005)
        generated = [job.result() for job in jobs]
    middle = drain(8)
    replies = []
    for i, first in enumerate(generated):
        text = "".join(c["delta"].get("content") or "" for _, f in first["frames"]
                       for c in f["choices"])
        assert text and first["usage"]["completion_tokens"] == limits[i]
        messages = [dict(role="user", content=prompt(cases[i], False)),
                    dict(role="assistant", content=text),
                    dict(role="user", content="Repeat the word echo 100 times. No explanation.")]
        replies.append(request("resume-" + str(i), threading.Event(), messages=messages, budget=16))
    return dict(generated=generated, middle=middle, resumed=replies, final=drain(16))
