# SPDX-License-Identifier: MIT
"""Generate eight distinct assistant prefixes and continue each after retirement."""
import concurrent.futures
import threading


def exercise(request, prompt, drain):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        cases = [f"survivor-{i}" for i in range(8)]
        jobs = [pool.submit(request, name, threading.Event()) for name in cases]
        generated = [job.result() for job in jobs]
    middle = drain(8)
    replies = []
    for i, first in enumerate(generated):
        text = "".join(c["delta"].get("content") or "" for _, f in first["frames"]
                       for c in f["choices"])
        assert text and first["usage"]["completion_tokens"] == 96
        messages = [dict(role="user", content=prompt(cases[i], False)),
                    dict(role="assistant", content=text),
                    dict(role="user", content="Repeat the word echo 100 times. No explanation.")]
        replies.append(request("resume-" + str(i), threading.Event(), messages=messages, budget=16))
    return dict(generated=generated, middle=middle, resumed=replies, final=drain(16))
