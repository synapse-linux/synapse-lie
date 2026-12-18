# SPDX-License-Identifier: MIT
"""HTTP workloads for the bounded loopback fixture. The harness owns the server."""
import concurrent.futures
import http.client
import json
import socket
import threading
import time


QUESTIONS = (
    "Explain in 200 words how tree rings record changes in rainfall. Give examples.",
    "Write a dialogue in Italian about planning a holiday by train. Include 16 lines.",
    "Show how to implement a queue with two stacks in Python. Include tests and an explanation.",
    "Describe a fictional village in winter in 12 sentences. Use a different opening for each.",
)


def disconnect_stream(host, port, model, content):
    """Close only our eighth client after seeing content from the active batch."""
    client = http.client.HTTPConnection(host, port, timeout=60)
    body = dict(model=model, messages=[dict(role="user", content=content)],
                temperature=0, stream=True, max_tokens=96)
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"Content-Type": "application/json"})
        # Connection: close transfers ownership to the response. Retain
        # a descriptor before reading the headers so shutdown is explicit.
        with client.sock.dup() as control, client.getresponse() as response:
            assert response.status == 200
            stamps = []
            while raw := response.readline(65536):
                if not raw.startswith(b"data: "):
                    continue
                assert raw[6:].strip() != b"[DONE]"
                frame = json.loads(raw[6:])
                if any(c.get("delta", {}).get("content") for c in frame["choices"]):
                    stamps.append(time.monotonic_ns())
                if len(stamps) == 8:
                    before = time.monotonic_ns()
                    control.shutdown(socket.SHUT_RDWR)
                    return dict(id=frame["id"], frames=stamps, sent_ns=before,
                                closed_ns=time.monotonic_ns())
        raise RuntimeError("Victim closed before eight content events")
    finally:
        client.close()


def exercise(request, prompt, drain, host, port, model):
    """Run distinct cohorts with idle boundaries so recycled slot IDs stay local."""
    before = request("probe", threading.Event(), budget=24)
    drain(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        mixed = [pool.submit(request, f"mixed-{i}", threading.Event(),
                             content=QUESTIONS[i] if i < len(QUESTIONS) else None)
                 for i in range(8)]
        replies = [future.result() for future in mixed]
        middle = drain(9)
        cut_ns = time.monotonic_ns()
        ready = [threading.Event() for _ in range(7)]
        peers = [pool.submit(request, f"survivor-{i}", started)
                 for i, started in enumerate(ready)]
        assert all(started.wait(15) for started in ready) and not any(p.done() for p in peers)
        victim = disconnect_stream(host, port, model, prompt("victim", False))
        survivors = [future.result() for future in peers]
    drained = drain(16)
    after = request("probe", threading.Event(), budget=24)
    return dict(single_before=before, mixed=replies, middle=middle, cut_ns=cut_ns,
                victim=victim, survivors=survivors, drained=drained, single_after=after,
                final=drain(17))
