#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Private Spark HTTP check. Run one owned server under the coordinated keeper."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

from c8_http_turns import HOST, arguments, fixture as short_fixture, observed, snapshot, stream, submit, wait

CASES = {"single": ("OFF", 1), "generic": ("OFF", 8), "guarded": ("ON", 8)}
PEERS = tuple(f"peer-{i}" for i in range(7))
COMPLETED = (*PEERS, "archive", "follow")


def fixture():
    bodies = short_fixture()
    bodies["peer-6"] = json.loads(json.dumps(bodies["peer-0"]).replace("peer-0", "peer-6"))
    # Keep the query free of the expected answer and use separate field names.
    notes = "".join(f"Line {i}: The field notes describe an old road below three hills.\n"
                    for i in range(7900))
    task = ("Read the complete archive. Two records give the requested labels.\n"
            "Record A. The label of the western depot is VIOLET.\n" + notes +
            "Record B. The label of the eastern depot is CEDAR.\n"
            "What are the western and eastern depot labels in that order? "
            "Return just the two uppercase words separated by one space.")
    bodies["archive"] = dict(bodies["seed"], messages=[dict(role="user", content=task)],
                             max_tokens=24)
    return {k: bodies[k] for k in (*COMPLETED, "victim", "ninth")}


def options(server, model, api, management, width):
    argv = arguments(server, model, api, management, "ar")
    for key, value in (("--context", 262144), ("--max-active", width),
                       ("--kv-cache-ram-mb", 0), ("--request-timeout-ms", 240000)):
        argv[argv.index(key)+1] = str(value)
    # Exercise the actual default policy on the server.
    return argv + ["--temperature", "0"]


def exercise(child, api, management, log, width, results):
    bodies = fixture()

    def occupancy(n):
        state = snapshot(management)
        if state and state["scheduler"]["active"]+state["scheduler"]["queued"] == n:
            return state["scheduler"]

    def single(key):
        results[key] = stream(api, key, bodies[key])
        if results[key]["status"] != 200:
            raise ValueError(f"{key} failed")
        wait(child, lambda: occupancy(0), 10, "requests remain")

    if width == 1:
        for key in COMPLETED:
            single(key)
        return
    with ThreadPoolExecutor(max_workers=8) as clients:
        first = {k: threading.Event() for k in PEERS}
        pending = {k: clients.submit(stream, api, k, bodies[k], first[k]) for k in PEERS}
        wait(child, lambda: all(e.is_set() for e in first.values()), 30, "peers did not emit")
        results["seven"] = wait(child, lambda: occupancy(7), 5, "missing peers")
        victim = http.client.HTTPConnection(HOST, api, timeout=10)
        try:
            submit(victim, bodies["victim"])
            results["grant"] = wait(child, lambda: observed(log, 12, 8), 10, "no eighth cold turn")
            results["ninth"] = stream(api, "ninth", bodies["ninth"])
            results["second"] = wait(child, lambda: observed(log, 1, 8, 2), 15, "missing second chunk")
            results["disconnect"] = time.monotonic_ns()
            victim.sock.shutdown(socket.SHUT_RDWR)
        finally:
            victim.close()
        results["retired"] = wait(child, lambda: observed(log, 11, 8), 20, "failed to retire")
        pending["archive"] = clients.submit(stream, api, "archive", bodies["archive"])
        for name, response in pending.items():
            results[name] = response.result()
    wait(child, lambda: occupancy(0), 10, "cohort did not drain")
    single("follow")


def run(server, model, base):
    base = Path(base)
    _, width = CASES[base.name]
    with socket.socket() as a, socket.socket() as b:
        for sock in (a, b):
            sock.bind((HOST, 0))
        api, management = [sock.getsockname()[1] for sock in (a, b)]
        argv = options(server, model, api, management, width)

    def write(ext, data):
        with base.with_suffix(ext).open("x") as out:
            json.dump(data, out, sort_keys=True)
            out.write("\n")

    write(".argv.json", argv)
    results = {}
    log = base.with_suffix(".server.log")
    with log.open("x") as out:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
        try:
            fields = Path(f"/proc/{child.pid}/stat").read_text().rsplit(") ", 1)[1].split()
            write(".server-identity.json", dict(pid=child.pid, process_group=int(fields[2]),
                                                start_ticks=int(fields[19])))
            ready = wait(child, lambda: snapshot(management), 115, "server not ready")
            write(".ready.json", ready)
            state = ready["scheduler"]
            if state["policy"] != "cold-exclusive" or state["max_active"] != width:
                raise ValueError("unexpected scheduler")
            exercise(child, api, management, log, width, results)
            write(".final.json", wait(child, lambda: snapshot(management), 5, "no final counters"))
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
            write(".server-exit.json", dict(exit=child.returncode))
            write(".result.json", results)
    if child.returncode:
        raise RuntimeError("owned server did not close normally")


if __name__ == "__main__":
    run(*sys.argv[1:])
