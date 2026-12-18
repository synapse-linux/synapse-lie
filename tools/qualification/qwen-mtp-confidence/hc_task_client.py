#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the frozen cold C8 task groups on a private server under the Halo supervisor."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")


def request(port, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60 if body else 1)
    try:
        if body is None:
            connection.request("GET", "/actuator/llm")
        else:
            connection.request("POST", "/v1/chat/completions", json.dumps(body),
                               {"Content-Type": "application/json"})
        response = connection.getresponse()
        return dict(status=response.status, output=json.loads(response.read(2*1024*1024)))
    finally:
        connection.close()


def wait_ready(server, port, completed):
    end = time.monotonic() + (10 if completed else 90)
    while server.poll() is None and time.monotonic() < end:
        try:
            response = request(port)
            if response["status"] == 200 and response["output"]["ready"]:
                state = response["output"]["scheduler"]
                if state["completed"] == completed and not state["active"] and not state["queued"]:
                    return response["output"]
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.1)
    raise RuntimeError("server did not reach expected idle boundary")


def cohort(port, tasks):
    assert len(tasks) == 8
    ready = threading.Barrier(8, timeout=10)
    def submit(body):
        ready.wait()
        return request(port, body)
    with ThreadPoolExecutor(max_workers=8) as clients:
        pending = {key: clients.submit(submit, body) for key, body in tasks.items()}
        return {key: reply.result() for key, reply in pending.items()}


def run(name):
    root = Path.cwd()
    plan = json.loads((root/"plan.json").read_bytes())
    api, management = plan["ports"]
    argv = plan["server_commands"][name]
    assert __debug__ and name in ("quality-ar", "quality-ordinary", "quality-packed")
    assert argv[0] == str(root/"server") and 32768 <= api != management >= 32768
    tasks = json.loads((root/"tokens.json").read_bytes())
    results = []
    write(root/(name+".argv.json"), argv)
    with (root/(name+".server.log")).open("x") as log:
        server = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            fields = Path(f"/proc/{server.pid}/stat").read_text().rsplit(") ", 1)[1].split()
            write(root/(name+".server-identity.json"), dict(pid=server.pid,
                  process_group=int(fields[2]), start_ticks=int(fields[19])))
            write(root/(name+".ready.json"), wait_ready(server, management, 0))
            for turn, group in enumerate(tasks, 1):
                replies = cohort(api, group)
                results.append(dict(replies=replies,
                                    scheduler=wait_ready(server, management, 8*turn)["scheduler"]))
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
            write(root/(name+".server-exit.json"), dict(exit=server.returncode))
            write(root/(name+".result.json"), results)
    assert server.returncode == 0


if __name__ == "__main__":
    run(sys.argv[1])
