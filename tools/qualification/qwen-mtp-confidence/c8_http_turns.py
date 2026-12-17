# SPDX-License-Identifier: MIT
"""Stagger six streaming peers, a cancelled cold prompt and a resumed prefix."""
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

HOST = "127.0.0.1"
MODEL = "g01-original-qwen"
PATH = "/v1/chat/completions"
PEERS = tuple(f"peer-{i}" for i in range(6))


def observer(source):
    """Keep the original capture source unchanged for its published controls."""
    at = '    fprintf(stderr, "G01_HTTP trace %'
    if source.count(at) != 1 or "G01_HTTP tick" in source:
        raise ValueError("unexpected capture source")
    return source.replace(at, '    fprintf(stderr, "G01_HTTP tick %" PRIu64 " %" PRIu64 "\\n", '
                          'row.serial, row.timestamp_ns);\n' + at)


def fixture():
    def notes(count):
        return "".join(f"Line {i}: The field notes describe an old road below three hills.\n"
                       for i in range(count))

    def body(name, passage="", maximum=96):
        text = (f"Archive exercise for independent case {name}. " + passage +
                "Output at least 200 separated repetitions of the word echo. "
                "Return only the repeated words, no explanation and no numbering.")
        return dict(model=MODEL, messages=[dict(role="user", content=text)],
                    max_tokens=maximum, temperature=0, stream=True,
                    stream_options={"include_usage": True})

    seed = body("shared", notes(162), 16)
    return dict(seed=seed, full=seed, **{k: body(k) for k in PEERS},
                victim=body("cancelled", notes(410)), suffix=body("shared", notes(460), 48),
                replacement=body("distinct", notes(350), 48), ninth=body("overflow"),
                follow=body("return", maximum=16))


def arguments(server, weights, api, management, mode):
    if mode not in ("ar", "mtp") or api == management or not all(32768 <= p < 65536 for p in (api, management)):
        raise ValueError("invalid loopback controls")
    return [server, "--host", HOST, "--management-host", HOST, "--port", str(api),
            "--management-port", str(management), "--model", weights, "--model-id", MODEL,
            "--context", "16384", "--max-active", "8", "--prefill-chunk", "2048",
            "--max-output-tokens", "96", "--thinking", "off", "--diagnostics",
            "--request-timeout-ms", "120000", "--kv-live-session-cache", "off",
            "--kv-cache-ram-mb", "auto", "--kv-cache-min-tokens", "512",
            "--kv-cache-text-prefix", "off", "--kv-cache-boundary-trim-tokens", "64",
            "--kv-cache-boundary-align-tokens", "0", "--kv-cache-capture-finish", "off",
            *(["--mtp"] if mode == "mtp" else [])]


def snapshot(port):
    client = http.client.HTTPConnection(HOST, port, timeout=2)
    try:
        client.request("GET", "/actuator/llm")
        res = client.getresponse()
        if res.status == 200:
            sample = json.loads(res.read(2 << 20))
            if sample["ready"]:
                return sample
    except (OSError, http.client.HTTPException):
        return None
    finally:
        client.close()


def submit(client, body):
    client.request("POST", PATH, json.dumps(body), {"Content-Type": "application/json"})


def stream(port, name, body, first=None):
    client = http.client.HTTPConnection(HOST, port, timeout=125)
    try:
        start = time.monotonic_ns()
        submit(client, body)
        with client.getresponse() as res:
            if name == "ninth" or res.status != 200:
                return dict(status=res.status, body=json.loads(res.read(8192)), start=start)
            frames = []
            while line := res.readline(65536):
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                stamp = time.monotonic_ns()
                if data == b"[DONE]":
                    return dict(status=200, start=start, done=stamp, frames=frames)
                item = json.loads(data)
                frames.append([stamp, item])
                if first and any(c.get("delta", {}).get("content") for c in item.get("choices", [])):
                    first.set()
                if len(frames) > 256:
                    raise ValueError("SSE frame limit exceeded")
            raise ValueError(f"{name} disconnected before DONE")
    finally:
        client.close()


def wait(child, probe, seconds, message):
    end = time.monotonic() + seconds
    while time.monotonic() < end and child.poll() is None:
        value = probe()
        if value:
            return value
        time.sleep(.025)
    raise RuntimeError(message)


def observed(path, kind, key, occurrence=1):
    """The log is private and bounded. A partial last line cannot be a trigger."""
    for row in path.read_bytes().split(b"\n")[:-1]:
        if row.startswith(b"G01_HTTP trace "):
            seq, event, _, count, job, *_ = map(int, row.split()[2:])
            if event == kind and count == 1 and job == key:
                occurrence -= 1
                if not occurrence:
                    return seq
    return None


def exercise(child, api, management, log, bodies, results):
    def occupancy(n):
        snap = snapshot(management)
        if snap:
            state = snap["scheduler"]
            if state["active"] + state["queued"] == n:
                return state

    for key in ("seed", "full"):
        results[key] = stream(api, key, bodies[key])
        wait(child, lambda: occupancy(0), 10, key+" did not retire")
    with ThreadPoolExecutor(max_workers=8) as clients:
        signals = {k: threading.Event() for k in PEERS}
        pending = {k: clients.submit(stream, api, k, bodies[k], signals[k]) for k in PEERS}
        wait(child, lambda: all(e.is_set() for e in signals.values()), 30, "six streams not producing")
        results["six"] = wait(child, lambda: occupancy(6), 5, "six peers not active")
        victim = http.client.HTTPConnection(HOST, api, timeout=10)
        try:
            submit(victim, bodies["victim"])
            results["seven"] = wait(child, lambda: observed(log, 12, 9), 10, "missing cold grant")
            pending["suffix"] = clients.submit(stream, api, "suffix", bodies["suffix"])
            results["eight"] = wait(child, lambda: observed(log, 0, 10), 5, "suffix not admitted")
            results["ninth"] = stream(api, "ninth", bodies["ninth"])
            results["second"] = wait(child, lambda: observed(log, 1, 9, 2), 20, "missing second chunk")
            results["disconnect"] = time.monotonic_ns()
            victim.sock.shutdown(socket.SHUT_RDWR)
        finally:
            victim.close()
        results["retired"] = wait(child, lambda: observed(log, 11, 9), 20, "cancel did not retire")
        pending["replacement"] = clients.submit(stream, api, "replacement", bodies["replacement"])
        for key, future in pending.items():
            results[key] = future.result()
    wait(child, lambda: occupancy(0), 10, "cohort did not drain")
    results["follow"] = stream(api, "follow", bodies["follow"])
    wait(child, lambda: occupancy(0), 10, "follow-up did not retire")


def run(server, weights, basename, api, management, mode):
    api, management = int(api), int(management)
    base = Path(basename)
    bodies = json.loads((base.parent/"tokens.json").read_bytes())
    if bodies != fixture():
        raise ValueError("changed request bodies")

    def write(ext, value):
        with base.with_suffix(ext).open("x") as out:
            json.dump(value, out, sort_keys=True)
            out.write("\n")

    argv = arguments(server, weights, api, management, mode)
    write(".argv.json", argv)
    log = base.with_suffix(".server.log")
    results = {}
    with log.open("x") as output:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=output, stderr=output)
        try:
            fields = Path(f"/proc/{child.pid}/stat").read_text().rsplit(") ", 1)[1].split()
            write(".server-identity.json", dict(pid=child.pid, process_group=int(fields[2]),
                                                start_ticks=int(fields[19])))
            ready = wait(child, lambda: snapshot(management), 115, "server not ready")
            write(".ready.json", ready)
            if ready["scheduler"]["policy"] != "cold-exclusive" or ready["scheduler"]["max_active"] != 8:
                raise ValueError("wrong default scheduler")
            exercise(child, api, management, log, bodies, results)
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
