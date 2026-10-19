#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exercise linked bench/server model rejection before device admission."""

import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


BENCH, SERVER = sys.argv[1:]


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def main():
    environment = os.environ.copy()
    environment.update(
        HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES=""
    )
    with tempfile.TemporaryDirectory(prefix="lie-linked-model-rejection-") as directory:
        missing = Path(directory) / "missing.gguf"
        output = Path(directory) / "bench.jsonl"
        assert not missing.exists()
        bench = subprocess.run(
            [BENCH, "--model", str(missing), "--output", str(output),
             "--suite", "loading"],
            env=environment, capture_output=True, text=True, timeout=15,
        )
        assert bench.returncode == 1, (bench.returncode, bench.stdout, bench.stderr)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        assert [row["event"] for row in rows] == ["identity", "failed"], rows
        assert not rows[0]["synthetic"] and rows[1]["exit_code"] == 1, rows
        assert rows[1]["error"], rows[1]

        api, management = available_port(), available_port()
        while api == management:
            management = available_port()
        command = [
            SERVER, "--host", "127.0.0.1", "--port", str(api),
            "--management-host", "127.0.0.1", "--management-port",
            str(management), "--model", str(missing),
        ]
        server = subprocess.Popen(
            command, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        )
        observed = None
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                assert server.poll() is None, "server exited before failure observation"
                try:
                    status, info = request(management, "/actuator/info")
                    if status == 200 and info["backend"]["state"] == "FAILED":
                        observed = info
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.05)
            assert observed is not None, "worker failure was not observable"
            assert observed["backend"]["build_id"] == rows[0]["build_id"]
            assert not observed["backend"]["synthetic"]
            assert request(management, "/actuator/health/readiness")[0] == 503
            server.send_signal(signal.SIGTERM)
            stdout, stderr = server.communicate(timeout=8)
        finally:
            if server.poll() is None:
                server.kill()
                server.communicate()
        assert server.returncode == 1, (server.returncode, stdout, stderr)
        assert "Worker failed:" in stderr, stderr
        assert rows[1]["error"] in stderr, (rows[1]["error"], stderr)
        print(json.dumps({
            "build_id": rows[0]["build_id"], "engine": rows[0]["engine"],
            "bench_exit": bench.returncode, "server_exit": server.returncode,
            "worker_state": observed["backend"]["state"],
            "error": rows[1]["error"], "gpu_visible": False,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
