#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check protocol routing with a no-model server and private loopback ports."""

import http.client
import json
import socket
import subprocess
import sys
import time


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get(port_number, path):
    conn = http.client.HTTPConnection("127.0.0.1", port_number, timeout=2)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


def main(server):
    api, management = port(), port()
    while api == management:
        management = port()
    process = subprocess.Popen(
        [server, "--port", str(api), "--management-port", str(management)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while True:
            if process.poll() is not None:
                raise AssertionError("server exited during startup")
            try:
                if get(management, "/actuator/health/liveness")[0] == 200:
                    break
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise AssertionError("server startup timed out")
            time.sleep(0.02)

        status, headers, body = get(management, "/actuator")
        assert status == 200
        assert headers["Content-Type"] == "application/vnd.spring-boot.actuator.v3+json"
        links = json.loads(body)["_links"]
        assert links["llm-prefill"] == {"href": "/actuator/llm/prefill", "templated": False}
        assert links["llm-kernel-plan"] == {"href": "/actuator/llm/kernel-plan", "templated": False}
        assert links["monitor"] == {"href": "/monitor", "templated": False}
        assert links["metrics-requiredMetricName"] == {
            "href": "/actuator/metrics/{requiredMetricName}", "templated": True
        }
        assert len({entry["href"] for entry in links.values()}) == len(links)
        assert get(management, "/actuator/metrics/runtime.ready")[0] == 200
        assert get(management, "/monitor")[0] == 200
        assert get(management, "/actuator/llm/kernel-plan")[0] == 503
        assert get(management, "/actuator/llm/kernel-plan?x=1")[0] == 400
        assert get(api, "/actuator/llm/kernel-plan")[0] == 404
        assert get(api, "/actuator")[0] == 404
        assert get(management, "/v1/models")[0] == 404
        assert get(api, "/v1/models")[0] == 200
        assert get(api, "/v1/models/cpu-test-fixture")[0] == 404
    finally:
        if process.poll() is None:
            process.terminate()
        assert process.wait(timeout=5) == 0

    api, management = port(), port()
    while api == management:
        management = port()
    process = subprocess.Popen(
        [server, "--port", str(api), "--management-port", str(management),
         "--model", ":fixture-model-close-failure:"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while True:
            if process.poll() is not None:
                raise AssertionError("model server exited during startup")
            try:
                if get(management, "/actuator/health/readiness")[0] == 200:
                    break
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise AssertionError("model server readiness timed out")
            time.sleep(0.02)
    finally:
        if process.poll() is None:
            process.terminate()
        _, stderr = process.communicate(timeout=5)
        assert process.returncode == 1, stderr
        assert "Worker failed: synthetic_model_close_failure" in stderr


if __name__ == "__main__":
    main(sys.argv[1])
