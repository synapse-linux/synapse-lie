#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One bounded loopback Chat request against the integrated GLM server."""

import http.client
import json
from pathlib import Path
import subprocess
import sys
import time


def request(port, method, route, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
        headers = {} if data is None else {"Content-Type": "application/json"}
        connection.request(method, route, body=data, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def main():
    if len(sys.argv) != 6:
        return 2
    server, model, chat_path, result_path, log_path = map(Path, sys.argv[1:])
    body = json.loads(chat_path.read_text())
    if (body != {"model": "glm53-phase-e", "messages": [
            {"role": "user", "content": "Reply with the single word READY."}],
            "reasoning_effort": "low", "max_tokens": 16,
            "temperature": 0}):
        raise ValueError("frozen Chat request changed")
    argv = [str(server), "--model", str(model), "--model-id", body["model"],
            "--host", "127.0.0.1", "--port", "19881",
            "--management-host", "127.0.0.1", "--management-port", "19882",
            "--context", "4096", "--prefill-chunk", "2048",
            "--prefill-capacity", "2048", "--max-active", "1",
            "--max-output-tokens", "16", "--kv-cache-ram-mb", "0",
            "--thinking", "off"]
    with log_path.open("xb") as log:
        child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f"server exited during readiness: {child.returncode}")
                try:
                    status, _ = request(19881, "GET", "/v1/models")
                    if status == 200:
                        break
                except (ConnectionError, OSError, http.client.HTTPException):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("server readiness timeout")
            status, raw = request(19881, "POST", "/v1/chat/completions", body)
            response = json.loads(raw)
            result = {"status": status, "request": body, "response": response,
                      "server_returncode_before_stop": child.poll()}
            result_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
            if (status != 200 or response.get("model") != body["model"] or
                    len(response.get("choices", [])) != 1 or
                    response["choices"][0].get("finish_reason") not in ("stop", "length")):
                raise RuntimeError("bounded Chat response failed its shape gate")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
