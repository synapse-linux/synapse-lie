# SPDX-License-Identifier: MIT
"""Actual bounded C observer with owned SQLite/loopback fixtures; no model."""
import base64
import http.client
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

binary = str(Path(sys.argv[1]).resolve())

def eventually(function, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = function()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Owned observer condition did not complete")

with tempfile.TemporaryDirectory(prefix="lie-agent-observer-component-") as temporary:
    root = Path(temporary)
    with tempfile.TemporaryFile() as diagnostics:
        process = subprocess.Popen([binary, str(root / "state")], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=diagnostics, text=True, bufsize=1)
        streams, sockets = [], []
        headers_path = None
        try:
            def reply():
                assert select.select([process.stdout], [], [], 30)[0], "C fixture reply timed out"
                line = process.stdout.readline()
                assert line, "C fixture exited before its reply"
                return json.loads(line)

            info = reply()
            def command(op, **fields):
                process.stdin.write(json.dumps({"op": op, **fields}) + "\n")
                process.stdin.flush()
                return reply()

            def access(value):
                path = Path(value["headers_file"])
                assert path.stat().st_mode & 0o777 == 0o600
                line = path.read_text().strip()
                assert line.startswith("Authorization: Bearer ") and len(line.split()[-1]) == 64
                return urlsplit(value["events_url"]).port, line.split(": ", 1)[1], path

            port, authorization, headers_path = access(info)
            epoch = info["epoch"]
            def get(path, auth=authorization, extra=None, method="GET"):
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                headers = {"Authorization": auth} if auth else {}
                headers.update(extra or {})
                try:
                    connection.request(method, path, headers=headers)
                    response = connection.getresponse()
                    return response.status, dict(response.getheaders()), response.read()
                finally:
                    connection.close()

            def stream(cursor=None, timeout=4):
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
                headers = {"Authorization": authorization}
                if cursor is not None:
                    headers["Last-Event-ID"] = cursor
                connection.request("GET", "/v1/session/events", headers=headers)
                response = connection.getresponse()
                assert response.status == 200
                streams.append((connection, response))
                return response

            def frame(response):
                result, data = {}, []
                while True:
                    line = response.readline()
                    assert line, "SSE closed before a complete frame"
                    line = line.decode().rstrip("\r\n")
                    if not line:
                        if data:
                            result["data"] = json.loads("\n".join(data))
                            return result
                        continue
                    if line.startswith(":"):
                        continue
                    key, value = line.split(":", 1)
                    if key == "data": data.append(value.lstrip(" "))
                    else: result[key] = value.lstrip(" ")

            assert get("/v1/session/snapshot", auth=None)[0] == 401
            assert get("/v1/session/snapshot", auth="Bearer " + "0" * 64)[0] == 401
            assert get("/v1/session/snapshot", extra={"Host": "foreign.invalid"})[0] == 403
            assert get("/v1/session/snapshot", method="POST")[0] == 405
            assert get("/v1/session/snapshot?token=never-used")[0] == 404
            assert get("/unknown")[0] == 404
            snapshot = json.loads(get("/v1/session/snapshot")[2])
            assert snapshot["epoch"] == epoch and snapshot["state"]["nonce"] == epoch
            initial = stream()
            first = frame(initial)
            assert first["event"] == "agent.snapshot" and first["data"]["sequence"] == snapshot["sequence"]
            assert first["id"] == first["data"]["cursor"]
            cursor = first["id"]

            command("append", count=1, bytes=25)
            event = frame(initial)
            assert event["event"] == "agent.event" and event["data"]["type"] == "fixture.output"
            assert event["data"]["operation"] == "b" * 32 and not event["data"]["data_omitted"]
            assert len(event["data"]["data"]["text"]) == 25
            resumed = stream(cursor)
            replay = frame(resumed)
            assert replay == event, "Replay must be the same observation, with no new execution"
            before = event["data"]["sequence"]

            command("begin")
            command("append", count=1, bytes=123)
            assert json.loads(get("/v1/session/snapshot")[2])["sequence"] == before
            command("rollback")
            command("append", count=1, bytes=127)
            committed = frame(initial)
            assert committed["data"]["sequence"] > before and len(committed["data"]["data"]["text"]) == 127
            stable = json.loads(get("/v1/session/snapshot")[2])
            after_snapshot = stream(stable["cursor"])
            command("append", count=1, bytes=40000)
            omitted = frame(after_snapshot)
            seq = omitted["data"]["sequence"]
            assert omitted["data"]["data_omitted"] and omitted["data"]["omission_reason"] == "projection_limit"
            chunks, offset = [], 0
            while True:
                status, headers, raw = get(f"/v1/session/event/{seq}?offset={offset}&limit=4096")
                assert status == 200
                value = json.loads(raw)
                chunk = base64.b64decode(value["data_base64"], validate=True)
                assert value["bytes"] == len(chunk) <= 4096
                assert value["event_type"] == "fixture.output" and value["epoch"] == epoch
                chunks.append(chunk)
                offset = value["next_offset"]
                if value["complete"]:
                    break
            assert len(json.loads(b"".join(chunks))["text"]) == 40000
            assert get(f"/v1/session/event/{seq}?offset={offset + 1}")[0] == 400
            assert get(f"/v1/session/event/{seq}?limit=4097")[0] == 400
            assert get(f"/v1/session/event/{seq}?limit=1&limit=2")[0] == 400
            assert get("/v1/session/event/9007199254740991")[0] == 404

            for bad, status in ((epoch + ":01", 400), (epoch + ":9007199254740991", 409),
                                ("d" * 32 + ":1", 409), ("invalid", 400)):
                assert get("/v1/session/events", extra={"Last-Event-ID": bad})[0] == status

            def raw_request(data):
                with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                    sock.sendall(data)
                    output = b""
                    while True:
                        try:
                            part = sock.recv(65536)
                        except ConnectionResetError:
                            return output
                        if not part: return output
                        output += part
            prefix = f"GET /v1/session/snapshot HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: {authorization}\r\n".encode()
            assert raw_request(prefix + f"Authorization: {authorization}\r\n\r\n".encode()).startswith(b"HTTP/1.1 400")
            assert raw_request(prefix + b"Transfer-Encoding: chunked\r\n\r\n").startswith(b"HTTP/1.1 400")
            assert raw_request(prefix + b"Content-Length: 1\r\n\r\nx").startswith(b"HTTP/1.1 400")
            assert raw_request(prefix + b"X-Empty:\x00x\r\n\r\n").startswith(b"HTTP/1.1 400")
            assert raw_request(prefix + b"X-Large: " + b"x" * 8192).startswith(b"HTTP/1.1 431")

            # Non-readers cannot pin the source or create an unbounded queue.
            command("append", count=600, bytes=18000)
            stats = eventually(lambda: (v := command("info"))["replay"]["projected_through"] ==
                               v["replay"]["committed_through"] and v)
            assert stats["replay"]["replay_bytes"] <= 8 * 1024 * 1024
            assert stats["replay"]["evictions"] > 0 and stats["pending_bytes"] <= 8 * 65536
            status, headers, raw = get("/v1/session/events", extra={"Last-Event-ID": cursor})
            assert status == 409 and json.loads(raw)["reason"] == "cursor_expired"
            assert get("/v1/session/snapshot")[0] == 200
            lagged = eventually(lambda: (v := command("info"))["clients"] == 0 and v, timeout=8)
            assert lagged["slow_disconnects"] + lagged["resync_disconnects"] > 0
            for connection, response in streams:
                response.close(); connection.close()
            streams.clear()
            eventually(lambda: command("info")["clients"] == 0)

            # The record bound also applies when payloads are tiny; backlog skip
            # requires resynchronization instead of an unbounded catch-up read.
            command("append", count=5000, bytes=1)
            stats = eventually(lambda: (v := command("info"))["replay"]["projected_through"] ==
                               v["replay"]["committed_through"] and v, timeout=20)
            assert stats["replay"]["records"] <= 4096 and stats["replay"]["backlog_skips"] > 0
            heartbeat = stream(timeout=18)
            point = frame(heartbeat)
            assert heartbeat.readline() == b": heartbeat\n" and heartbeat.readline() == b"\n"
            assert json.loads(get("/v1/session/snapshot")[2])["sequence"] == point["data"]["sequence"]
            heartbeat.close(); streams[-1][0].close(); streams.pop()
            eventually(lambda: command("info")["clients"] == 0)

            for _ in range(8):
                sock = socket.create_connection(("127.0.0.1", port), timeout=3)
                sock.sendall(b"GET /v1/session/events HTTP/1.1\r\n")
                sockets.append(sock)
            eventually(lambda: command("info")["clients"] == 8)
            overflow = socket.create_connection(("127.0.0.1", port), timeout=3)
            try:
                assert overflow.recv(1) == b""
            except ConnectionResetError:
                pass
            overflow.close()
            command("append", count=1, bytes=3)
            dropped = eventually(lambda: (v := command("info"))["clients"] == 0 and v, timeout=8)
            assert dropped["slow_disconnects"] >= 8 and dropped["full_disconnects"] >= 1
            for sock in sockets: sock.close()
            sockets.clear()

            old_epoch, old_auth, old_headers = epoch, authorization, headers_path
            info = command("rotate")
            port, authorization, headers_path = access(info)
            epoch = info["epoch"]
            assert epoch != old_epoch and not old_headers.exists()
            assert get("/v1/session/snapshot", auth=old_auth)[0] == 401
            assert get("/v1/session/events", auth=authorization, extra={"Last-Event-ID": old_epoch + ":1"})[0] == 409
            secret = authorization.split()[-1].encode()
            assert all(secret not in path.read_bytes() for path in root.rglob("*") if path.is_file())
            command("quit")
            process.wait(timeout=8)
            assert process.returncode == 0 and not headers_path.exists()
        finally:
            for connection, response in streams:
                response.close(); connection.close()
            for sock in sockets: sock.close()
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=5)
            if headers_path and headers_path.exists():
                headers_path.unlink()
            diagnostics.seek(0)
            text = diagnostics.read().decode(errors="replace")
            assert not any(marker in text for marker in ("AddressSanitizer", "LeakSanitizer", "runtime error:")), text
print("Observer auth/parser, committed replay/snapshot, bounded ranges, slow clients, caps and epoch rotation pass (CPU fixtures).")
