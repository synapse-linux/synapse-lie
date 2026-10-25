# SPDX-License-Identifier: MIT
"""Owned ephemeral loopback oracle. No model or external server is used."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import sys
import threading


def event(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def encode(value):
    return b"data: " + json.dumps(value, separators=(",", ":")).encode() + b"\r\n\r\n"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["stream"] is True
        assert self.headers["Authorization"] == "Bearer fixture-secret"
        mode = self.path[1:]
        if mode == "http-error":
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()
        data = b"\xef\xbb\xbf:keepalive\r\n\r\n"
        data += encode(event({"content": "hello ", "reasoning_content": "plan"}))
        data += encode(event({"content": "world", "tool_calls": [{
            "index": 0, "id": "call_1", "type": "function", "function": {
                "name": "read_file", "arguments": '{"path":'}}]}))
        data += encode(event({"tool_calls": [{"index": 0, "function": {
            "arguments": '"x.c"}' if mode != "bad-arguments" else '"x.c"'}}]}))
        if mode == "malformed":
            data += b"data: {broken\r\n\r\n"
        elif mode == "duplicate":
            data += b'data: {"choices":[],"choices":[]}\r\n\r\n'
        elif mode == "truncated":
            data += b'data: {"cho'
        elif mode != "no-finish":
            data += encode(event({}, "tool_calls"))
            data += encode({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 5}})
            data += b"data: [DONE]\r\n\r\n"
        try:
            # Splits between CR/LF, UTF-8 BOM bytes, JSON escape characters
            # and arguments. A single network read may coalesce any writes.
            for offset in range(0, len(data), 7):
                self.wfile.write(data[offset:offset + 7])
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    for mode in ("valid", "bad-arguments", "malformed", "duplicate", "truncated", "no-finish", "http-error", "cancel"):
        subprocess.run([sys.argv[1], f"http://127.0.0.1:{server.server_port}/{mode}", mode], check=True, timeout=25)
finally:
    server.shutdown()
    server.server_close()
    thread.join()
print("HTTP fixtures passed: fragmentation, invalid turns, cancellation, auth and lifetime.")
