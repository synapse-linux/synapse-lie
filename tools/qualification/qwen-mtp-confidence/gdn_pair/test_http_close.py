# SPDX-License-Identifier: MIT
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest

from http_cases import disconnect_stream


class Loopback(unittest.TestCase):
    def test_stream_closes_at_eight_without_server_eof(self):
        class CloseAfterResponse(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.connection.settimeout(3)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response_only(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                frame = b'data: {"id":"probe","choices":[{"delta":{"content":"echo"}}]}\n\n'
                self.wfile.write(frame * 8)
                self.server.client_eof = self.rfile.read(1) == b""

        with HTTPServer(("127.0.0.1", 0), CloseAfterResponse) as server, ThreadPoolExecutor(1) as pool:
            server.timeout = 3
            worker = pool.submit(server.handle_request)
            reply = disconnect_stream(*server.server_address, "test", "echo")
            worker.result(timeout=5)
            self.assertTrue(server.client_eof)
            self.assertEqual(len(reply["frames"]), 8)
            self.assertLessEqual(reply["sent_ns"], reply["closed_ns"])


if __name__ == "__main__":
    unittest.main()
