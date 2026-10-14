# SPDX-License-Identifier: MIT
"""The two core clients resolve one opt-in profile without loading a model."""
import json
import http.client
import pathlib
import socket
import subprocess
import sys
import tempfile
import time


def run(binary, *args):
    return subprocess.run([binary, *args], text=True, capture_output=True,
                          timeout=5, check=False)


def resolved(binary, args):
    result = run(binary, *args)
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return json.loads(result.stdout)


def private_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def serve_profile(server, root):
    api, management = private_port(), private_port()
    while api == management:
        management = private_port()
    child = subprocess.Popen(
        [server, "--config-dir", str(root), "--model", ":fixture:",
         "--host", "127.0.0.1", "--port", str(api),
         "--management-host", "127.0.0.1", "--management-port", str(management)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise AssertionError(child.stderr.read())
            try:
                conn = http.client.HTTPConnection("127.0.0.1", api, timeout=1)
                conn.request("GET", "/v1/models")
                response = conn.getresponse()
                body = json.loads(response.read())
                conn.close()
                if response.status == 200 and body["data"]:
                    assert body["data"][0]["id"] == "demo", body
                    return
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.02)
        raise AssertionError("profile-backed synthetic server did not become ready")
    finally:
        child.terminate()
        try:
            child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate(timeout=5)


def main(bench, server):
    with tempfile.TemporaryDirectory(prefix="lie-config-frontends-") as temp:
        root = pathlib.Path(temp)
        (root / "profiles").mkdir()
        (root / "model.gguf").write_bytes(b"CPU fixture, not model weights")
        (root / "override.gguf").write_bytes(b"CPU fixture, not model weights")
        (root / "config.yaml").write_text(
            "version: 1\nprofiles:\n  directory: profiles\n  default: demo\n",
            encoding="utf-8")
        (root / "profiles" / "demo.yaml").write_text(
            "version: 1\nid: demo\nmodel:\n  path: model.gguf\n"
            "  context: 4096\nprefill:\n  chunk_tokens: 1024\n"
            "  capacity_tokens: 2048\nserving:\n  max_active: 2\n"
            "kv_cache:\n  ram_mb: 8\ngeneration:\n"
            "  max_output_tokens: 64\n  thinking: off\n",
            encoding="utf-8")
        common = ["--config-dir", str(root), "--profile", "demo", "--config-check"]
        initial_bench = resolved(bench, ["--suite", "core", *common])
        initial_server = resolved(server, common)
        assert initial_bench == initial_server, (initial_bench, initial_server)
        assert initial_bench["model_path"] == str(root / "model.gguf")
        assert initial_bench["context"] == 4096
        assert initial_bench["prefill_capacity_tokens"] == 2048

        override = str(root / "override.gguf")
        next_bench = resolved(bench, ["--suite", "core", *common,
                                      "--model", override, "--context", "8192",
                                      "--prefill-chunk", "512", "--users", "3",
                                      "--tg", "96"])
        next_server = resolved(server, [*common, "--model", override,
                                        "--context", "8192", "--prefill-chunk", "512",
                                        "--max-active", "3", "--max-output-tokens", "96"])
        assert next_bench == next_server, (next_bench, next_server)
        assert next_bench["model_path"] == override
        assert next_bench["context"] == 8192
        assert next_bench["max_output_tokens"] == 96

        tokens = root / "tokens.json"
        tokens.write_text("[0,1,2,3]", encoding="utf-8")
        output = root / "synthetic.jsonl"
        sample = run(bench, "--suite", "core", "--config-dir", str(root),
                     "--model", ":fixture:", "--tokens-file", str(tokens),
                     "--output", str(output), "--warmups", "0",
                     "--repetitions", "1", "--timeout-ms", "30000")
        assert sample.returncode == 0, sample.stderr
        events = [json.loads(line) for line in output.read_text().splitlines()]
        assert events[0]["model_profile"] == "demo"
        assert events[0]["prefill_chunk"] == 1024
        assert events[-1] == {"event": "complete", "exit_code": 0}
        serve_profile(server, root)

        for binary, base in ((bench, ["--suite", "core"]), (server, [])):
            assert run(binary, *base, "--config-check").returncode == 2
            bad = run(binary, *base, "--profile", "demo", "--config-check")
            assert bad.returncode == 2 and "requires --config-dir" in bad.stderr
            duplicate = run(binary, *base, *common, "--profile", "demo")
            assert duplicate.returncode == 2 and "only once" in duplicate.stderr
            assert run(binary, *base, "--build-info", "--config-dir",
                       str(root / "absent")).returncode == 0
    print("shared bench/server profile resolution passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
