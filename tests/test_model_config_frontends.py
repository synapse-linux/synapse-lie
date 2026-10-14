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


def serve_profile(server, root, chat_request, expected_status=200):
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
                    conn = http.client.HTTPConnection("127.0.0.1", api, timeout=5)
                    conn.request("POST", "/v1/chat/completions",
                                 json.dumps(chat_request).encode(),
                                 {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    body = json.loads(response.read())
                    conn.close()
                    assert response.status == expected_status, body
                    return body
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

        # Zero means the provider's MTP draft default in both core clients.
        predictor = str(root / "model.gguf")
        for spelling, expected in (("0", 0), ("00", 0), ("+0", 0), ("3", 3)):
            common_mtp = [*common, "--model-mtp", predictor,
                          "--mtp-draft-tokens", spelling]
            from_bench = resolved(bench, ["--suite", "core", *common_mtp])
            from_server = resolved(server, common_mtp)
            assert from_bench == from_server
            assert from_server["mtp_draft_tokens"] == expected
            assert from_server["mtp_path"] == predictor
        for spelling in ("-0", "999999"):
            common_bad = [*common, "--model-mtp", predictor,
                          "--mtp-draft-tokens", spelling]
            assert run(bench, "--suite", "core", *common_bad).returncode == 2
            assert run(server, *common_bad).returncode == 2

        for spelling in ("0", "00", "+0"):
            disabled = [*common, "--kv-cache-ram-mb", spelling]
            from_bench = resolved(bench, ["--suite", "core", *disabled])
            from_server = resolved(server, disabled)
            assert from_bench == from_server
            assert from_server["prefix_cache_bytes"] == 0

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
        chat_request = {"model": "demo", "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "one two three"}],
            "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}}
        chat_file = root / "chat.json"
        chat_file.write_text(json.dumps(chat_request), encoding="utf-8")
        chat_output = root / "chat.jsonl"
        chat_sample = run(bench, "--suite", "core", "--config-dir", str(root),
                          "--model", ":fixture:", "--chat-file", str(chat_file),
                          "--output", str(chat_output), "--repetitions", "1",
                          "--warmups", "0")
        assert chat_sample.returncode == 0, chat_sample.stderr
        chat_events = [json.loads(line) for line in chat_output.read_text().splitlines()]
        chat_input = next(row for row in chat_events if row["event"] == "input")
        chat_job = next(row for row in chat_events if row["event"] == "job")
        served = serve_profile(server, root, chat_request)
        assert chat_events[0]["input_kind"] == "chat-messages"
        assert served["usage"]["prompt_tokens"] == chat_input["prompt_tokens"], (served["usage"], chat_input)
        assert served["usage"]["completion_tokens"] == chat_job["output_tokens"]
        assert served["choices"][0]["finish_reason"] == chat_job["finish"]

        # n=2 must use the server's single-request choices admission, not two
        # unrelated bench submissions that happen to share a prompt.
        chat_request["n"] = 2
        chat_file.write_text(json.dumps(chat_request), encoding="utf-8")
        chat_output.unlink()
        choices_sample = run(bench, "--suite", "core", "--config-dir", str(root),
                             "--model", ":fixture:", "--chat-file", str(chat_file),
                             "--output", str(chat_output), "--repetitions", "1",
                             "--warmups", "0")
        assert choices_sample.returncode == 0, choices_sample.stderr
        choice_events = [json.loads(line) for line in chat_output.read_text().splitlines()]
        choice_jobs = [row for row in choice_events if row["event"] == "job"]
        served_choices = serve_profile(server, root, chat_request)
        assert choice_events[0]["cohort_kind"] == "chat-choices"
        assert len(choice_jobs) == len(served_choices["choices"]) == 2
        assert [row["user"] for row in choice_jobs] == [0, 1]
        assert [row["finish"] for row in choice_jobs] == [row["finish_reason"] for row in served_choices["choices"]]
        assert sum(row["output_tokens"] for row in choice_jobs) == served_choices["usage"]["completion_tokens"]

        chat_output.unlink()
        over_budget = chat_request | {"n": 1, "max_tokens": 65}
        chat_file.write_text(json.dumps(over_budget), encoding="utf-8")
        bench_rejected = run(bench, "--suite", "core", "--config-dir", str(root),
                             "--model", ":fixture:", "--chat-file", str(chat_file),
                             "--output", str(chat_output), "--repetitions", "1",
                             "--warmups", "0")
        assert bench_rejected.returncode == 2, bench_rejected.stderr
        assert not chat_output.exists()
        served_rejection = serve_profile(server, root, over_budget, expected_status=400)
        assert served_rejection["error"]["code"] == "max_output_tokens_exceeds_policy"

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
