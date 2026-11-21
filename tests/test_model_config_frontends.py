# SPDX-License-Identifier: MIT
"""Shared profile and physical-request contracts through CPU-only synthetic clients."""
import json
import http.client
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
from test_tools_http import TOOLS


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


def serve_profile(server, root, chat_request, expected_status=200, bench_events=None,
                  extra=()):
    api, management = private_port(), private_port()
    while api == management:
        management = private_port()
    witness_dir = pathlib.Path(tempfile.mkdtemp(prefix="request-witness-", dir=root))
    child = subprocess.Popen(
        [server, "--config-dir", str(root), "--model", ":fixture:",
         "--host", "127.0.0.1", "--port", str(api),
         "--management-host", "127.0.0.1", "--management-port", str(management),
         "--debug-request-dir", str(witness_dir), *extra],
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
                    break
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.02)
        else:
            raise AssertionError("profile-backed synthetic server did not become ready")
        conn = http.client.HTTPConnection("127.0.0.1", api, timeout=5)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps(chat_request).encode(),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            body = json.loads(response.read())
            assert response.status == expected_status, body
        finally:
            conn.close()
        if bench_events is not None:
            prompt = next(row for row in bench_events if row["event"] == "input")
            jobs = [row for row in bench_events if row["event"] == "job"]
            for job in jobs:
                prefix = witness_dir / (body["id"] + "." + str(job["user"]))
                witness = None
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    try:
                        witness = json.loads(pathlib.Path(str(prefix) + ".witness.json").read_text())
                        break
                    except (OSError, ValueError):
                        time.sleep(.01)
                assert witness and witness["retired"] and witness["physical_ids_complete"], witness
                for suffix, expected in (("prompt", prompt["physical_ids"]),
                                         ("output", job["output_ids"])):
                    actual = json.loads(pathlib.Path(str(prefix) + "." + suffix + ".json").read_text())
                    assert actual == expected, (suffix, actual, expected)
                for field in ("prompt_tokens", "output_tokens", "cached_tokens",
                              "prefill_tokens", "prefill_calls"):
                    assert witness[field] == job[field], (field, witness, job)
                assert witness["finish"] == {"stop": 1, "length": 2}[job["finish"]]
        return body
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
            "kv_cache:\n  live_sessions: true\n  ram_mb: 8\ngeneration:\n"
            "  max_output_tokens: 64\n  thinking: off\n",
            encoding="utf-8")
        common = ["--config-dir", str(root), "--profile", "demo", "--config-check"]
        initial_bench = resolved(bench, ["--suite", "core", *common])
        initial_server = resolved(server, common)
        assert initial_bench == initial_server, (initial_bench, initial_server)
        assert initial_bench["model_path"] == str(root / "model.gguf")
        assert initial_bench["context"] == 4096
        assert initial_bench["prefill_capacity_tokens"] == 2048
        assert initial_bench["live_session_cache"] is True
        assert initial_bench["preserve_thinking"] is True
        assert initial_bench["require_reasoning_answer"] is False
        assert initial_bench["close_repeated_reasoning_object"] is False
        assert initial_bench["require_reasoning_object"] is False
        assert initial_bench["reasoning_answer_reserve"] == 0

        for binary, base in ((bench, ["--suite", "core"]), (server, [])):
            unlimited = resolved(binary, [*base, *common, "--thinking", "on",
                                          "--reasoning-budget", "0"])
            assert unlimited["thinking_mode"] == 2 and unlimited["reasoning_budget"] == 0
            for key, value in (("--reasoning-budget", "-1"), ("--reasoning-budget", "1048577"),
                               ("--thinking", "sometimes")):
                assert run(binary, *base, *common, key, value).returncode == 2

        # YAML and both CLIs must preserve the zero thresholds already accepted
        # by the core, including disabled alignment and continued capture.
        (root / "profiles" / "zero.yaml").write_text(
            "version: 1\nid: zero\nmodel:\n  path: model.gguf\n"
            "kv_cache:\n  policy:\n    enabled: true\n"
            "    text_prefix: false\n    capture_finish: false\n"
            "    min_tokens: 0\n    cold_max_tokens: 0\n"
            "    continued_interval_tokens: 0\n"
            "    boundary_trim_tokens: 0\n    boundary_align_tokens: 0\n",
            encoding="utf-8")
        zero_args = ["--config-dir", str(root), "--profile", "zero",
                     "--config-check"]
        zero_bench = resolved(bench, ["--suite", "core", *zero_args])
        zero_server = resolved(server, zero_args)
        assert zero_bench == zero_server, (zero_bench, zero_server)
        cache_thresholds = ("min_tokens", "cold_max_tokens",
                            "continued_interval_tokens", "boundary_trim_tokens",
                            "boundary_align_tokens")
        for field in cache_thresholds:
            assert zero_server["cache_" + field] == 0, (field, zero_server)
        assert zero_server["cache_enabled"] is True
        assert zero_server["cache_text_prefix"] is False
        assert zero_server["cache_capture_finish"] is False
        # No generation limit in this profile: input kind must not change it.
        # config-check does not open the named Chat input or run a model.
        chat_policy = resolved(bench, ["--suite", "core", *zero_args,
                                       "--chat-file", str(root / "unopened.json")])
        assert chat_policy == zero_server, (chat_policy, zero_server)
        cli_zero = ["--kv-cache-policy", "ds4", "--kv-cache-text-prefix", "off",
                    "--kv-cache-capture-finish", "off"]
        for field in cache_thresholds:
            cli_zero.extend(["--kv-cache-" + field.replace("_", "-"), "0"])
        from_cli = resolved(bench, ["--suite", "core", *common, *cli_zero])
        assert from_cli == resolved(server, [*common, *cli_zero])
        for field in cache_thresholds:
            assert from_cli["cache_" + field] == zero_server["cache_" + field]
        for invalid in ("-1", "4294967296"):
            (root / "profiles" / "invalid.yaml").write_text(
                "version: 1\nid: invalid\nmodel:\n  path: model.gguf\n"
                "kv_cache:\n  policy:\n    min_tokens: " + invalid + "\n",
                encoding="utf-8")
            args = ["--config-dir", str(root), "--profile", "invalid", "--config-check"]
            assert run(bench, "--suite", "core", *args).returncode == 2
            assert run(server, *args).returncode == 2

        # Zero means the provider's MTP draft default in both core clients.
        predictor = str(root / "model.gguf")
        embedded_bench = resolved(bench, ["--suite", "core", *common, "--mtp"])
        embedded_server = resolved(server, [*common, "--mtp"])
        assert embedded_bench == embedded_server
        assert embedded_server["mtp_path"] == predictor
        assert embedded_server["mtp_draft_tokens"] == 0
        (root / "profiles" / "embedded.yaml").write_text(
            "version: 1\nid: embedded\nmodel:\n  path: model.gguf\n"
            "mtp:\n  enabled: true\n",
            encoding="utf-8")
        embedded_args = ["--config-dir", str(root), "--profile", "embedded",
                         "--config-check"]
        configured_bench = resolved(bench, ["--suite", "core", *embedded_args])
        configured_server = resolved(server, embedded_args)
        assert configured_bench == configured_server
        assert configured_server["mtp_path"] == predictor
        assert configured_server["mtp_draft_tokens"] == 0
        (root / "predictor.gguf").write_bytes(b"fixture")
        (root / "profiles" / "sidecar.yaml").write_text(
            "version: 1\nid: sidecar\nmodel:\n  path: model.gguf\n"
            "mtp:\n  enabled: true\n  path: predictor.gguf\n",
            encoding="utf-8")
        sidecar_args = ["--config-dir", str(root), "--profile", "sidecar",
                        "--config-check", "--mtp"]
        from_bench = resolved(bench, ["--suite", "core", *sidecar_args])
        from_server = resolved(server, sidecar_args)
        assert from_bench == from_server
        assert from_server["mtp_path"] == str(root / "predictor.gguf")
        assert from_server["mtp_draft_tokens"] == 0
        for old in ("--model-mtp", "--mtp-draft-tokens"):
            assert run(bench, "--suite", "core", *common, old, predictor).returncode == 2
            assert run(server, *common, old, predictor).returncode == 2

        for spelling in ("0", "00", "+0"):
            disabled = [*common, "--kv-cache-ram-mb", spelling]
            from_bench = resolved(bench, ["--suite", "core", *disabled])
            from_server = resolved(server, disabled)
            assert from_bench == from_server
            assert from_server["prefix_cache_bytes"] == 0
            assert from_server["live_session_cache"] is True

        automatic=[*common,"--kv-cache-ram-mb","auto"]
        from_bench=resolved(bench,["--suite","core",*automatic])
        from_server=resolved(server,automatic)
        assert from_bench==from_server
        assert from_server["cache_budget_mode"]=="auto"
        assert from_server["prefix_cache_bytes"] is None
        for invalid in ("-1","AUTO","1.5","1048577"):
            assert run(bench,"--suite","core",*common,"--kv-cache-ram-mb",invalid).returncode==2
            assert run(server,*common,"--kv-cache-ram-mb",invalid).returncode==2

        disabled_live = [*common, "--kv-live-session-cache", "off"]
        from_bench = resolved(bench, ["--suite", "core", *disabled_live])
        from_server = resolved(server, disabled_live)
        assert from_bench == from_server
        assert from_server["live_session_cache"] is False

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
        served = serve_profile(server, root, chat_request, bench_events=chat_events)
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
        served_choices = serve_profile(server, root, chat_request, bench_events=choice_events)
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

        # Match the same physical request through both clients, including the
        # shared tool-history, reasoning and decoded-image mappings. These are
        # synthetic provider contracts, not original-model feature evidence.
        tool_history = {"model": "demo", "tools": TOOLS, "max_tokens": 64,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": "TOOL"},
                            {"role": "assistant", "content": "Reading.\n", "tool_calls": [
                                {"id": "call_read", "type": "function", "function": {
                                    "name": "read", "arguments": '{"path":"  caffè 🙂.txt  "}'}}]},
                            {"role": "tool", "tool_call_id": "call_read", "content": "TOOL-RESULT"}]}
        reasoning = {"model": "demo", "max_tokens": 64,
                     "messages": [{"role": "user", "content": "REASONING"}],
                     "chat_template_kwargs": {"enable_thinking": True}}
        thinking_tools = {**tool_history, "chat_template_kwargs": {"enable_thinking": True}}
        image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGMQUDAAAACkAGE0Zn1yAAAAAElFTkSuQmCC"
        vision = {"model": "demo", "max_tokens": 16, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": image_url}}]}]}
        for name, request, extra in (("tool-history", tool_history, []),
                                     ("tools-opt-in", tool_history, ["--require-reasoning-answer"]),
                                     ("off-opt-in", {**chat_request, "n": 1}, ["--require-reasoning-answer"]),
                                     ("length-opt-in", {**reasoning, "max_tokens": 2}, ["--require-reasoning-answer"]),
                                     ("reasoning", reasoning, []),
                                     ("plain-answer", reasoning, ["--require-reasoning-answer"]),
                                     ("object-answer", reasoning, ["--require-reasoning-object"]),
                                     ("bounded-object-answer", reasoning,
                                      ["--thinking", "on", "--reasoning-effort", "medium",
                                       "--reasoning-budget", "32", "--require-reasoning-object"]),
                                     ("object-tools", tool_history, ["--require-reasoning-object"]),
                                     ("object-off", {**chat_request, "n": 1}, ["--require-reasoning-object"]),
                                     ("object-explicit", {**reasoning, "response_format": {"type": "json_object"}},
                                      ["--require-reasoning-object"]),
                                     ("draft-answer", reasoning, ["--close-repeated-reasoning-object"]),
                                     ("thinking-tools", thinking_tools, []),
                                     ("draft-tools", thinking_tools, ["--close-repeated-reasoning-object"]),
                                     ("draft-off", {**chat_request, "n": 1}, ["--close-repeated-reasoning-object"]),
                                     ("draft-explicit", {**reasoning, "response_format": {"type": "json_object"}},
                                      ["--close-repeated-reasoning-object"]),
                                     ("vision", vision, ["--model-vision", ":vision-a:"])):
            source, output = root / (name + ".json"), root / (name + ".jsonl")
            source.write_text(json.dumps(request), encoding="utf-8")
            sample = run(bench, "--suite", "core", "--config-dir", str(root),
                         "--model", ":fixture:", "--chat-file", str(source),
                         "--output", str(output), "--repetitions", "1",
                         "--warmups", "0", *extra)
            assert sample.returncode == 0, (name, sample.stderr)
            events = [json.loads(line) for line in output.read_text().splitlines()]
            body = serve_profile(server, root, request, bench_events=events, extra=extra)
            message = body["choices"][0]["message"]
            assert events[0]["require_reasoning_answer"] is ("--require-reasoning-answer" in extra)
            assert events[0]["require_reasoning_object"] is ("--require-reasoning-object" in extra)
            assert events[0]["close_repeated_reasoning_object"] is ("--close-repeated-reasoning-object" in extra)
            if name in ("tool-history", "tools-opt-in", "object-tools"):
                assert message["content"] == "Tool result received.", message
            elif name == "thinking-tools":
                thinking_tool_output = next(row["output_ids"] for row in events if row["event"] == "job")
            elif name == "draft-tools":
                assert next(row["output_ids"] for row in events if row["event"] == "job") == thinking_tool_output
            elif name == "reasoning":
                assert message["reasoning_content"], message
            elif name in ("off-opt-in", "object-off", "draft-off"):
                assert body["choices"][0]["message"] == served["choices"][0]["message"], message
            elif name == "length-opt-in":
                assert body["choices"][0]["finish_reason"] == "length" and not message.get("content"), body
            elif name in ("object-answer", "bounded-object-answer", "draft-answer"):
                assert message["reasoning_content"] == "Check." and message["content"] == "Result: {}", message
                if name == "bounded-object-answer":
                    assert events[0]["reasoning_effort"] == 3 and events[0]["reasoning_budget_tokens"] == 32
            elif name in ("object-explicit", "draft-explicit"):
                assert json.loads(message["content"]) == {"ok": True}, message
            elif name == "plain-answer":
                assert message["reasoning_content"] == "Check." and message["content"] == "Free text.", message
            else:
                assert events[0]["input_kind"] == "chat-messages-with-image"
                assert events[0]["image_inputs"][0]["text_offset"] == 4

        invalid_history = root / "profiles" / "invalid.yaml"
        invalid_history.write_text("version: 1\nid: invalid\nmodel:\n  path: model.gguf\n"
                                   "generation:\n  preserve_thinking: sometimes\n")
        args = ["--config-dir", str(root), "--profile", "invalid", "--config-check"]
        for binary, base in ((bench, ["--suite", "core"]), (server, [])):
            bad = run(binary, *base, *args)
            assert bad.returncode == 2 and "preserve_thinking" in bad.stderr, bad.stderr

        profile = root / "profiles" / "demo.yaml"
        effort_file = root / "profiles" / "effort.yaml"
        effort_base = "version: 1\nid: effort\nmodel:\n  path: model.gguf\ngeneration:\n"
        effort_args = ["--config-dir", str(root), "--profile", "effort", "--config-check"]
        effort_file.write_text(effort_base + "  require_reasoning_answer: true\n")
        for binary, base in ((bench, ["--suite", "core"]), (server, [])):
            assert resolved(binary, [*base, *effort_args])["require_reasoning_answer"] is True
        effort_file.write_text(effort_base + "  require_reasoning_object: true\n")
        for binary, base in ((bench, ["--suite", "core"]), (server, [])):
            assert resolved(binary, [*base, *effort_args])["require_reasoning_object"] is True
        for setting in ("true", "false"):
            effort_file.write_text(effort_base + f"  close_repeated_reasoning_object: {setting}\n")
            for binary, base in ((bench, ["--suite", "core"]), (server, [])):
                assert resolved(binary, [*base, *effort_args])["close_repeated_reasoning_object"] == (setting == "true")
                assert resolved(binary, [*base, *effort_args, "--close-repeated-reasoning-object"])["close_repeated_reasoning_object"] is True
        for field in ("recover_reasoning_draft_eos", "recover_reasoning_eos"):
            for setting in ("true", "false"):
                effort_file.write_text(effort_base + f"  {field}: {setting}\n")
                for binary, base in ((bench, ["--suite", "core"]), (server, [])):
                    assert resolved(binary, [*base, *effort_args])[field] == (setting == "true")
                    flag = "--" + field.replace("_", "-")
                    assert resolved(binary, [*base, *effort_args, flag])[field] is True
        effort_file.write_text(effort_base + "  reasoning_answer_reserve: 512\n")
        for binary, base in ((bench, ["--suite", "core"]), (server, [])):
            assert resolved(binary, [*base, *effort_args])["reasoning_answer_reserve"] == 512
            assert resolved(binary, [*base, *effort_args, "--reasoning-answer-reserve", "0"])["reasoning_answer_reserve"] == 0
            assert run(binary, *base, *effort_args, "--reasoning-answer-reserve", "-1").returncode == 2
        for level, name in enumerate(("none", "minimal", "low", "medium", "high", "xhigh")):
            effort_file.write_text(effort_base + f"  reasoning_effort: {name}\n")
            for binary, base in ((bench, ["--suite", "core"]), (server, [])):
                actual = resolved(binary, [*base, *effort_args])
                assert (actual["thinking_mode"], actual["reasoning_effort"]) == (2 if level else 1, level)
                override = "none" if level else "medium"
                cli = resolved(binary, [*base, *effort_args, "--reasoning-effort", override])
                assert (cli["thinking_mode"], cli["reasoning_effort"]) == ((1, 0) if level else (2, 3))
        for fields in ("  reasoning_effort: unknown\n", "  thinking: off\n  reasoning_effort: medium\n",
                       "  reasoning_effort: none\n  thinking: on\n"):
            effort_file.write_text(effort_base + fields)
            for binary, base in ((bench, ["--suite", "core"]), (server, [])):
                bad = run(binary, *base, *effort_args)
                assert bad.returncode == 2 and "reasoning_effort" in bad.stderr, bad.stderr
        profile.write_text(profile.read_text().replace("thinking: off", "thinking: on")
                           + "  preserve_thinking: false\n  reasoning_budget: 32\n  reasoning_effort: medium\n")
        assert resolved(server, common)["preserve_thinking"] is False
        history = [{"role": "system", "content": "REASONING-HISTORY-FIXTURE"},
                   {"role": "user", "content": "start"},
                   {"role": "assistant", "content": "answer", "reasoning_content": "prior"},
                   {"role": "user", "content": "continue"}]
        for name, overrides, cli, preserve, effort, budget in (
                ("inherit", {}, [], False, 3, 32),
                ("cli", {}, ["--reasoning-effort", "low"], False, 2, 32),
                ("effort", {"reasoning_effort": "high"}, ["--reasoning-effort", "low"], False, 4, 32),
                ("preserve", {"chat_template_kwargs": {"preserve_thinking": True}}, [], True, 3, 32),
                ("discard", {"chat_template_kwargs": {"preserve_thinking": False},
                             "reasoning_budget": 0}, [], False, 3, 0)):
            request = {"model": "demo", "max_tokens": 64, "messages": history, **overrides}
            source = root / "history.json"
            output = root / ("history-" + name + ".jsonl")
            source.write_text(json.dumps(request))
            sample = run(bench, "--suite", "core", "--config-dir", str(root),
                         "--model", ":fixture:", "--chat-file", str(source),
                         "--output", str(output), "--repetitions", "1", "--warmups", "0", *cli)
            assert sample.returncode == 0, (name, sample.stderr)
            events = [json.loads(line) for line in output.read_text().splitlines()]
            identity = events[0]
            assert identity["reasoning_discard_history"] is (not preserve), identity
            assert identity["reasoning_mode"] == "on" and identity["reasoning_effort"] == effort, identity
            assert identity["reasoning_budget_tokens"] == budget, identity
            prompt = next(row["physical_ids"] for row in events if row["event"] == "input")
            assert prompt == [0, 10, 10, 10] + ([128 + b for b in b"prior"] if preserve else [])
            serve_profile(server, root, request, bench_events=events, extra=cli)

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
