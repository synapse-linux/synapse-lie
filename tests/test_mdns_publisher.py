#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Adapted from publisher b748950f: fake SDK, loopback-only bind, no LAN claim."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def port6():
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind(("::1", 0))
        return sock.getsockname()[1]


def port4():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def api_management_ports():
    while True:
        api, management = port6(), port4()
        if api != management:
            return api, management


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


def get(port, path, method="GET", ipv6=False):
    conn = http.client.HTTPConnection("::1" if ipv6 else "127.0.0.1", port, timeout=2)
    try:
        conn.request(method, path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def wait_for(predicate, path, process=None, timeout=6):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate(lines(path)):
            return lines(path)
        if process is not None and process.poll() is not None:
            raise AssertionError(f"server exited {process.returncode}: {path.read_text() if path.exists() else ''}")
        time.sleep(0.02)
    raise TimeoutError(path.read_text() if path.exists() else "expected event absent")


def launch(binary, directory, api, management, extra=(), **environment):
    marker = directory / f"marker-{api}.log"
    log_path = directory / f"server-{api}.log"
    log = log_path.open("wb")
    env = os.environ.copy()
    env.update({"LIE_TEST_MDNS_MARKER": str(marker), **environment})
    process = subprocess.Popen(
        [binary, "--host", "::", "--port", str(api), "--management-port",
         str(management), *extra], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_for(lambda xs: any(x.startswith("API http://") for x in xs),
                 log_path, process)
    except BaseException:
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=6)
        log.close()
        raise
    return process, marker, log


def stop(process, marker, log):
    if process.poll() is None:
        process.terminate()
    process.wait(timeout=6)
    log.close()
    assert process.returncode == 0, f"server shutdown rc={process.returncode}"
    assert lines(marker).count("stop") == 1, "publication must be withdrawn exactly once"

def probe_with_agent(api, ready):
    if len(sys.argv) < 3:
        return
    # Actual C consumer/probe, controlled SDK observation of the owned IPv6 server.
    # No Avahi interoperability is implied by substituting either SDK boundary.
    with tempfile.TemporaryDirectory(prefix="lie-publisher-agent-probe-") as temporary:
        environment = dict(os.environ, LIE_DISCOVERY_FIXTURE_PORT=str(api),
                           LIE_DISCOVERY_FIXTURE_IPV6="1",
                           LIE_API_KEY="DO_NOT_SEND_DISCOVERY_CREDENTIAL")
        command = [sys.argv[2], "discover", "--jsonl", "--window-ms", "1",
                   "--state-dir", str(Path(temporary) / "no-state")]
        listing = subprocess.run(command, env=environment, capture_output=True,
                                 text=True, timeout=5)
        assert listing.returncode == 0, listing.stderr
        peer = json.loads(listing.stdout)["peers"][0]
        result = subprocess.run([*command, "--peer", peer["id"][:12]],
                                env=environment, capture_output=True, text=True, timeout=5)
        assert result.returncode == 0, result.stderr
        selected = json.loads(result.stdout)["selected"]
        assert selected["ready"] is ready and selected["model_catalog_valid"], selected
        assert selected["base_url"] == f"http://[::1]:{api}", selected
        assert not selected["identity_verified"] and not selected["inference_qualified"]
        assert not selected["credentials_sent"]
        assert bool(selected["models"]) is ready, selected
        assert not (Path(temporary) / "no-state").exists()


def main():
    binary = sys.argv[1]
    undefined = subprocess.check_output(["nm", "-u", binary], text=True)
    assert "synapse_mdns_browse" not in undefined, "LIE must not browse services"
    with tempfile.TemporaryDirectory(prefix="lie-mdns-publisher-NOT-DISCOVERY-") as tmp:
        root = Path(tmp)

        # No default advertisement; ordinary loopback startup remains independent.
        api, management = api_management_ports()
        marker = root / "not-published.log"
        log = (root / "not-published.server.log").open("wb")
        p = subprocess.Popen([binary, "--port", str(api),
                              "--management-port", str(management)],
                             stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, "LIE_TEST_MDNS_MARKER": str(marker)})
        try:
            wait_for(lambda xs: any(x.startswith("API http://") for x in xs),
                     root / "not-published.server.log", p)
            assert not marker.exists(), "mDNS is opt-in, never an implicit management/API publisher"
            status, body = get(api, "/health/ready")
            assert status == 503 and b'"OUT_OF_SERVICE"' in body, "listener response and model readiness are distinct"
            assert get(api, "/health/ready", method="POST")[0] == 405
            assert get(api, "/health/ready?x=1")[0] == 400
        finally:
            if p.poll() is None: p.terminate()
            p.wait(timeout=6); log.close()
            assert p.returncode == 0

        # Opt-in publication is called only after the API socket is listening.
        api, management = api_management_ports()
        p, marker, log = launch(binary, root, api, management,
                                ("--advertise-api", "--service-instance", "LIE-Test-API"))
        try:
            records = wait_for(lambda xs: any(x.startswith("start ") for x in xs), marker, p)
            start = next(x for x in records if x.startswith("start "))
            for fragment in ("listener=true", "type=_synapse-lie._tcp",
                             "instance=LIE-Test-API", f"port={api}",
                             "wait=2000", "recover=true", "committed=true",
                             "txt0=api=1", "txt1=protocol=http"):
                assert fragment in start, (fragment, start)
            assert str(management) not in start, "management listener must never be published"
            # mDNS group commit is not model readiness. The API responds through
            # the independent management endpoint with its own readiness result.
            status, body = get(management, "/actuator/health/readiness")
            assert status == 503 and b'"OUT_OF_SERVICE"' in body
            status, body = get(api, "/health/ready", ipv6=True)
            assert status == 503 and b'"OUT_OF_SERVICE"' in body
            status, _ = get(api, "/actuator/health/readiness", ipv6=True)
            assert status == 404, "management remains private and unadvertised"
            probe_with_agent(api, False)
        finally:
            stop(p, marker, log)

        # The deterministic host-derived instance remains within one DNS label.
        api, management = api_management_ports()
        p, marker, log = launch(binary, root, api, management, ("--advertise-api",))
        try:
            records = wait_for(lambda xs: any(x.startswith("start ") for x in xs), marker, p)
            start = next(x for x in records if x.startswith("start "))
            instance = start.split(" instance=", 1)[1].split(" ", 1)[0]
            assert instance.startswith("LIE-API-") and len(instance) <= 63, instance
        finally:
            stop(p, marker, log)

        # Collision is explicit, keeps the exact name, and does not silently rename.
        api, management = api_management_ports()
        p, marker, log = launch(binary, root, api, management, ("--advertise-api",),
                                LIE_TEST_MDNS_REASON="name-collision")
        try:
            records = wait_for(lambda xs: any(x.startswith("start ") for x in xs), marker, p)
            start = next(x for x in records if x.startswith("start "))
            assert "committed=false reason=name-collision" in start
            deadline = time.monotonic() + 4
            observed = ""
            while time.monotonic() < deadline:
                observed = (root / f"server-{api}.log").read_text(errors="replace")
                if "committed=false" in observed and "reason=name-collision" in observed:
                    break
                if p.poll() is not None: raise AssertionError("collision must not crash publisher")
                time.sleep(0.02)
            assert "committed=false" in observed and "reason=name-collision" in observed
        finally:
            stop(p, marker, log)

        # The LIE poll loop observes SDK recovery without changing service identity.
        # The library fixture separately verifies its bounded retry cooldown.
        api, management = api_management_ports()
        p, marker, log = launch(
            binary, root, api, management,
            ("--advertise-api", "--service-instance", "LIE-Test-Recovery"),
            LIE_TEST_MDNS_REASON="name-collision",
            LIE_TEST_MDNS_RECOVER_ON_ITERATE="1")
        try:
            log_path = root / f"server-{api}.log"
            records = wait_for(
                lambda xs: any("committed=true retries=1 reason=none" in x for x in xs),
                log_path, p)
            starts = [x for x in lines(marker) if x.startswith("start ")]
            assert len(starts) == 1, starts
            for fragment in ("listener=true", "instance=LIE-Test-Recovery",
                             f"port={api}", "recover=true",
                             "committed=false reason=name-collision"):
                assert fragment in starts[0], (fragment, starts[0])
            assert any("committed=false retries=0 reason=name-collision" in x
                       for x in records), records
            assert any("committed=true retries=1 reason=none" in x
                       for x in records), records
        finally:
            stop(p, marker, log)

        # A publisher failure after a successful listen fails the opt-in startup
        # and closes the API instead of selecting an alternate discovery path.
        api, management = api_management_ports()
        failed_marker = root / "publisher-failure.marker"
        failed = subprocess.run([binary, "--host", "::", "--port", str(api),
                                 "--management-port", str(management), "--advertise-api"],
                                env={**os.environ, "LIE_TEST_MDNS_MARKER": str(failed_marker),
                                     "LIE_TEST_MDNS_FAIL_START": "1"},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=6)
        assert failed.returncode == 1 and "no fallback was selected" in failed.stdout
        assert any("start listener=true" in row and "failure=service-unavailable" in row
                   for row in lines(failed_marker))
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.settimeout(1)
            assert probe.connect_ex(("::1", api)) != 0, "failed publisher startup must close the listener"

        # A failed API bind and an API-only/loopback mismatch must not publish.
        api, management = api_management_ports()
        occupied = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        occupied.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        occupied.bind(("::1", api)); occupied.listen(1)
        failed_marker = root / "bind-failure.marker"
        failed = subprocess.run([binary, "--host", "::", "--port", str(api),
                                 "--management-port", str(management), "--advertise-api"],
                                env={**os.environ, "LIE_TEST_MDNS_MARKER": str(failed_marker)},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=6)
        occupied.close()
        assert failed.returncode != 0 and "Listener startup failed" in failed.stdout
        assert not failed_marker.exists(), "no listening API means no publisher call"
        mismatch = subprocess.run([binary, "--advertise-api"],
                                  env={**os.environ, "LIE_TEST_MDNS_MARKER": str(failed_marker)},
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=6)
        assert mismatch.returncode == 2 and "requires --host ::" in mismatch.stdout
        assert not failed_marker.exists(), "loopback-only endpoint must not be advertised"

        # A dual-stack wildcard overlaps every management address on the same port.
        api, _ = api_management_ports()
        overlap_marker = root / "overlap.marker"
        overlap = subprocess.run([binary, "--host", "::", "--port", str(api),
                                 "--management-host", "::1", "--management-port", str(api),
                                 "--advertise-api"],
                                env={**os.environ, "LIE_TEST_MDNS_MARKER": str(overlap_marker)},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=6)
        assert overlap.returncode == 2 and "Invalid listener configuration" in overlap.stdout
        assert not overlap_marker.exists(), "overlapping dual-stack listeners must fail before bind"
        zero_port = subprocess.run([binary, "--host", "::", "--port", "0",
                                    "--management-port", str(api), "--advertise-api"],
                                   env={**os.environ, "LIE_TEST_MDNS_MARKER": str(overlap_marker)},
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, timeout=6)
        assert zero_port.returncode == 2 and "Invalid listener configuration" in zero_port.stdout
        assert not overlap_marker.exists(), "mDNS must never publish an ephemeral/unknown port"

        # Unsupported runtime API is refused before any socket or publication.
        api, management = api_management_ports()
        failed_marker = root / "major-mismatch.marker"
        mismatch = subprocess.run([binary, "--host", "::", "--port", str(api),
                                   "--management-port", str(management), "--advertise-api"],
                                  env={**os.environ, "LIE_TEST_MDNS_MARKER": str(failed_marker),
                                       "LIE_TEST_MDNS_MAJOR": "2"},
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=6)
        assert mismatch.returncode == 2 and "API major mismatch" in mismatch.stdout
        assert not failed_marker.exists(), "major mismatch must precede bind and publish"

        # The management listener must also succeed before any publication.
        api, management = api_management_ports()
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", management))
            occupied.listen(1)
            marker = root / "management-bind-failure.marker"
            result = subprocess.run(
                [binary, "--host", "::", "--port", str(api),
                 "--management-port", str(management), "--advertise-api"],
                env={**os.environ, "LIE_TEST_MDNS_MARKER": str(marker)},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=6)
            assert result.returncode == 1 and "Listener startup failed" in result.stdout
            assert not marker.exists()

        # Each startup failure retires an acquired SDK handle exactly once.
        for fault, value, expected in [
            ("LIE_TEST_MDNS_START_HANDLE_FAILURE", "1", "no fallback"),
            ("LIE_TEST_MDNS_FAIL_STATE", "start", "state unavailable"),
            ("LIE_TEST_MDNS_FAIL_TIMER_INIT", "1", "timer initialization failed"),
            ("LIE_TEST_MDNS_FAIL_TIMER_START", "1", "no fallback"),
            ("LIE_TEST_WORKER_POLL_START_FAILURE", "1", "Worker startup failed"),
        ]:
            api, management = api_management_ports()
            marker = root / (fault + ".marker")
            result = subprocess.run(
                [binary, "--host", "::", "--port", str(api),
                 "--management-port", str(management), "--advertise-api",
                 "--model", ":fixture:"],
                env={**os.environ, "LIE_TEST_MDNS_MARKER": str(marker), fault: value},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=8)
            assert result.returncode == 1 and expected in result.stdout, (fault, result.stdout)
            assert lines(marker).count("stop") == 1, (fault, lines(marker))
            assert "AddressSanitizer" not in result.stdout and "runtime error:" not in result.stdout

        # A failed runtime publisher retires its SDK handle, while the API remains
        # available. Shutdown then frees the inactive timer without another stop.
        for fault, expected in [
            ("LIE_TEST_MDNS_FAIL_ITERATE", "iteration failed"),
            ("LIE_TEST_MDNS_FAIL_STATE", "state unavailable"),
        ]:
            api, management = api_management_ports()
            p, marker, log = launch(binary, root, api, management, ("--advertise-api",),
                                     **{fault: "iterate"})
            try:
                wait_for(lambda rows: "stop" in rows, marker, p)
                wait_for(lambda rows: any(expected in row for row in rows),
                         root / f"server-{api}.log", p)
                assert p.poll() is None
                assert get(api, "/health/ready", ipv6=True)[0] == 503
            finally:
                stop(p, marker, log)

        # Bounded SDK reason strings cannot inject terminal lines or over-read
        # an unterminated producer buffer.
        for environment, expected in [
            ({"LIE_TEST_MDNS_REASON": "bad\nINJECTED"}, "invalid-sdk-reason"),
            ({"LIE_TEST_MDNS_UNTERMINATED_REASON": "1"}, "reason=" + "x" * 63),
        ]:
            api, management = api_management_ports()
            p, marker, log = launch(binary, root, api, management,
                                    ("--advertise-api",), **environment)
            try:
                rows = wait_for(lambda rows: any(expected in row for row in rows),
                                root / f"server-{api}.log", p)
                assert not any(row == "INJECTED" for row in rows)
            finally:
                stop(p, marker, log)

        # Readiness follows the shared core, independently of publication.
        api, management = api_management_ports()
        p, marker, log = launch(binary, root, api, management,
                                ("--advertise-api", "--model", ":fixture:"))
        try:
            deadline = time.monotonic() + 5
            while get(api, "/health/ready", ipv6=True)[0] != 200:
                assert time.monotonic() < deadline and p.poll() is None
                time.sleep(0.02)
            assert get(api, "/health/ready", ipv6=True)[1] == b'{"status":"UP"}'
            assert get(api, "/v1/models", ipv6=True)[0] == 200
            assert get(api, "/health/ready", method="POST", ipv6=True)[0] == 405
            assert get(api, "/health/ready?x=1", ipv6=True)[0] == 400
            assert get(management, "/health/ready")[0] == 404
            probe_with_agent(api, True)
        finally:
            stop(p, marker, log)

        for extra in [
            ("--service-instance", "orphan"),
            ("--advertise-api", "--service-instance", ""),
            ("--advertise-api", "--service-instance", "x" * 64),
            ("--advertise-api", "--service-instance", "bad\nlabel"),
            ("--advertise-api", "--service-instance", "bad\x7flabel"),
            ("--advertise-api", "--advertise-api"),
        ]:
            invalid = subprocess.run([binary, "--host", "::", *extra],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, timeout=6)
            assert invalid.returncode == 2, (extra, invalid.stdout)

        # Optional discovery must not make ordinary startup depend on SDK major.
        api, management = api_management_ports()
        p, marker, log = launch(binary, root, api, management,
                                LIE_TEST_MDNS_MAJOR="2")
        try:
            assert not marker.exists()
            assert get(api, "/health/ready", ipv6=True)[0] == 503
        finally:
            p.terminate()
            p.wait(timeout=6)
            log.close()
            assert p.returncode == 0

    print("publisher-only opt-in, listener ordering, metadata, collision, readiness separation, withdrawal, no-bind/no-fallback: PASS (fake mDNS; NOT network discovery)")


if __name__ == "__main__":
    main()
