# SPDX-License-Identifier: MIT
"""Read cumulative counters for one known Mini trial container through Docker's local socket."""

import argparse
from datetime import datetime
import http.client
import json
import math
import re
import socket
import time


class LocalDocker(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        try:
            self.sock.connect("/var/run/docker.sock")
        except OSError:
            self.sock.close()
            raise


def docker_get(path):
    connection = LocalDocker("localhost", timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Docker GET returned HTTP {response.status}")
        limit = 2 * 1024 * 1024
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("Docker response exceeded size limit")
        return json.loads(raw)
    finally:
        connection.close()


def counter(mapping, key):
    value = mapping.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid Docker counter {key}")
    return value


def snapshot(container_id, name, get=docker_get):
    if not re.fullmatch(r"[0-9a-f]{64}", container_id) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Expected a full container ID and exact name")
    path = "/containers/" + container_id

    def identity():
        info = get(path + "/json")
        state = info["State"]
        if info["Id"] != container_id or info["Name"] != "/" + name or state["Running"] is not True:
            raise ValueError("Container identity or running state changed")
        return state["StartedAt"], info["Image"]

    started, image = identity()
    stats = get(path + "/stats?stream=false&one-shot=true")
    stamp = time.monotonic_ns()
    if stats.get("id") != container_id or (started, image) != identity():
        raise ValueError("Docker stats crossed a container restart or identity change")
    networks = stats.get("networks") or {}
    interfaces = {
        iface: {key: counter(counts, key) for key in ("rx_bytes", "tx_bytes")}
        for iface, counts in networks.items()
    }
    cpu = stats.get("cpu_stats") or {}
    usage = cpu.get("cpu_usage") or {}
    throttle = cpu.get("throttling_data") or {}
    return dict(container_id=container_id, name=name, image=image, started_at=started,
                stats_read=stats["read"], monotonic_ns=stamp, interfaces=interfaces,
                cpu_ns=counter(usage, "total_usage") if "total_usage" in usage else None,
                throttled_ns=counter(throttle, "throttled_time") if "throttled_time" in throttle else None)


def interval(first, second):
    for key in ("container_id", "name", "image", "started_at"):
        if first[key] != second[key]:
            raise ValueError("Samples refer to different container lifetimes")
    elapsed = (second["monotonic_ns"] - first["monotonic_ns"]) / 1e9
    stats_elapsed = (datetime.fromisoformat(second["stats_read"]) -
                     datetime.fromisoformat(first["stats_read"])).total_seconds()
    if elapsed <= 0 or stats_elapsed <= 0:
        raise ValueError("Samples must be fresh and chronological")

    def difference(a, b):
        if a is None or b is None:
            return None
        if b < a:
            raise ValueError("Docker counter reset between samples")
        return b - a

    a, b = first["interfaces"], second["interfaces"]
    if a.keys() != b.keys():
        raise ValueError("Network interfaces changed between samples")
    net = {key: sum(difference(a[iface][key], b[iface][key]) for iface in a) if a else None
           for key in ("rx_bytes", "tx_bytes")}
    return dict(elapsed_s=elapsed, stats_elapsed_s=stats_elapsed, **net,
                cpu_ns=difference(first["cpu_ns"], second["cpu_ns"]),
                throttled_ns=difference(first["throttled_ns"], second["throttled_ns"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container_id")
    parser.add_argument("name")
    parser.add_argument("--interval", type=float, metavar="SECONDS",
                        help="Take two samples and report changes over their measured interval.")
    args = parser.parse_args()
    if args.interval is not None and (not math.isfinite(args.interval) or args.interval <= 0):
        parser.error("--interval must be positive and finite")
    first = snapshot(args.container_id, args.name)
    if args.interval is None:
        report = first
    else:
        time.sleep(args.interval)
        second = snapshot(args.container_id, args.name)
        report = dict(first=first, second=second, change=interval(first, second))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
