# SPDX-License-Identifier: MIT
"""Read the process stages of one original Harbor recording-tool installation."""
import argparse
from collections import Counter, defaultdict
import json
import re
from urllib.parse import urlencode

from mini_container_stats import docker_get


INSTALL = ("DEBIAN_FRONTEND=noninteractive apt-get update && "
           "DEBIAN_FRONTEND=noninteractive apt-get install -y tmux asciinema")


def process_roles(rows, root_pid):
    children = defaultdict(list)
    processes = {}
    for pid, parent, state, command, args in rows:
        pid, parent = int(pid), int(parent)
        if pid <= 0 or parent < 0 or pid in processes:
            raise ValueError("Invalid process list")
        processes[pid] = command, args
        children[parent].append(pid)
    if root_pid not in processes:
        return None
    roles = Counter()
    pending = [root_pid]
    seen = set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            raise ValueError("Cycle in process list")
        seen.add(pid)
        name, args = processes[pid]
        if name == "apt-get":
            words = args.split()
            role = next(("apt_" + op for op in ("update", "install") if op in words), "apt_get")
        elif name in ("http", "https") and "/apt/methods/" in args:
            role = "apt_" + name
        elif name in ("dpkg", "dpkg-deb", "gpgv", "sqv", "store", "xz", "zstd"):
            role = name
        elif pid == root_pid and name in ("bash", "dash", "sh"):
            role = "installer_shell"
        else:
            role = "other"
        roles[role] += 1
        pending.extend(children[pid])
    return dict(roles)


def installer_snapshot(container_id, exec_id, get=docker_get):
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (container_id, exec_id)):
        raise ValueError("Expected full container and exec IDs")

    def inspect():
        info = get("/exec/" + exec_id + "/json")
        config = info["ProcessConfig"]
        if (info["ID"] != exec_id or info["ContainerID"] != container_id or
                config["entrypoint"] not in ("bash", "/bin/bash", "sh", "/bin/sh") or
                config["arguments"] != ["-c", INSTALL]):
            raise ValueError("Docker exec is not the original recording installer")
        if type(info["Running"]) is not bool or type(info["Pid"]) is not int:
            raise ValueError("Invalid Docker exec state")
        return info

    def inactive(info):
        return {"state": "not_running", "docker_exit_code": info["ExitCode"]}

    before = inspect()
    if not before["Running"]:
        return inactive(before)
    if before["Pid"] <= 0:
        raise ValueError("Running exec has no process ID")
    query = urlencode({"ps_args": "-eo pid,ppid,stat,comm,args"})
    top = get("/containers/" + container_id + "/top?" + query)
    after = inspect()
    if not after["Running"]:
        return inactive(after)
    if after["Pid"] != before["Pid"]:
        raise ValueError("Installer process identity changed")
    if len(top["Titles"]) != 5 or top["Titles"][:2] != ["PID", "PPID"]:
        raise ValueError("Unexpected Docker top columns")
    roles = process_roles(top["Processes"], before["Pid"])
    return {"state": "sample_gap"} if roles is None else {"state": "running", "roles": roles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container_id")
    parser.add_argument("exec_id")
    args = parser.parse_args()
    print(json.dumps(installer_snapshot(args.container_id, args.exec_id)))
