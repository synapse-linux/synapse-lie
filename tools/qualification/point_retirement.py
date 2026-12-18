# SPDX-License-Identifier: MIT
"""Narrow retirement check for a split KFD / process snapshot on Point."""


def confirm_point_exit(previous, current, pid, start, cid, inspect, exists, observe):
    """Return a fresh clear row only for an already retired, identified worker.

    The caller still enforces temperature, cancellation, ownership, the
    command exit code and both subsequent external checks. Other conflicts
    fail immediately, including any visible foreign device file descriptor.
    """
    if not (pid and start and cid and previous and current["kernel_kfd"] == [pid]
            and not current["kfd"] and not current["dri"]
            and previous["kernel_kfd"] == [pid] and len(previous["kfd"]) == 1):
        return None
    proc = previous["kfd"][0]
    if (proc["pid"] != pid or proc["start_ticks"] != start or
            proc["cgroup"].strip() != "0::/system.slice/docker-" + cid + ".scope" or
            proc not in previous["dri"] or "/dev/kfd" not in proc["devices"]):
        return None
    state = inspect(cid)
    if (state["Status"] != "exited" or state["Running"] or state["Pid"] or
            state["ExitCode"] or state["OOMKilled"] or state["Error"] or
            state["Restarting"] or state["Dead"] or exists(pid)):
        return None
    again = observe()
    if (again["kernel_kfd"] or again["kfd"] or again["dri"] or exists(pid) or
            any(t["value_c"] >= t["limit_c"] for t in again["temperatures"])):
        return None
    return again
