# SPDX-License-Identifier: MIT
"""Check KFD registrations between sequential GPU diagnostic processes."""
from pathlib import Path
import time


def registered_pids():
    return {int(entry.name) for entry in Path("/sys/class/kfd/kfd/proc").iterdir()}


def process_present(pid):
    try:
        (Path("/proc") / str(pid)).stat()
    except FileNotFoundError:
        return False
    return True


def wait_for_reaped_client(pid, *, clients=registered_pids, process_exists=process_present,
                           clock=time.monotonic, sleep=time.sleep):
    """Call after waitpid. Only the exited child's driver entry can drain."""
    if pid <= 0:
        raise ValueError("Expected a reaped child PID")
    deadline = clock() + 10
    while True:
        active = clients()
        if not active:
            return
        if active != {pid} or process_exists(pid):
            raise RuntimeError("Another GPU client is registered between cases")
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("Reaped GPU client's KFD registration persists")
        sleep(min(0.1, remaining))
