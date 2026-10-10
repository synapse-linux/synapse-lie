#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exercise wrapper arrival and failure release without loading model weights."""
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters' / 'tensorfold'))
from lie_tensorfold_path import PathEngine


class FakeEngine:
    def __init__(self, fail_first=False):
        self.lock = threading.Lock()
        self.calls = 0
        self.first_emitting = False
        self.second_started_early = False
        self.fail_first = fail_first

    def generate(self, prompt, count, sampling, emitted, draft):
        assert prompt == [1, 2, 3] and count == 2 and not draft
        with self.lock:
            index = self.calls
            self.calls += 1
            if index == 1 and not self.first_emitting and not self.fail_first:
                self.second_started_early = True
        if index == 0:
            if self.fail_first:
                time.sleep(.01)  # Let the second worker enter the arrival wait.
                raise RuntimeError('injected first request failure')
            with self.lock:
                self.first_emitting = True
            emitted([11])
            time.sleep(.01)
            emitted([12])
        else:
            emitted([21, 22])
        return {'fake': True}


def owner(fake):
    path = PathEngine.__new__(PathEngine)
    path.failed = False
    path.slots = 2
    path.reactive = None
    path.engine = fake
    path.Sampling = lambda *args: args
    return path


def main():
    fake = FakeEngine()
    path = owner(fake)
    trial = json.loads(path.run([1, 2, 3], 2, 2, 0, 20, .95, 1234, False,
                                stagger_after_first_output=True))
    assert trial['arrival_schedule'] == 'after-first-output'
    assert [row['ids'] for row in trial['requests']] == [[11, 12], [21, 22]]
    assert fake.calls == 2 and not fake.second_started_early and not path.failed

    fake = FakeEngine(fail_first=True)
    path = owner(fake)
    try:
        path.run([1, 2, 3], 2, 2, 0, 20, .95, 1234, False,
                 stagger_after_first_output=True)
    except RuntimeError as error:
        assert str(error) == 'injected first request failure'
    else:
        raise AssertionError('first request failure was lost')
    assert fake.calls == 2 and path.failed


if __name__ == '__main__':
    main()
