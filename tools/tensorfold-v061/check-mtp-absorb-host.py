# SPDX-License-Identifier: MIT
"""Compare actual C HOST descriptors with unchanged original MTP stage/absorb.

Only list/integer ownership/order metadata is evaluated; no model forward,
PyTorch/Triton dependency, CUDA call or numerical CPU substitute is executed.
"""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
upstream = root / "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda"

def original(path, name, namespace, parent=None):
    tree = ast.parse(path.read_text())
    body = tree.body if parent is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == parent).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]

events, clones, sources, positions = [], [], [], []
class Tensor:
    serial = 0
    def __init__(self, name, data, start=0, end=None, base=None):
        self.name, self.data, self.start = name, data, start
        self.end = len(data) if end is None else end
        if base is None:
            Tensor.serial += 1
            base = Tensor.serial * 10000
        self.base = base
    def __getitem__(self, key):
        assert isinstance(key, slice) and key.step is None
        begin, end, _ = key.indices(self.end - self.start)
        return Tensor(self.name, self.data, self.start + begin, self.start + end, self.base)
    def __setitem__(self, key, value):
        assert isinstance(key, slice) and key == slice(None)
        assert len(value) == self.end - self.start
        self.data[self.start:self.end] = value
    def numpy(self):
        return self
    def data_ptr(self):
        return self.base + self.start
    def copy_(self, source, non_blocking=False):
        assert non_blocking
        self.data[self.start:self.end] = source.data[source.start:source.end]
        events.append(self.name)
        if self.name == "streams":
            sources.append(source.start)
        return self
    def clone(self):
        events.append("clone")
        assert self.end - self.start == 1
        clones.append(self.start)
        return Tensor("saved", self.data[self.start:self.end].copy())
class Event:
    waits = 0
    def synchronize(self):
        self.waits += 1
    def record(self):
        events.append("staged")
class State:
    capacity = 256
    mtp_len = 0
    def set_mtp_len(self, value):
        self.mtp_len = value
        positions.append(value)
        events.append("mtp_pos")

pb = SimpleNamespace(streams=Tensor("residual", list(range(6))), staged=Event(),
                     ids_host=Tensor("host_ids", [None] * 8), ids=Tensor("ids", [None] * 8),
                     last_host=Tensor("host_last", [None] * 4), last=Tensor("last", [None] * 4),
                     mtp_in=Tensor("streams", [None] * 8))
stage = original(upstream / "mtp.py", "mtp_stage", {})
def compute(w, segs, b, *, logits):
    assert not logits
    events.append("compute")
    # Symbolic overwrite checks that original clones preserve their metadata.
    b.streams.data[:] = ["MTP overwritten"] * len(b.streams.data)
def commit(w, st, b, rows, kept, *, at):
    assert rows == kept
    events.append("commit")

absorb = original(upstream / "multi.py", "_absorb",
                  {"mtp_stage": stage, "mtp_compute": compute, "commit": commit}, "MultiDecoder")
streams = [SimpleNamespace(sid=i, st=State(), prompt=prompt) for i, prompt in enumerate(([10, 11, 12, 13, 14], [20, 21, 22], [30]))]
owner = SimpleNamespace(w=None, pbuf=pb, fills={i: [None, i < 2] for i in range(3)}, _point=lambda s, a: None)
lasts = absorb(owner, [(streams[0], 0, 2), (streams[1], 0, 3), (streams[2], 0, 1)],
               [(streams[0].st, 0, 2), (streams[1].st, 2, 5), (streams[2].st, 5, 6)])
assert [t.data for t in lasts] == [[1], [4], [5]] and pb.staged.waits == 1
expected = {"tokens": pb.ids.data[:4], "last": pb.last.data[:2], "sources": sources,
            "clones": clones, "mtp_positions": positions, "events": events}
result = subprocess.run([str(args.binary.resolve()), "--absorb"], text=True, capture_output=True, check=True)
actual = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
assert len(actual) == 4 and "HOST ONLY" in result.stdout
assert {(v["kv_bits"], v["mixed"]) for v in actual} == {(0, 0), (0, 1), (8, 0), (8, 1)}
for case in actual:
    assert case["events"][-1] == "complete"
    assert {k: v for k, v in case.items() if k in expected and k != "events"} == {k: v for k, v in expected.items() if k != "events"}
    assert [e for e in case["events"] if e != "complete"] == expected["events"]
receipt = {"schema": "synapse-lie.original-mtp-absorb-host.v1", "upstream_pin": "17c73e189f5e6a5304cda7ea37f086f9c49b4788",
           "original_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (upstream / "mtp.py", upstream / "multi.py")},
           "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(), "binary_exit": result.returncode,
           "original": expected, "native": actual, "scope": "HOST metadata/order only; numerical operators replaced by inert endpoints",
           "complete_algorithm_parity": False, "gpu_inference": False, "performance_evidence": False}
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("x") as output:
    json.dump(receipt, output, indent=2, sort_keys=True)
    output.write("\n")
print("Four actual C staging/absorb traces match unchanged original methods; last residuals survive reuse (HOST ONLY)")
