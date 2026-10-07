# SPDX-License-Identifier: MIT
"""Compare C draft policy/packet consumers with unchanged original methods.

No CPU model forward, PyTorch/Triton runtime, CUDA submission or GPU candidate
extraction. Symbolic residual rows and completed candidate packets are fixtures.
"""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace, ModuleType
import numpy as np

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--chains-only", action="store_true", help="Compare a collective binding's chain traces without running packet fixtures")
args = parser.parse_args()
original_root = root / "third_party/tensorfold-v061-path/src/tensorfold"
multi = original_root / "families/qwen4_exp/cuda/multi.py"
sampling = original_root / "engine/exact_sampling.py"

def method(path, name, namespace, parent=None):
    tree = ast.parse(path.read_text())
    body = tree.body if parent is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == parent).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]

reference = ModuleType("lie_original_draft_sampling")
sys.modules[reference.__name__] = reference
reference.__dict__.update(np=np, math=math, dataclass=dataclass)
nodes = [n for n in ast.parse(sampling.read_text()).body if getattr(n, "name", None) in ("Sampling", "_mix", "uniform_rows", "choose_rows")]
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes, type_ignores=[])), str(sampling), "exec"), reference.__dict__)
margin = next(n.value.value for n in ast.parse(sampling.read_text()).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MARGIN" for t in n.targets))

class Matrix:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32)
    def float(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.data
class PacketRows:
    def __init__(self, rows, vocabulary):
        self.rows, self.shape = rows, (len(rows), vocabulary)
    def float(self):
        return self
    def max(self, *, dim, keepdim):
        assert dim == -1 and keepdim
        return Matrix([[r["top"]] for r in self.rows]), Matrix([[r["top_column"]] for r in self.rows])
class TorchPackets:
    def topk(self, row, k, *, dim, sorted):
        assert dim == -1 and not sorted and all(len(r["values"]) == k for r in row.rows)
        return Matrix([r["values"] for r in row.rows]), Matrix([r["columns"] for r in row.rows])
    def logsumexp(self, row, *, dim, keepdim):
        assert dim == -1 and keepdim
        return Matrix([[r["logsumexp"]] for r in row.rows])
    def cat(self, rows, *, dim):
        assert dim == 1
        return Matrix(np.concatenate([r.data for r in rows], axis=dim))

picks = method(multi, "_picks", {"torch": TorchPackets(), "np": np, "MARGIN": margin, "choose_rows": reference.choose_rows}, "MultiDecoder")
choice_frames, frames = [], []
if not args.chains_only:
    choice_run = subprocess.run([str(args.binary.resolve()), "--choices"], text=True, capture_output=True, check=True)
    choice_frames = [json.loads(line) for line in choice_run.stdout.splitlines()]
    header, frames = choice_frames[0], choice_frames[1:]
    configs = [reference.Sampling(**{k: v for k, v in c.items() if k != "present"}) if c["present"] else None for c in header["configurations"]]
    owner = SimpleNamespace(draft_host=np.asarray(header["id_map"], dtype=np.int64))
tokens, exact_probabilities, max_probability_ulp = 0, 0, 0
for frame in frames:
    rows = frame["rows"]
    expected = picks(owner, PacketRows(rows, len(header["id_map"])), [r["position"] for r in rows], [configs[r["slot"]] for r in rows])
    for actual, (token, probability) in zip(rows, expected):
        assert actual["token"] == token, (frame["iteration"], actual, token)
        native = float(actual["probability"])
        a = int(np.asarray(native, dtype=np.float64).view(np.uint64))
        b = int(np.asarray(probability, dtype=np.float64).view(np.uint64))
        ulp = abs(a - b)
        assert ulp <= 4, (frame["iteration"], native, probability, ulp)
        tokens += 1
        exact_probabilities += ulp == 0
        max_probability_ulp = max(max_probability_ulp, ulp)

class Residual:
    def __init__(self, source, at=0):
        self.source, self.at = source, at
    def __getitem__(self, key):
        assert isinstance(key, slice)
        return Residual(self.source, self.at + (key.start or 0))
class Logits:
    def __init__(self, entries):
        self.entries = entries
    def __getitem__(self, rows):
        return Logits([self.entries[i] for i in rows])
class State:
    def __init__(self, stream):
        self.sid = stream["slot"]
        self.pos, self.mtp_len, self.mtp_drafted = stream["position"], stream["mtp_len"], stream["mtp_drafted"]
    def set_mtp_len(self, value):
        self.mtp_len = value
class Copy:
    def __init__(self, tokens):
        self.tokens = tokens
    def propose(self, context, count):
        return self.tokens[:count]
copy_match = next(n.value.value for n in ast.parse(multi.read_text()).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COPY_MATCH" for t in n.targets))
chain_frames = [json.loads(line) for line in subprocess.check_output([str(args.binary.resolve()), "--chains"], text=True).splitlines()]
assert chain_frames
gdn = original_root / "families/qwen4_exp/cuda/gdn_multi.py"
if args.chains_only:
    keep_rows = method(gdn, "keep", {})
for frame in chain_frames:
    if args.chains_only:
        table = SimpleNamespace(scratch=SimpleNamespace(parity=0), cur=0,
                                segs=[(None, s["source_row"], s["source_row"] + len(s["tokens"])) for s in frame["streams"]])
        # Recurrent held-row indices and sampled-token MTP operands are
        # separate outputs of round; the full-round checker binds the latter.
        assert keep_rows(table, [len(s["tokens"]) for s in frame["streams"]]) == [list(range(s["source_row"], s["source_row"] + len(s["tokens"]))) for s in frame["streams"]]
    steps = []
    generation = [0]
    def stage(w, b, windows):
        current = {"windows": [{"slot": st.sid, "mtp_len": st.mtp_len, "source": residual.source, "source_row": residual.at, "tokens": list(ids)} for st, ids, residual in windows], "picks": []}
        steps.append(current)
        segs, at = [], 0
        for st, ids, residual in windows:
            segs.append((st, at, at + len(ids)))
            at += len(ids)
        return segs
    def compute(segs):
        return Logits([(st.sid, i, end - 1) for i, (st, begin, end) in enumerate(segs)])
    def sample(logits, positions, samplings):
        chosen = []
        for (slot, logit_row, residual_row), position in zip(logits.entries, positions):
            probability = .95
            if frame["case"] == 1 and ((slot == 0 and generation[0] == 0) or (slot == 1 and generation[0] == 1)):
                probability = .1
            if frame["case"] == 2 and slot == 0 and generation[0] == 2:
                probability = .1
            token = 100 + generation[0] * 16 + slot
            chosen.append((token, probability))
            steps[-1]["picks"].append(dict(slot=slot, logit_row=logit_row, residual_row=residual_row, position=position, token=token, probability=probability))
        generation[0] += 1
        return chosen
    chain = method(multi, "_draft_all", {"mtp_stage": stage, "COPY_MATCH": copy_match}, "MultiDecoder")
    streams = []
    for item in frame["streams"]:
        s = SimpleNamespace(sid=item["slot"], st=State(item), drafts=[999], count=item["remaining"], out=[], sampling=None, context=[])
        if item["copy"]:
            s.copies = Copy(item["copy"])
        streams.append((s, item["source_row"], item["tokens"]))
    owner = SimpleNamespace(depth=frame["depth"], confidence=frame["confidence"], w=None, buf=SimpleNamespace(streams=Residual(0)), mbuf=SimpleNamespace(streams=Residual(1)), _mtp=compute, _picks=sample)
    new = {s.sid: [201, 202] for s, _, _ in streams if hasattr(s, "copies")}
    chain(owner, streams, new)
    results = [dict(slot=s.sid, mtp_len=s.st.mtp_len, mtp_drafted=s.st.mtp_drafted, tokens=s.drafts) for s, _, _ in streams]
    assert steps == frame["steps"], (frame["case"], steps, frame["steps"])
    assert results == frame["results"], (frame["case"], results, frame["results"])
    assert all(s.context == [] for s, _, _ in streams)

receipt = {"schema": "synapse-lie.original-draft-policy-host.v1", "upstream_pin": "17c73e189f5e6a5304cda7ea37f086f9c49b4788",
           "original_sha256": {str(p.relative_to(original_root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in ((multi, sampling, gdn) if args.chains_only else (multi, sampling))},
           "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(), "numpy_version": np.__version__,
           "choice_frames": len(frames), "matching_physical_tokens": tokens, "bit_exact_confidences": exact_probabilities,
           "maximum_confidence_ulp": max_probability_ulp, "matching_chain_frames": len(chain_frames),
           "chains": chain_frames, "choices": choice_frames,
           "candidate_consumer_tested": not args.chains_only,
           "scope": "unchanged original methods over symbolic residuals/completed candidate packets; HOST policy/sampling only",
           "gpu_candidate_extraction": False, "real_model_inference": False, "full_algorithm_parity": False, "performance_evidence": False}
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("x") as out:
    json.dump(receipt, out, indent=2, sort_keys=True)
    out.write("\n")
if args.chains_only:
    print(f"Original held-row metadata and sampled-token _draft_all match {len(chain_frames)} collective chain traces; candidate sampling is not run (HOST ONLY)")
else:
    print(f"Original _draft_all matches {len(chain_frames)} complete traces; _picks matches {tokens} physical tokens, {exact_probabilities} exact confidence bits, max {max_probability_ulp} ULP (HOST ONLY)")
