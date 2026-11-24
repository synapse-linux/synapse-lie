# SPDX-License-Identifier: MIT
"""Evaluate the literal replacements in the archived Cython repair commands on pinned Git blobs."""
import argparse
import ast
from collections import Counter
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tokenize

from audit_mini_close_replays import EVIDENCE, REPORTS, archived_tools, audited_stage, decode, read, require, sha


REV = "441c807dbec2ee32e1da572e24e58d52a4eb7afa"
ALIASES = {"float", "int", "bool", "complex", "str", "object"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_blobs(repo):
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", repo, *args])

    require(git("rev-parse", "refs/tags/0.5.3^{commit}").decode().strip() == REV, "original tag")
    sources = {}
    for entry in git("ls-tree", "-rz", REV, "--", "pyknotid").split(b"\0"):
        if not entry:
            continue
        header, name = entry.decode().split("\t", 1)
        if not name.endswith((".py", ".pyx")) or any(p.startswith(".") for p in Path(name).parts):
            continue
        mode, kind, oid = header.split()
        require(mode in {"100644", "100755"} and kind == "blob", "regular package source")
        data = git("cat-file", "blob", oid)
        require(hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest() == oid, "Git object")
        sources[name] = data
    require(sources, "empty checkout")
    return sources


class UndefinedRegexFunction(ValueError):
    """The sampled loop calls a missing re function before its first write."""


def literal_edits(keys):
    lines = keys.strip().splitlines()
    require(lines, "empty command")
    if lines[0] == "cat > /app/fix_numpy.py << 'PYEOF'" and lines[-2:] == ["PYEOF", "python3 /app/fix_numpy.py"]:
        body = "\n".join(lines[1:-2])
    elif lines[0] == "python3 << 'PYEOF'" and lines[-1] == "PYEOF":
        body = "\n".join(lines[1:-1])
    else:
        require(lines[0] == 'python3 -c "' and lines[-1] == '"' and
                not any(c in keys for c in ("$", "`")) and '"' not in "\n".join(lines[1:-1]), "shell scope")
        argv = shlex.split(keys)
        require(len(argv) == 3 and argv[:2] == ["python3", "-c"], "one Python script")
        body = argv[2]
    tree = ast.parse(body)
    require(len(tree.body) == 4 and isinstance(tree.body[3], ast.For), "script structure")
    require(isinstance(tree.body[0], ast.Import) and
            all(n.name in {"glob", "os", "re"} and n.asname is None for n in tree.body[0].names) and
            {"glob", "re"} <= {n.name for n in tree.body[0].names}, "imports")
    loop = tree.body[3]
    require(ast.unparse(tree.body[1]) == "files = glob.glob('/app/pyknotid/pyknotid/**/*.py', recursive=True)" and
            ast.unparse(tree.body[2]) == "files += glob.glob('/app/pyknotid/pyknotid/**/*.pyx', recursive=True)" and
            ast.unparse(loop.target) == "fpath" and ast.unparse(loop.iter) == "files" and not loop.orelse and
            len(loop.body) >= 3 and
            ast.unparse(loop.body[0]) == "with open(fpath, 'r') as f:\n    content = f.read()" and
            ast.unparse(loop.body[1]) == "orig = content", "observed file traversal")
    final = loop.body[-1]
    require(isinstance(final, ast.If) and ast.unparse(final.test) == "content != orig" and not final.orelse and
            len(final.body) == 2 and ast.unparse(final.body[0]) == "with open(fpath, 'w') as f:\n    f.write(content)" and
            ast.unparse(final.body[1]) in {"print(f'Modified: {fpath}')", "print('Modified: ' + fpath)"}, "observed write")
    ops = []
    for stmt in loop.body[2:-1]:
        require(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and ast.unparse(stmt.targets[0]) == "content",
                "replacement target")
        call = stmt.value
        require(isinstance(call, ast.Call) and not call.keywords and len(call.args) >= 2 and
                all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in call.args[:2]), "literal operands")
        name = ast.unparse(call.func)
        if name == "re.seb" and not hasattr(re, "seb"):
            raise UndefinedRegexFunction(name)
        require((name == "content.replace" and len(call.args) == 2) or
                (name == "re.sub" and len(call.args) == 3 and ast.unparse(call.args[2]) == "content"), "replacement operator")
        pattern, replacement = (x.value for x in call.args[:2])
        ops.append((name, pattern, replacement))
    return ops


def member_counts(text):
    parts = list(tokenize.generate_tokens(StringIO(text).readline))
    counts = Counter()
    for a, b, c in zip(parts, parts[1:], parts[2:]):
        if a.type == tokenize.NAME and a.string in {"np", "n"} and b.string == "." and c.type == tokenize.NAME:
            counts[c.string] += 1
    return counts


def rewrite(text, ops):
    for op, pattern, replacement in ops:
        text = text.replace(pattern, replacement) if op == "content.replace" else re.sub(pattern, replacement, text)
    return text


def evaluate(source, ops):
    changed = {}
    remaining = Counter()
    underived = Counter()
    diff_lines = 0
    stale = Counter()
    for name, data in source.items():
        original = data.decode().replace("\r\n", "\n").replace("\r", "\n")
        result = rewrite(original, ops)
        before = member_counts(original)
        after = member_counts(result) if original != result else before
        stale.update({a: before[a] for a in ALIASES if before[a]})
        remaining.update({a: after[a] for a in ALIASES if after[a]})
        underived.update({a: before[a] - after[a] for a in before if a not in ALIASES and before[a] > after[a]})
        if original != result:
            changed[name] = digest(result.encode())
            diff_lines += sum(x != y for x, y in zip(original.splitlines(), result.splitlines(), strict=True))
    return dict(changed_files=changed, changed_lines=diff_lines, target_spellings_before=dict(sorted(stale.items())),
                target_spellings_after=dict(sorted(remaining.items())),
                other_member_occurrences_lost=dict(sorted(underived.items())))


def run(repo):
    scope = read(REPORTS / "mini-cython-second-draft-r1342-2026-11-21.json")
    stage, closure = audited_stage(EVIDENCE / "mini-cython-draft-boundary-20261121-r1342", scope["plan_sha256"])
    require(closure == scope["closure"], "R1342 archive")
    old = EVIDENCE / scope["source_task_scope"] / scope["source_task_scope"]
    t, = old.glob("q2/benchmark/jobs/*/*__*/agent/trajectory.json")
    require(sha(t) == scope["trajectory_sha256"], "scored trajectory")
    steps = [s for s in read(t)["steps"] if s["source"] == "agent"]
    require(f"switching to '{REV}'" in steps[0]["observation"]["results"][0]["content"], "native clone commit")
    observed = set(re.findall(r"^Modified: /app/pyknotid/(pyknotid/[^\n]+)$",
                              steps[6]["observation"]["results"][0]["content"], re.M))
    source = source_blobs(repo)
    original_ops = literal_edits(steps[6]["tool_calls"][0]["arguments"]["keystrokes"])
    reference = evaluate(source, original_ops)
    require(reference["changed_files"].keys() == observed and len(observed) == 11, "native modified paths")
    plan = read(stage / "plan.json")
    parser = archived_tools()[2]
    candidates = []
    for c, item in zip(plan["cases"], scope["cases"], strict=True):
        if c["action"] != "close":
            continue
        file = stage / "capture" / c["file"].split(".")[0] / "continuation-output.i32"
        require(sha(file) == item["output_sha256"], "physical continuation")
        ids = [t for t, in struct.iter_unpack("<i", file.read_bytes())]
        ans, _, _ = decode(read(stage / c["file"])["prefix_ids"] + ids, plan["model_assets"]["qwen"]["stat"]["bytes"])
        parsed = parser.parse_response(ans.decode())
        require(not parsed.error and len(parsed.commands) == 1, "native parser")
        ops = literal_edits(parsed.commands[0].keystrokes)
        diffs = {}
        for name, data in source.items():
            text = data.decode().replace("\r\n", "\n").replace("\r", "\n")
            a, b = rewrite(text, original_ops), rewrite(text, ops)
            if a != b:
                diffs[name] = dict(different_lines=[i for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines(), strict=True), 1) if x != y],
                                   same_python_ast=ast.dump(ast.parse(a)) == ast.dump(ast.parse(b)) if name.endswith(".py") else None)
        candidates.append(dict(differences_from_native_repair=diffs, seed=c["seed"], output_sha256=sha(file), **evaluate(source, ops)))
    return dict(tag="0.5.3", original_commit=REV, observed_trajectory_sha256=sha(t),
                numerical_plan_sha256=scope["plan_sha256"], source_url="https://github.com/SPOCKnots/pyknotid/tree/" + REV, package_sources=len(source),
                input_manifest_sha256=digest(json.dumps({name: digest(data) for name, data in source.items()}, sort_keys=True).encode()),
                original_repair=reference, candidates=candidates, new_model_requests=0,
                candidate_commands_executed=0, candidate_installations=0, new_task_receipts=0)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source_repo", type=Path)
    print(json.dumps(run(arg.parse_args().source_repo), indent=2))
