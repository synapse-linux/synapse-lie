# SPDX-License-Identifier: MIT
"""Prepare private APT mounts for one original Harbor task on a local Docker daemon."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import uuid

ARCHIVES = "/var/cache/lie-mini-recording/archives"
SEED = """set -eu
test ! -e /dev/kfd && test ! -e /dev/nvidiactl
before=$(sha256sum /var/lib/dpkg/status)
apt-get -o Acquire::Retries=0 -o APT::Update::Error-Mode=any update
DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=0 --download-only -y install tmux asciinema
test "$before" = "$(sha256sum /var/lib/dpkg/status)"
"""


def immutable_image(tag, expected_digest):
    if not tag or tag.startswith("-") or not re.fullmatch(r"sha256:[0-9a-f]{64}", expected_digest):
        raise ValueError("Expected a task image and its full repository digest")
    if "@" in tag and tag.rsplit("@", 1)[1] != expected_digest:
        raise ValueError("The task specifies a different image digest")
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", tag],
                            check=True, capture_output=True, text=True, timeout=15)
    repository = tag.partition("@")[0]
    if ":" in repository.rsplit("/", 1)[-1]:
        repository = repository.rsplit(":", 1)[0]
    for pin in json.loads(result.stdout) or []:
        name, _, digest = pin.partition("@")
        if name.removeprefix("docker.io/") == repository.removeprefix("docker.io/") and digest == expected_digest:
            return pin
    raise ValueError("The local task image does not match the requested repository digest")


def mounts(directory):
    def bind(name, target, read_only=False):
        entry = {"type": "bind", "source": str(directory / name), "target": target,
                 "bind": {"create_host_path": False}}
        if read_only:
            entry["read_only"] = True
        return entry
    return [bind("lists", "/var/lib/apt/lists"), bind("archives", ARCHIVES),
            bind("apt.conf", "/etc/apt/apt.conf.d/99lie-recording", True)]


def inventory(directory, pattern):
    result = {}
    for path in sorted(directory.glob(pattern)):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected package-cache entry {path.name}")
        with path.open("rb") as stream:
            result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def prepare(task, expected_digest, output):
    task_config = tomllib.loads((task / "task.toml").read_text())
    image = immutable_image(task_config["environment"]["docker_image"], expected_digest)
    directory = output.absolute()
    # Docker --mount parses comma-separated fields.
    if any(char in str(directory) for char in ',\n"'):
        raise ValueError("Cache path contains an unsupported Docker mount character")
    directory.mkdir(mode=0o700, exist_ok=False)
    (directory / "lists").mkdir()
    (directory / "archives").mkdir()
    (directory / "apt.conf").write_text(f'Dir::Cache::archives "{ARCHIVES}";\n')
    entries = mounts(directory)
    name = "lie-recording-cache-" + uuid.uuid4().hex
    label = "org.synapse-lie.recording-cache=" + name
    command = ["docker", "run", "--rm", "--pull=never", "--name", name, "--label", label,
               "--cpus=1", "--memory=1g", "--pids-limit=180", "--security-opt=no-new-privileges"]
    for entry in entries:
        spec = f"type=bind,src={entry['source']},dst={entry['target']}"
        command.extend(["--mount", spec + (",readonly" if entry.get("read_only") else "")])
    command.extend(["--entrypoint", "sh", image, "-c", SEED])
    try:
        with (directory / "prepare.log").open("x") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    finally:
        owned = subprocess.check_output(
            ["docker", "ps", "--all", "--quiet", "--no-trunc", "--filter", "name=^/" + name + "$",
             "--filter", "label=" + label], text=True, timeout=15).splitlines()
        for container in owned:
            if not re.fullmatch(r"[0-9a-f]{64}", container):
                raise RuntimeError("Unexpected Docker container identity")
            subprocess.run(["docker", "container", "rm", "--force", container], check=True,
                           stdout=subprocess.DEVNULL, timeout=15)
    packages = inventory(directory / "archives", "*.deb")
    releases = inventory(directory / "lists", "*InRelease")
    if not releases or any(not any(n.startswith(pkg + "_") for n in packages) for pkg in ("tmux", "asciinema")):
        raise ValueError("Missing signed index or recording packages in the prepared cache")
    record = {"image": image, "packages": packages, "signed_indexes": releases, "mounts": entries}
    with (directory / "receipt.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="Original task directory containing task.toml")
    parser.add_argument("image_digest", help="Expected sha256 repository digest of the local image")
    parser.add_argument("directory", type=Path, help="New cache directory dedicated to this trial")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.task, args.image_digest, args.directory), indent=2))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
