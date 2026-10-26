<!-- SPDX-License-Identifier: MIT -->
# Private container terminal launcher

These deployment templates connect a host terminal to a separately installed
C17 lie-agent inside an already available fixed runtime image. They are excluded
from the portable base, extensions and CodeMode archives. The host needs POSIX
sh and Docker; the reviewed image supplies Python3 with Linux pidfd support.
No dependency is downloaded or installed by the launcher. Container, prefix,
project, state and compiled variant placeholders are fixed during deployment.
The helper never chooses an inference backend or starts a model.

An interactive Docker exec can leave its internal tmux client attached after
the external terminal closes. The shell keeps the original terminal descriptor
before starting Docker and traps HUP/EXIT. A private one-use ticket admits the
client helper, recording nonce, PID and start time under a lock that closes
at exec. Cleanup verifies the ticket, process instance, executable and nonce,
then signals that client through a pidfd. It never signals the separate durable
C/tmux session owner or a process group. A late start after ticket revocation
cannot create a new ticket or attach. Unknown identity or pending retirement
returns an explicit error without a speculative signal. SIGKILL of the host
wrapper and host power loss are not covered by its HUP/EXIT cleanup.

Project/session state, tool permissions, effects, inference and recovery remain
owned by the C runtime. Noninteractive invocations use the existing foreground
Docker path. Both launchers name their respective compiled executable directly;
there is no runtime REMOTE/NATIVE selector. TERM is forwarded for Linux consoles.

Run `python3 tests/agent/test_private_client_owner.py` for nine ticket/ownership
cases, including actual retirement of an owned sleep process through pidfd.
The target postflight additionally verifies terminal loss, zero attached
clients, unchanged owner PID/nonce, reattach and explicit owner stop/removal.
The private deployment audit retains its initial launcher/postflight failures.
Actual-model persistence is qualified separately with the exact packaged ELF.
Do not treat an idle terminal test as a new model qualification.

Deployment changes are inventoried as an addendum to the original installation
review; archive and C executable hashes remain unchanged. State and credentials
are outside the read-only installed prefix. Private deployment authorization is
separate from public source, tag or package publication.
