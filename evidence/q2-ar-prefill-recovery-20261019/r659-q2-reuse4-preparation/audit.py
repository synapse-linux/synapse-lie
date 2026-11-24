# SPDX-License-Identifier: MIT
import json,subprocess
from pathlib import Path
h=Path(__file__).resolve().parent
raise SystemExit(subprocess.run(json.loads((h/"audit-command.json").read_bytes())).returncode)
