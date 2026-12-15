"""Validate a c0ven runtime profile: the schema, span ids and parents, durations, and the loss records.

    python -m tools.profile_check run.jsonl

Exit code 1 on a violation, so a test or a script can gate on it.
"""

from __future__ import annotations

import sys

from tools.profile import main

if __name__ == "__main__":
    raise SystemExit(main(["check", *sys.argv[1:]]))
