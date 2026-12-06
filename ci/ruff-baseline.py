"""Turn a `ruff check --output-format json` report into the per-file-ignores baseline.

Usage, from the repository root and with the Ruff version pinned in
.github/actions/check-syntax:
    ruff check --no-cache --output-format json . > ruff.json
    python3 ci/ruff-baseline.py ruff.json
Prints one entry per file with the rules it already breaks and how many times,
to replace the [tool.ruff.lint.per-file-ignores] table in pyproject.toml.
Generate it with that table emptied, or the report only shows what is outside it.
"""
import json
import os
import sys
from collections import Counter, defaultdict

issues = json.load(open(sys.argv[1], encoding="utf-8"))
root = os.getcwd()
per_file = defaultdict(Counter)
for issue in issues:
    path = os.path.relpath(issue["filename"], root).replace(os.sep, "/")
    per_file[path][issue["code"]] += 1

print("[tool.ruff.lint.per-file-ignores]")
for path in sorted(per_file):
    codes = per_file[path]
    detail = ", ".join(f"{c} x{n}" for c, n in sorted(codes.items()))
    rules = ", ".join(f'"{c}"' for c in sorted(codes))
    print(f'"{path}" = [{rules}]  # {detail}')
