"""Split test files into balanced shards (greedy longest-first by line count).

Usage: python shard.py <partial|full> <num_shards>
Prints a GitHub Actions matrix as JSON: {"include":[{"shard":1,"files":"a.py b.py"},...]}
"""
import json
import sys
from pathlib import Path

mode, n = sys.argv[1], int(sys.argv[2])
EXCLUDED = {"test_pde_everything.py"} if mode == "partial" else set()

files = sorted(
    p for p in Path("tests").rglob("*.py")
    if (p.name.startswith("test_") or p.name.endswith("_test.py"))
    and p.name not in EXCLUDED
    and "__pycache__" not in p.parts
    and p.stat().st_size > 0          # e.g. the empty torch_test.py
)
weight = {p: sum(1 for _ in p.open(encoding="utf-8", errors="ignore")) for p in files}

shards = [{"files": [], "load": 0} for _ in range(min(n, len(files)))]
for p in sorted(files, key=lambda f: -weight[f]):
    s = min(shards, key=lambda s: s["load"])
    s["files"].append(p.as_posix())
    s["load"] += weight[p]

matrix = {"include": [{"shard": i + 1, "files": " ".join(sorted(s["files"]))}
                      for i, s in enumerate(shards) if s["files"]]}
print(json.dumps(matrix))
for i, s in enumerate(shards):
    print(f"shard {i+1}: {s['load']} lines, {len(s['files'])} files", file=sys.stderr)
