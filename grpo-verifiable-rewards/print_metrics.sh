#!/usr/bin/env bash
set -eo pipefail
python3 <<'PY'
import json
from pathlib import Path
root = Path("/mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards/results")
for p in sorted(root.glob("pass_at_k__*.json")):
    if "aggregate" in p.name:
        continue
    d = json.load(open(p))
    s = d["summary"]
    p1 = s["pass_at_k"].get("1", s.get("greedy_or_first_pass_rate"))
    print(f"{s['tag']}: pass@1={p1}")
print("---")
agg = root / "pass_at_k_aggregate.json"
print(agg.read_text() if agg.exists() else "no agg")
for p in sorted(root.glob("train_summary__seed*.json")):
    d = json.load(open(p))
    print(p.name, "loss", d["metrics"].get("train_loss"), "gens", d["num_generations"])
PY
