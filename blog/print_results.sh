#!/usr/bin/env bash
# Fill blog results tables from JSON summaries (run after training).
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
python - <<'PY'
import json
from pathlib import Path

ppo = Path("ppo-from-scratch/results")
grpo = Path("grpo-verifiable-rewards/results")
blog = Path("blog/era-is-already-rlvr.md")

cart = json.loads((ppo / "summary__CartPole-v1__full.json").read_text())
lunar_path = ppo / "summary__LunarLander-v3__full.json"
lunar = json.loads(lunar_path.read_text()) if lunar_path.exists() else None

lines = []
lines.append(f"| CartPole-v1 | {len(cart['seeds'])} | **{cart['mean']:.2f}** | **{cart['std']:.2f}** | {cart['target_return']:.0f} |")
if lunar:
    lines.append(
        f"| LunarLander-v3 | {len(lunar['seeds'])} × {int(sum(lunar.get('elapsed_sec',[0])) and 1_000_000)} | "
        f"**{lunar['mean']:.2f}** | **{lunar['std']:.2f}** | {lunar['target_return']:.0f} |"
    )

print("PPO table rows:")
print("\n".join(lines))

agg = grpo / "pass_at_k_aggregate.json"
if agg.exists():
    print("GRPO aggregate:", agg.read_text())
else:
    print("GRPO aggregate not ready yet")
PY
