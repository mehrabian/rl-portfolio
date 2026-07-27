#!/usr/bin/env bash
set -eo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
pip install pygame
python - <<'PY'
import gymnasium as g
e = g.make("LunarLander-v3")
print("OK LunarLander-v3", e.observation_space, e.action_space)
e.close()
PY
