#!/usr/bin/env bash
set -eo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
pip install gymnasium wandb
# Box2D for LunarLander
if ! command -v swig >/dev/null 2>&1; then
  echo "swig missing — trying conda install"
  conda install -y -c conda-forge swig
fi
pip install box2d-py
python - <<'PY'
import gymnasium as g
print("gymnasium", g.__version__)
for eid in ("CartPole-v1", "LunarLander-v2", "LunarLander-v3"):
    try:
        e = g.make(eid)
        print(f"OK {eid}")
        e.close()
    except Exception as err:
        print(f"FAIL {eid}: {err}")
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
