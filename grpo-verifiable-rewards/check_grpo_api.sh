#!/usr/bin/env bash
set -eo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
python - <<'PY'
from trl import GRPOConfig
import inspect
sig = inspect.signature(GRPOConfig.__init__)
params = list(sig.parameters.keys())
for name in [
    "num_generations", "max_prompt_length", "max_completion_length",
    "beta", "temperature", "use_vllm", "log_completions",
    "learning_rate", "bf16", "max_steps", "remove_unused_columns",
]:
    print(f"{name}: {'YES' if name in params else 'NO'}")
print("total params", len(params))
PY
