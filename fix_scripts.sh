#!/usr/bin/env bash
set -eo pipefail
find /mnt/c/mnt/00-rl-portfolio -name '*.sh' | while read -r f; do
  sed -i 's/\r$//' "$f"
  bash -n "$f"
  file "$f"
done
echo DONE
