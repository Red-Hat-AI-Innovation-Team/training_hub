#!/usr/bin/env bash
# Set up NeMo RL (with its pinned NeMo Gym) for training_hub's nemo-rl GRPO backend.
#
# NeMo RL is distributed as source only (the "nemo-rl" package on PyPI is an empty
# placeholder), so the backend runs it from a checkout: this script clones NeMo RL
# v0.8.0 with its submodules (NeMo Gym is pinned there at v0.7.0), creates its uv venv
# and builds the Ray worker venvs training uses. training_hub itself stays in its own
# Python; it only needs NEMO_RL_ROOT to point at the checkout.
#
# Usage:
#   examples/scripts/setup_nemo_rl.sh [DEST]        # DEST defaults to ./nemo-rl
#   export NEMO_RL_ROOT=<DEST>                       # printed at the end
#
# Environment:
#   NEMO_RL_VERSION  git tag to check out (default v0.8.0; the backend targets Gym 0.7)
#   SKIP_PREFETCH=1  skip building the worker venvs now (NeMo RL then builds them on the
#                    first training run, which makes that run start much later)
#
# Needs git, uv and a CUDA toolkit. Some worker dependencies (deep_ep,
# transformer-engine) compile from source; if that fails on missing headers (rdma-core,
# NCCL, cuDNN), put them on CPATH / LIBRARY_PATH and rerun: the script is idempotent.
set -euo pipefail

VERSION=${NEMO_RL_VERSION:-v0.8.0}
REPO=https://github.com/NVIDIA-NeMo/RL.git
DEST=$(realpath -m "${1:-nemo-rl}")
GYM_DIR=3rdparty/Gym-workspace/Gym

for tool in git uv; do
  command -v "$tool" >/dev/null || { echo "error: $tool is not on PATH" >&2; exit 1; }
done

if [ -d "$DEST/.git" ]; then
  have=$(git -C "$DEST" describe --tags --exact-match 2>/dev/null || echo "an untagged commit")
  if [ "$have" != "$VERSION" ]; then
    echo "error: $DEST is at $have, not $VERSION; use another DEST" >&2
    exit 1
  fi
  echo "Using existing NeMo RL $VERSION checkout at $DEST"
  git -C "$DEST" submodule update --init --recursive
else
  echo "Cloning NeMo RL $VERSION into $DEST"
  git clone --recurse-submodules --branch "$VERSION" "$REPO" "$DEST"
fi

cd "$DEST"

# training_hub's backend refuses any other Gym minor version
gym_version=$(sed -nE 's/^(MAJOR|MINOR|PATCH) *= *([0-9]+).*/\2/p' "$GYM_DIR/nemo_gym/package_info.py" | paste -sd.)
echo "NeMo Gym (submodule $GYM_DIR): $gym_version"
case "$gym_version" in
  0.7.*) ;;
  *) echo "error: the nemo-rl backend needs NeMo Gym 0.7.x, found $gym_version" >&2; exit 1 ;;
esac

echo "Creating the NeMo RL venv (uv sync --extra nemo_gym)"
uv sync --locked --extra nemo_gym

if [ "${SKIP_PREFETCH:-0}" != "1" ]; then
  # The workers the backend starts: colocated vLLM generation, the Automodel (FSDP2,
  # LoRA) policy and the Gym environment actor
  echo "Building worker venvs (vLLM, Automodel policy, NeMo Gym); this takes a while"
  uv run --locked python nemo_rl/utils/prefetch_venvs.py \
    VllmAsyncGenerationWorker AutomodelPolicyWorker nemo_gym
fi

uv run --locked python -c "import nemo_rl, nemo_gym; print('nemo_rl and nemo_gym import OK')"

echo
echo "NeMo RL is ready. Point training_hub at it:"
echo "  export NEMO_RL_ROOT=$DEST"
