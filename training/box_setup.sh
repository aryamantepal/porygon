#!/usr/bin/env bash
# Set up a Linux GPU box for #40, with no GPU time spent: mGBA with Python bindings, the project,
# the training stack, then the two gates (ROM tests and save-state determinism). Stops on failure.
#
#   bash training/box_setup.sh
#
# The ROM, saves and Claude's trajectory are private and never go in git. Copy them first,
# from the machine that has them (paths relative to the repo root on both ends):
#
#   rsync -av roms/firered.gba        box:porygon/roms/
#   rsync -av saves/                  box:porygon/saves/
#   rsync -av runs/rl40/data/         box:porygon/runs/rl40/data/        # from training.data
#   rsync -av <claude-play>/runs/claude-play/main/trajectory.jsonl box:porygon/runs/claude-play/main/
set -euo pipefail
cd "$(dirname "$0")/.."

for f in roms/firered.gba saves/start.state saves/starter.state saves/forest.state; do
  [ -f "$f" ] || { echo "missing $f: copy the private files first (see the top of this script)"; exit 1; }
done

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# mGBA with its Python bindings, built from source
if ! uv run python -c "import mgba.core" 2>/dev/null; then
  sudo apt-get update -y
  sudo apt-get install -y build-essential cmake git pkg-config libzip-dev libpng-dev zlib1g-dev libsqlite3-dev libedit-dev python3-dev
  [ -d "$HOME/src/mgba" ] || git clone --depth 1 https://github.com/mgba-emu/mgba.git "$HOME/src/mgba"
  cmake -S "$HOME/src/mgba" -B "$HOME/src/mgba/build" -DBUILD_PYTHON=ON -DBUILD_QT=OFF -DBUILD_SDL=OFF -DUSE_FFMPEG=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$HOME/src/mgba/build" -j"$(nproc)"
  uv sync --group dev --group rl
  site=$(uv run python -c "import site; print(site.getsitepackages()[0])")
  echo "$HOME/src/mgba/build/python/lib.linux-$(uname -m)-cpython-$(uv run python -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')" > "$site/mgba-local.pth"
fi
uv sync --group dev --group rl
uv run python -c "import mgba.core" || { echo "mGBA bindings did not import; check the .pth path under build/python"; exit 1; }

# Training and serving stack (not project dependencies: GPU box only)
uv pip install transformers peft accelerate vllm

# Gate 1: ROM tests. Gate 2: save-state determinism.
PORYGON_ROM=roms/firered.gba PORYGON_STATE=saves/start.state uv run pytest -q | tee runs/box_pytest.log
# pipefail stops on any failure. The pass count depends on the branch (561 on fix/starter-items,
# 564 on rl/sft-grpo, which lacks that branch's ball test and adds 4); compare it with the Mac.
grep -E "[0-9]+ passed" runs/box_pytest.log
uv run python -m experiments.determinism_check || { echo "determinism check failed: stop"; exit 1; }
echo "box ready"
