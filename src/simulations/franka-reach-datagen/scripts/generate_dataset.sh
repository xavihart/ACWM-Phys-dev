#!/usr/bin/env bash
# Record the train, test, and OOD raw splits with the published dataset's settings.
#
# Usage: scripts/generate_dataset.sh [output_dir] [extra record.py args...]
# Override with env vars: PYTHON, NUM_ENVS, TRAIN_TRAJECTORIES, TEST_TRAJECTORIES,
# OOD_TRAJECTORIES, TRAIN_SEED, TEST_SEED, OOD_SEED.
set -euo pipefail

OUTPUT_DIR=${1:-data/raw}
[ $# -gt 0 ] && shift

PYTHON=${PYTHON:-python}
NUM_ENVS=${NUM_ENVS:-7}
TRAIN_TRAJECTORIES=${TRAIN_TRAJECTORIES:-2000}
TEST_TRAJECTORIES=${TEST_TRAJECTORIES:-100}
OOD_TRAJECTORIES=${OOD_TRAJECTORIES:-100}
TRAIN_SEED=${TRAIN_SEED:-42}
TEST_SEED=${TEST_SEED:-43}
OOD_SEED=${OOD_SEED:-44}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$SCRIPT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"

record() {
  local task=$1 split=$2 trajectories=$3 seed=$4
  shift 4
  "$PYTHON" "$SCRIPT_DIR/record.py" \
    --enable_cameras --headless \
    --rendering_mode quality \
    --task "$task" \
    --num_envs "$NUM_ENVS" \
    --episode_length_s 4 \
    --num_trajectories "$trajectories" \
    --dataset_file "$OUTPUT_DIR/$split/${trajectories}_curobo.hdf5" \
    --seed "$seed" \
    --progress \
    "$@"
}

record Isaac-Reach-Franka-CuRobo-Play-v0 indist_train "$TRAIN_TRAJECTORIES" "$TRAIN_SEED" "$@"
record Isaac-Reach-Franka-CuRobo-Play-v0 indist_test "$TEST_TRAJECTORIES" "$TEST_SEED" "$@"
record Isaac-Reach-Franka-CuRobo-OOD-Play-v0 ood_test "$OOD_TRAJECTORIES" "$OOD_SEED" "$@"
