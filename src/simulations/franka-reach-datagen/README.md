# franka-reach-datagen

Generate Franka Panda reaching data in the format of the `kinematics/robot_arm` and
`robot_arm_64` splits of [ACWM-Phys](https://huggingface.co/datasets/t1an/ACWM-Phys),
using Isaac Lab and cuRobo motion planning.

The raw recordings behind the published dataset are at
[peterchenyipu/franka_data](https://huggingface.co/datasets/peterchenyipu/franka_data).
Use them directly if you only need the original data.

## Install

Tested with Isaac Sim 5.1.0, Isaac Lab v2.3.2, and Python 3.11.

1. Install [Isaac Sim and Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html),
   including the `isaaclab_mimic` extension.
2. Install this package and patched cuRobo in the same environment:

   ```bash
   pip install -e .
   scripts/install_curobo.sh
   ```

   This needs CUDA toolkit 12.8 (`nvcc`). The script pins cuRobo to the commit Isaac Lab tests
   against, applies two bug fixes from `patches/curobo_fixes.patch`, and keeps Isaac Sim's
   `packaging` version.
3. Check the scene and recorder, which does not need cuRobo:

   ```bash
   python scripts/smoke_test_env.py --enable_cameras --headless --rendering_mode quality \
     --device cuda:0 --dataset_file data/smoke/2_curobo.hdf5
   python scripts/validate_dataset.py data/smoke/2_curobo.hdf5
   ```

Use `--device cuda:0`. On other GPUs, Isaac Sim logged an unsupported-GPU error and the run hung.

## Generate data

```bash
# Raw HDF5: train (seed 42), test (seed 43), OOD test (seed 44)
scripts/generate_dataset.sh data/raw

python scripts/validate_dataset.py data/raw/indist_train/2000_curobo.hdf5
python scripts/validate_dataset.py data/raw/indist_test/100_curobo.hdf5
python scripts/validate_dataset.py data/raw/ood_test/100_curobo.hdf5 --ood

# MP4 + metadata.pt, like kinematics/robot_arm
python scripts/convert_to_mp4.py --input_dir data/raw --output_dir data/robot_arm

# Half the frames, like kinematics/robot_arm_64
python scripts/downsample.py --input_dir data/robot_arm --output_dir data/robot_arm_64 --stride 2 --is_delta
```

To generate more data, set a new seed and count, and keep each split's seed distinct:

```bash
TRAIN_TRAJECTORIES=5000 TRAIN_SEED=1000 scripts/generate_dataset.sh data/raw_more
```

`generate_dataset.sh` records all three splits. Recording stops at the first multiple of
`NUM_ENVS` at or above the request, so the defaults give 2002, 105, and 105 episodes.

The default seeds with `NUM_ENVS=7` closely reproduce the published episodes, but not bit for bit
(see below). Use new seeds for new data.

## Data format

Raw HDF5, one file per split:

```text
data/
  attrs: total, env_args (JSON with sim_args: dt=1/64, decimation=2, num_envs)
  demo_N/
    actions           (128, 7)            float32  cuRobo joint target minus current joint position
    commands/ee_pose  (128, 7)            float32  goal as x, y, z, qw, qx, qy, qz
    obs/side_rgb      (128, 480, 640, 3)  uint8
```

Episodes last 4 s at a 32 Hz control rate.

| Split | Task | Goal x | Goal y | Goal z |
|---|---|---|---|---|
| `indist_train`, `indist_test` | `Isaac-Reach-Franka-CuRobo-Play-v0` | 0.45 to 0.55 | -0.10 to 0.10 | 0.25 to 0.40 |
| `ood_test` | `Isaac-Reach-Franka-CuRobo-OOD-Play-v0` | 0.35 to 0.65 | -0.20 to 0.20 | 0.15 to 0.50 |

OOD goals are sampled outside the in-distribution range on every axis. Goal orientation is fixed.

Converted splits contain `episode_{i}.mp4` and a `metadata.pt` list of
`{video_path, actions, length}`:

| Dataset | Frames | Video | Actions |
|---|---|---|---|
| `robot_arm` | 128 | 640x480, 10 fps, H.264 | `(128, 7)` |
| `robot_arm_64` | 64 | 640x480, 5 fps, MPEG-4 | `(64, 7)`, each the sum of two consecutive actions |

## What has been tested

| Check | Result |
|---|---|
| Raw `franka_data` actions vs published `robot_arm` | Identical for all 2002, 105, and 105 episodes |
| Raw `franka_data` goals vs the ranges above | All three splits in range |
| `validate_dataset.py` on the raw test splits | Pass |
| `convert_to_mp4.py` and `downsample.py` on raw test splits vs published metadata | Actions, names, and lengths identical for 105/105 episodes per split |
| Scene, camera, and recorder in Isaac Sim 5.1.0 and Isaac Lab v2.3.2, arm held still | Runs both tasks, output passes the validator |
| `install_curobo.sh`, then `generate_dataset.sh` with 7 episodes per split | Runs, output passes the validator |
| Full run vs raw `franka_data`, goals | Identical for all 2002, 105, and 105 episodes |
| Full run vs raw `franka_data`, action RMS difference | 0.0007 train, 0.0005 test, 0.0021 OOD; largest single difference 0.080 |
| `convert_to_mp4.py` and `downsample.py` on new recordings | Expected counts, shapes, sizes, frame rates, and codecs |
| `pytest tests` (synthetic data, no simulator) | Pass |

The full run took about 48 minutes on one RTX 5090 and wrote 50 GB of raw HDF5.

## Known differences from the published data

- **`robot_arm_64` videos:** the original downsampling script was lost, so `downsample.py` is a
  reconstruction. Actions match exactly. Videos have the same frame count, size, frame rate, and
  codec, but are not pixel-identical.
- **Trajectories:** new recordings differ slightly from the published ones, as shown above. The
  cause was not investigated. The Isaac Lab commit used for the published data was not recorded.
- **File closing:** `record.py` closes the HDF5 file explicitly before exit, because the last
  episodes could otherwise be lost. The original script did not.

## License

BSD 3-Clause. Parts are derived from [Isaac Lab](https://github.com/isaac-sim/IsaacLab). cuRobo has
[its own license](https://github.com/NVlabs/curobo/blob/main/LICENSE), and the patch in `patches/`
modifies cuRobo source.
