"""Run convert, downsample, and validate on a synthetic dataset. Needs no simulator."""
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LENGTH = 128


def write_raw(path, num_demos=2):
    rng = np.random.default_rng(0)
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"sim_args": {"dt": 1 / 64, "decimation": 2}})
        for i in range(num_demos):
            demo = data.create_group(f"demo_{i}")
            demo["actions"] = rng.normal(size=(LENGTH, 7)).astype(np.float32)
            demo["obs/side_rgb"] = rng.integers(0, 255, (LENGTH, 480, 640, 3), dtype=np.uint8)
            goal = np.tile([0.5, 0.0, 0.3, 0.0, -1.0, 0.0, 0.0], (LENGTH, 1))
            demo["commands/ee_pose"] = goal.astype(np.float32)


def run(script, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], capture_output=True, text=True)


def frame_count(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames",
         "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def test_pipeline(tmp_path):
    raw = tmp_path / "raw/indist_test/2_curobo.hdf5"
    write_raw(raw)

    result = run("validate_dataset.py", raw)
    assert result.returncode == 0, result.stdout

    robot_arm = tmp_path / "robot_arm"
    result = run("convert_to_mp4.py", "--input_dir", tmp_path / "raw", "--output_dir", robot_arm, "--num_workers", 2)
    assert result.returncode == 0, result.stderr
    metadata = torch.load(robot_arm / "ind_test/metadata.pt", weights_only=True)
    assert [m["video_path"] for m in metadata] == ["episode_0.mp4", "episode_1.mp4"]
    assert metadata[0]["actions"].shape == (LENGTH, 7) and metadata[0]["length"] == LENGTH
    with h5py.File(raw, "r") as f:
        assert np.array_equal(metadata[1]["actions"].numpy(), f["data/demo_1/actions"][:])
    assert frame_count(robot_arm / "ind_test/episode_0.mp4") == "640,480,10/1,128"

    robot_arm_64 = tmp_path / "robot_arm_64"
    result = run("downsample.py", "--input_dir", robot_arm, "--output_dir", robot_arm_64,
                 "--stride", 2, "--is_delta", "--splits", "ind_test", "--num_workers", 2)
    assert result.returncode == 0, result.stderr
    downsampled = torch.load(robot_arm_64 / "ind_test/metadata.pt", weights_only=True)
    assert downsampled[0]["length"] == LENGTH // 2
    assert torch.equal(downsampled[0]["actions"][0], metadata[0]["actions"][:2].sum(0))
    assert frame_count(robot_arm_64 / "ind_test/episode_0.mp4") == "640,480,5/1,64"


def test_validate_rejects_bad_goals(tmp_path):
    raw = tmp_path / "raw/ood_test/2_curobo.hdf5"
    write_raw(raw)  # in-distribution goals are invalid for the OOD split
    result = run("validate_dataset.py", raw, "--ood")
    assert result.returncode == 1
    assert "inside the in-distribution box" in result.stdout
