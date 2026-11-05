#!/usr/bin/env python3
"""Check a raw HDF5 file against the published franka_data conventions."""
import argparse
import json
import sys

import h5py
import numpy as np

ID_LOW = np.array([0.45, -0.10, 0.25])
ID_HIGH = np.array([0.55, 0.10, 0.40])
OOD_LOW = np.array([0.35, -0.20, 0.15])
OOD_HIGH = np.array([0.65, 0.20, 0.50])
GOAL_QUAT = np.array([0.0, -1.0, 0.0, 0.0])
TOLERANCE = 1e-3


def validate(path, ood, length):
    errors = []
    with h5py.File(path, "r") as f:
        data = f["data"]
        sim_args = json.loads(data.attrs["env_args"])["sim_args"]
        if sim_args["dt"] != 1 / 64 or sim_args["decimation"] != 2:
            errors.append(f"unexpected sim settings: {sim_args}")

        names = sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))
        goals = []
        for name in names:
            demo = data[name]
            shapes = {
                "actions": (demo["actions"].shape, demo["actions"].dtype, (length, 7), np.float32),
                "commands/ee_pose": (demo["commands/ee_pose"].shape, demo["commands/ee_pose"].dtype, (length, 7), np.float32),
                "obs/side_rgb": (demo["obs/side_rgb"].shape, demo["obs/side_rgb"].dtype, (length, 480, 640, 3), np.uint8),
            }
            for key, (shape, dtype, want_shape, want_dtype) in shapes.items():
                if shape != want_shape or dtype != want_dtype:
                    errors.append(f"{name}/{key}: got {shape} {dtype}, want {want_shape} {want_dtype}")
            goals.append(demo["commands/ee_pose"][:])

    goals = np.concatenate(goals)
    position = goals[:, :3]
    low, high = (OOD_LOW, OOD_HIGH) if ood else (ID_LOW, ID_HIGH)
    if (position < low - TOLERANCE).any() or (position > high + TOLERANCE).any():
        errors.append(f"goals outside {low}..{high}: {position.min(0)}..{position.max(0)}")
    if ood and np.all((position >= ID_LOW) & (position <= ID_HIGH), axis=1).any():
        errors.append("OOD goals fall inside the in-distribution box")
    if not np.allclose(goals[:, 3:], GOAL_QUAT, atol=TOLERANCE):
        errors.append("goal orientations differ from (0, -1, 0, 0)")

    print(f"{path}: {len(names)} episodes, {len(errors)} errors")
    print(f"  goal range {position.min(0).round(4).tolist()} to {position.max(0).round(4).tolist()}")
    for error in errors[:20]:
        print(f"  ERROR {error}")
    return not errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5")
    parser.add_argument("--ood", action="store_true", help="Check goals against the OOD ranges")
    parser.add_argument("--length", type=int, default=128)
    args = parser.parse_args()
    sys.exit(0 if validate(args.hdf5, args.ood, args.length) else 1)


if __name__ == "__main__":
    main()
