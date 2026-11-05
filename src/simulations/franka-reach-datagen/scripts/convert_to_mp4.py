#!/usr/bin/env python3
"""Convert raw HDF5 splits to the published MP4 + metadata.pt layout (kinematics/robot_arm)."""
import argparse
import multiprocessing as mp
from pathlib import Path

import h5py
import imageio
import torch
from tqdm import tqdm

SPLITS = {"indist_train": "ind_train", "indist_test": "ind_test", "ood_test": "ood_test"}
FPS = 10.0


def process_episode(args):
    h5_path, demo_name, dst_dir, ep_idx = args
    with h5py.File(h5_path, "r") as f:
        demo = f["data"][demo_name]
        rgb = demo["obs"]["side_rgb"][:]
        actions = demo["actions"][:]

    T = min(rgb.shape[0], actions.shape[0])
    video_name = f"episode_{ep_idx}.mp4"
    writer = imageio.get_writer(str(dst_dir / video_name), fps=FPS, codec="libx264", quality=7)
    for frame in rgb[:T]:
        writer.append_data(frame)
    writer.close()

    return {"video_path": video_name, "actions": torch.from_numpy(actions[:T]).float(), "length": T}


def process_split(h5_path, dst_dir, num_workers, max_episodes=None):
    dst_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as f:
        demo_names = sorted(f["data"].keys(), key=lambda name: int(name.split("_")[-1]))
    if max_episodes is not None:
        demo_names = demo_names[:max_episodes]

    tasks = [(h5_path, name, dst_dir, i) for i, name in enumerate(demo_names)]
    with mp.Pool(num_workers) as pool:
        # imap keeps results in episode order.
        results = list(tqdm(pool.imap(process_episode, tasks), total=len(tasks), desc=dst_dir.name))
    torch.save(results, dst_dir / "metadata.pt")


def find_hdf5(split_dir):
    files = sorted(split_dir.glob("*.hdf5"))
    if len(files) != 1:
        raise SystemExit(f"Expected one .hdf5 file in {split_dir}, found {len(files)}")
    return files[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Contains indist_train/, indist_test/, ood_test/")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_workers", type=int, default=max(1, mp.cpu_count() // 2))
    parser.add_argument("--max_episodes", type=int, default=None, help="Convert only the first N episodes per split")
    args = parser.parse_args()

    for src_split, dst_split in SPLITS.items():
        split_dir = args.input_dir / src_split
        if not split_dir.exists():
            print(f"Skipping {src_split} (not found)")
            continue
        process_split(find_hdf5(split_dir), args.output_dir / dst_split, args.num_workers, args.max_episodes)


if __name__ == "__main__":
    main()
