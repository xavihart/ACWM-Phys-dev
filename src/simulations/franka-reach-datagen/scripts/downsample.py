#!/usr/bin/env python3
"""Downsample the MP4 + metadata.pt layout in time (kinematics/robot_arm to robot_arm_64).

Actions match the published robot_arm_64 exactly: each output action is the sum of
``--stride`` consecutive delta actions. Videos have the same frame count, size, frame
rate, and codec, but are not pixel-identical to the published ones.
"""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

OUTPUT_FPS = 5


def downsample_video(src, dst, stride):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-vf", f"select=not(mod(n\\,{stride})),setpts=N/({OUTPUT_FPS}*TB)",
         "-r", str(OUTPUT_FPS), "-c:v", "mpeg4", "-q:v", "3", str(dst)],
        check=True,
    )


def downsample_actions(actions, stride, is_delta):
    n = actions.shape[0] // stride * stride
    if is_delta:
        return actions[:n].reshape(-1, stride, actions.shape[-1]).sum(1)
    return actions[:n:stride]


def process_split(input_dir, output_dir, stride, is_delta, num_workers):
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = torch.load(input_dir / "metadata.pt", weights_only=True)
    output = []
    with ThreadPoolExecutor(num_workers) as pool:
        jobs = []
        for episode in metadata:
            actions = downsample_actions(episode["actions"], stride, is_delta)
            output.append({**episode, "actions": actions, "length": actions.shape[0]})
            jobs.append(pool.submit(
                downsample_video, input_dir / episode["video_path"],
                output_dir / episode["video_path"], stride,
            ))
        for job in jobs:
            job.result()
    torch.save(output, output_dir / "metadata.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--is_delta", action="store_true", help="Sum actions over each stride")
    parser.add_argument("--splits", nargs="+", default=["ind_train", "ind_test", "ood_test"])
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    for split in args.splits:
        process_split(args.input_dir / split, args.output_dir / split, args.stride, args.is_delta, args.num_workers)


if __name__ == "__main__":
    main()
