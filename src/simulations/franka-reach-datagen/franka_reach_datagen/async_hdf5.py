# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler


@dataclass
class _RawEpisodeJob:
    seq_id: int
    demo_id: int
    is_default_demo_id: bool
    data: dict
    num_samples: int
    seed: int | None
    success: bool | None


@dataclass
class _ConvertedEpisodeJob:
    seq_id: int
    demo_id: int
    is_default_demo_id: bool
    np_data: dict
    num_samples: int
    seed: int | None
    success: bool | None
    convert_time_s: float


class AsyncHDF5DatasetFileHandler(HDF5DatasetFileHandler):
    """Task-local async exporter with parallel tensor->numpy conversion and single HDF5 writer thread."""

    def __init__(self):
        super().__init__()
        cpu_count = os.cpu_count() or 1
        self._worker_count = max(1, int(os.getenv("ISAACLAB_ASYNC_HDF5_WORKERS", str(min(4, max(1, cpu_count // 2))))))
        self._queue_size = max(1, int(os.getenv("ISAACLAB_ASYNC_HDF5_QUEUE_SIZE", "32")))
        self._fast_flush = os.getenv("ISAACLAB_ASYNC_HDF5_FAST_FLUSH", "1").lower() in ("1", "true", "yes", "on")
        self._flush_every_episodes = max(1, int(os.getenv("ISAACLAB_ASYNC_HDF5_FLUSH_EVERY_EPISODES", "8")))
        self._flush_every_seconds = max(0.01, float(os.getenv("ISAACLAB_ASYNC_HDF5_FLUSH_EVERY_SECONDS", "2.0")))
        self._profile = os.getenv("ISAACLAB_ASYNC_HDF5_PROFILE", "0").lower() in ("1", "true", "yes", "on")

        self._active_write_mode = False
        self._closed = False
        self._fatal_error: BaseException | None = None

        self._cv = threading.Condition()
        self._h5_lock = threading.Lock()
        self._slots = threading.Semaphore(self._queue_size)
        self._executor: ThreadPoolExecutor | None = None
        self._writer_thread: threading.Thread | None = None
        self._pending_converted: dict[int, _ConvertedEpisodeJob] = {}
        self._reserved_demo_ids: set[int] = set()
        self._seq_to_demo_id: dict[int, int] = {}
        self._future_seq_ids: dict[Future, int] = {}
        self._stop_writer = False
        self._flush_requested = False

        self._next_seq_id = 0
        self._next_seq_to_write = 0
        self._next_default_demo_id = 0
        self._outstanding_jobs = 0

        self._timing_enqueue_blocked_s = 0.0
        self._timing_convert_s = 0.0
        self._timing_write_s = 0.0
        self._timing_flush_s = 0.0
        self._max_queue_block_s = 0.0
        self._flush_count = 0

    def create(self, file_path: str, env_name: str = None):
        super().create(file_path=file_path, env_name=env_name)
        self._active_write_mode = True
        self._closed = False
        self._fatal_error = None
        self._next_default_demo_id = self._demo_count
        self._start_threads()

    def open(self, file_path: str, mode: str = "r"):
        super().open(file_path=file_path, mode=mode)
        self._active_write_mode = mode != "r"
        self._closed = False
        self._fatal_error = None
        self._next_default_demo_id = self._demo_count
        if self._active_write_mode:
            self._start_threads()

    def add_env_args(self, env_args: dict):
        self._raise_if_not_initialized()
        if not self._active_write_mode:
            return super().add_env_args(env_args)
        self._raise_if_failed()
        with self._h5_lock:
            super().add_env_args(env_args)

    def write_episode(self, episode: EpisodeData, demo_id: int | None = None):
        self._raise_if_not_initialized()
        if episode.is_empty():
            return
        if not self._active_write_mode:
            return super().write_episode(episode=episode, demo_id=demo_id)

        self._raise_if_failed()
        self._ensure_writable()

        seq_id, reserved_demo_id, is_default_demo_id = self._reserve_job_metadata(demo_id=demo_id)
        num_samples = len(episode.data["actions"]) if "actions" in episode.data else 0
        job = _RawEpisodeJob(
            seq_id=seq_id,
            demo_id=reserved_demo_id,
            is_default_demo_id=is_default_demo_id,
            data=episode.data,
            num_samples=num_samples,
            seed=episode.seed,
            success=episode.success,
        )

        wait_start = time.perf_counter()
        self._slots.acquire()
        blocked = time.perf_counter() - wait_start
        self._timing_enqueue_blocked_s += blocked
        self._max_queue_block_s = max(self._max_queue_block_s, blocked)

        with self._cv:
            if self._fatal_error is not None:
                self._slots.release()
                self._release_reserved_demo_id(reserved_demo_id, seq_id=seq_id)
                self._raise_if_failed()
            self._outstanding_jobs += 1

        assert self._executor is not None
        future = self._executor.submit(self._convert_episode_to_numpy, job)
        future.add_done_callback(self._on_convert_done)
        with self._cv:
            self._future_seq_ids[future] = seq_id

    def flush(self):
        self._raise_if_not_initialized()
        if not self._active_write_mode:
            return super().flush()
        self._raise_if_failed()

        if self._fast_flush:
            with self._cv:
                self._flush_requested = True
                self._cv.notify_all()
            return

        self._wait_until_queue_drained()
        self._flush_file()

    def close(self):
        if self._hdf5_file_stream is None:
            return

        close_error: BaseException | None = None
        if self._active_write_mode:
            try:
                self._wait_until_queue_drained()
                self._flush_file()
            except BaseException as exc:
                close_error = exc
            finally:
                self._stop_async_workers()

        if self._profile and self._active_write_mode:
            print(
                "[ASYNC HDF5] "
                f"workers={self._worker_count} queue={self._queue_size} "
                f"enqueue_block_s={self._timing_enqueue_blocked_s:.4f} "
                f"max_block_s={self._max_queue_block_s:.4f} "
                f"convert_s={self._timing_convert_s:.4f} "
                f"write_s={self._timing_write_s:.4f} "
                f"flush_s={self._timing_flush_s:.4f} "
                f"flush_count={self._flush_count}"
            )

        with self._h5_lock:
            super().close()
        self._closed = True
        self._active_write_mode = False
        self._fatal_error = None
        if close_error is not None:
            raise close_error

    def _start_threads(self):
        self._executor = ThreadPoolExecutor(max_workers=self._worker_count, thread_name_prefix="hdf5-convert")
        self._stop_writer = False
        self._flush_requested = False
        self._writer_thread = threading.Thread(target=self._writer_loop, name="hdf5-writer", daemon=True)
        self._writer_thread.start()

    def _stop_async_workers(self):
        with self._cv:
            self._stop_writer = True
            self._cv.notify_all()

        if self._writer_thread is not None:
            self._writer_thread.join()
            self._writer_thread = None

        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

        with self._cv:
            self._pending_converted.clear()
            self._future_seq_ids.clear()
            self._reserved_demo_ids.clear()
            self._seq_to_demo_id.clear()
            self._outstanding_jobs = 0

    def _reserve_job_metadata(self, demo_id: int | None) -> tuple[int, int, bool]:
        with self._cv:
            self._raise_if_failed()
            seq_id = self._next_seq_id
            self._next_seq_id += 1
            is_default_demo_id = demo_id is None
            resolved_demo_id = self._next_default_demo_id if is_default_demo_id else int(demo_id)
            if is_default_demo_id:
                self._next_default_demo_id += 1

            if resolved_demo_id in self._reserved_demo_ids:
                raise ValueError(f"Episode group 'demo_{resolved_demo_id}' already reserved in pending queue")
            with self._h5_lock:
                if f"demo_{resolved_demo_id}" in self._hdf5_data_group:
                    raise ValueError(f"Episode group 'demo_{resolved_demo_id}' already exists in the dataset")
            self._reserved_demo_ids.add(resolved_demo_id)
            self._seq_to_demo_id[seq_id] = resolved_demo_id
            return seq_id, resolved_demo_id, is_default_demo_id

    def _release_reserved_demo_id(self, demo_id: int, seq_id: int | None = None):
        with self._cv:
            self._reserved_demo_ids.discard(demo_id)
            if seq_id is not None:
                self._seq_to_demo_id.pop(seq_id, None)
            self._cv.notify_all()

    def _on_convert_done(self, future: Future):
        with self._cv:
            seq_id = self._future_seq_ids.pop(future, None)
        if seq_id is None:
            return

        try:
            converted_job = future.result()
            self._timing_convert_s += converted_job.convert_time_s
        except BaseException as exc:
            wrapped_exc = RuntimeError(f"Failed converting episode seq={seq_id}: {exc}")
            wrapped_exc.__cause__ = exc
            self._set_fatal_error(wrapped_exc)
            self._slots.release()
            with self._cv:
                demo_id = self._seq_to_demo_id.pop(seq_id, None)
                if demo_id is not None:
                    self._reserved_demo_ids.discard(demo_id)
                self._outstanding_jobs = max(0, self._outstanding_jobs - 1)
                self._cv.notify_all()
            return

        with self._cv:
            self._pending_converted[seq_id] = converted_job
            self._cv.notify_all()

    def _writer_loop(self):
        last_flush_time = time.monotonic()
        writes_since_flush = 0
        while True:
            should_flush = False
            job = None
            with self._cv:
                while True:
                    if self._fatal_error is not None:
                        return

                    if self._next_seq_to_write in self._pending_converted:
                        job = self._pending_converted.pop(self._next_seq_to_write)
                        self._next_seq_to_write += 1
                        break

                    if self._stop_writer and self._outstanding_jobs == 0:
                        if self._flush_requested:
                            should_flush = True
                            self._flush_requested = False
                        else:
                            return
                        break

                    if self._flush_requested:
                        should_flush = True
                        self._flush_requested = False
                        break

                    self._cv.wait(timeout=0.1)

            if should_flush:
                self._flush_file()
                last_flush_time = time.monotonic()
                writes_since_flush = 0
                continue

            if job is None:
                continue

            try:
                write_start = time.perf_counter()
                self._write_converted_episode(job)
                self._timing_write_s += time.perf_counter() - write_start
            except BaseException as exc:
                wrapped_exc = RuntimeError(f"Failed writing episode seq={job.seq_id}: {exc}")
                wrapped_exc.__cause__ = exc
                self._set_fatal_error(wrapped_exc)
                with self._cv:
                    self._reserved_demo_ids.discard(job.demo_id)
                    self._seq_to_demo_id.pop(job.seq_id, None)
                    self._outstanding_jobs = max(0, self._outstanding_jobs - 1)
                    self._cv.notify_all()
                return
            finally:
                self._slots.release()

            with self._cv:
                self._outstanding_jobs = max(0, self._outstanding_jobs - 1)
                self._reserved_demo_ids.discard(job.demo_id)
                self._seq_to_demo_id.pop(job.seq_id, None)
                self._cv.notify_all()

            writes_since_flush += 1
            now = time.monotonic()
            if self._fast_flush and (
                writes_since_flush >= self._flush_every_episodes or (now - last_flush_time) >= self._flush_every_seconds
            ):
                self._flush_file()
                writes_since_flush = 0
                last_flush_time = now

    def _convert_episode_to_numpy(self, job: _RawEpisodeJob) -> _ConvertedEpisodeJob:
        start = time.perf_counter()

        def convert(value):
            if isinstance(value, dict):
                return {sub_key: convert(sub_value) for sub_key, sub_value in value.items()}
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                return value
            return np.array(value)

        np_data = {key: convert(value) for key, value in job.data.items()}
        return _ConvertedEpisodeJob(
            seq_id=job.seq_id,
            demo_id=job.demo_id,
            is_default_demo_id=job.is_default_demo_id,
            np_data=np_data,
            num_samples=job.num_samples,
            seed=job.seed,
            success=job.success,
            convert_time_s=time.perf_counter() - start,
        )

    def _write_converted_episode(self, job: _ConvertedEpisodeJob):
        episode_group_name = f"demo_{job.demo_id}"
        with self._h5_lock:
            if episode_group_name in self._hdf5_data_group:
                raise ValueError(f"Episode group '{episode_group_name}' already exists in the dataset")

            h5_episode_group = self._hdf5_data_group.create_group(episode_group_name)
            h5_episode_group.attrs["num_samples"] = job.num_samples
            if job.seed is not None:
                h5_episode_group.attrs["seed"] = job.seed
            if job.success is not None:
                h5_episode_group.attrs["success"] = job.success

            def write_dataset_recursive(group, key, value):
                if isinstance(value, dict):
                    key_group = group.create_group(key)
                    for sub_key, sub_value in value.items():
                        write_dataset_recursive(key_group, sub_key, sub_value)
                else:
                    group.create_dataset(key, data=value, compression="gzip")

            for key, value in job.np_data.items():
                write_dataset_recursive(h5_episode_group, key, value)

            self._hdf5_data_group.attrs["total"] += job.num_samples
            if job.is_default_demo_id:
                self._demo_count += 1

    def _wait_until_queue_drained(self):
        with self._cv:
            while self._outstanding_jobs > 0:
                self._raise_if_failed()
                self._cv.wait(timeout=0.1)
        self._raise_if_failed()

    def _flush_file(self):
        self._raise_if_failed()
        start = time.perf_counter()
        with self._h5_lock:
            self._hdf5_file_stream.flush()
        self._timing_flush_s += time.perf_counter() - start
        self._flush_count += 1

    def _set_fatal_error(self, exc: BaseException):
        with self._cv:
            if self._fatal_error is None:
                self._fatal_error = exc
            self._cv.notify_all()

    def _raise_if_failed(self):
        if self._fatal_error is not None:
            raise RuntimeError("Async HDF5 writer failed. See chained exception for root cause.") from self._fatal_error

    def _ensure_writable(self):
        if self._closed:
            raise RuntimeError("HDF5 dataset file handler is already closed")
