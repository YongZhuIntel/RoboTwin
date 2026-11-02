"""RoboTwin client for the HOST WebSocket inference service."""
from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
import sys

import numpy as np


def _default_demo_path(usr_args: dict) -> Path:
    explicit_path = usr_args.get("demo_hdf5")
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    task = usr_args.get("demo_task") or usr_args["task_name"]
    episode = int(usr_args.get("demo_episode", 3))
    embodiment = usr_args.get("demo_embodiment", "aloha-agilex")
    return (
        Path(__file__).resolve().parents[1]
        / "data"
        / task
        / f"{embodiment}_clean"
        / "data"
        / f"episode{episode}.hdf5"
    ).resolve()


def _resample_indices(count: int, source_fps: int, target_fps: int) -> np.ndarray:
    # Must match resample_indices in HOST policy_training/scripts/prepare_robotwin_xpu_data.py,
    # which resampled every training episode (and its demonstration peers).
    if count < 2 or not 1 <= target_fps <= source_fps:
        raise ValueError("Need at least two frames and 1 <= target_fps <= source_fps")
    return np.unique(np.rint(np.arange(0, count - 1 + 1e-8, source_fps / target_fps)).astype(int))


def _load_demo_frames(path: Path, source_fps: int, target_fps: int) -> dict:
    import h5py
    from PIL import Image

    frames = {}
    with h5py.File(path, "r") as episode:
        for camera in ("head_camera", "left_camera", "right_camera"):
            images = episode[f"observation/{camera}/rgb"]
            indices = _resample_indices(len(images), source_fps, target_fps)
            frames[camera] = []
            for index in indices:
                with Image.open(BytesIO(bytes(images[index]))) as image:
                    frames[camera].append(np.array(image.convert("RGB")))
    lengths = [len(camera_frames) for camera_frames in frames.values()]
    if min(lengths) == 0 or len(set(lengths)) != 1:
        raise ValueError(f"Invalid demonstration camera lengths in {path}: {lengths}")
    return frames


class HostRobotwinClient:
    def __init__(self, host: str, port: int, demo_hdf5: Path, source_fps: int, target_fps: int):
        self._demo_frames = _load_demo_frames(demo_hdf5, source_fps, target_fps)
        lingbot_root = os.environ.get(
            "LINGBOT_VLA_ROOT", "/llm/zhuyong/vla/lingbot-vla"
        )
        if not Path(lingbot_root).is_dir():
            raise FileNotFoundError(
                f"LingBot WebSocket client not found at {lingbot_root}; "
                "set LINGBOT_VLA_ROOT to its repository root."
            )
        sys.path.insert(0, lingbot_root)
        from deploy.websocket_client_policy import WebsocketClientPolicy

        self._client = WebsocketClientPolicy(host=host, port=port)

    def reset(self):
        response = self._client.infer(
            {"reset": True, "demo_frames": self._demo_frames}
        )
        if not response.get("reset"):
            raise RuntimeError(f"HOST server rejected reset: {response}")

    def infer(self, observation: dict) -> dict:
        return self._client.infer(observation)


def get_model(usr_args):
    demo_hdf5 = _default_demo_path(usr_args)
    if not demo_hdf5.is_file():
        raise FileNotFoundError(
            f"RoboTwin demo HDF5 not found: {demo_hdf5}. "
            "Set demo_hdf5 or provide demo_task and demo_episode overrides."
        )
    host = usr_args.get("host", "127.0.0.1")
    port = int(usr_args.get("port", 8080))
    # Training data was resampled with these rates; the demo must use the same ones.
    source_fps = int(usr_args.get("demo_source_fps", 30))
    target_fps = int(usr_args.get("demo_target_fps", 24))
    print(f"Connecting to HOST at {host}:{port}; demo={demo_hdf5} ({source_fps}->{target_fps} fps)")
    return HostRobotwinClient(host, port, demo_hdf5, source_fps, target_fps)


def reset_model(model):
    model.reset()


def eval(TASK_ENV, model, observation):
    raw_obs = observation["observation"]
    joints = observation.get("joint_action", {})
    if "vector" not in joints:
        raise KeyError("RoboTwin observation is missing joint_action.vector")

    payload = {
        "observation.images.cam_high": np.asarray(raw_obs["head_camera"]["rgb"]),
        "observation.images.cam_left_wrist": np.asarray(raw_obs["left_camera"]["rgb"]),
        "observation.images.cam_right_wrist": np.asarray(raw_obs["right_camera"]["rgb"]),
        "observation.state": np.asarray(joints["vector"], dtype=np.float32),
        "task": TASK_ENV.get_instruction(),
    }
    response = model.infer(payload)
    if not isinstance(response, dict) or "action" not in response:
        raise RuntimeError(f"Invalid HOST inference response: {response!r}")
    actions = np.asarray(response["action"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 14:
        raise ValueError(f"HOST must return [K, 14] qpos actions, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("HOST returned non-finite qpos actions")
    for action in actions:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type="qpos")
