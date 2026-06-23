"""Evaluate trained DDQN policies on one or more maps.

This script is intended for transfer evaluation: train policies on one track
(for example Oschersleben), then evaluate the saved Q-network checkpoints on
other maps without further learning.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "pkg" / "src" / "pkg"
GYM_DIR = REPO_ROOT / "gym"
if str(GYM_DIR) not in sys.path:
    sys.path.insert(0, str(GYM_DIR))

import gym  # noqa: E402
import f110_gym  # noqa: F401,E402


LIDAR_MIN = 0.0
LIDAR_MAX = 30.0
STATE_DIM = 110
SMOOTHING_ALPHA = 0.3


class QNet(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = 5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 128)
        self.fc4 = nn.Linear(128, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

    @torch.no_grad()
    def action(self, state: np.ndarray) -> int:
        x = torch.from_numpy(state).float().unsqueeze(0)
        return int(self.forward(x).argmax().item())


def preprocess_lidar_min_pool(ranges: np.ndarray, num_sectors: int = 108) -> np.ndarray:
    split_ranges = np.array_split(np.asarray(ranges, dtype=np.float32), num_sectors)
    return np.asarray([np.min(sector) for sector in split_ranges], dtype=np.float32)


def convert_range(value: np.ndarray, input_range: tuple[float, float], output_range: tuple[float, float]) -> np.ndarray:
    in_min, in_max = input_range
    out_min, out_max = output_range
    return (((value - in_min) * (out_max - out_min)) / (in_max - in_min)) + out_min


def define_state(obs: dict, prev_steer: float) -> np.ndarray:
    lidar = np.clip(preprocess_lidar_min_pool(obs["scans"][0]), LIDAR_MIN, LIDAR_MAX)
    lidar_point = convert_range(lidar, (LIDAR_MIN, LIDAR_MAX), (-1.0, 1.0)).astype(np.float32)
    car_speed = np.tanh(float(obs["linear_vels_x"][0]) / 10.0)
    return np.concatenate([lidar_point, np.asarray([car_speed, prev_steer], dtype=np.float32)]).astype(np.float32)


def action_to_control(action_id: int, prev_steer: float, max_speed: float) -> tuple[float, float]:
    target_steer = (int(action_id) - 2) * (np.pi / 30.0)
    steer = (SMOOTHING_ALPHA * target_steer) + ((1.0 - SMOOTHING_ALPHA) * prev_steer)
    if max_speed >= 10.0:
        speed = max_speed if action_id == 2 else max_speed * (0.88 if action_id in (1, 3) else 0.52)
    else:
        speed = max_speed if action_id == 2 else max_speed * (0.85 if action_id in (1, 3) else 0.60)
    return float(steer), float(speed)


def centerline_name(track: str) -> str:
    if track.upper() == "SILVERSTONE":
        return "Silverstone_centerline.csv"
    if track.upper() == "SOCHI":
        return "Sochi_centerline.csv"
    return f"{track}_centerline.csv"


def load_waypoints(track: str) -> np.ndarray:
    path = PKG_DIR / "maps" / centerline_name(track)
    waypoints = np.genfromtxt(path, delimiter=",", comments="#")
    return np.flip(waypoints, axis=0)


def make_env(track: str, seed: int):
    return gym.make(
        "f110_gym:f110-v1",
        map=str(PKG_DIR / "maps" / track),
        map_ext=".png",
        num_agents=1,
        seed=seed,
    )


def pose_from_waypoint(waypoints: np.ndarray, start_idx: int) -> np.ndarray:
    idx = int(start_idx) % len(waypoints)
    next_idx = (idx + 1) % len(waypoints)
    x, y = waypoints[idx][:2]
    dx = waypoints[next_idx][0] - x
    dy = waypoints[next_idx][1] - y
    theta = np.arctan2(dy, dx)
    return np.asarray([[x, y, theta]], dtype=np.float32)


def load_policy(path: Path) -> QNet:
    q = QNet()
    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location="cpu")
    q.load_state_dict(state_dict)
    q.eval()
    return q


def parse_policy(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    label, path = value.split("=", 1)
    return label.strip(), Path(path.strip())


def infer_checkpoint_max_speed(path: Path) -> float:
    match = re.search(r"_episode_(\d+)$", path.stem)
    if match is None:
        raise ValueError(
            f"Cannot infer max_speed from checkpoint name without '_episode_N': {path}. "
            "Use --max-speed-override if this is intentional."
        )
    episode = int(match.group(1))
    train_csv = path.parent.parent / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(
            f"Cannot infer max_speed because train log is missing: {train_csv}. "
            "Use --max-speed-override if this checkpoint was moved."
        )

    with train_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["episode"]) == episode:
                return float(row["max_speed"])
    raise ValueError(f"Episode {episode} from {path.name} was not found in {train_csv}.")


def parse_ints(value: str | None) -> list[int] | None:
    if value is None or not value.strip():
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def evaluate_episode(
    q: QNet,
    env,
    waypoints: np.ndarray,
    start_idx: int,
    max_speed: float,
    max_steps: int,
    render: str,
) -> dict[str, object]:
    obs, _, done, _ = env.reset(poses=pose_from_waypoint(waypoints, start_idx))
    prev_steer = 0.0
    state = define_state(obs, prev_steer)
    steps = 0

    while not done and steps < max_steps:
        if render != "none":
            env.render(mode=render)
        action_id = q.action(state)
        steer, speed = action_to_control(action_id, prev_steer, max_speed)
        obs, _, done, _ = env.step(np.asarray([[steer, speed]], dtype=np.float32))
        state = define_state(obs, steer)
        prev_steer = steer
        steps += 1

    lap_count = int(obs["lap_counts"][0])
    collision = int(bool(obs["collisions"][0]))
    return {
        "start_idx": int(start_idx),
        "steps": int(steps),
        "lap_time": float(obs["lap_times"][0]),
        "lap_count": lap_count,
        "success": int(lap_count >= 2 and collision == 0 and bool(done)),
        "collision": collision,
        "done": int(bool(done)),
        "timed_out": int(not done),
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    successes = [int(row["success"]) for row in rows]
    collisions = [int(row["collision"]) for row in rows]
    lap_times = [float(row["lap_time"]) for row in rows]
    successful_laps = [float(row["lap_time"]) for row in rows if int(row["success"])]
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean(successes)) if rows else 0.0,
        "collision_rate": float(np.mean(collisions)) if rows else 0.0,
        "mean_lap_time": float(np.mean(lap_times)) if rows else 0.0,
        "median_lap_time": float(np.median(lap_times)) if rows else 0.0,
        "best_success_lap_time": float(np.min(successful_laps)) if successful_laps else None,
        "mean_lap_count": float(np.mean([int(row["lap_count"]) for row in rows])) if rows else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", action="append", required=True, help="label=path or path. Repeatable.")
    parser.add_argument("--tracks", type=str, default="Oschersleben,SOCHI,SILVERSTONE")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument(
        "--max-speed-override",
        type=float,
        default=None,
        help="Override policy checkpoint max_speed inference. Prefer leaving this unset.",
    )
    parser.add_argument("--start-indices", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "policy_transfer_eval")
    parser.add_argument("--render", choices=["none", "human", "human_fast"], default="none")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.out_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    policies = []
    for label, path in map(parse_policy, args.policy):
        max_speed = args.max_speed_override if args.max_speed_override is not None else infer_checkpoint_max_speed(path)
        policies.append((label, load_policy(path), path, max_speed))
    tracks = [track.strip() for track in args.tracks.split(",") if track.strip()]
    requested_starts = parse_ints(args.start_indices)

    all_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for track in tracks:
        waypoints = load_waypoints(track)
        start_indices = requested_starts
        if start_indices is None:
            start_indices = [random.randint(0, len(waypoints) - 1) for _ in range(args.episodes)]
        else:
            start_indices = [start_indices[i % len(start_indices)] for i in range(args.episodes)]

        env = make_env(track, args.seed)
        try:
            for policy_label, q, policy_path, policy_max_speed in policies:
                rows = []
                for episode, start_idx in enumerate(start_indices):
                    result = evaluate_episode(q, env, waypoints, start_idx, policy_max_speed, args.max_steps, args.render)
                    row = {
                        "policy": policy_label,
                        "policy_path": str(policy_path),
                        "track": track,
                        "episode": episode,
                        "max_speed": policy_max_speed,
                        **result,
                    }
                    rows.append(row)
                    all_rows.append(row)
                summary = {
                    "policy": policy_label,
                    "policy_path": str(policy_path),
                    "track": track,
                    "max_speed": policy_max_speed,
                    **summarize(rows),
                }
                summary_rows.append(summary)
                print(summary, flush=True)
        finally:
            env.close()

    detail_path = run_dir / "episodes.csv"
    summary_path = run_dir / "summary.csv"
    json_path = run_dir / "summary.json"

    with detail_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"saved_detail={detail_path}")
    print(f"saved_summary={summary_path}")


if __name__ == "__main__":
    main()
