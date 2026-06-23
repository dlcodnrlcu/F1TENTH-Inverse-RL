"""Extract DDQN rollout trajectories for AIRL.

This mirrors the evaluation logic in ``pkg/src/pkg/laptime_57.340.py``:
108-sector LiDAR min pooling, tanh-normalized speed, previous steering,
greedy DDQN action selection, steering EMA, and the max-speed-dependent
discrete action speed schedule.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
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

LIDAR_MIN = 0.0
LIDAR_MAX = 30.0
LIDAR_SECTORS = 108
STATE_DIM = 110
SMOOTHING_ALPHA = 0.3


class Qnet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 128)
        self.fc4 = nn.Linear(128, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

    @torch.no_grad()
    def action(self, obs: torch.Tensor) -> int:
        return int(self.forward(obs).argmax().item())

    @torch.no_grad()
    def greedy_action_and_values(self, obs: torch.Tensor) -> tuple[int, torch.Tensor]:
        values = self.forward(obs)
        return int(values.argmax().item()), values.squeeze(0)


def preprocess_lidar_min_pool(ranges: np.ndarray, num_sectors: int = LIDAR_SECTORS) -> np.ndarray:
    split_ranges = np.array_split(np.asarray(ranges, dtype=np.float32), num_sectors)
    return np.asarray([np.min(sector) for sector in split_ranges], dtype=np.float32)


def convert_range(value: np.ndarray, input_range: tuple[float, float], output_range: tuple[float, float]) -> np.ndarray:
    in_min, in_max = input_range
    out_min, out_max = output_range
    return (((value - in_min) * (out_max - out_min)) / (in_max - in_min)) + out_min


def obs_for_state(obs: dict, lidar_noise_std: float, rng: np.random.Generator) -> dict:
    if lidar_noise_std <= 0.0:
        return obs

    noisy_obs = copy.copy(obs)
    noisy_scans = np.array(obs["scans"], copy=True)
    noisy_scans[0] += rng.normal(0.0, lidar_noise_std, size=noisy_scans[0].shape)
    noisy_scans[0] = np.clip(noisy_scans[0], LIDAR_MIN, LIDAR_MAX)
    noisy_obs["scans"] = noisy_scans
    return noisy_obs


def define_state(obs: dict, prev_steer: float) -> np.ndarray:
    lidar = np.clip(preprocess_lidar_min_pool(obs["scans"][0]), LIDAR_MIN, LIDAR_MAX)
    lidar_point = convert_range(lidar, (LIDAR_MIN, LIDAR_MAX), (-1.0, 1.0)).astype(np.float32)
    car_speed = np.tanh(float(obs["linear_vels_x"][0]) / 10.0)
    state = np.concatenate([lidar_point, np.asarray([car_speed, prev_steer], dtype=np.float32)]).astype(np.float32)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"Expected state shape {(STATE_DIM,)}, got {state.shape}")
    return state


def decode_action(action_id: int, prev_steer: float, current_eval_max: float) -> tuple[float, float]:
    target_steer = (int(action_id) - 2) * (math.pi / 30.0)
    steer = (SMOOTHING_ALPHA * target_steer) + ((1.0 - SMOOTHING_ALPHA) * prev_steer)

    if current_eval_max >= 10.0:
        if action_id == 2:
            speed = current_eval_max
        elif action_id in (1, 3):
            speed = current_eval_max * 0.88
        else:
            speed = current_eval_max * 0.52
    else:
        if action_id == 2:
            speed = current_eval_max
        elif action_id in (1, 3):
            speed = current_eval_max * 0.85
        else:
            speed = current_eval_max * 0.60

    return float(steer), float(speed)


def load_waypoints(track: str) -> np.ndarray:
    waypoints = np.genfromtxt(PKG_DIR / "maps" / f"{track}_centerline.csv", delimiter=",")
    return np.flip(waypoints, axis=0)


def pose_from_waypoint(waypoints: np.ndarray, start_idx: int, heading_offset: float = 0.0) -> np.ndarray:
    idx = int(start_idx) % len(waypoints)
    next_idx = (idx + 1) % len(waypoints)
    x, y = waypoints[idx][:2]
    dx = waypoints[next_idx][0] - x
    dy = waypoints[next_idx][1] - y
    theta = np.arctan2(dy, dx) + heading_offset
    return np.asarray([[x, y, theta]], dtype=np.float64)


def append_step(
    storage: dict[str, list],
    *,
    state: np.ndarray,
    next_state: np.ndarray,
    action_id: int,
    log_policy_prob: float,
    executed_steer: float,
    executed_speed: float,
    max_speed: float,
    prev_steer: float,
    obs: dict,
    done: bool,
    start_index: int,
    episode_id: int,
    dataset_type: str,
) -> None:
    storage["state"].append(state.astype(np.float32))
    storage["next_state"].append(next_state.astype(np.float32))
    storage["action_id"].append(int(action_id))
    storage["log_policy_prob"].append(float(log_policy_prob))
    storage["executed_steer"].append(float(executed_steer))
    storage["executed_speed"].append(float(executed_speed))
    storage["max_speed"].append(float(max_speed))
    storage["prev_steer"].append(float(prev_steer))
    storage["position"].append(np.asarray([obs["poses_x"][0], obs["poses_y"][0], obs["poses_theta"][0]], dtype=np.float32))
    storage["velocity"].append(float(obs["linear_vels_x"][0]))
    storage["collision"].append(float(obs["collisions"][0]))
    storage["lap_count"].append(int(obs["lap_counts"][0]))
    storage["lap_time"].append(float(obs["lap_times"][0]))
    storage["done"].append(bool(done))
    storage["start_index"].append(int(start_index))
    storage["episode_id"].append(int(episode_id))
    storage["dataset_type"].append(str(dataset_type))


def empty_storage() -> dict[str, list]:
    return {
        "state": [],
        "next_state": [],
        "action_id": [],
        "log_policy_prob": [],
        "executed_steer": [],
        "executed_speed": [],
        "max_speed": [],
        "prev_steer": [],
        "position": [],
        "velocity": [],
        "collision": [],
        "lap_count": [],
        "lap_time": [],
        "done": [],
        "start_index": [],
        "episode_id": [],
        "dataset_type": [],
    }


def choose_action(
    q: Qnet,
    state: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[int, float]:
    obs_tensor = torch.from_numpy(state).float().unsqueeze(0)
    greedy_action, _values = q.greedy_action_and_values(obs_tensor)
    n_actions = 5
    epsilon = float(np.clip(epsilon, 0.0, 1.0))
    if epsilon > 0.0 and rng.random() < epsilon:
        action_id = int(rng.integers(0, n_actions))
    else:
        action_id = greedy_action
    if epsilon <= 0.0:
        log_policy_prob = 0.0 if action_id == greedy_action else -np.inf
    elif action_id == greedy_action:
        log_policy_prob = math.log((1.0 - epsilon) + (epsilon / n_actions))
    else:
        log_policy_prob = math.log(epsilon / n_actions)
    return action_id, float(log_policy_prob)


def extend_storage(storage: dict[str, list], episode_storage: dict[str, list]) -> None:
    for key, values in episode_storage.items():
        storage[key].extend(values)


def episode_is_success(episode_storage: dict[str, list]) -> bool:
    if not episode_storage["state"]:
        return False
    collision_free = max(episode_storage["collision"]) <= 0.0
    completed_two_laps = max(episode_storage["lap_count"]) >= 2
    ended = bool(episode_storage["done"][-1])
    return collision_free and completed_two_laps and ended


def summarize(path: Path, arrays: dict[str, np.ndarray]) -> dict[str, object]:
    episode_ids = np.unique(arrays["episode_id"])
    collisions = arrays["collision"].astype(float)
    lap_count = arrays["lap_count"].astype(int)
    lap_time = arrays["lap_time"].astype(float)
    done = arrays["done"].astype(bool)

    episode_completion = []
    episode_collision = []
    for episode_id in episode_ids:
        mask = arrays["episode_id"] == episode_id
        episode_completion.append(bool(np.max(lap_count[mask]) >= 2))
        episode_collision.append(bool(np.max(collisions[mask]) > 0))

    return {
        "path": str(path),
        "transitions": int(len(arrays["state"])),
        "episodes": int(len(episode_ids)),
        "unique_start_indices": int(len(np.unique(arrays["start_index"]))),
        "collision_rate": float(np.mean(collisions)) if len(collisions) else 0.0,
        "episode_collision_rate": float(np.mean(episode_collision)) if episode_collision else 0.0,
        "completion_rate": float(np.mean(episode_completion)) if episode_completion else 0.0,
        "done_count": int(np.sum(done)),
        "max_lap_count": int(np.max(lap_count)) if len(lap_count) else 0,
        "max_lap_time": float(np.max(lap_time)) if len(lap_time) else 0.0,
        "state_dim": int(arrays["state"].shape[1]) if arrays["state"].ndim == 2 else 0,
    }


def collect(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    import gym
    import f110_gym  # noqa: F401

    waypoints = load_waypoints(args.track)
    start_indices = [int(part.strip()) for part in args.start_indices.split(",") if part.strip()]
    if not start_indices:
        raise ValueError("At least one start index is required.")
    rng = np.random.default_rng(args.seed)

    q = Qnet()
    try:
        state_dict = torch.load(args.model, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(args.model, map_location="cpu")
    q.load_state_dict(state_dict)
    q.eval()

    env = gym.make("f110_gym:f110-v1", map=str(PKG_DIR / "maps" / args.track), map_ext=".png", num_agents=1)
    storage = empty_storage()
    accepted_episodes = 0
    attempted_episodes = 0
    rejected_episodes = 0
    max_attempts = args.max_attempts if args.max_attempts is not None else max(args.episodes * 5, args.episodes)

    try:
        while accepted_episodes < args.episodes and attempted_episodes < max_attempts:
            episode_storage = empty_storage()
            start_idx = start_indices[attempted_episodes % len(start_indices)]
            heading_offset = rng.normal(0.0, args.heading_perturb_std) if args.heading_perturb_std > 0.0 else 0.0
            speed_scale = 1.0 + rng.normal(0.0, args.speed_perturb_std) if args.speed_perturb_std > 0.0 else 1.0
            current_max_speed = max(1.0, args.max_speed * speed_scale)

            obs, _, done, _ = env.reset(poses=pose_from_waypoint(waypoints, start_idx, heading_offset))
            prev_steer = 0.0
            state = define_state(obs_for_state(obs, args.lidar_noise_std, rng), prev_steer)

            for _step in range(args.max_steps):
                if args.render:
                    env.render(mode="human_fast")

                action_id, log_policy_prob = choose_action(q, state, args.epsilon, rng)
                steer, speed = decode_action(action_id, prev_steer, current_max_speed)
                if args.steering_perturb_std > 0.0:
                    steer += float(rng.normal(0.0, args.steering_perturb_std))
                action = np.asarray([[steer, speed]], dtype=np.float32)
                next_obs, _, done, _ = env.step(action)
                next_state = define_state(obs_for_state(next_obs, args.lidar_noise_std, rng), steer)

                append_step(
                    episode_storage,
                    state=state,
                    next_state=next_state,
                    action_id=action_id,
                    log_policy_prob=log_policy_prob,
                    executed_steer=steer,
                    executed_speed=speed,
                    max_speed=current_max_speed,
                    prev_steer=prev_steer,
                    obs=next_obs,
                    done=done,
                    start_index=start_idx,
                    episode_id=accepted_episodes,
                    dataset_type=args.dataset_type,
                )

                state = next_state
                prev_steer = steer
                if done:
                    break

            attempted_episodes += 1
            if not args.success_only or episode_is_success(episode_storage):
                extend_storage(storage, episode_storage)
                accepted_episodes += 1
            else:
                rejected_episodes += 1
    finally:
        env.close()

    arrays = {key: np.asarray(values) for key, values in storage.items()}
    if len(arrays["state"]) == 0:
        raise RuntimeError(
            "No episodes were accepted. Try smaller noise, larger --max-attempts, "
            "or omit --success-only for debugging."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)

    summary = summarize(args.output, arrays)
    summary["attempted_episodes"] = int(attempted_episodes)
    summary["rejected_episodes"] = int(rejected_episodes)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)

    return arrays, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--track", type=str, default="Oschersleben")
    parser.add_argument("--start-indices", type=str, default="136")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--max-speed", type=float, default=10.7)
    parser.add_argument("--heading-perturb-std", type=float, default=0.0)
    parser.add_argument("--lidar-noise-std", type=float, default=0.0)
    parser.add_argument("--steering-perturb-std", type=float, default=0.0)
    parser.add_argument("--speed-perturb-std", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--dataset-type", type=str, default="expert_ddqn")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--success-only", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    arrays, summary = collect(args)
    print(f"Saved trajectory dataset to {args.output}")
    print(f"state: {arrays['state'].shape}, next_state: {arrays['next_state'].shape}")
    print(summary)


if __name__ == "__main__":
    main()
