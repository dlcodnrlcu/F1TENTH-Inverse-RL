"""Run DDQN comparison between handcrafted and learned MLP rewards.

Both agents use the same environment, state representation, action mapping,
DDQN update, replay buffer, random starts, and hyperparameters. Only the reward
provider differs:
  - baseline: handcrafted safety/completion reward
  - mlp: learned reward from oschersleben_augmented_mlp_reward_valacc_0p70.pt
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "pkg" / "src" / "pkg"
GYM_DIR = REPO_ROOT / "gym"
if str(GYM_DIR) not in sys.path:
    sys.path.insert(0, str(GYM_DIR))

import gym  # noqa: E402


RACETRACK = "SILVERSTONE"
DEFAULT_REWARD_MODEL = REPO_ROOT / "models/irl/accuracy_targets/oschersleben_augmented_mlp_reward_valacc_0p80.pt"
DEFAULT_OUT_DIR = REPO_ROOT / "results/irl_ddqn_comparison"

LEARNING_RATE = 5e-5
GAMMA = 0.98
BUFFER_LIMIT = 50_000
BATCH_SIZE = 64
TRAIN_START = 20_000
N_STEP = 4
SMOOTHING_ALPHA = 0.3

LIDAR_MIN = 0.0
LIDAR_MAX = 30.0


class ReplayBuffer:
    def __init__(self, limit: int = BUFFER_LIMIT) -> None:
        self.buffer = collections.deque(maxlen=limit)
        self.priorities = collections.deque(maxlen=limit)
        self.max_priority = 1.0
        self.alpha = 0.6

    def put(self, transition: tuple[np.ndarray, int, float, np.ndarray, float]) -> None:
        self.buffer.append(transition)
        self.priorities.append(self.max_priority)

    def clear(self) -> None:
        self.buffer.clear()
        self.priorities.clear()
        self.max_priority = 1.0

    def size(self) -> int:
        return len(self.buffer)

    def sample(self, n_samples: int, beta: float):
        probs = np.asarray(self.priorities, dtype=np.float64)
        probs = probs / probs.sum()
        valid_len = len(self.buffer) - N_STEP
        if valid_len <= 0:
            indices = np.random.choice(len(self.buffer), n_samples, p=probs)
        else:
            valid_probs = probs[:valid_len]
            valid_probs = valid_probs / valid_probs.sum()
            indices = np.random.choice(valid_len, n_samples, p=valid_probs)

        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights = weights / weights.max()

        states, actions, rewards, next_states, done_masks = [], [], [], [], []
        for idx in indices:
            n_reward = 0.0
            discount = 1.0
            final_done_mask = 1.0
            s_n = None

            for k in range(N_STEP):
                if idx + k >= len(self.buffer):
                    break
                _, _, curr_r, curr_s_prime, curr_done_mask = self.buffer[idx + k]
                n_reward += discount * curr_r
                discount *= GAMMA
                s_n = curr_s_prime
                if curr_done_mask == 0.0:
                    final_done_mask = 0.0
                    break

            s, a, _, _, _ = self.buffer[idx]
            states.append(s)
            actions.append([a])
            rewards.append([n_reward])
            next_states.append(s_n)
            done_masks.append([final_done_mask])

        return (
            torch.tensor(np.asarray(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.asarray(next_states), dtype=torch.float32),
            torch.tensor(done_masks, dtype=torch.float32),
            indices,
            torch.tensor(weights, dtype=torch.float32),
        )

    def update_priorities(self, indices: Iterable[int], td_errors: np.ndarray) -> None:
        for idx, error in zip(indices, td_errors):
            priority = (abs(float(error)) + 1e-5) ** self.alpha
            if idx < len(self.priorities):
                self.priorities[idx] = priority
                self.max_priority = max(self.max_priority, priority)


class QNet(nn.Module):
    def __init__(self, state_dim: int = 110, action_dim: int = 5) -> None:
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

    def sample_action(self, obs: torch.Tensor, epsilon: float, force_random: bool) -> int:
        if force_random or random.random() < epsilon:
            return random.randint(0, 4)
        with torch.no_grad():
            return int(self.forward(obs).argmax().item())


class RewardMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Iterable[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def preprocess_lidar_min_pool(ranges: np.ndarray, num_sectors: int = 108) -> np.ndarray:
    split_ranges = np.array_split(ranges, num_sectors)
    return np.asarray([np.min(sector) for sector in split_ranges], dtype=np.float32)


def convert_range(value: np.ndarray, input_range: tuple[float, float], output_range: tuple[float, float]) -> np.ndarray:
    in_min, in_max = input_range
    out_min, out_max = output_range
    return (((value - in_min) * (out_max - out_min)) / (in_max - in_min)) + out_min


def define_state(obs: dict, prev_steer: float) -> np.ndarray:
    lidar_point = convert_range(preprocess_lidar_min_pool(obs["scans"][0]), (LIDAR_MIN, LIDAR_MAX), (-1.0, 1.0))
    car_speed = np.tanh(float(obs["linear_vels_x"][0]) / 10.0)
    return np.concatenate([lidar_point, np.array([car_speed, prev_steer], dtype=np.float32)]).astype(np.float32)


def action_to_control(action_id: int, prev_steer: float, current_max_speed: float) -> tuple[float, float]:
    target_steer = (action_id - 2) * (np.pi / 30.0)
    steer = (SMOOTHING_ALPHA * target_steer) + ((1.0 - SMOOTHING_ALPHA) * prev_steer)
    if current_max_speed >= 10.0:
        speed = current_max_speed if action_id == 2 else current_max_speed * (0.88 if action_id in (1, 3) else 0.52)
    else:
        speed = current_max_speed if action_id == 2 else current_max_speed * (0.85 if action_id in (1, 3) else 0.60)
    return float(steer), float(speed)


class CenterlineTracker:
    def __init__(self, waypoints: np.ndarray) -> None:
        self.waypoints = waypoints[:, :2].astype(np.float32)
        self.closest_idx = 0

    def reset(self, obs: dict) -> None:
        self.closest_idx, _ = self.closest(obs)

    def closest(self, obs: dict) -> tuple[int, float]:
        x = float(obs["poses_x"][0])
        y = float(obs["poses_y"][0])
        search_indices = [(self.closest_idx + i) % len(self.waypoints) for i in range(-10, 25)]
        dists = np.linalg.norm(self.waypoints[search_indices] - np.array([x, y], dtype=np.float32), axis=1)
        local = int(np.argmin(dists))
        idx = int(search_indices[local])
        return idx, float(dists[local])

    def progress(self, obs: dict) -> tuple[float, float, float]:
        old_idx = self.closest_idx
        new_idx, dist = self.closest(obs)
        delta = new_idx - old_idx
        if delta < -len(self.waypoints) // 2:
            delta += len(self.waypoints)
        elif delta > len(self.waypoints) // 2:
            delta -= len(self.waypoints)
        self.closest_idx = new_idx
        return float(delta), dist, float(new_idx)

    def alignment(self, obs: dict) -> float:
        idx = self.closest_idx
        next_idx = (idx + 1) % len(self.waypoints)
        wp_vec = self.waypoints[next_idx] - self.waypoints[idx]
        wp_dir = wp_vec / (np.linalg.norm(wp_vec) + 1e-6)
        theta = float(obs["poses_theta"][0])
        car_dir = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        return float(np.dot(car_dir, wp_dir))


class HandcraftedReward:
    name = "handcraft"

    def __init__(self, waypoints: np.ndarray) -> None:
        self.tracker = CenterlineTracker(waypoints)

    def reset(self, obs: dict) -> None:
        self.tracker.reset(obs)

    def __call__(
        self,
        obs: dict,
        state: np.ndarray,
        action: tuple[float, float],
        done: bool,
        prev_steer: float,
    ) -> float:
        steer, speed_cmd = action
        scan = np.asarray(obs["scans"][0], dtype=np.float32)
        n = len(scan)
        left = scan[: n // 3]
        front = scan[n // 3 : 2 * n // 3]
        right = scan[2 * n // 3 :]
        left_dist = float(np.mean(left))
        right_dist = float(np.mean(right))
        front_dist = float(np.min(front))

        progress, dist_to_centerline, _ = self.tracker.progress(obs)
        alignment = self.tracker.alignment(obs)
        speed = max(0.0, float(obs["linear_vels_x"][0]))
        center_score = 1.0 - abs(left_dist - right_dist) / (left_dist + right_dist + 1e-6)
        clearance_score = np.clip(front_dist / 4.0, 0.0, 1.0)

        reward = 0.25
        reward += 2.5 * np.clip(progress, -2.0, 4.0)
        reward += 2.0 * np.clip(alignment, -1.0, 1.0)
        reward += 1.5 * np.clip(center_score, 0.0, 1.0)
        reward += 2.0 * clearance_score
        reward += 0.08 * speed * max(0.0, alignment)
        reward -= 0.8 * abs(steer)
        reward -= 0.6 * abs(steer - prev_steer)
        reward -= 0.7 * min(dist_to_centerline, 3.0)

        if front_dist < 1.2:
            reward -= 4.0 * (1.2 - front_dist)
        if front_dist < 0.55:
            reward -= 12.0
        if alignment < 0.0:
            reward -= 4.0 * abs(alignment)
        if bool(obs["collisions"][0]):
            reward = -150.0
        elif done and int(obs["lap_counts"][0]) >= 2:
            reward += 120.0
        return float(np.clip(reward, -150.0, 150.0))


class MLPReward:
    name = "mlp"

    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        metadata = checkpoint["metadata"]
        self.mean = torch.tensor(metadata["normalization"]["mean"], dtype=torch.float32, device=device)
        self.std = torch.tensor(metadata["normalization"]["std"], dtype=torch.float32, device=device)
        self.model = RewardMLP(metadata["input_dim"], metadata["hidden_dims"], metadata["dropout"]).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.prev_lap_count = 0

    def reset(self, obs: dict) -> None:
        self.prev_lap_count = int(obs["lap_counts"][0])

    def __call__(
        self,
        obs: dict,
        state: np.ndarray,
        action: tuple[float, float],
        done: bool,
        prev_steer: float,
    ) -> float:
        steer, speed = action
        features = np.concatenate([state, np.array([steer, speed], dtype=np.float32)]).astype(np.float32)
        x = torch.tensor(features, dtype=torch.float32, device=self.device)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            reward = float(self.model(x.unsqueeze(0)).item())

        lap_count = int(obs["lap_counts"][0])
        lap_delta = max(0, lap_count - self.prev_lap_count)
        self.prev_lap_count = max(self.prev_lap_count, lap_count)

        if bool(obs["collisions"][0]):
            return -150.0

        reward = float(np.clip(reward, -20.0, 20.0))
        reward += 60.0 * lap_delta
        if done and lap_count >= 2:
            reward += 120.0
        return float(np.clip(reward, -150.0, 150.0))


def train_step(q: QNet, q_target: QNet, memory: ReplayBuffer, optimizer: optim.Optimizer, beta: float) -> float:
    losses = []
    for _ in range(10):
        s, a, r_n, s_n, done_mask, indices, weights = memory.sample(BATCH_SIZE, beta)
        q_out = q(s)
        q_a = q_out.gather(1, a)
        with torch.no_grad():
            argmax_a = q(s_n).argmax(dim=1, keepdim=True)
            max_q_prime = q_target(s_n).gather(1, argmax_a)
            target = r_n + (GAMMA**N_STEP) * max_q_prime * done_mask
        loss_each = F.smooth_l1_loss(q_a, target, reduction="none")
        loss = (weights.unsqueeze(1) * loss_each).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            td_errors = torch.abs(q_a - target).cpu().numpy().flatten()
        memory.update_priorities(indices, td_errors)
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@dataclass
class TrainConfig:
    episodes: int
    seed: int
    reward_scale: float
    initial_max_speed: float
    target_top_speed: float
    required_success: int
    print_interval: int
    out_dir: Path
    render: str


def make_env(seed: int):
    return gym.make(
        "f110_gym:f110-v1",
        map=str(PKG_DIR / "maps" / RACETRACK),
        map_ext=".png",
        num_agents=1,
        seed=seed,
    )


def run_training(reward_provider, waypoints: np.ndarray, config: TrainConfig) -> Path:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    run_dir = config.out_dir / reward_provider.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.csv"
    model_dir = run_dir / "models"
    model_dir.mkdir(exist_ok=True)

    env = make_env(config.seed)
    q = QNet()
    q_target = QNet()
    q_target.load_state_dict(q.state_dict())
    memory = ReplayBuffer()
    optimizer = optim.Adam(q.parameters(), lr=LEARNING_RATE)

    current_max_speed = config.initial_max_speed
    consecutive_success = 0
    base_epsilon = 1.0
    fastlap = float("inf")
    best_model_path = model_dir / "latest.pt"
    last_loss = 0.0

    fieldnames = [
        "episode",
        "reward_name",
        "episode_reward",
        "lap_time",
        "lap_count",
        "success",
        "collision",
        "steps",
        "epsilon",
        "buffer_size",
        "max_speed",
        "train_loss",
    ]
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for episode in range(config.episodes):
            base_epsilon = max(0.01, base_epsilon * 0.998)
            epsilon = base_epsilon
            beta = min(1.0, 0.4 + 0.6 * (episode / max(1, config.episodes)))

            random_idx = random.randint(0, len(waypoints) - 1)
            start_x, start_y = waypoints[random_idx][:2]
            next_idx = (random_idx + 1) % len(waypoints)
            dx = waypoints[next_idx][0] - start_x
            dy = waypoints[next_idx][1] - start_y
            poses = np.array([[start_x, start_y, np.arctan2(dy, dx)]], dtype=np.float32)

            obs, _, done, _ = env.reset(poses=poses)
            reward_provider.reset(obs)
            prev_steer = 0.0
            state = define_state(obs, prev_steer)
            episode_reward = 0.0
            steps = 0

            while not done:
                if config.render != "none":
                    env.render(mode=config.render)
                force_random = current_max_speed == config.initial_max_speed and memory.size() < TRAIN_START
                action_id = q.sample_action(torch.from_numpy(state).float(), epsilon, force_random)
                steer, speed = action_to_control(action_id, prev_steer, current_max_speed)
                obs, _, done, _ = env.step(np.array([[steer, speed]], dtype=np.float32))
                next_state = define_state(obs, steer)

                reward = reward_provider(obs, state, (steer, speed), done, prev_steer)
                done_mask = 0.0 if done else 1.0
                memory.put((state, action_id, reward / config.reward_scale, next_state, done_mask))

                state = next_state
                prev_steer = steer
                episode_reward += reward
                steps += 1

            success = int(obs["lap_counts"][0]) >= 2
            collision = bool(obs["collisions"][0])
            lap_time = float(obs["lap_times"][0])

            if success:
                consecutive_success += 1
                if consecutive_success >= config.required_success and current_max_speed < config.target_top_speed:
                    speed_step = 0.1 if current_max_speed >= 10.0 else 0.2
                    current_max_speed = min(config.target_top_speed, current_max_speed + speed_step)
                    memory.clear()
                    base_epsilon = min(0.4, epsilon + 0.25)
                    consecutive_success = 0
                if lap_time < fastlap:
                    fastlap = lap_time
                    best_model_path = model_dir / f"best_lap_{lap_time:.2f}_episode_{episode}.pt"
                    torch.save(q.state_dict(), best_model_path)
            else:
                consecutive_success = 0

            should_train = (
                current_max_speed == config.initial_max_speed
                and memory.size() > TRAIN_START
            ) or (
                current_max_speed > config.initial_max_speed
                and memory.size() > BATCH_SIZE
            )
            if should_train:
                last_loss = train_step(q, q_target, memory, optimizer, beta)

            if episode % config.print_interval == 0 and episode != 0:
                q_target.load_state_dict(q.state_dict())
                print(
                    f"[{reward_provider.name}] episode={episode} reward={episode_reward:.2f} "
                    f"lap={lap_time:.3f} success={success} buffer={memory.size()} "
                    f"eps={epsilon:.3f} max_speed={current_max_speed:.1f}",
                    flush=True,
                )

            writer.writerow(
                {
                    "episode": episode,
                    "reward_name": reward_provider.name,
                    "episode_reward": episode_reward,
                    "lap_time": lap_time,
                    "lap_count": int(obs["lap_counts"][0]),
                    "success": int(success),
                    "collision": int(collision),
                    "steps": steps,
                    "epsilon": epsilon,
                    "buffer_size": memory.size(),
                    "max_speed": current_max_speed,
                    "train_loss": last_loss,
                }
            )
            f.flush()

    torch.save(q.state_dict(), model_dir / "final.pt")
    env.close()
    summary_path = run_dir / "summary.json"
    summary = {
        "reward_name": reward_provider.name,
        "episodes": config.episodes,
        "seed": config.seed,
        "fastlap": None if fastlap == float("inf") else fastlap,
        "best_model_path": str(best_model_path),
        "log_path": str(log_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return log_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "mlp", "both"], default="both")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--reward-model", type=Path, default=DEFAULT_REWARD_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reward-scale", type=float, default=100.0)
    parser.add_argument("--initial-max-speed", type=float, default=9.0)
    parser.add_argument("--target-top-speed", type=float, default=12.0)
    parser.add_argument("--required-success", type=int, default=3)
    parser.add_argument("--print-interval", type=int, default=10)
    parser.add_argument("--render", choices=["none", "human", "human_fast"], default="none")
    args = parser.parse_args()

    if(RACETRACK == "SILVERSTONE"):
        waypoints = np.genfromtxt(PKG_DIR / "maps" / f"Silverstone_centerline.csv", delimiter=",")
    elif(RACETRACK == "SOCHI"):
        waypoints = np.genfromtxt(PKG_DIR / "maps" / f"Sochi_centerline.csv", delimiter=",")
    else:
        waypoints = np.genfromtxt(PKG_DIR / "maps" / f"{RACETRACK}_centerline.csv", delimiter=",")
    waypoints = np.flip(waypoints, axis=0)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir / f"{RACETRACK.lower()}_{timestamp}"
    config = TrainConfig(
        episodes=args.episodes,
        seed=args.seed,
        reward_scale=args.reward_scale,
        initial_max_speed=args.initial_max_speed,
        target_top_speed=args.target_top_speed,
        required_success=args.required_success,
        print_interval=args.print_interval,
        out_dir=out_dir,
        render=args.render,
    )

    providers = []
    if args.mode in ("baseline", "both"):
        providers.append(HandcraftedReward(waypoints))
    if args.mode in ("mlp", "both"):
        providers.append(MLPReward(args.reward_model, torch.device("cpu")))

    for provider in providers:
        print(f"starting_reward={provider.name}", flush=True)
        log_path = run_training(provider, waypoints, config)
        print(f"finished_reward={provider.name} log={log_path}", flush=True)


if __name__ == "__main__":
    main()
