"""Build an augmented Oschersleben expert trajectory suite.

The suite keeps only successful two-lap rollouts, then combines condition
parts into one NPZ for AIRL training.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from extract_ddqn_trajectory import collect


def parse_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def combine_npz(parts: list[Path], output: Path) -> dict[str, np.ndarray]:
    combined: dict[str, list[np.ndarray]] = {}
    episode_offset = 0
    for condition_id, path in enumerate(parts):
        data = np.load(path)
        n = len(data["state"])
        for key in data.files:
            values = data[key]
            if key == "episode_id":
                values = values.astype(np.int64) + episode_offset
            combined.setdefault(key, []).append(values)
        combined.setdefault("condition_id", []).append(np.full(n, condition_id, dtype=np.int32))
        episode_offset += int(len(np.unique(data["episode_id"])))

    arrays = {key: np.concatenate(values, axis=0) for key, values in combined.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return arrays


def summarize_combined(path: Path, arrays: dict[str, np.ndarray]) -> dict[str, object]:
    episode_ids = np.unique(arrays["episode_id"])
    episode_completion = []
    episode_collision = []
    for episode_id in episode_ids:
        mask = arrays["episode_id"] == episode_id
        episode_completion.append(bool(np.max(arrays["lap_count"][mask]) >= 2))
        episode_collision.append(bool(np.max(arrays["collision"][mask]) > 0))
    return {
        "path": str(path),
        "transitions": int(len(arrays["state"])),
        "episodes": int(len(episode_ids)),
        "conditions": int(len(np.unique(arrays["condition_id"]))),
        "unique_start_indices": int(len(np.unique(arrays["start_index"]))),
        "unique_max_speeds": int(len(np.unique(np.round(arrays["max_speed"].astype(float), 2)))),
        "completion_rate": float(np.mean(episode_completion)) if episode_completion else 0.0,
        "episode_collision_rate": float(np.mean(episode_collision)) if episode_collision else 0.0,
        "min_max_speed": float(np.min(arrays["max_speed"])) if len(arrays["max_speed"]) else 0.0,
        "max_max_speed": float(np.max(arrays["max_speed"])) if len(arrays["max_speed"]) else 0.0,
        "state_dim": int(arrays["state"].shape[1]) if arrays["state"].ndim == 2 else 0,
    }


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def condition_args(args: argparse.Namespace, **overrides) -> SimpleNamespace:
    values = {
        "model": args.model,
        "output": overrides["output"],
        "csv": overrides["csv"],
        "track": args.track,
        "start_indices": args.start_indices,
        "episodes": args.episodes_per_condition,
        "max_steps": args.max_steps,
        "max_speed": overrides["max_speed"],
        "heading_perturb_std": overrides.get("heading_perturb_std", 0.0),
        "lidar_noise_std": overrides.get("lidar_noise_std", 0.0),
        "steering_perturb_std": overrides.get("steering_perturb_std", 0.0),
        "speed_perturb_std": overrides.get("speed_perturb_std", 0.0),
        "epsilon": overrides.get("epsilon", 0.0),
        "dataset_type": overrides["dataset_type"],
        "seed": overrides["seed"],
        "success_only": True,
        "max_attempts": args.max_attempts,
        "render": False,
    }
    return SimpleNamespace(**values)


def build_conditions(args: argparse.Namespace) -> list[dict[str, object]]:
    conditions: list[dict[str, object]] = []
    speeds = parse_floats(args.max_speeds)
    noise_levels = parse_floats(args.lidar_noise_stds)
    weak_epsilons = parse_floats(args.weak_epsilons)
    seed = args.seed

    for speed in speeds:
        conditions.append(
            {
                "name": f"clean_v{speed:g}",
                "dataset_type": "expert_clean",
                "max_speed": speed,
                "seed": seed,
            }
        )
        seed += 1

    for speed in speeds:
        for noise in noise_levels:
            if noise <= 0.0:
                continue
            conditions.append(
                {
                    "name": f"noisy_l{noise:g}_v{speed:g}",
                    "dataset_type": "expert_noisy",
                    "max_speed": speed,
                    "lidar_noise_std": noise,
                    "heading_perturb_std": args.noisy_heading_perturb_std,
                    "steering_perturb_std": args.noisy_steering_perturb_std,
                    "speed_perturb_std": args.noisy_speed_perturb_std,
                    "seed": seed,
                }
            )
            seed += 1

    for speed in speeds:
        for epsilon in weak_epsilons:
            if epsilon <= 0.0:
                continue
            conditions.append(
                {
                    "name": f"weak_eps{epsilon:g}_v{speed:g}",
                    "dataset_type": "expert_weak_success",
                    "max_speed": speed,
                    "epsilon": epsilon,
                    "seed": seed,
                }
            )
            seed += 1

    return conditions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/expert/oschersleben_augmented_expert_suite.npz"))
    parser.add_argument("--summary", type=Path, default=Path("logs/airl/oschersleben_augmented_expert_suite_summary.csv"))
    parser.add_argument("--parts-dir", type=Path, default=Path("data/expert/oschersleben_augmented_parts"))
    parser.add_argument("--track", type=str, default="Oschersleben")
    parser.add_argument("--start-indices", type=str, default="80,136,200,273,340")
    parser.add_argument("--episodes-per-condition", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--max-attempts", type=int, default=60)
    parser.add_argument("--max-speeds", type=str, default="8.0,9.0,10.5")
    parser.add_argument("--lidar-noise-stds", type=str, default="0.0,0.02,0.05")
    parser.add_argument("--weak-epsilons", type=str, default="0.05,0.10")
    parser.add_argument("--noisy-heading-perturb-std", type=float, default=0.02)
    parser.add_argument("--noisy-steering-perturb-std", type=float, default=0.01)
    parser.add_argument("--noisy-speed-perturb-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--skip-failed", action="store_true")
    args = parser.parse_args()

    if not parse_ints(args.start_indices):
        raise ValueError("At least one start index is required.")

    args.parts_dir.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []
    rows: list[dict[str, object]] = []
    for condition_id, condition in enumerate(build_conditions(args)):
        name = str(condition["name"]).replace(".", "p")
        part_path = args.parts_dir / f"{condition_id:02d}_{name}.npz"
        part_csv = args.parts_dir / f"{condition_id:02d}_{name}.csv"
        print(f"[{condition_id}] extracting {condition['name']} -> {part_path}")
        try:
            _, summary = collect(condition_args(args, output=part_path, csv=part_csv, **condition))
        except RuntimeError as exc:
            if not args.skip_failed:
                raise
            summary = {
                "path": str(part_path),
                "transitions": 0,
                "episodes": 0,
                "completion_rate": 0.0,
                "episode_collision_rate": 1.0,
                "attempted_episodes": args.max_attempts,
                "rejected_episodes": args.max_attempts,
                "error": str(exc),
            }
            print(f"[{condition_id}] skipped failed condition {condition['name']}: {exc}")
            summary["condition_id"] = condition_id
            summary["condition_name"] = condition["name"]
            rows.append(summary)
            continue
        summary["condition_id"] = condition_id
        summary["condition_name"] = condition["name"]
        rows.append(summary)
        part_paths.append(part_path)

    if not part_paths:
        raise RuntimeError("No condition produced accepted trajectories.")

    arrays = combine_npz(part_paths, args.output)
    combined_summary = summarize_combined(args.output, arrays)
    combined_summary["condition_id"] = "combined"
    combined_summary["condition_name"] = "combined"
    rows.append(combined_summary)
    write_summary(args.summary, rows)
    print(f"Saved combined expert suite to {args.output}")
    print(combined_summary)


if __name__ == "__main__":
    main()
