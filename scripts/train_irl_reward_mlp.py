"""Train an MLP reward model for inverse RL from Oschersleben augmented data.

The reward model consumes a state-action pair:
    x = concat(state, executed_steer, executed_speed)

Because the augmented expert suite does not contain scalar reward labels, this
script trains a contrastive reward scorer: clean expert transitions are positive
examples and noisy/weak-success transitions are lower-quality negatives. The
saved MLP emits a scalar logit that can be used as a learned reward score.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_DATASET = Path("data/expert/oschersleben_augmented_expert_suite.npz")
DEFAULT_OUTPUT = Path("models/irl/oschersleben_augmented_mlp_reward.pt")
DEFAULT_LOG = Path("logs/irl/oschersleben_augmented_mlp_reward_train.csv")
DEFAULT_TARGET_DIR = Path("models/irl/accuracy_targets")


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


def parse_hidden_dims(value: str) -> list[int]:
    dims = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not dims:
        raise argparse.ArgumentTypeError("hidden dims must contain at least one integer")
    return dims


def parse_targets(value: str) -> list[float]:
    targets = [float(part.strip()) for part in value.split(",") if part.strip()]
    for target in targets:
        if target <= 0 or target > 1:
            raise argparse.ArgumentTypeError("target accuracies must be in (0, 1]")
    return sorted(set(targets))


def accuracy_tag(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def build_state_action_features(data: np.lib.npyio.NpzFile) -> np.ndarray:
    state = np.asarray(data["state"], dtype=np.float32)
    steer = np.asarray(data["executed_steer"], dtype=np.float32).reshape(-1, 1)
    speed = np.asarray(data["executed_speed"], dtype=np.float32).reshape(-1, 1)
    return np.concatenate([state, steer, speed], axis=1)


def split_by_episode(episode_ids: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    unique_episodes = np.unique(episode_ids)
    rng.shuffle(unique_episodes)
    val_count = max(1, int(round(len(unique_episodes) * val_fraction)))
    val_episodes = set(unique_episodes[:val_count].tolist())
    val_mask = np.array([episode_id in val_episodes for episode_id in episode_ids], dtype=bool)
    return ~val_mask, val_mask


def split_stratified(labels: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    val_mask = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        val_count = max(1, int(round(len(indices) * val_fraction)))
        val_mask[indices[:val_count]] = True
    return ~val_mask, val_mask


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total_correct += int(((logits >= 0) == (yb >= 0.5)).sum().item())
            total_count += len(yb)
    return total_loss / max(1, total_count), total_correct / max(1, total_count)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    metadata: dict,
    mean: np.ndarray,
    std: np.ndarray,
    epoch: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    target_acc: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_metadata = {
        **metadata,
        "saved_epoch": epoch,
        "saved_train_loss": train_loss,
        "saved_train_acc": train_acc,
        "saved_val_loss": val_loss,
        "saved_val_acc": val_acc,
        "target_val_acc": target_acc,
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metadata": checkpoint_metadata,
        },
        path,
    )
    path.with_suffix(".json").write_text(json.dumps(checkpoint_metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dims", type=parse_hidden_dims, default=parse_hidden_dims("256,256,128"))
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--split-strategy", choices=["stratified", "episode"], default="stratified")
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--target-accuracies", type=parse_targets, default=parse_targets("0.70,0.80,0.90,0.95"))
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--stop-after-all-targets", action="store_true")
    parser.add_argument("--patience-epochs", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = np.load(args.dataset, allow_pickle=True)
    x = build_state_action_features(data)
    dataset_type = np.asarray(data["dataset_type"]).astype(str)
    episode_ids = np.asarray(data["episode_id"])
    y = (dataset_type == "expert_clean").astype(np.float32)

    if args.split_strategy == "episode":
        train_mask, val_mask = split_by_episode(episode_ids, args.val_fraction, args.seed)
    else:
        train_mask, val_mask = split_stratified(y, args.val_fraction, args.seed)
    x_train = x[train_mask]
    y_train = y[train_mask]
    x_val = x[val_mask]
    y_val = y[val_mask]

    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RewardMLP(x_train.shape[1], args.hidden_dims, args.dropout).to(device)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"resumed_model={args.resume}", flush=True)

    positive = float(y_train.sum())
    negative = float(len(y_train) - y_train.sum())
    pos_weight = torch.tensor([negative / max(1.0, positive)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.target_dir.mkdir(parents=True, exist_ok=True)

    dataset_counts = {str(k): int(v) for k, v in zip(*np.unique(dataset_type, return_counts=True))}
    metadata = {
        "dataset": str(args.dataset),
        "input": "concat(state, executed_steer, executed_speed)",
        "input_dim": int(x.shape[1]),
        "state_dim": int(data["state"].shape[1]),
        "action_dim": 2,
        "positive_label": "expert_clean",
        "negative_labels": sorted([label for label in dataset_counts if label != "expert_clean"]),
        "dataset_counts": dataset_counts,
        "hidden_dims": list(args.hidden_dims),
        "dropout": args.dropout,
        "split_strategy": args.split_strategy,
        "val_fraction": args.val_fraction,
        "train_positive_fraction": float(y_train.mean()),
        "val_positive_fraction": float(y_val.mean()),
    }

    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_state = None
    best_row = None
    epochs_since_best_acc = 0
    saved_targets: set[float] = set()
    rows: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * len(yb)
            train_correct += int(((logits.detach() >= 0) == (yb >= 0.5)).sum().item())
            train_count += len(yb)

        train_loss = train_loss_sum / max(1, train_count)
        train_acc = train_correct / max(1, train_count)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        rows.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.5f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.5f} val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_row = row
            epochs_since_best_acc = 0
        else:
            epochs_since_best_acc += 1

        for target_acc in args.target_accuracies:
            if target_acc in saved_targets or val_acc < target_acc:
                continue
            target_path = args.target_dir / f"oschersleben_augmented_mlp_reward_valacc_{accuracy_tag(target_acc)}.pt"
            save_checkpoint(
                target_path,
                model,
                metadata,
                mean,
                std,
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                target_acc,
            )
            saved_targets.add(target_acc)
            print(f"saved_target={target_acc:.2f} path={target_path}", flush=True)

        if args.stop_after_all_targets and len(saved_targets) == len(args.target_accuracies):
            break
        if args.patience_epochs > 0 and epochs_since_best_acc >= args.patience_epochs:
            print(
                f"stopping_after_no_val_acc_improvement={args.patience_epochs} "
                f"best_val_acc={best_val_acc:.4f}",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    with args.log.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(rows)

    final_metadata = {
        **metadata,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_val_acc_epoch": int(best_row["epoch"]) if best_row else None,
        "requested_target_accuracies": list(args.target_accuracies),
        "reached_target_accuracies": list(sorted(saved_targets)),
        "missing_target_accuracies": [target for target in args.target_accuracies if target not in saved_targets],
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metadata": final_metadata,
        },
        args.output,
    )
    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps(final_metadata, indent=2), encoding="utf-8")
    print(f"saved_model={args.output}")
    print(f"saved_metadata={meta_path}")
    print(f"saved_log={args.log}")
    print(f"best_val_acc={best_val_acc:.4f}")
    print(f"reached_target_accuracies={list(sorted(saved_targets))}")


if __name__ == "__main__":
    main()
