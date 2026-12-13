"""Training loop with early stopping and learning-rate decay."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 10
    grad_clip: float = 1.0
    seed: int = 0


def _validation_loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor, loss_fn, batch_size: int) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb, yb = X[i : i + batch_size], y[i : i + batch_size]
            total += loss_fn(model(xb), yb).item() * len(xb)
            count += len(xb)
    return total / max(count, 1)


def train_model(model: nn.Module, train: dict, val: dict, cfg: TrainConfig, device: str | None = None, log=print):
    """Train with MSE on scaled loads; keep the best validation weights."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    train_ds = TensorDataset(
        torch.from_numpy(train["X"]).float(),
        torch.from_numpy(train["y"]).float(),
    )
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)

    val_x = torch.from_numpy(val["X"]).float().to(device)
    val_y = torch.from_numpy(val["y"]).float().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )
    loss_fn = nn.MSELoss()

    history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
    best_loss = float("inf")
    best_state = None
    bad_epochs = 0
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)

        train_loss = total / max(count, 1)
        val_loss = _validation_loss(model, val_x, val_y, loss_fn, cfg.batch_size)
        scheduler.step(val_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        improved = val_loss < best_loss - 1e-6
        if improved:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        log(
            f"  epoch {epoch:03d}/{cfg.epochs}  "
            f"train {train_loss:.4f}  val {val_loss:.4f}  "
            f"lr {optimizer.param_groups[0]['lr']:.1e}"
            + ("  *" if improved else "")
        )

        if bad_epochs >= cfg.patience:
            log(f"  early stopping after {epoch} epochs (no improvement for {cfg.patience}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.perf_counter() - start
    return {
        "model": model,
        "history": history,
        "best_val_loss": best_loss,
        "best_epoch": int(history["epoch"][int(np.argmin(history["val_loss"]))]),
        "epochs_run": len(history["epoch"]),
        "train_seconds": round(elapsed, 1),
        "config": asdict(cfg),
        "device": device,
    }
