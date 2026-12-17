"""Training loop, kept free of data/model construction concerns.

The Trainer receives a model, two loaders and an optimiser setup, so any
model from the registry and any loader can be plugged in. It owns:
epochs, optimisation, validation, checkpointing (best + last), early
stopping and a JSON history. Mixed precision is used on CUDA only.

Extended for high-accuracy training:
  - Mixup / CutMix on-the-fly
  - Label smoothing via CrossEntropyLoss
  - Cosine annealing with linear warmup
  - Stochastic Weight Averaging (SWA)
  - Backbone freezing for the first N epochs (transfer learning)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..config import TrainConfig
from ..seed import resolve_device
from .metrics import accuracy, per_class_accuracy


# ── Mixup / CutMix ──────────────────────────────────────────────────
def _mixup_data(x, y, alpha, device):
    """Mixup: convex-combination of two random samples."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def _cutmix_data(x, y, alpha, device):
    """CutMix: paste a random patch from one image onto another."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=device)

    _, _, h, w = x.shape
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)
    cy = np.random.randint(h)
    cx = np.random.randint(w)
    y1 = np.clip(cy - cut_h // 2, 0, h)
    y2 = np.clip(cy + cut_h // 2, 0, h)
    x1 = np.clip(cx - cut_w // 2, 0, w)
    x2 = np.clip(cx + cut_w // 2, 0, w)

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)  # actual lambda
    return mixed_x, y, y[index], lam


def _mixup_criterion(criterion, logits, y_a, y_b, lam):
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


# ── Optimizer / Scheduler ────────────────────────────────────────────
def build_optimizer(cfg: TrainConfig, model: nn.Module) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
    raise KeyError(f"Unknown optimizer {cfg.optimizer!r}")


def build_scheduler(
    cfg: TrainConfig,
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: Optional[int] = None,
):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.scheduler == "onecycle":
        if steps_per_epoch is None or steps_per_epoch < 1:
            raise ValueError("onecycle scheduler requires a positive steps_per_epoch")
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.lr,
            epochs=cfg.epochs,
            steps_per_epoch=steps_per_epoch,
        )
    if cfg.scheduler == "cosine_warmup":
        # Linear warmup then cosine decay
        warmup = cfg.warmup_epochs
        def lr_lambda(epoch):
            if epoch < warmup:
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, cfg.epochs - warmup)
            return 0.5 * (1 + np.cos(np.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    if cfg.scheduler == "none":
        return None
    raise KeyError(f"Unknown scheduler {cfg.scheduler!r}")


def class_weights_from_labels(labels: List[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights so rare classes count as much as common ones."""
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    counts = np.clip(counts, 1, None)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


# ── Backbone freeze/unfreeze ─────────────────────────────────────────
def _freeze_backbone(model: nn.Module) -> None:
    """Freeze everything except the final classifier head."""
    # Common patterns for the head name in torchvision models
    head_names = {"fc", "classifier", "head"}
    for name, param in model.named_parameters():
        top_name = name.split(".")[0]
        if top_name not in head_names:
            param.requires_grad = False


def _unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        cfg: TrainConfig,
        train_labels: Optional[List[int]] = None,
        num_classes: int = 11,
    ) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes

        # ── Loss ──
        loss_kwargs = {}
        if cfg.label_smoothing > 0:
            loss_kwargs["label_smoothing"] = cfg.label_smoothing
        if cfg.class_weighted:
            if train_labels is None:
                raise ValueError("class_weighted=True requires train_labels")
            weight = class_weights_from_labels(train_labels, num_classes).to(self.device)
            loss_kwargs["weight"] = weight
        self.criterion = nn.CrossEntropyLoss(**loss_kwargs)

        # ── Freeze backbone for transfer learning ──
        self._backbone_frozen = False
        if cfg.freeze_backbone_epochs > 0:
            _freeze_backbone(self.model)
            self._backbone_frozen = True

        self.optimizer = build_optimizer(cfg, model)
        self.scheduler = build_scheduler(
            cfg, self.optimizer, steps_per_epoch=len(self.train_loader)
        )

        # ── SWA ──
        self.swa_model = None
        self.swa_scheduler = None
        if cfg.swa:
            self.swa_model = torch.optim.swa_utils.AveragedModel(self.model)
            self.swa_scheduler = torch.optim.swa_utils.SWALR(
                self.optimizer, swa_lr=cfg.swa_lr
            )

        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # ── AMP scaler ──
        self.scaler = torch.amp.GradScaler("cuda") if self.device.type == "cuda" else None

        self.history: List[Dict] = []
        self.best_val_acc = -1.0
        self._epochs_without_improvement = 0
        self._start_epoch = 1
        self._last_epoch = 0

    # ------------------------------------------------------------------
    def _run_epoch(self, train: bool, epoch: int = 0) -> Tuple[float, float]:
        model = self.model
        model.train() if train else model.eval()
        loader = self.train_loader if train else self.val_loader
        total_loss = 0.0
        y_true: List[int] = []
        y_pred: List[int] = []
        use_amp = self.device.type == "cuda"

        # Whether to use mixup/cutmix this epoch (only during training)
        use_mixup = train and self.cfg.mixup_alpha > 0
        use_cutmix = train and self.cfg.cutmix_alpha > 0

        with torch.set_grad_enabled(train):
            for images, targets in loader:
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                if use_mixup or use_cutmix:
                    # 50/50 chance of mixup vs cutmix if both enabled
                    if use_mixup and use_cutmix:
                        if np.random.rand() < 0.5:
                            images, t_a, t_b, lam = _mixup_data(images, targets, self.cfg.mixup_alpha, self.device)
                        else:
                            images, t_a, t_b, lam = _cutmix_data(images, targets, self.cfg.cutmix_alpha, self.device)
                    elif use_mixup:
                        images, t_a, t_b, lam = _mixup_data(images, targets, self.cfg.mixup_alpha, self.device)
                    else:
                        images, t_a, t_b, lam = _cutmix_data(images, targets, self.cfg.cutmix_alpha, self.device)

                    with torch.autocast(device_type=self.device.type, enabled=use_amp):
                        logits = model(images)
                        loss = _mixup_criterion(self.criterion, logits, t_a, t_b, lam)
                    if train:
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.scaler is not None:
                            self.scaler.scale(loss).backward()
                            if self.cfg.grad_clip > 0:
                                self.scaler.unscale_(self.optimizer)
                                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                            scale_before_step = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            if (
                                self.cfg.scheduler == "onecycle"
                                and self.scaler.get_scale() >= scale_before_step
                            ):
                                self.scheduler.step()
                        else:
                            loss.backward()
                            if self.cfg.grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                            self.optimizer.step()
                            if self.cfg.scheduler == "onecycle":
                                self.scheduler.step()
                    total_loss += loss.item() * len(targets)
                    # For accuracy tracking, use the original targets
                    y_true.extend(targets.tolist())
                    y_pred.extend(logits.argmax(dim=1).tolist())
                else:
                    with torch.autocast(device_type=self.device.type, enabled=use_amp):
                        logits = model(images)
                        loss = self.criterion(logits, targets)
                    if train:
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.scaler is not None:
                            self.scaler.scale(loss).backward()
                            if self.cfg.grad_clip > 0:
                                self.scaler.unscale_(self.optimizer)
                                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                            scale_before_step = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            if (
                                self.cfg.scheduler == "onecycle"
                                and self.scaler.get_scale() >= scale_before_step
                            ):
                                self.scheduler.step()
                        else:
                            loss.backward()
                            if self.cfg.grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                            self.optimizer.step()
                            if self.cfg.scheduler == "onecycle":
                                self.scheduler.step()
                    total_loss += loss.item() * len(targets)
                    y_true.extend(targets.tolist())
                    y_pred.extend(logits.argmax(dim=1).tolist())

        return total_loss / len(y_true), accuracy(y_true, y_pred)

    # ------------------------------------------------------------------
    def _save_checkpoint(self, name: str) -> None:
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_num_classes": self.num_classes,
                "val_acc": self.best_val_acc,
            },
            self.out_dir / name,
        )

    def fit(self, max_seconds: float | None = None) -> List[Dict]:
        started_fit = time.time()
        for epoch in range(self._start_epoch, self.cfg.epochs + 1):
            started = time.time()

            # Unfreeze backbone after freeze_backbone_epochs
            if (self._backbone_frozen and
                    epoch > self.cfg.freeze_backbone_epochs):
                _unfreeze_all(self.model)
                self._backbone_frozen = False
                # Rebuild optimizer with all params now unfrozen
                self.optimizer = build_optimizer(self.cfg, self.model)
                self.scheduler = build_scheduler(
                    self.cfg, self.optimizer, steps_per_epoch=len(self.train_loader)
                )
                print(f"epoch {epoch}: backbone unfrozen, optimizer reset", flush=True)

            gen = getattr(self.train_loader, 'generator', None)
            if gen is not None:
                gen.manual_seed(self.cfg.seed + epoch)
            train_loss, train_acc = self._run_epoch(train=True, epoch=epoch)
            val_loss, val_acc = self._run_epoch(train=False, epoch=epoch)

            # SWA update
            if self.swa_model is not None and epoch >= self.cfg.swa_start_epoch:
                self.swa_model.update_parameters(self.model)
                self.swa_scheduler.step()
            elif self.scheduler is not None and self.cfg.scheduler != "onecycle":
                if self.cfg.scheduler == "plateau":
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "lr": self.optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - started, 1),
            }
            self._last_epoch = epoch
            self.history.append(record)
            print(
                f"epoch {epoch:03d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
                f"| val loss {val_loss:.4f} acc {val_acc:.4f} | {record['seconds']}s",
                flush=True,
            )

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._epochs_without_improvement = 0
                self._save_checkpoint("best.pt")
            else:
                self._epochs_without_improvement += 1
            self._save_checkpoint("last.pt")
            (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))

            self._save_state()
            if self._epochs_without_improvement >= self.cfg.early_stopping_patience:
                print(f"early stopping after epoch {epoch}", flush=True)
                break
            if max_seconds is not None and time.time() - started_fit > max_seconds:
                print(f"stopping chunk after epoch {epoch} (time budget)", flush=True)
                break

        # SWA: update batch norm and save SWA model
        if self.swa_model is not None and self._last_epoch >= self.cfg.swa_start_epoch:
            print("updating SWA batch norm statistics...", flush=True)
            torch.optim.swa_utils.update_bn(self.train_loader, self.swa_model, device=self.device)
            # Save SWA model as swa.pt
            torch.save(
                {
                    "model_state": self.swa_model.module.state_dict(),
                    "model_num_classes": self.num_classes,
                    "val_acc": self.best_val_acc,
                },
                self.out_dir / "swa.pt",
            )
            print("saved SWA checkpoint to swa.pt", flush=True)

        return self.history

    # ------------------------------------------------------------------
    def _save_state(self) -> None:
        import numpy as _np, random as _random
        state_dict = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "epoch": self._last_epoch,
            "history": self.history,
            "best_val_acc": self.best_val_acc,
            "epochs_without_improvement": self._epochs_without_improvement,
            "torch_rng": torch.get_rng_state(),
            "np_rng": _np.random.get_state(),
            "py_rng": _random.getstate(),
        }
        if self.scaler is not None:
            state_dict["scaler_state"] = self.scaler.state_dict()
        torch.save(state_dict, self.out_dir / "state.pt")

    def load_state(self) -> None:
        import numpy as _np, random as _random
        state = torch.load(self.out_dir / "state.pt", map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])
        if self.scheduler and state["scheduler_state"]:
            self.scheduler.load_state_dict(state["scheduler_state"])
        self._start_epoch = state["epoch"] + 1
        self.history = state["history"]
        self.best_val_acc = state["best_val_acc"]
        self._epochs_without_improvement = state["epochs_without_improvement"]
        torch.set_rng_state(state["torch_rng"].cpu())
        _np.random.set_state(state["np_rng"])
        _random.setstate(state["py_rng"])
        if self.scaler is not None and "scaler_state" in state:
            self.scaler.load_state_dict(state["scaler_state"])

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self) -> Dict:
        """Validation metrics of the *best* checkpoint (reloaded)."""
        best = self.out_dir / "best.pt"
        if best.exists():
            state = torch.load(best, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state["model_state"])
        self.model.eval()
        y_true: List[int] = []
        y_pred: List[int] = []
        for images, targets in self.val_loader:
            logits = self.model(images.to(self.device))
            y_true.extend(targets.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())
        return {
            "val_acc": accuracy(y_true, y_pred),
            "per_class_acc": per_class_accuracy(y_true, y_pred, self.num_classes),
        }
