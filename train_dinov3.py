from __future__ import annotations

import gc
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm


TARGET_COLUMNS = ["Dry_Green_g", "Dry_Clover_g", "Dry_Dead_g"]
TARGET_WEIGHTS = {
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
}
METRIC_TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
REQUIRED_METRIC_BASE_COLS = ["Dry_Green_g", "Dry_Clover_g", "Dry_Dead_g"]


@dataclass
class TrainConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("models_dinov3")
    model_name: str = "vit_large_patch16_dinov3_qkvb"
    image_size: int = 512
    epochs: int = 100
    batch_size: int = 2
    num_workers: int = 4
    lr_head: float = 1e-4
    lr_backbone: float = 0 # 2e-5
    weight_decay: float = 0.01
    dropout: float = 0.1
    seed: int = 42
    n_folds: int = 5
    folds: List[int] | None = None
    gradient_clip: float = 0.0 # 20.0
    freeze_backbone: bool = True # False
    validate_only: bool = False
    target_cols: List[str] = field(default_factory=lambda: TARGET_COLUMNS)
    device: torch.device = field(default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    def __post_init__(self) -> None:
        self.train_csv = self.data_dir / "train.csv"
        self.output_dir.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataframe(config: TrainConfig) -> pd.DataFrame:
    df = pd.read_csv(config.train_csv)
    df["image_name"] = df["image_path"].apply(lambda p: Path(p).name)

    pivot = (
        df.pivot_table(
            index=[
                "image_name",
                "image_path",
                "State",
                "Species",
                "Sampling_Date",
                "Pre_GSHH_NDVI",
                "Height_Ave_cm",
            ],
            columns="target_name",
            values="target",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )

    for col in config.target_cols:
        if col not in pivot.columns:
            pivot[col] = 0.0
    pivot[config.target_cols] = pivot[config.target_cols].fillna(0.0)

    pivot["image_path_full"] = pivot["image_path"].apply(lambda rel: str((config.data_dir / rel).resolve()))
    return pivot


class Dinov3RegressionDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, target_cols: List[str], transform: A.Compose | None):
        self.frame = frame.reset_index(drop=True)
        self.target_cols = target_cols
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[idx]
        image = cv2.imread(row["image_path_full"])
        if image is None:
            raise FileNotFoundError(f"Image not found: {row['image_path_full']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        width = image.shape[1]
        split_point = width // 2
        left = image[:, :split_point]
        right = image[:, split_point:]

        if self.transform is not None:
            augmented = self.transform(image=left, image_right=right)
            left_tensor = augmented["image"]
            right_tensor = augmented["image_right"]
        else:
            left_tensor = torch.from_numpy(left.transpose(2, 0, 1)).float() / 255.0
            right_tensor = torch.from_numpy(right.transpose(2, 0, 1)).float() / 255.0

        targets = torch.tensor(row[self.target_cols].values.astype(np.float32))
        return left_tensor, right_tensor, targets


def build_transforms(image_size: int) -> Tuple[A.Compose, A.Compose]:
    train_tf = A.Compose(
        [
            A.Resize(image_size, image_size),
            A.RandomResizedCrop(image_size, image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.RandomRotate90(p=0.2),
            A.RandomBrightnessContrast(0.15, 0.15, p=0.3),
            A.HueSaturationValue(10, 15, 10, p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        additional_targets={"image_right": "image"},
    )

    valid_tf = A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        additional_targets={"image_right": "image"},
    )
    return train_tf, valid_tf


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count


class FiLM(nn.Module):
    def __init__(self, feat_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 2, feat_dim * 2),
        )

    def forward(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.mlp(context)
        return torch.chunk(gamma_beta, 2, dim=1)


class CSIROModelRegressor(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        dropout: float = 0.0,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.film = FiLM(self.backbone.num_features)
        self.dropout = nn.Dropout(dropout)

        def make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(self.backbone.num_features * 2, 8),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(8, 1),
            )

        self.head_green = make_head()
        self.head_clover = make_head()
        self.head_dead = make_head()
        self.softplus = nn.Softplus(beta=1.0)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, left_img: torch.Tensor, right_img: torch.Tensor) -> torch.Tensor:
        left_feat = self.backbone(left_img)
        right_feat = self.backbone(right_img)

        context = (left_feat + right_feat) / 2
        gamma, beta = self.film(context)

        left_mod = left_feat * (1 + gamma) + beta
        right_mod = right_feat * (1 + gamma) + beta

        combined = torch.cat([left_mod, right_mod], dim=1)
        combined = self.dropout(combined)

        green = self.softplus(self.head_green(combined))
        clover = self.softplus(self.head_clover(combined))
        dead = self.softplus(self.head_dead(combined))

        logits = torch.cat([green, clover, dead], dim=1)
        return logits


def rmse_metric(preds: torch.Tensor, targets: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((preds - targets) ** 2)).item()


def expand_for_metric(values: np.ndarray, target_cols: List[str]) -> np.ndarray:
    missing = [col for col in REQUIRED_METRIC_BASE_COLS if col not in target_cols]
    if missing:
        raise ValueError(f"Missing required columns for metric computation: {missing}")

    idx_green = target_cols.index("Dry_Green_g")
    idx_clover = target_cols.index("Dry_Clover_g")
    idx_dead = target_cols.index("Dry_Dead_g")

    green = values[:, idx_green]
    clover = values[:, idx_clover]
    dead = values[:, idx_dead]

    gdm = green + clover
    dry_total = gdm + dead
    expanded = np.stack([green, dead, clover, gdm, dry_total], axis=1)
    return np.clip(expanded, a_min=0.0, a_max=None)


def compute_weighted_r2(preds: np.ndarray, targets: np.ndarray) -> float:
    if preds.shape != targets.shape:
        raise ValueError("Predictions and targets must have the same shape for weighted R2.")

    weights = np.array([TARGET_WEIGHTS[name] for name in METRIC_TARGETS], dtype=np.float32)
    weights = np.broadcast_to(weights, preds.shape).reshape(-1)
    preds_flat = preds.reshape(-1)
    targets_flat = targets.reshape(-1)

    weight_sum = weights.sum()
    if weight_sum == 0:
        return 0.0

    weighted_mean = np.sum(weights * targets_flat) / weight_sum
    ss_res = np.sum(weights * np.square(targets_flat - preds_flat))
    ss_tot = np.sum(weights * np.square(targets_flat - weighted_mean))
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    grad_clip: float,
) -> Tuple[float, float | None, float | None, float | None]:
    model.train()
    loss_meter = AverageMeter()
    clip_norms: List[float] = []
    clip_counts = 0
    clip_excess_sum = 0.0

    for left, right, targets in tqdm(loader, desc="train", leave=False):
        left = left.to(device, non_blocking=True)
        right = right.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            outputs = model(left, right)
            loss = criterion(outputs, targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                grad_norm_value = float(grad_norm)
                clip_norms.append(grad_norm_value)
                if grad_norm_value > grad_clip:
                    clip_counts += 1
                    clip_excess_sum += grad_norm_value - grad_clip
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                grad_norm_value = float(grad_norm)
                clip_norms.append(grad_norm_value)
                if grad_norm_value > grad_clip:
                    clip_counts += 1
                    clip_excess_sum += grad_norm_value - grad_clip
            optimizer.step()

        loss_meter.update(loss.item(), left.size(0))

    avg_clip_norm = float(np.mean(clip_norms)) if clip_norms else None
    if clip_norms:
        measurements = len(clip_norms)
        clip_freq = clip_counts / measurements if measurements > 0 else 0.0
        clip_strength = clip_excess_sum / clip_counts if clip_counts > 0 else 0.0
    else:
        clip_freq = None
        clip_strength = None

    return loss_meter.avg, avg_clip_norm, clip_freq, clip_strength


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_cols: List[str],
) -> Tuple[float, float, float]:
    model.eval()
    loss_meter = AverageMeter()
    preds_all: List[torch.Tensor] = []
    targets_all: List[torch.Tensor] = []

    for left, right, targets in tqdm(loader, desc="valid", leave=False):
        left = left.to(device, non_blocking=True)
        right = right.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(left, right)
        loss = criterion(outputs, targets)

        preds_all.append(outputs.detach().cpu())
        targets_all.append(targets.detach().cpu())
        loss_meter.update(loss.item(), left.size(0))

    preds = torch.cat(preds_all)
    targets = torch.cat(targets_all)
    rmse = rmse_metric(preds, targets)

    preds_metric = expand_for_metric(preds.numpy(), target_cols)
    targets_metric = expand_for_metric(targets.numpy(), target_cols)
    wr2 = compute_weighted_r2(preds_metric, targets_metric)
    return loss_meter.avg, rmse, wr2


def run_fold(config: TrainConfig, fold_idx: int, train_df: pd.DataFrame, valid_df: pd.DataFrame) -> float:
    train_tf, valid_tf = build_transforms(config.image_size)
    valid_dataset = Dinov3RegressionDataset(valid_df, config.target_cols, valid_tf)

    train_loader: DataLoader | None = None
    if not config.validate_only:
        train_dataset = Dinov3RegressionDataset(train_df, config.target_cols, train_tf)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=True,
            drop_last=True,
        )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    model = CSIROModelRegressor(
        config.model_name,
        dropout=config.dropout,
        pretrained=True,
        freeze_backbone=config.freeze_backbone,
    )
    model.to(config.device)

    criterion = nn.SmoothL1Loss()
    ckpt_path = config.output_dir / f"dinov3_fold{fold_idx}.pth"

    if config.validate_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for fold {fold_idx + 1}: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=config.device)
        model.load_state_dict(state_dict)
        valid_loss, valid_rmse, valid_wr2 = validate_one_epoch(model, valid_loader, criterion, config.device, config.target_cols)
        print(
            f"[Validate only] Fold {fold_idx + 1}: val_loss={valid_loss:.4f} | val_rmse={valid_rmse:.4f} | val_wr2={valid_wr2:.4f}"
        )
        return valid_wr2

    head_params = list(model.head_green.parameters())
    head_params += list(model.head_clover.parameters())
    head_params += list(model.head_dead.parameters())
    head_params += list(model.film.parameters())

    optimizer = AdamW(
        [
            {"params": model.backbone.parameters(), "lr": config.lr_backbone},
            {"params": head_params, "lr": config.lr_head},
        ],
        weight_decay=config.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config.device.type == "cuda")

    best_loss = float("inf")
    best_rmse = float("inf")
    best_wr2 = float("-inf")

    writer = SummaryWriter(log_dir=str(config.output_dir / "tensorboard" / f"fold_{fold_idx + 1}"))

    for epoch in range(config.epochs):
        print(f"\nFold {fold_idx + 1} | Epoch {epoch + 1}/{config.epochs}")
        train_loss, grad_clip_norm, clip_freq, clip_strength = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            config.device,
            scaler,
            config.gradient_clip,
        )
        valid_loss, valid_rmse, valid_wr2 = validate_one_epoch(model, valid_loader, criterion, config.device, config.target_cols)

        print(
            f"Epoch {epoch + 1}: train_loss={train_loss:.4f} | val_loss={valid_loss:.4f} | val_rmse={valid_rmse:.4f} | val_wr2={valid_wr2:.4f}"
        )

        # Record learning-rate curve
        backbone_lr = optimizer.param_groups[0]["lr"]
        head_lr = optimizer.param_groups[1]["lr"]

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/lr_backbone", backbone_lr, epoch)
        writer.add_scalar("train/lr_head", head_lr, epoch)
        writer.add_scalar("valid/loss", valid_loss, epoch)
        writer.add_scalar("valid/rmse", valid_rmse, epoch)
        writer.add_scalar("valid/weighted_R2", valid_wr2, epoch)
        if grad_clip_norm is not None:
            writer.add_scalar("train/grad_clip_norm", grad_clip_norm, epoch)
            print(f"Average gradient norm: {grad_clip_norm:.4f}")
        if clip_freq is not None:
            writer.add_scalar("train/grad_clip_frequency", clip_freq, epoch)
            print(f"Gradient clipping frequency: {clip_freq * 100:.2f}% of steps")
        if clip_strength is not None:
            writer.add_scalar("train/grad_clip_strength", clip_strength, epoch)
            print(f"Average clipping strength (excess norm): {clip_strength:.4f}")

        improved = valid_wr2 > best_wr2 or (np.isclose(valid_wr2, best_wr2) and valid_loss < best_loss)
        if improved:
            best_loss = valid_loss
            best_rmse = valid_rmse
            best_wr2 = valid_wr2
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved new best model to {ckpt_path}")

        gc.collect()
        torch.cuda.empty_cache()

    writer.add_scalar("summary/best_weighted_R2", best_wr2, config.epochs)
    writer.close()

    print(f"Fold {fold_idx + 1} complete. Best val_loss={best_loss:.4f}, val_rmse={best_rmse:.4f}, val_wr2={best_wr2:.4f}")
    return best_wr2


def run_training(config: TrainConfig) -> None:
    seed_everything(config.seed)
    frame = build_dataframe(config)
    kf = KFold(n_splits=config.n_folds, shuffle=True, random_state=config.seed)

    fold_scores: List[float] = []

    for fold_idx, (train_idx, valid_idx) in enumerate(kf.split(frame)):
        if config.folds and fold_idx not in config.folds:
            continue

        print(f"\n===== Fold {fold_idx + 1}/{config.n_folds} =====")
        train_df = frame.iloc[train_idx].reset_index(drop=True)
        valid_df = frame.iloc[valid_idx].reset_index(drop=True)
        fold_wr2 = run_fold(config, fold_idx, train_df, valid_df)
        fold_scores.append(fold_wr2)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if fold_scores:
        scores_arr = np.array(fold_scores)
        mean_score = scores_arr.mean()
        std_score = scores_arr.std(ddof=0)

        print("\n===== Cross-validation weighted R2 =====")
        for idx, score in enumerate(fold_scores, 1):
            print(f"Fold {idx}: {score:.4f}")
        print(f"Mean ± Std: {mean_score:.4f} ± {std_score:.4f}")

        summary_writer = SummaryWriter(log_dir=str(config.output_dir / "tensorboard" / "cv_summary"))
        for idx, score in enumerate(fold_scores, 1):
            summary_writer.add_scalar("fold_weighted_R2", score, idx)
        summary_writer.add_scalar("weighted_R2_mean", mean_score, len(fold_scores))
        summary_writer.add_scalar("weighted_R2_std", std_score, len(fold_scores))
        summary_writer.close()


def main() -> None:
    config = TrainConfig()
    run_training(config)


if __name__ == "__main__":
    main()
