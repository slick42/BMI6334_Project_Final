"""
Step 7: the presentation baseline -- Siamese ResNet18 (v3 recipe), trained once and scored on D4.

Replaces: train_paired_progression_final.py, evaluate_paired_progression_against_d4.py

This is the model every new result is compared against. Its recipe is frozen:
  - shared ResNet18 (ImageNet weights), only layer4.1 trainable (~4.7M parameters)
  - head on [prev, curr, curr - prev]; dropout 0.5, weight decay 1e-3, Adam lr 1e-3, batch 32
  - fixed 8 epochs (median best epoch of the v3 cross-validation); a 5% holdout is kept for
    diagnostics only and does NOT decide when to stop
(Cross-validation and new experiments live in the root-level train_paired_cnn.py.)

Steps (named explicitly; there is no 'all', because `evaluate` scores D4):
  train     Fit on train_manifest_paired_progression.csv -> paired_progression_cnn_v3_FINAL.pt
  evaluate  Score the checkpoint on eval_manifest_paired_for_inference.csv (D4). The result is
            deterministic for a given checkpoint: it should print AUROC 0.5240 with the saved model.

    python 07_baseline_cnn.py --step evaluate
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

TRAIN_MANIFEST = "train_manifest_paired_progression.csv"
EVAL_MANIFEST = "eval_manifest_paired_for_inference.csv"
CHECKPOINT_PATH = "paired_progression_cnn_v3_FINAL.pt"

LABEL_MAP = {"not_progressed": 0, "progressed": 1}
BATCH_SIZE = 32
FIXED_EPOCHS = 8          # median best epoch across the 5 v3 CV folds (7, 6, 11, 5, 10)
LR = 1e-3
WEIGHT_DECAY = 1e-3
DROPOUT = 0.5
HOLDOUT_FRACTION = 0.05   # diagnostics only
SEED = 42
TRAINABLE_BACKBONE_PREFIX = "layer4.1"

SUFFIX = ""


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def load_and_prep(path: str) -> np.ndarray:
    arr = np.squeeze(np.load(path))
    if arr.ndim != 2:
        raise ValueError(f"Unexpected slice shape {arr.shape} at {path}")
    return arr


class PairedSliceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prev_t = torch.from_numpy(load_and_prep(row["prev_slice_path"])).float().unsqueeze(0)
        curr_t = torch.from_numpy(load_and_prep(row["curr_slice_path"])).float().unsqueeze(0)

        if self.augment:
            # One geometric draw shared by the pair, so any remaining difference is real change.
            if random.random() < 0.5:
                prev_t, curr_t = TF.hflip(prev_t), TF.hflip(curr_t)
            angle = random.uniform(-10, 10)
            prev_t, curr_t = TF.rotate(prev_t, angle), TF.rotate(curr_t, angle)
            # Independent intensity jitter per image (real sessions differ in scanner intensity).
            for t in (prev_t, curr_t):
                t.mul_(random.uniform(0.9, 1.1)).add_(random.uniform(-0.05, 0.05)).clamp_(0.0, 1.0)

        return prev_t.repeat(3, 1, 1), curr_t.repeat(3, 1, 1), LABEL_MAP[row["label"]]


class SiameseProgressionNetV3(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        n_frozen = n_trainable = 0
        for name, param in self.backbone.named_parameters():
            if name.startswith(TRAINABLE_BACKBONE_PREFIX):
                param.requires_grad = True
                n_trainable += param.numel()
            else:
                param.requires_grad = False
                n_frozen += param.numel()
        print(f"Backbone: {n_trainable:,} trainable ({TRAINABLE_BACKBONE_PREFIX} only), {n_frozen:,} frozen")

        self.head = nn.Sequential(
            nn.Linear(self.feature_dim * 3, 128), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(128, len(LABEL_MAP)))
        n_head = sum(p.numel() for p in self.head.parameters())
        print(f"Head trainable params: {n_head:,}")
        print(f"Total trainable params: {n_trainable + n_head:,}")

    def forward(self, x_prev, x_curr):
        feat_prev, feat_curr = self.backbone(x_prev), self.backbone(x_curr)
        return self.head(torch.cat([feat_prev, feat_curr, feat_curr - feat_prev], dim=1))


def compute_class_weights(labels: pd.Series) -> torch.Tensor:
    counts = labels.map(LABEL_MAP).value_counts().sort_index()
    return torch.tensor((len(labels) / (len(counts) * counts)).values, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, preds, labels, probs = 0.0, [], [], []
    with torch.set_grad_enabled(train):
        for x_prev, x_curr, y in loader:
            x_prev, x_curr, y = x_prev.to(device), x_curr.to(device), y.to(device)
            logits = model(x_prev, x_curr)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x_prev.size(0)
            probs.extend(torch.softmax(logits, dim=1)[:, LABEL_MAP["progressed"]].detach().cpu().numpy())
            preds.extend(logits.argmax(dim=1).cpu().numpy())
            labels.extend(y.cpu().numpy())
    try:
        auroc = roc_auc_score(labels, probs)
    except ValueError:
        auroc = float("nan")
    return total_loss / len(loader.dataset), f1_score(labels, preds, average="macro"), auroc


def step_train(epochs: int, pretrained: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    df = pd.read_csv(TRAIN_MANIFEST, low_memory=False)
    ever = df.groupby("RID")["label"].apply(lambda s: (s == "progressed").any())
    train_rids, holdout_rids = train_test_split(ever.index, test_size=HOLDOUT_FRACTION,
                                                stratify=ever.values, random_state=SEED)
    train_split, holdout_split = df[df["RID"].isin(train_rids)], df[df["RID"].isin(holdout_rids)]
    print(f"Final training subjects: {len(train_rids)} ({len(train_split)} pairs)")
    print(f"Diagnostic-only holdout subjects: {len(holdout_rids)} ({len(holdout_split)} pairs) -- NOT used to decide when to stop")

    train_loader = DataLoader(PairedSliceDataset(train_split, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    holdout_loader = DataLoader(PairedSliceDataset(holdout_split), batch_size=BATCH_SIZE, shuffle=False)

    model = SiameseProgressionNetV3(pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_split["label"]).to(device))
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)

    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, True)
        di = run_epoch(model, holdout_loader, criterion, optimizer, device, False)
        print(f"epoch {epoch:2d}/{epochs} | train loss {tr[0]:.4f} f1 {tr[1]:.4f} auroc {tr[2]:.4f} | "
              f"[diagnostic only] holdout loss {di[0]:.4f} f1 {di[1]:.4f} auroc {di[2]:.4f}")

    torch.save(model.state_dict(), out(CHECKPOINT_PATH))
    print(f"\nTrained for the fixed {epochs} epochs. Final model saved to {out(CHECKPOINT_PATH)}.")


def step_evaluate(checkpoint: str, pretrained: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    eval_df = pd.read_csv(EVAL_MANIFEST, low_memory=False)
    print(f"Eval subjects scoreable: {len(eval_df)}")
    print("\nGround-truth distribution (last known pre-D4 visit -> D4):")
    print(eval_df["true_progression"].value_counts())

    # The dataset reads a "label" column; true_progression uses the same vocabulary.
    loader = DataLoader(PairedSliceDataset(eval_df.rename(columns={"true_progression": "label"})),
                        batch_size=BATCH_SIZE, shuffle=False)
    model = SiameseProgressionNetV3(pretrained).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    probs, truth = [], []
    with torch.no_grad():
        for x_prev, x_curr, y in loader:
            p = torch.softmax(model(x_prev.to(device), x_curr.to(device)), dim=1)[:, LABEL_MAP["progressed"]]
            probs.extend(p.cpu().numpy())
            truth.extend(y.numpy())
    truth, probs = np.array(truth), np.array(probs)
    preds = (probs >= 0.5).astype(int)
    print(f"\nAUROC (predicted P(progressed) vs. true D4 progression): {roc_auc_score(truth, probs):.4f}")
    print(f"Macro F1 (threshold 0.5): {f1_score(truth, preds, average='macro'):.4f}")
    print(f"Predicted-positive rate: {preds.mean():.4f} | True-positive rate (base rate): {truth.mean():.4f}")


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["train", "evaluate"], required=True)
    ap.add_argument("--checkpoint", default=CHECKPOINT_PATH, help="evaluate: checkpoint to score")
    ap.add_argument("--out-suffix", default="", help="train: append to the checkpoint name, e.g. _check")
    ap.add_argument("--epochs", type=int, default=FIXED_EPOCHS, help="train: default 8 (the frozen recipe)")
    ap.add_argument("--random-init", action="store_true", help="testing only: skip ImageNet weights")
    args = ap.parse_args()
    SUFFIX = args.out_suffix
    if args.step == "train":
        step_train(args.epochs, not args.random_init)
    else:
        step_evaluate(args.checkpoint, not args.random_init)


if __name__ == "__main__":
    main()
