"""
Siamese progression CNN -- 5-fold subject-level cross-validation.

This is the ONLY trainer. It replaces train_paired_progression_cnn.py,
train_paired_progression_cnn_cv.py, _cv_v3.py and _cv_v4.py (and any
"(Copy)" of them). Everything that was varied between those versions is a
flag here; with no flags it reproduces the v3 recipe exactly.

    v1  --trainable layer4 --no-diff-feature --dropout 0.3 --weight-decay 1e-4
    v2  --trainable none   --no-diff-feature
    v3  (defaults)         layer4.1 + difference feature, dropout 0.5, wd 1e-3
    v4  --dropout 0.35 --weight-decay 3e-4

Model: a SHARED ResNet18 encodes the previous and current scan; the head sees [prev, curr, curr - prev].
Augmentation (unchanged since v1): one shared random flip/rotation per PAIR (so no fake difference is injected),
plus independent brightness/contrast jitter per scan.

NEW -- multi-slice input (--volumes). Instead of the one saved slice per scan, each scan is cut from its registered
3-D box (written by `extract_slices_registered.py --volumes`) at the coronal planes in --slice-posterior (mm posterior of the MNI origin). The
SAME ResNet18 encodes every slice and the slice features are averaged into one embedding per scan, so extra slices
add no parameters. Pairs whose scans have no volume are dropped (and counted).

NEW -- auxiliary targets (--aux). Extra training signal that the CNN must predict FROM THE IMAGE, so it learns
anatomy instead of only one noisy binary label:
    per scan : hippocampal, entorhinal, ventricle and whole-brain volume (each / ICV), from D1/D2   (4 targets x 2 scans)
    per pair : change in ADAS13 per year                                                          (1 target)
They are targets only: no tabular value is ever an input, and the progression head and the early-stopping loss
(validation cross-entropy) are unchanged. Missing values are masked out of the loss. Loss = CE + --aux-weight * aux.
Each epoch also prints the validation correlation of the predicted volumes with the real FreeSurfer volumes, a direct
check that the encoder is learning anatomy.

NEW -- intensity harmonization. Scanner, field strength and atrophy all shift T1 intensities. Two levers:
    --norm wmpeak|quantile   re-normalise each volume at load time (default 'percentile' = as saved). wmpeak scales so the
                             white-matter histogram peak sits at a fixed level (less sensitive to atrophy than the saved
                             1-99 percentile scaling); quantile maps every scan's intensity distribution onto the cohort
                             mean distribution (reference built from 200 scans, label-free, saved next to the checkpoints).
    --intensity-aug strong   training-time gamma, smooth bias-field and noise on top of the usual brightness/contrast
                             jitter, so the network learns to ignore scanner-style contrast differences.

NEW -- initialisation and training-signal options for comparing starting points:
    --trainable all          train the whole backbone (pair with a lower --lr, e.g. 1e-4)
    --init random            no pretrained weights (use with --trainable all)
    --init-from TAG          start each fold from the backbone of run TAG's checkpoint for the SAME fold (same manifest and
                             --seed, so no subject leaks across folds); the head starts fresh. This gives a two-stage
                             recipe: stage 1 learns anatomy (--aux --ce-weight 0 --select-on aux --trainable layer3,layer4),
                             stage 2 fine-tunes on progression.
    --init-seed N            seed for weights / augmentation / batching, separate from --seed (which fixes the folds), so
                             the run-to-run noise of one configuration can be measured on identical folds.
    --ce-weight, --select-on loss weight of the progression term, and which validation loss picks the best epoch.

Every run appends one line to results/experiments.csv, so runs stay comparable without keeping a script per
experiment, and writes checkpoints/<tag>_config.json so predict_cnn.py rebuilds the same model without extra flags.

Examples (from the project folder):
    python train_paired_cnn.py --manifest train_manifest_paired_progression_registered.csv --tag registered_v3
    python train_paired_cnn.py --manifest ... --tag vol1      --volumes --slice-posterior 20
    python train_paired_cnn.py --manifest ... --tag vol1_aux  --volumes --slice-posterior 20 --aux
    python train_paired_cnn.py --manifest ... --tag vol4      --volumes --slice-posterior 36,28,20,12 --batch-size 16
    python train_paired_cnn.py --manifest ... --tag vol4_aux  --volumes --slice-posterior 36,28,20,12 --aux --batch-size 16
    python train_paired_cnn.py --manifest ... --tag quicktest --max-folds 1
"""

import argparse
import json
import random
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models

LABEL_MAP = {"not_progressed": 0, "progressed": 1}
RESULTS_DIR = Path("results")
CHECKPOINT_DIR = Path("checkpoints")
MIN_DELTA = 1e-4
PAIR_KEYS = ["RID", "VISCODE", "prev_VISCODE"]

# auxiliary targets: name -> column of the visit table (tadpole_data.load_visits); all volumes are fractions of ICV
AUX_SCAN = {"hippocampus": "fs_hippo", "entorhinal": "fs_entorhinal", "ventricles": "vent", "wholebrain": "fs_wholebrain"}
N_SCAN = len(AUX_SCAN)
AUX_COLS = ([f"aux_prev_{n}" for n in AUX_SCAN] + [f"aux_curr_{n}" for n in AUX_SCAN] + ["aux_dadas"])
AUX_NAMES = [f"prev_{n}" for n in AUX_SCAN] + [f"curr_{n}" for n in AUX_SCAN] + ["dadas"]
CONFIG_KEYS = ["volumes", "volumes_manifest", "slice_posterior", "aux", "trainable", "no_diff_feature", "norm", "norm_ref"]
QGRID = np.linspace(0.0, 1.0, 101)
WM_TARGET = 0.75           # where the white-matter peak is placed by --norm wmpeak
_REF_CACHE = {}


def trainable_prefixes(spec: str) -> list:
    s = spec.lower()
    return [] if s == "none" else [""] if s == "all" else spec.split(",")


def normalize_volume(vol: np.ndarray, mode: str, ref_q=None) -> np.ndarray:
    """Load-time intensity harmonization of a saved volume (values in [0, 1], zero outside the brain mask)."""
    if mode == "percentile":
        return vol
    fg = vol > 0
    if fg.sum() < 100:
        return vol
    if mode == "wmpeak":
        v = vol[fg]
        hist, edges = np.histogram(v, bins=64, range=(0.0, 1.0))
        hist = np.convolve(hist, np.ones(3) / 3, mode="same")
        lo = int(np.searchsorted(edges, np.median(v)))          # the white-matter peak lies in the bright half
        k = min(lo + int(np.argmax(hist[lo:])), len(hist) - 1)
        peak = max(0.5 * (edges[k] + edges[k + 1]), 0.1)
        return np.clip(vol / peak * WM_TARGET, 0.0, 1.0).astype(np.float32)
    if mode == "quantile":
        q = np.quantile(vol[fg], QGRID) + np.arange(len(QGRID)) * 1e-7   # strictly increasing for interp
        out = vol.copy()
        out[fg] = np.interp(vol[fg], q, ref_q)
        return out.astype(np.float32)
    raise ValueError(f"unknown --norm {mode}")


def build_quantile_reference(paths, n=200, seed=0) -> np.ndarray:
    """Mean intensity quantile function over a random sample of scans (intensities only; no labels involved)."""
    rng = np.random.default_rng(seed)
    paths = list(pd.unique(pd.Series(list(paths))))
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    qs = []
    for i in pick:
        v = np.load(paths[i]).astype(np.float32)
        fg = v[v > 0]
        if fg.size > 100:
            qs.append(np.quantile(fg, QGRID))
    return np.mean(qs, axis=0)


def load_reference(path):
    if path not in _REF_CACHE:
        _REF_CACHE[path] = np.load(path)
    return _REF_CACHE[path]


def parse_ys(spec) -> list:
    """'36,28,20' (mm posterior of the MNI origin, positive numbers) -> MNI y coordinates [-36, -28, -20]."""
    return [-abs(float(v)) for v in str(spec).split(",") if v.strip() != ""]


# ----------------------------------------------------------------- data
def load_slice(path: str) -> np.ndarray:
    arr = np.squeeze(np.load(path))
    if arr.ndim != 2:
        raise ValueError(f"Unexpected slice shape {arr.shape} at {path}")
    return arr


def _aux_item(row):
    """Auxiliary targets and their mask for one pair (NaN -> value 0, mask 0)."""
    v = row[AUX_COLS].to_numpy(dtype="float64")
    m = ~np.isnan(v)
    return torch.tensor(np.where(m, v, 0.0), dtype=torch.float32), torch.tensor(m, dtype=torch.float32)


def _strong_intensity(t):
    """Gamma, smooth multiplicative bias field and noise: scanner-style contrast changes. Same draw for all slices of a scan."""
    t = t.clamp(0.0, 1.0).pow(random.uniform(0.7, 1.4))
    h, w = t.shape[-2:]
    field = F.interpolate(torch.empty(1, 1, 4, 4).uniform_(0.85, 1.15), size=(h, w), mode="bilinear", align_corners=False)
    t = t * (field[0] if t.dim() == 3 else field)
    return (t + torch.randn_like(t) * random.uniform(0.0, 0.03)).clamp(0.0, 1.0)


def _augment(prev_t, curr_t, strong=False):
    """Shared geometric draw (any remaining difference between the scans is real change) + independent intensity jitter.
    Works on (C, H, W) or (K, 1, H, W) tensors; the same draw is applied to every slice of both scans."""
    if random.random() < 0.5:
        prev_t, curr_t = TF.hflip(prev_t), TF.hflip(curr_t)
    angle = random.uniform(-10, 10)
    prev_t, curr_t = TF.rotate(prev_t, angle), TF.rotate(curr_t, angle)
    for t in (prev_t, curr_t):
        t.mul_(random.uniform(0.9, 1.1)).add_(random.uniform(-0.05, 0.05)).clamp_(0.0, 1.0)
    if strong:
        prev_t, curr_t = _strong_intensity(prev_t), _strong_intensity(curr_t)
    return prev_t, curr_t


class PairedSliceDataset(Dataset):
    """One saved slice per scan (the original pipeline). Returns (prev, curr, label[, aux, aux_mask])."""

    def __init__(self, df: pd.DataFrame, augment: bool, strong: bool = False):
        self.df = df.reset_index(drop=True)
        self.augment, self.strong = augment, strong
        self.use_aux = all(c in self.df.columns for c in AUX_COLS)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prev_t = torch.from_numpy(load_slice(row["prev_slice_path"])).float().unsqueeze(0)
        curr_t = torch.from_numpy(load_slice(row["curr_slice_path"])).float().unsqueeze(0)
        if self.augment:
            prev_t, curr_t = _augment(prev_t, curr_t, self.strong)
        out = (prev_t.repeat(3, 1, 1), curr_t.repeat(3, 1, 1), LABEL_MAP[row["label"]])
        return out + _aux_item(row) if self.use_aux else out


class PairedVolumeDataset(Dataset):
    """K coronal slices per scan, cut from the registered 3-D box. Each scan is a (K, 1, 224, 224) tensor."""

    def __init__(self, df: pd.DataFrame, augment: bool, slice_ys, norm="percentile", ref_q=None, strong=False):
        self.df = df.reset_index(drop=True)
        self.augment, self.ys, self.strong = augment, list(slice_ys), strong
        self.norm, self.ref_q = norm, ref_q
        self.use_aux = all(c in self.df.columns for c in AUX_COLS)

    def __len__(self):
        return len(self.df)

    def _scan(self, path):
        from extract_slices_registered import volume_to_slice
        vol = normalize_volume(np.load(path).astype(np.float32), self.norm, self.ref_q)
        return torch.from_numpy(np.stack([volume_to_slice(vol, y) for y in self.ys])).float().unsqueeze(1)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prev_t, curr_t = self._scan(row["prev_volume_path"]), self._scan(row["curr_volume_path"])
        if self.augment:
            prev_t, curr_t = _augment(prev_t, curr_t, self.strong)
        out = (prev_t, curr_t, LABEL_MAP[row["label"]])
        return out + _aux_item(row) if self.use_aux else out


def make_dataset(df, cfg, augment):
    strong = augment and getattr(cfg, "intensity_aug", "basic") == "strong"
    if cfg.volumes:
        norm = getattr(cfg, "norm", "percentile")
        ref = load_reference(cfg.norm_ref) if norm == "quantile" else None
        return PairedVolumeDataset(df, augment, parse_ys(cfg.slice_posterior), norm, ref, strong)
    return PairedSliceDataset(df, augment, strong)


def prepare_pairs(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """In volumes mode: attach each scan's volume path and drop pairs missing one (counted). Otherwise unchanged."""
    if not cfg.volumes:
        return df
    vm = pd.read_csv(cfg.volumes_manifest, low_memory=False)[["RID", "VISCODE", "volume_path"]].drop_duplicates(["RID", "VISCODE"])
    n0 = len(df)
    df = df.merge(vm.rename(columns={"volume_path": "curr_volume_path"}), on=["RID", "VISCODE"], how="left")
    df = df.merge(vm.rename(columns={"VISCODE": "prev_VISCODE", "volume_path": "prev_volume_path"}),
                  on=["RID", "prev_VISCODE"], how="left")
    ok = df["curr_volume_path"].notna() & df["prev_volume_path"].notna()
    df = df[ok].reset_index(drop=True)
    exists = {p: Path(p).exists() for p in pd.unique(df[["curr_volume_path", "prev_volume_path"]].values.ravel())}
    ok = df["curr_volume_path"].map(exists) & df["prev_volume_path"].map(exists)
    df = df[ok].reset_index(drop=True)
    print(f"volumes: {len(df):,} of {n0:,} pairs have both volumes ({n0 - len(df):,} dropped)")
    return df


def attach_aux(df: pd.DataFrame, d1d2: str, image_manifest: str) -> pd.DataFrame:
    """Add the auxiliary target columns (raw values; z-scored per fold later)."""
    import tadpole_data as td
    visits = td.load_visits(d1d2)
    df = df.reset_index(drop=True)
    cols = list(AUX_SCAN.values()) + ["adas"]
    v = td.scan_values(df, visits, image_manifest, cols)
    for n, c in AUX_SCAN.items():
        df[f"aux_prev_{n}"], df[f"aux_curr_{n}"] = v[f"{c}_prev"], v[f"{c}_cur"]
    interval = ((v["date_cur"] - v["date_prev"]).dt.days / td.DAYS_PER_MONTH).clip(lower=1)
    df["aux_dadas"] = (v["adas_cur"] - v["adas_prev"]) / (interval / 12)
    print("auxiliary targets, share of pairs with a value: " +
          ", ".join(f"{n} {df[c].notna().mean():.0%}" for n, c in zip(AUX_NAMES, AUX_COLS)))
    return df


def normalize_aux(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """z-score every auxiliary target with TRAINING-fold statistics (scan-level targets pool prev and curr)."""
    tr, va = train_df.copy(), val_df.copy()
    for n in AUX_SCAN:
        pooled = pd.concat([train_df[f"aux_prev_{n}"], train_df[f"aux_curr_{n}"]]).dropna()
        mu, sd = pooled.mean(), max(pooled.std(), 1e-8)
        for part in ("prev", "curr"):
            tr[f"aux_{part}_{n}"] = (train_df[f"aux_{part}_{n}"] - mu) / sd
            va[f"aux_{part}_{n}"] = (val_df[f"aux_{part}_{n}"] - mu) / sd
    d = train_df["aux_dadas"].dropna()
    mu, sd = d.mean(), max(d.std(), 1e-8)
    for part, df_ in ((tr, train_df), (va, val_df)):
        part["aux_dadas"] = ((df_["aux_dadas"] - mu) / sd).clip(-5, 5)    # change in ADAS13 has outliers
    return tr, va


# ---------------------------------------------------------------- model
class SiameseProgressionNet(nn.Module):
    def __init__(self, trainable_prefixes, dropout, use_diff, pretrained, aux=False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.use_diff = use_diff

        n_train = n_frozen = 0
        for name, p in self.backbone.named_parameters():
            if any(name.startswith(pref) for pref in trainable_prefixes):
                p.requires_grad = True
                n_train += p.numel()
            else:
                p.requires_grad = False
                n_frozen += p.numel()

        in_dim = self.feature_dim * (3 if use_diff else 2)
        self.head = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, len(LABEL_MAP)))
        n_head = sum(p.numel() for p in self.head.parameters())
        n_aux = 0
        if aux:   # linear probes: the scan embedding must LINEARLY encode the volumes
            self.aux_scan = nn.Linear(self.feature_dim, N_SCAN)
            self.aux_pair = nn.Linear(in_dim, 1)
            n_aux = sum(p.numel() for m in (self.aux_scan, self.aux_pair) for p in m.parameters())
        label = "all" if list(trainable_prefixes) == [""] else (",".join(trainable_prefixes) or "none")
        print(f"Backbone: {n_train:,} trainable ({label}), {n_frozen:,} frozen | "
              f"head {n_head:,}" + (f" | aux heads {n_aux:,}" if aux else "") + f" | total trainable {n_train + n_head + n_aux:,}")

    def encode(self, x):
        """(B, C, H, W) -> (B, 512); (B, K, C, H, W) -> mean over the K slices (shared weights). C may be 1 or 3."""
        if x.dim() == 5:
            b, k = x.shape[:2]
            x = x.flatten(0, 1)
            if x.shape[1] == 1:
                x = x.expand(-1, 3, -1, -1)
            return self.backbone(x).view(b, k, -1).mean(1)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        return self.backbone(x)

    def forward(self, x_prev, x_curr, return_aux=False):
        f_prev, f_curr = self.encode(x_prev), self.encode(x_curr)
        parts = [f_prev, f_curr] + ([f_curr - f_prev] if self.use_diff else [])
        z = torch.cat(parts, dim=1)
        logits = self.head(z)
        if not return_aux:
            return logits
        return logits, torch.cat([self.aux_scan(f_prev), self.aux_scan(f_curr), self.aux_pair(z)], dim=1)


def build_model(cfg, dropout, pretrained):
    return SiameseProgressionNet(trainable_prefixes(cfg.trainable), dropout, not cfg.no_diff_feature, pretrained, aux=bool(cfg.aux))


def set_frozen_bn_eval(model):
    """Keep BatchNorm layers whose parameters are frozen in eval mode, so their running statistics
    stop drifting during training (model.train() otherwise updates them even for a 'frozen' backbone)."""
    for m in model.backbone.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters(recurse=False)):
            m.eval()


# ------------------------------------------------------------- training
def class_weights(labels: pd.Series) -> torch.Tensor:
    counts = labels.map(LABEL_MAP).value_counts().sort_index()
    return torch.tensor((len(labels) / (len(counts) * counts)).values, dtype=torch.float32)


def masked_aux_loss(pred, target, mask):
    return (F.smooth_l1_loss(pred, target, reduction="none") * mask).sum() / mask.sum().clamp(min=1.0)


def run_epoch(model, loader, criterion, optimizer, device, train, freeze_bn, aux_weight=0.0, ce_weight=1.0):
    model.train() if train else model.eval()
    if train and freeze_bn:
        set_frozen_bn_eval(model)
    use_aux = aux_weight > 0
    total, aux_total, n_seen, n_pos = 0.0, 0.0, 0, 0
    bad = []                                     # validation rows whose outputs were not finite (see below)
    preds, labels, probs = [], [], []
    a_pred, a_true, a_mask = [], [], []
    with torch.set_grad_enabled(train):
        for batch in loader:
            x_prev, x_curr, y = (t.to(device) for t in batch[:3])
            if use_aux:
                logits, ap = model(x_prev, x_curr, return_aux=True)
                at, am = batch[3].to(device), batch[4].to(device)
            else:
                logits = model(x_prev, x_curr)
            if not train:
                # A non-finite output for even one validation pair makes the whole epoch's loss and AUROC NaN. Drop such
                # pairs from this epoch's metrics and report them, so the epoch is still usable and the pair can be inspected.
                ok = torch.isfinite(logits).all(1)
                if use_aux:
                    ok &= torch.isfinite(ap).all(1)
                bad.extend((n_pos + torch.nonzero(~ok).flatten()).tolist())
                n_pos += ok.numel()
                if not ok.all():
                    if not ok.any():
                        continue
                    x_prev, logits, y = x_prev[ok], logits[ok], y[ok]
                    if use_aux:
                        ap, at, am = ap[ok], at[ok], am[ok]
            if use_aux:
                a_loss = masked_aux_loss(ap, at, am)
            ce = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                (ce_weight * ce + aux_weight * a_loss if use_aux else ce).backward()
                optimizer.step()
            total += ce.item() * x_prev.size(0)
            n_seen += x_prev.size(0)
            if use_aux:
                aux_total += a_loss.item() * x_prev.size(0)
                a_pred.append(ap.detach().cpu().numpy()); a_true.append(at.cpu().numpy()); a_mask.append(am.cpu().numpy())
            probs.extend(torch.softmax(logits, 1)[:, 1].detach().cpu().numpy())
            preds.extend(logits.argmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())
    try:
        auroc = roc_auc_score(labels, probs)
    except ValueError:
        auroc = float("nan")
    extras = {}
    if use_aux:
        extras["aux_loss"] = aux_total / max(n_seen, 1)
        P, T, M = (np.concatenate(a) for a in (a_pred, a_true, a_mask))
        for j, name in enumerate(AUX_NAMES):   # Pearson r between predicted and real value, valid entries only
            ok = M[:, j] > 0
            extras[f"r_{name}"] = float(np.corrcoef(P[ok, j], T[ok, j])[0, 1]) if ok.sum() > 2 and P[ok, j].std() > 0 else float("nan")
    if bad:
        keys = loader.dataset.df.iloc[bad][PAIR_KEYS].head(5).to_dict("records")
        print(f"    WARNING: {len(bad)} validation pair(s) gave non-finite output this epoch and were left out of its "
              f"metrics, e.g. {keys}")
    extras["n_nonfinite"] = len(bad)
    return total / max(n_seen, 1), f1_score(labels, preds, average="macro"), auroc, extras


def train_one_fold(fold, train_df, val_df, args, device):
    if args.aux:
        train_df, val_df = normalize_aux(train_df, val_df)
    loader = lambda df, aug: DataLoader(make_dataset(df, args, aug), batch_size=args.batch_size,
                                        shuffle=aug, num_workers=args.num_workers)
    train_loader, val_loader = loader(train_df, True), loader(val_df, False)

    model = build_model(args, args.dropout, args.init == "imagenet").to(device)
    if args.init_from:
        src = CHECKPOINT_DIR / f"{args.init_from}_fold{fold}.pt"
        sd = {k: v for k, v in torch.load(src, map_location="cpu").items() if k.startswith("backbone.")}
        missing = model.load_state_dict(sd, strict=False)
        assert not [k for k in missing.missing_keys if k.startswith("backbone.")], "backbone keys missing in " + str(src)
        print(f"  [fold {fold}] backbone initialised from {src.name} (head starts fresh)")
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df["label"]).to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(params, lr=args.lr, weight_decay=args.weight_decay)
    aux_w = args.aux_weight if args.aux else 0.0

    best = {"loss": float("inf"), "auroc": float("nan"), "f1": float("nan"), "epoch": 0, "extras": {}}
    best_sel, stale = float("inf"), 0
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    ckpt = CHECKPOINT_DIR / f"{args.tag}_fold{fold}.pt"

    for epoch in range(1, args.max_epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, True, args.freeze_bn, aux_w, args.ce_weight)
        va = run_epoch(model, val_loader, criterion, optimizer, device, False, args.freeze_bn, aux_w, args.ce_weight)
        line = (f"  [fold {fold}] epoch {epoch:2d}/{args.max_epochs} | train loss {tr[0]:.4f} f1 {tr[1]:.4f} "
                f"auroc {tr[2]:.4f} | val loss {va[0]:.4f} f1 {va[1]:.4f} auroc {va[2]:.4f}")
        if aux_w:
            r = [va[3][f"r_{n}"] for n in AUX_NAMES if n.startswith("curr_")]
            line += f" | val aux {va[3]['aux_loss']:.3f}, volume r (curr) " + "/".join(f"{x:.2f}" for x in r)
        print(line)
        sel = va[3]["aux_loss"] if args.select_on == "aux" else va[0]   # default: progression cross-entropy only
        if sel < best_sel - MIN_DELTA:
            best_sel = sel
            best = {"loss": va[0], "f1": va[1], "auroc": va[2], "epoch": epoch, "extras": va[3]}
            stale = 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  [fold {fold}] early stopping at epoch {epoch} (best was epoch {best['epoch']})")
                break
    print(f"  [fold {fold}] done. Best epoch {best['epoch']}: val loss {best['loss']:.4f}, "
          f"val f1 {best['f1']:.4f}, val auroc {best['auroc']:.4f}\n")
    return best


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="train_manifest_paired_progression.csv",
                    help="paired manifest (RID, curr_slice_path, prev_slice_path, label)")
    ap.add_argument("--restrict-to", help="keep only pairs (RID, VISCODE, prev_VISCODE) that also appear in this manifest; "
                    "use it to run another image view on exactly the same pairs/subjects for a paired comparison")
    ap.add_argument("--tag", required=True, help="name for this run (used for checkpoints and the results log)")
    ap.add_argument("--trainable", default="layer4.1",
                    help="comma-separated backbone prefixes to train; 'none' = head only; 'layer4' = all of layer4")
    ap.add_argument("--no-diff-feature", action="store_true", help="head sees [prev, curr] only (v1/v2 style)")
    ap.add_argument("--volumes", action="store_true", help="cut slices from the registered 3-D boxes instead of the saved slice")
    ap.add_argument("--volumes-manifest", default="volumes_manifest_registered.csv")
    ap.add_argument("--slice-posterior", default="20", help="with --volumes: comma-separated coronal planes, given as mm "
                    "POSTERIOR of the MNI origin (positive numbers; 20 = MNI y -20). The hippocampus spans about 10-42, "
                    "e.g. 36,28,20,12. Stored planes cover 4-51.")
    ap.add_argument("--aux", action="store_true", help="add the auxiliary volume / ADAS13-change targets (see docstring)")
    ap.add_argument("--aux-weight", type=float, default=0.5, help="weight of the auxiliary loss")
    ap.add_argument("--d1d2", default="TADPOLE_D1_D2.csv", help="source of the auxiliary targets")
    ap.add_argument("--image-manifest", default="image_manifest_final.csv", help="maps a scan to its visit date")
    ap.add_argument("--norm", choices=["percentile", "wmpeak", "quantile"], default="percentile",
                    help="with --volumes: intensity harmonization applied at load time (see docstring)")
    ap.add_argument("--intensity-aug", choices=["basic", "strong"], default="basic",
                    help="strong = add gamma, bias-field and noise augmentation")
    ap.add_argument("--init-from", help="tag of an earlier run whose same-fold backbone starts each fold (see docstring)")
    ap.add_argument("--init-seed", type=int, help="seed for weights/augmentation/batching; --seed still fixes the folds")
    ap.add_argument("--ce-weight", type=float, default=1.0, help="weight of the progression loss (0 = auxiliary-only stage; needs --aux)")
    ap.add_argument("--select-on", choices=["ce", "aux"], default="ce",
                    help="validation loss that picks the best epoch (aux needs --aux)")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    ap.add_argument("--freeze-bn", action="store_true",
                    help="keep BatchNorm of frozen layers in eval mode (off by default to match v3)")
    ap.add_argument("--init", choices=["imagenet", "random"], default="imagenet")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, help="run only the first K folds (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    init_seed = args.seed if args.init_seed is None else args.init_seed
    random.seed(init_seed); np.random.seed(init_seed); torch.manual_seed(init_seed)
    if (args.ce_weight == 0 or args.select_on == "aux") and not args.aux:
        raise SystemExit("--ce-weight 0 and --select-on aux need --aux")
    if args.norm != "percentile" and not args.volumes:
        raise SystemExit("--norm needs --volumes")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | run '{args.tag}' | manifest {args.manifest}")

    df = pd.read_csv(args.manifest, low_memory=False)
    if args.restrict_to:
        ref = pd.read_csv(args.restrict_to, low_memory=False)[PAIR_KEYS].drop_duplicates()
        n0 = len(df)
        df = df.merge(ref, on=PAIR_KEYS, how="inner")
        print(f"--restrict-to {args.restrict_to}: {n0:,} -> {len(df):,} pairs, {df['RID'].nunique():,} subjects")
    df = prepare_pairs(df, args)
    args.norm_ref = ""
    if args.norm == "quantile":
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        args.norm_ref = str(CHECKPOINT_DIR / f"{args.tag}_quantile_ref.npy")
        np.save(args.norm_ref, build_quantile_reference(np.concatenate([df["curr_volume_path"].values, df["prev_volume_path"].values]),
                                                        seed=args.seed))
        print(f"quantile reference built from 200 scans -> {args.norm_ref}")
    if args.aux:
        df = attach_aux(df, args.d1d2, args.image_manifest)
    print(f"{len(df):,} pairs, {df['RID'].nunique():,} subjects"
          + (f" | coronal planes at MNI y = {parse_ys(args.slice_posterior)}" if args.volumes else " | single saved slice"))
    ever = df.groupby("RID")["label"].apply(lambda s: (s == "progressed").any())
    rids, strata = ever.index.values, ever.values.astype(int)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    (CHECKPOINT_DIR / f"{args.tag}_config.json").write_text(
        json.dumps({k: getattr(args, k) for k in CONFIG_KEYS}, indent=1))

    results = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(rids, strata), start=1):
        if args.max_folds and fold > args.max_folds:
            break
        train_df = df[df["RID"].isin(set(rids[tr_idx]))]
        val_df = df[df["RID"].isin(set(rids[va_idx]))]
        print(f"=== Fold {fold}/{args.folds} === {len(tr_idx)} train subj / {len(va_idx)} val subj | "
              f"{len(train_df)} train pairs / {len(val_df)} val pairs "
              f"({int((val_df['label'] == 'progressed').sum())} val positives)")
        b = train_one_fold(fold, train_df, val_df, args, device)
        results.append({"fold": fold, "best_epoch": b["epoch"], "val_loss": b["loss"],
                        "val_f1": b["f1"], "val_auroc": b["auroc"], **b["extras"]})

    res = pd.DataFrame(results)
    print("=" * 60 + "\nPer-fold results:\n" + res.to_string(index=False))
    m, s = res["val_auroc"].mean(), res["val_auroc"].std()
    print(f"\nAcross folds:  val_loss {res['val_loss'].mean():.4f} +/- {res['val_loss'].std():.4f} | "
          f"val_f1 {res['val_f1'].mean():.4f} +/- {res['val_f1'].std():.4f} | val_auroc {m:.4f} +/- {s:.4f}")
    r_cols = [c for c in res.columns if c.startswith("r_curr_")]
    if r_cols:
        print("Volume correlation on held-out subjects (curr scan, mean over folds): " +
              ", ".join(f"{c[7:]} {res[c].mean():.2f}" for c in r_cols))

    RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(RESULTS_DIR / f"{args.tag}_cv_folds.csv", index=False)
    row = {"tag": args.tag, **{k: v for k, v in vars(args).items() if k != "tag"},
           "n_folds_run": len(res), "val_auroc_mean": round(m, 4), "val_auroc_std": round(s, 4),
           "val_f1_mean": round(res["val_f1"].mean(), 4), "val_loss_mean": round(res["val_loss"].mean(), 4),
           "median_best_epoch": float(res["best_epoch"].median()),
           **{f"{c}_mean": round(res[c].mean(), 3) for c in r_cols}}
    log = RESULTS_DIR / "experiments.csv"
    new = pd.DataFrame([row])
    if log.exists():
        # If a flag was added since earlier runs, the columns differ: rewrite with the union
        # instead of appending misaligned rows.
        try:
            new = pd.concat([pd.read_csv(log), new], ignore_index=True)
        except pd.errors.ParserError:
            raise SystemExit(f"{log} has misaligned rows from an older version of this script. "
                             f"Move it aside (mv {log} {log}.old) and rerun.")
    new.to_csv(log, index=False)
    print(f"Logged to {log}")


def cfg_from_checkpoint_dir(tag, trainable="layer4.1", no_diff_feature=False) -> Namespace:
    """Model/data config of a finished run: read from checkpoints/<tag>_config.json (runs from before it existed
    fall back to the legacy single-slice settings, with the given trainable / no_diff_feature)."""
    cfg = dict(volumes=False, volumes_manifest="volumes_manifest_registered.csv", slice_posterior="20", aux=False,
               trainable=trainable, no_diff_feature=no_diff_feature, norm="percentile", norm_ref="")
    path = CHECKPOINT_DIR / f"{tag}_config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return Namespace(**cfg)


if __name__ == "__main__":
    main()
