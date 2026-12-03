"""
Turn the cross-validated Siamese CNN into per-scan-pair predictions the forecaster can use as a feature.

For a run made by train_paired_cnn.py (--tag T, which saved checkpoints/T_fold1..K.pt):
  * Training pairs get OUT-OF-FOLD predictions: each pair is scored by the one fold model that never
    saw its subject. Feeding these to the forecaster is therefore leak-free.
  * Eval (D4) pairs get the AVERAGE of the K fold models. None of those subjects was in training.
The fold split is rebuilt exactly as the trainer built it (same manifest, --restrict-to, seed). The model and input
type (single saved slice, or multi-slice from the registered volumes, with or without auxiliary heads) are read from
checkpoints/<tag>_config.json, which train_paired_cnn.py writes; older runs without it are treated as single-slice.

Output: results/cnn_predictions_<tag>.csv with RID, VISCODE (the current scan's visit), prev_VISCODE,
p_progress, source ('oof' or 'eval'), fold.

    python predict_cnn.py --tag registered_v3 \\
        --manifest train_manifest_paired_progression_registered.csv \\
        --eval-manifest eval_manifest_paired_for_inference_registered.csv

SCAN OUTPUTS (--scan-outputs): instead of pair predictions, run EVERY scan through each fold model and save what the
encoder knows about that scan, for models that use a subject's whole scan history (train_sequence_head.py) and for the
forecaster:
    python predict_cnn.py --tag f_s1 --scan-outputs --manifest train_manifest_paired_progression_registered.csv
  use the tag of the anatomy stage (stage 1, made with --aux) so the volume estimates exist. Writes
    results/scan_outputs_<tag>.npz  one 512-number embedding per scan from EACH of the K fold models (emb_all, K x scans x 512),
                                    the K volume estimates (vol_all), scan ids, dates, and the scan's fold (0 = subject not in
                                    the manifest). A model for fold k must be fed fold k's embeddings throughout.
    results/scan_volumes_<tag>.csv  one volume estimate per scan (hippocampus, entorhinal, ventricles, whole brain; same
                                    units as the FreeSurfer / ICV columns): from the one fold model that never saw that
                                    subject (source 'oof'), or the average of the K models for subjects outside the manifest ('eval').

ENSEMBLES: runs on the same folds (seeds, recipes) can be averaged without any model code. After running predict_cnn.py
for each member, build the average as a new tag (no checkpoints needed; every member's out-of-fold prediction for a pair
comes from a model that never saw that subject, and so does the average):
    python predict_cnn.py --tag ens --average-of f_s2,f_s2c --manifest train_manifest_paired_progression_registered.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

import train_paired_cnn as tp

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")


def load_model(path, cfg, device):
    model = tp.build_model(cfg, 0.0, pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


@torch.no_grad()
def predict(model, df, label_col, cfg, device, batch_size):
    d = df.rename(columns={label_col: "label"}) if label_col != "label" else df
    loader = DataLoader(tp.make_dataset(d, cfg, augment=False), batch_size=batch_size, shuffle=False)
    out = []
    for batch in loader:
        out.extend(torch.softmax(model(batch[0].to(device), batch[1].to(device)), dim=1)[:, 1].cpu().numpy())
    return np.array(out)


class ScanDataset(torch.utils.data.Dataset):
    """One scan -> its K coronal slices (K, 1, 224, 224), cut and normalised exactly as the trainer does."""

    def __init__(self, paths, cfg):
        self.paths = list(paths)
        self.ys = tp.parse_ys(cfg.slice_posterior)
        self.norm = getattr(cfg, "norm", "percentile")
        self.ref = tp.load_reference(cfg.norm_ref) if self.norm == "quantile" else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from extract_slices_registered import volume_to_slice
        vol = tp.normalize_volume(np.load(self.paths[i]).astype(np.float32), self.norm, self.ref)
        return torch.from_numpy(np.stack([volume_to_slice(vol, y) for y in self.ys])).float().unsqueeze(1)


def aux_stats(dfa, train_rids):
    """Mean / sd the trainer used to z-score each scan-level auxiliary target in a fold (training subjects only)."""
    tr = dfa[dfa["RID"].isin(train_rids)]
    mu, sd = [], []
    for n in tp.AUX_SCAN:
        pooled = pd.concat([tr[f"aux_prev_{n}"], tr[f"aux_curr_{n}"]]).dropna()
        mu.append(pooled.mean())
        sd.append(max(pooled.std(), 1e-8))
    return np.array(mu), np.array(sd)


def scan_outputs(args):
    """Embedding (and, for --aux runs, volume estimates) of every scan from each fold model. See the docstring."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tp.cfg_from_checkpoint_dir(args.tag, args.trainable, args.no_diff_feature)
    if not cfg.volumes:
        raise SystemExit("--scan-outputs needs a run made with --volumes (it reads the registered 3-D volumes)")
    names = list(tp.AUX_SCAN)

    df = pd.read_csv(args.manifest, low_memory=False)
    if args.restrict_to:
        keys = ["RID", "VISCODE", "prev_VISCODE"]
        df = df.merge(pd.read_csv(args.restrict_to, low_memory=False)[keys].drop_duplicates(), on=keys, how="inner")
    df = tp.prepare_pairs(df, cfg)
    dfa = tp.attach_aux(df, args.d1d2, args.image_manifest) if cfg.aux else None
    ever = df.groupby("RID")["label"].apply(lambda s: (s == "progressed").any())
    rids, strata = ever.index.values, ever.values.astype(int)
    fold_of, stats = {}, {}
    for k, (tr, va) in enumerate(StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(rids, strata), start=1):
        fold_of.update({r: k for r in rids[va]})
        if cfg.aux:
            stats[k] = aux_stats(dfa, set(rids[tr]))

    vm = pd.read_csv(cfg.volumes_manifest, low_memory=False)[["RID", "VISCODE", "volume_path"]].drop_duplicates(["RID", "VISCODE"])
    vm = vm[vm["volume_path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    im = pd.read_csv(args.image_manifest, low_memory=False)[["RID", "matched_VISCODE", "matched_EXAMDATE"]]
    im = im.drop_duplicates(["RID", "matched_VISCODE"]).rename(columns={"matched_VISCODE": "VISCODE", "matched_EXAMDATE": "date"})
    vm = vm.merge(im, on=["RID", "VISCODE"], how="left")
    vm["date"] = pd.to_datetime(vm["date"], errors="coerce")
    vm["fold"] = vm["RID"].map(fold_of).fillna(0).astype(int)
    n, K = len(vm), args.folds
    print(f"{n:,} scans with a volume ({int((vm['fold'] > 0).sum()):,} from subjects in the manifest, "
          f"{int((vm['fold'] == 0).sum()):,} from other subjects); {int(vm['date'].isna().sum()):,} without a date")
    if not cfg.aux:
        print("This run has no auxiliary heads, so only embeddings are saved (no volume estimates).")

    models = [load_model(CHECKPOINT_DIR / f"{args.tag}_fold{k}.pt", cfg, device) for k in range(1, K + 1)]
    emb_all = np.zeros((K, n, 512), np.float32)
    vol_all = np.full((K, n, len(names)), np.nan, np.float32)
    loader = DataLoader(ScanDataset(vm["volume_path"], cfg), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    pos = 0
    with torch.no_grad():
        for x in loader:
            x = x.to(device)
            b = len(x)
            for k, m in enumerate(models):
                e = m.encode(x)
                emb_all[k, pos:pos + b] = e.cpu().numpy()
                if cfg.aux:
                    mu, sd = stats[k + 1]
                    vol_all[k, pos:pos + b] = m.aux_scan(e).cpu().numpy() * sd + mu    # back to physical units
            pos += b
            if (pos // args.batch_size) % 20 == 0:
                print(f"  {pos:,}/{n:,} scans", flush=True)

    fold = vm["fold"].values
    held = vol_all[np.clip(fold - 1, 0, None), np.arange(n)]     # the fold model that never saw the subject
    vol = np.where((fold > 0)[:, None], held, vol_all.mean(axis=0))
    RESULTS_DIR.mkdir(exist_ok=True)
    as_text = lambda col: np.array([str(v) for v in col], dtype="U")      # plain numpy strings: loads without pickle
    arrays = dict(rid=vm["RID"].to_numpy(), viscode=as_text(vm["VISCODE"]), date=as_text(vm["date"]),
                  fold=fold, emb_all=emb_all)
    if cfg.aux:
        arrays["vol_all"], arrays["vol"] = vol_all, vol.astype(np.float32)
    npz = RESULTS_DIR / f"scan_outputs_{args.tag}.npz"
    np.savez_compressed(npz, **arrays)
    print(f"Saved {npz} (embeddings {emb_all.shape}" + (f", volumes {vol_all.shape}" if cfg.aux else "") + ")")

    if cfg.aux:
        out = vm[["RID", "VISCODE", "date", "fold"]].copy()
        out.insert(3, "source", np.where(fold > 0, "oof", "eval"))
        for j, nm in enumerate(names):
            out[f"est_{nm}"] = vol[:, j]
        csv = RESULTS_DIR / f"scan_volumes_{args.tag}.csv"
        out.to_csv(csv, index=False)
        print(f"Saved {csv} ({len(out):,} scans)")
        # sanity check: held-out estimates against the FreeSurfer values the model was trained on; should match the
        # 'volume r' the trainer printed (hippocampus ~0.85, entorhinal ~0.7, ventricles ~0.95, whole brain ~0.85)
        cols = {f"aux_curr_{nm}": nm for nm in names}
        t1 = dfa[["RID", "VISCODE"] + list(cols)].rename(columns=cols)
        t2 = dfa[["RID", "prev_VISCODE"] + [f"aux_prev_{nm}" for nm in names]].rename(
            columns={"prev_VISCODE": "VISCODE", **{f"aux_prev_{nm}": nm for nm in names}})
        truth = pd.concat([t1, t2]).drop_duplicates(["RID", "VISCODE"])
        chk = out[out["fold"] > 0].merge(truth, on=["RID", "VISCODE"])
        r = {nm: chk[f"est_{nm}"].corr(chk[nm]) for nm in names if chk[nm].notna().sum() > 2}
        print("Held-out volume estimate vs FreeSurfer, Pearson r: " + ", ".join(f"{k} {v:.2f}" for k, v in r.items()))


def average_predictions(args):
    """Average the saved predictions of several runs (same folds) into results/cnn_predictions_<tag>.csv."""
    keys = ["RID", "VISCODE", "prev_VISCODE", "source"]
    tags = [t.strip() for t in args.average_of.split(",") if t.strip()]
    if len(tags) < 2:
        raise SystemExit("--average-of needs at least two tags")
    merged = None
    for i, t in enumerate(tags):
        p = pd.read_csv(RESULTS_DIR / f"cnn_predictions_{t}.csv", low_memory=False)
        p = p[keys + ["p_progress", "fold"]].rename(columns={"p_progress": f"p{i}", "fold": f"fold{i}"})
        merged = p if merged is None else merged.merge(p, on=keys, how="inner")
        print(f"{t}: {len(p):,} predictions" + ("" if merged is p else f" -> {len(merged):,} pairs in common so far"))
    folds = [merged[f"fold{i}"] for i in range(len(tags))]
    if any((f != folds[0]).any() for f in folds[1:]):
        raise SystemExit("These runs do not share the same fold assignment (different --manifest / --seed / pair sets), "
                         "so their out-of-fold predictions cannot be averaged.")
    out = merged[keys].assign(p_progress=merged[[f"p{i}" for i in range(len(tags))]].mean(axis=1), fold=folds[0])
    out = out[["RID", "VISCODE", "prev_VISCODE", "p_progress", "source", "fold"]]
    path = RESULTS_DIR / f"cnn_predictions_{args.tag}.csv"
    out.to_csv(path, index=False)
    print(f"Saved {path} ({len(out):,} rows): mean of {', '.join(tags)}")
    if args.manifest:
        from sklearn.metrics import roc_auc_score
        lab = pd.read_csv(args.manifest, low_memory=False)[["RID", "VISCODE", "prev_VISCODE", "label"]]
        oof = out[out["source"] == "oof"].merge(lab, on=["RID", "VISCODE", "prev_VISCODE"])
        print(f"Pooled out-of-fold AUROC of the average: {roc_auc_score(oof['label'] == 'progressed', oof['p_progress']):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="the --tag used by train_paired_cnn.py")
    ap.add_argument("--manifest", help="the training manifest that run used (required unless only averaging; then used for the AUROC check)")
    ap.add_argument("--eval-manifest", help="required unless --average-of")
    ap.add_argument("--average-of", help="comma-separated tags whose cnn_predictions files are averaged into --tag (no model is run)")
    ap.add_argument("--restrict-to", help="same value the training run used, if any")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trainable", default="layer4.1", help="only for runs made before config files existed")
    ap.add_argument("--no-diff-feature", action="store_true", help="only for runs made before config files existed")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--scan-outputs", action="store_true", help="save every scan's embedding / volume estimates instead of pair predictions")
    ap.add_argument("--d1d2", default="TADPOLE_D1_D2.csv", help="with --scan-outputs: source of the FreeSurfer values (for the stats and the check)")
    ap.add_argument("--image-manifest", default="image_manifest_final.csv", help="with --scan-outputs: maps a scan to its visit date")
    ap.add_argument("--num-workers", type=int, default=0, help="with --scan-outputs: data-loading workers")
    args = ap.parse_args()
    if args.average_of:
        return average_predictions(args)
    if args.scan_outputs:
        if not args.manifest:
            ap.error("--scan-outputs needs --manifest (the training manifest that run used)")
        return scan_outputs(args)
    if not (args.manifest and args.eval_manifest):
        ap.error("--manifest and --eval-manifest are required unless --average-of is given")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tp.cfg_from_checkpoint_dir(args.tag, args.trainable, args.no_diff_feature)
    print(f"model for '{args.tag}': " + ("multi-slice from volumes, planes " + str(cfg.slice_posterior) + " mm posterior" if cfg.volumes else "single saved slice")
          + (", with auxiliary heads" if cfg.aux else ""))

    df = pd.read_csv(args.manifest, low_memory=False)
    if args.restrict_to:
        keys = ["RID", "VISCODE", "prev_VISCODE"]
        df = df.merge(pd.read_csv(args.restrict_to, low_memory=False)[keys].drop_duplicates(), on=keys, how="inner")
    df = tp.prepare_pairs(df, cfg)     # volumes mode: drops pairs without a volume, exactly as the trainer did
    ever = df.groupby("RID")["label"].apply(lambda s: (s == "progressed").any())
    rids, strata = ever.index.values, ever.values.astype(int)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    parts = []
    for fold, (_, va) in enumerate(skf.split(rids, strata), start=1):
        val = df[df["RID"].isin(set(rids[va]))].copy()
        model = load_model(CHECKPOINT_DIR / f"{args.tag}_fold{fold}.pt", cfg, device)
        val["p_progress"] = predict(model, val, "label", cfg, device, args.batch_size)
        val["source"], val["fold"] = "oof", fold
        parts.append(val[["RID", "VISCODE", "prev_VISCODE", "p_progress", "source", "fold"]])
        print(f"fold {fold}: scored {len(val):,} held-out pairs")

    ev = tp.prepare_pairs(pd.read_csv(args.eval_manifest, low_memory=False), cfg)
    probs = np.mean([predict(load_model(CHECKPOINT_DIR / f"{args.tag}_fold{k}.pt", cfg, device), ev, "true_progression",
                             cfg, device, args.batch_size) for k in range(1, args.folds + 1)], axis=0)
    ev = ev.assign(p_progress=probs, source="eval", fold=0)
    parts.append(ev[["RID", "VISCODE", "prev_VISCODE", "p_progress", "source", "fold"]])
    print(f"eval: scored {len(ev):,} pairs with the {args.folds}-model average")

    out = pd.concat(parts, ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"cnn_predictions_{args.tag}.csv"
    out.to_csv(path, index=False)
    print(f"Saved {path} ({len(out):,} rows)")

    # sanity check: out-of-fold AUROC should match the CV result the trainer printed
    from sklearn.metrics import roc_auc_score
    oof = out[out["source"] == "oof"].merge(df[["RID", "VISCODE", "prev_VISCODE", "label"]], on=["RID", "VISCODE", "prev_VISCODE"])
    print(f"Pooled out-of-fold AUROC: {roc_auc_score(oof['label'] == 'progressed', oof['p_progress']):.4f} "
          f"(pooling across folds, so close to but not equal to the per-fold mean)")


if __name__ == "__main__":
    main()
