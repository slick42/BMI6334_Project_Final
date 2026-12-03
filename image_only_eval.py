"""
Image-only evaluation: how well do IMAGE-DERIVED features alone predict whether a scan pair progresses?

This is the yardstick for the imaging model itself. The full TADPOLE forecast is dominated by clinical scores
(last diagnosis, ADAS13, ...), so it cannot show whether an image encoder got better. Here no clinical score
enters any arm. Every arm is scored on the SAME 5 subject-level folds the CNN was trained with, by pooled
out-of-fold AUROC, with a subject-level bootstrap confidence interval.

Arms
  interval_only   control: only the months between the two scans (a pair's label depends on the gap length)
  fs              FreeSurfer volumes (hippocampus, entorhinal, fusiform, mid-temporal, whole brain; / ICV) at the
                  current and previous scan, their change and yearly change, plus the interval  [conventional]
  <name>          one arm per --cnn name=path: the CNN's out-of-fold P(progressed)             [learned]
  fs+<name>       FreeSurfer features plus that CNN score (a second-level model; see the note below)

Each CNN prediction file is the output of predict_cnn.py (RID, VISCODE, prev_VISCODE, p_progress, source).
Add one --cnn per model you want to compare (the multi-slice / multi-task models later use the same command).

Note on fs+<name>: the CNN scores are out-of-fold, but they were produced by models trained on other folds that
include this fold's neighbours in the second-level model, the usual mild optimism of stacking. Use fs+<name> to see
whether the two feature sets are complementary, and rely on the single-source arms for the head-to-head.

    python image_only_eval.py --cnn single_slice=results/cnn_predictions_registered_v3.csv \\
        --manifest train_manifest_paired_progression_registered.csv

D4 pairs (--d4-eval): also scores each CNN file on the held-out D4 scan pairs (the 'eval' rows predict_cnn.py /
train_sequence_head.py wrote: the average of the fold models, none of which saw those subjects), against the eval manifest's
true_progression. Only the CNN arms are scored (the FreeSurfer and interval arms are cross-validated, not fitted for D4).
This is the same one-shot pair-level D4 test as the presentation's 0.524. Use it ONCE, on the model you have frozen:
    python image_only_eval.py --d4-eval eval_manifest_paired_for_inference_registered.csv --tag d4 \\
        --cnn single_slice=results/cnn_predictions_registered_v3.csv --cnn final=results/cnn_predictions_ens_seq.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

import tadpole_data as td

KEYS = ["RID", "VISCODE", "prev_VISCODE"]
FS = list(td.FS_COLS)
RESULTS = Path("results")


# ------------------------------------------------------------------ data
def load_pairs(manifest, restrict_to=None):
    df = pd.read_csv(manifest, low_memory=False)
    if restrict_to:
        df = df.merge(pd.read_csv(restrict_to, low_memory=False)[KEYS].drop_duplicates(), on=KEYS, how="inner")
    df = df.drop_duplicates(KEYS).reset_index(drop=True)
    df["y"] = (df["label"] == "progressed").astype(int)
    return df


def attach_fs(pairs, d1d2, image_manifest, tol_days=60):
    """FreeSurfer values at each scan's visit date (nearest D1/D2 visit within tol_days), for the current and previous
    scan, and the derived change features."""
    visits = td.load_visits(d1d2)
    if visits[FS].notna().sum().sum() == 0:
        raise SystemExit("No FreeSurfer columns in D1/D2: " + ", ".join(td.FS_COLS.values()))
    out = pd.concat([pairs.reset_index(drop=True), td.scan_values(pairs, visits, image_manifest, FS, tol_days)], axis=1)
    out["interval_m"] = (out["date_cur"] - out["date_prev"]).dt.days / td.DAYS_PER_MONTH
    for c in FS:
        out[f"{c}_delta"] = out[f"{c}_cur"] - out[f"{c}_prev"]
        out[f"{c}_rate"] = out[f"{c}_delta"] / (out["interval_m"].clip(lower=1) / 12)
    key = ["fs_hippo", "fs_wholebrain"]   # a scan counts as having FreeSurfer data when these two are present at both ends
    out["fs_complete"] = out[[f"{c}_{x}" for c in key for x in ("cur", "prev")]].notna().all(axis=1)
    return out


def fs_columns():
    return [f"{c}_{s}" for s in ("cur", "prev", "delta", "rate") for c in FS] + ["interval_m"]


# --------------------------------------------------------------- models
def gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
                                          min_samples_leaf=40, random_state=42)


def oof_gbm(df, cols, folds):
    """Out-of-fold probabilities from a class-balanced gradient-boosted model, one fit per fold."""
    p = np.full(len(df), np.nan)
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        m = gbm().fit(df.loc[tr, cols].values, df.loc[tr, "y"].values,
                      sample_weight=compute_sample_weight("balanced", df.loc[tr, "y"].values))
        p[te] = m.predict_proba(df.loc[te, cols].values)[:, 1]
    return p


def assign_folds(df, n_folds, seed):
    """Same construction as train_paired_cnn.py / predict_cnn.py, so fold k here is fold k there."""
    ever = df.groupby("RID")["y"].max()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = {}
    for k, (_, va) in enumerate(skf.split(ever.index.values, ever.values), start=1):
        fold_of.update({r: k for r in ever.index.values[va]})
    return df["RID"].map(fold_of).values


# ------------------------------------------------------------ statistics
def boot_auc(y, scores, rids, n_boot, seed=0):
    """Pooled AUROC per arm and subject-level bootstrap draws (same resamples for every arm, so differences are paired)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(rids, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    names = list(scores)
    draws = {n: [] for n in names}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        for n in names:
            draws[n].append(roc_auc_score(y[idx], scores[n][idx]))
    return {n: np.array(v) for n, v in draws.items()}


def d4_table(eval_manifest, named_files, n_boot, seed=0):
    """AUROC / AP of each CNN file's 'eval' predictions on the D4 pairs, with a subject-level bootstrap CI."""
    lab = pd.read_csv(eval_manifest, low_memory=False)[KEYS + ["true_progression"]].drop_duplicates(KEYS)
    lab["y"] = (lab["true_progression"] == "progressed").astype(int)
    rng = np.random.default_rng(seed)
    rows = []
    for name, path in named_files:
        p = pd.read_csv(path, low_memory=False)
        p = p[p["source"] == "eval"][KEYS + ["p_progress"]].drop_duplicates(KEYS)
        d = lab.merge(p, on=KEYS, how="inner")
        if d["y"].nunique() < 2:
            print(f"{name}: fewer than two classes among {len(d)} D4 pairs; skipped")
            continue
        uniq, inv = np.unique(d["RID"].values, return_inverse=True)
        members = [np.where(inv == i)[0] for i in range(len(uniq))]
        draws = []
        for _ in range(n_boot):
            ix = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
            if d["y"].values[ix].min() != d["y"].values[ix].max():
                draws.append(roc_auc_score(d["y"].values[ix], d["p_progress"].values[ix]))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"arm": name, "n_pairs": len(d), "n_subjects": len(uniq), "n_progressed": int(d["y"].sum()),
                     "AUROC": roc_auc_score(d["y"], d["p_progress"]), "CI_lo": lo, "CI_hi": hi,
                     "AP": average_precision_score(d["y"], d["p_progress"]), "base_rate": d["y"].mean()})
    return pd.DataFrame(rows)


def summarize(df, scores, folds, n_boot, ref):
    y, rids = df["y"].values, df["RID"].values
    draws = boot_auc(y, scores, rids, n_boot)
    rows = []
    for n, s in scores.items():
        auc = roc_auc_score(y, s)
        per_fold = [roc_auc_score(y[folds == f], s[folds == f]) for f in sorted(set(folds))
                    if len(set(y[folds == f])) == 2]
        lo, hi = np.percentile(draws[n], [2.5, 97.5])
        row = {"arm": n, "n_pairs": len(y), "n_progressed": int(y.sum()), "AUROC": auc, "CI_lo": lo, "CI_hi": hi,
               "fold_mean": np.mean(per_fold), "fold_sd": np.std(per_fold, ddof=1) if len(per_fold) > 1 else np.nan,
               "AP": average_precision_score(y, s)}
        if ref and n != ref:
            d = draws[n] - draws[ref]          # same resamples for every arm, so this is a paired difference
            row.update({f"d_vs_{ref}": auc - roc_auc_score(y, scores[ref]),
                        "d_lo": np.percentile(d, 2.5), "d_hi": np.percentile(d, 97.5)})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="train_manifest_paired_progression_registered.csv")
    ap.add_argument("--restrict-to", help="same value the CNN training run used, if any")
    ap.add_argument("--image-manifest", default="image_manifest_final.csv")
    ap.add_argument("--d1d2", default="TADPOLE_D1_D2.csv")
    ap.add_argument("--cnn", action="append", default=[], metavar="NAME=PATH",
                    help="a predict_cnn.py output to evaluate; repeat for several models")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--ref", help="arm the d_vs_ columns are measured against (default: the first --cnn). "
                                  "Use --ref fs to see each CNN's gap to FreeSurfer, with a bootstrap interval.")
    ap.add_argument("--tag", default="image_only")
    ap.add_argument("--d4-eval", metavar="EVAL_MANIFEST", help="score each --cnn file on the D4 pairs of this manifest "
                    "(true_progression) and exit; see the docstring. Use once, on the frozen model.")
    args = ap.parse_args()
    if args.d4_eval:
        table = d4_table(args.d4_eval, [spec.split("=", 1) for spec in args.cnn], args.n_boot)
        print("\n=== D4 pairs: AUROC for progression, subject-level 95% bootstrap CI (models never saw these subjects) ===")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        RESULTS.mkdir(exist_ok=True)
        table.insert(0, "tag", args.tag)
        path = RESULTS / "image_only_eval_d4.csv"
        if path.exists():
            table = pd.concat([pd.read_csv(path), table], ignore_index=True)
        table.to_csv(path, index=False)
        print(f"\nLogged to {path}")
        return

    pairs = load_pairs(args.manifest, args.restrict_to)
    df = attach_fs(pairs, args.d1d2, args.image_manifest)
    cnn_names = []
    for spec in args.cnn:
        name, path = spec.split("=", 1)
        p = pd.read_csv(path, low_memory=False)
        p = p[p["source"] == "oof"][KEYS + ["p_progress"]].drop_duplicates(KEYS).rename(columns={"p_progress": f"cnn_{name}"})
        df = df.merge(p, on=KEYS, how="left")
        cnn_names.append(name)
    if cnn_names:   # every arm is scored on the pairs ALL the CNN files cover (a run may have dropped pairs without a volume)
        covered = df[[f"cnn_{n}" for n in cnn_names]].notna().all(axis=1)
        if not covered.all():
            print(f"{int((~covered).sum()):,} of {len(df):,} pairs have no out-of-fold CNN prediction in at least one file; "
                  "scoring every arm on the remaining pairs.")
        df = df[covered].reset_index(drop=True)
    df["fold"] = assign_folds(df, args.folds, args.seed)
    print(f"{len(df):,} pairs, {df['RID'].nunique():,} subjects, {int(df['y'].sum()):,} progressed "
          f"({df['y'].mean():.1%}); FreeSurfer at both scans for {df['fs_complete'].mean():.0%} of pairs")

    scores = {}
    folds = df["fold"].values
    scores["interval_only"] = oof_gbm(df.assign(interval_m=df["interval_m"].fillna(df["interval_m"].median())),
                                      ["interval_m"], folds)
    scores["fs"] = oof_gbm(df, fs_columns(), folds)
    for name in cnn_names:
        scores[name] = df[f"cnn_{name}"].values
        scores[f"fs+{name}"] = oof_gbm(df, fs_columns() + [f"cnn_{name}"], folds)

    ref = args.ref or (cnn_names[0] if cnn_names else "fs")
    if ref not in scores:
        raise SystemExit(f"--ref {ref}: not an arm. Arms are: {', '.join(scores)}")
    blocks = [("all pairs", np.ones(len(df), bool)), ("pairs with FreeSurfer at both scans", df["fs_complete"].values)]
    out = []
    for label, mask in blocks:
        sub = df[mask].reset_index(drop=True)
        if sub["y"].nunique() < 2:
            continue
        table = summarize(sub, {k: v[mask] for k, v in scores.items()}, folds[mask], args.n_boot, ref)
        table.insert(0, "subset", label)
        print(f"\n=== {label}: AUROC for progression, subject-level 95% bootstrap CI; d_vs_{ref} = difference to '{ref}' ===")
        show = [c for c in ("arm", "n_pairs", "AUROC", "CI_lo", "CI_hi", "fold_mean", "fold_sd", f"d_vs_{ref}", "d_lo", "d_hi") if c in table]
        print(table[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        out.append(table)

    RESULTS.mkdir(exist_ok=True)
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "tag", args.tag)
    path = RESULTS / "image_only_eval.csv"
    if path.exists():
        res = pd.concat([pd.read_csv(path), res], ignore_index=True)
    res.to_csv(path, index=False)
    print(f"\nLogged to {path}")


if __name__ == "__main__":
    main()
