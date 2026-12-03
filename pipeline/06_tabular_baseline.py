"""
Step 6: the MRI-derived tabular baseline (no pixels, no CNN).

Replaces: build_tabular_features.py, train_tabular_baseline_cv.py, train_and_evaluate_tabular_final.py

It uses exactly the same (RID, prev_VISCODE, VISCODE) pairs as the Siamese CNN, so the only thing
that differs is the representation: FreeSurfer-derived structural measures instead of pixels.

Steps (no flag runs features and cv; `final` only runs when named, because it scores D4):
  features  27 features per pair: 5 volumes (Ventricles, Hippocampus, WholeBrain, Entorhinal, ICV)
            at each visit (10), 4 ICV-normalised ratios at each visit (8), and curr - prev deltas (9).
            Pairs missing any raw value at either visit are dropped.
            -> train_manifest_tabular_features.csv, eval_manifest_tabular_features.csv
  cv        5-fold subject-level CV (same folds/seed as the CNN): HistGradientBoosting and
            LogisticRegression. Reference: HGB 0.694, LogReg 0.718 mean val AUROC.
  final     Fit both on all training pairs and score D4 ONCE (reference: HGB 0.582, LogReg 0.643).
            D4 has already been used for these models; do not tune against it.

Inputs : train_manifest_paired_progression.csv, eval_manifest_paired_for_inference.csv, TADPOLE_D1_D2.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

TRAIN_PAIRS_PATH = "train_manifest_paired_progression.csv"
EVAL_PAIRS_PATH = "eval_manifest_paired_for_inference.csv"
D1D2_PATH = "TADPOLE_D1_D2.csv"
TRAIN_FEATURES = "train_manifest_tabular_features.csv"
EVAL_FEATURES = "eval_manifest_tabular_features.csv"

RAW_COLS = ["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "ICV"]
RATIO_BASE_COLS = ["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal"]  # ratio to ICV
LABEL_MAP = {"not_progressed": 0, "progressed": 1}
ID_COLS_TRAIN = ["RID", "VISCODE", "prev_VISCODE", "label"]
ID_COLS_EVAL = ["RID", "VISCODE", "prev_VISCODE", "true_progression"]
N_FOLDS = 5
SEED = 42

SUFFIX = ""


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def src(name: str) -> str:
    """Read side of a within-step intermediate: the suffixed copy if it exists, else the original."""
    return out(name) if Path(out(name)).exists() else name


# --------------------------------------------------------------- features
def build_lookup(d1d2: pd.DataFrame) -> pd.DataFrame:
    lookup = d1d2[["RID", "VISCODE"] + RAW_COLS].copy()
    for col in RAW_COLS:
        lookup[col] = pd.to_numeric(lookup[col], errors="coerce")
    # (RID, VISCODE) rows duplicated across COLPROT re-exports: keep the first, deterministically.
    return lookup.sort_values(RAW_COLS, na_position="last").drop_duplicates(subset=["RID", "VISCODE"], keep="first")


def attach_features(pairs: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    df = pairs.merge(lookup.rename(columns={c: f"{c}_prev" for c in RAW_COLS}),
                     left_on=["RID", "prev_VISCODE"], right_on=["RID", "VISCODE"], how="left", suffixes=("", "_lkprev"))
    df = df.drop(columns=["VISCODE_lkprev"] if "VISCODE_lkprev" in df.columns else [])
    return df.merge(lookup.rename(columns={c: f"{c}_curr" for c in RAW_COLS}),
                    left_on=["RID", "VISCODE"], right_on=["RID", "VISCODE"], how="left", suffixes=("", "_lkcurr"))


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for base in RATIO_BASE_COLS:
        df[f"{base}_ICVratio_prev"] = df[f"{base}_prev"] / df["ICV_prev"]
        df[f"{base}_ICVratio_curr"] = df[f"{base}_curr"] / df["ICV_curr"]
    for col in RAW_COLS:
        df[f"{col}_delta"] = df[f"{col}_curr"] - df[f"{col}_prev"]
    for base in RATIO_BASE_COLS:
        df[f"{base}_ICVratio_delta"] = df[f"{base}_ICVratio_curr"] - df[f"{base}_ICVratio_prev"]
    return df


FEATURE_COLS = (
    [f"{c}_prev" for c in RAW_COLS] + [f"{c}_curr" for c in RAW_COLS]
    + [f"{b}_ICVratio_prev" for b in RATIO_BASE_COLS] + [f"{b}_ICVratio_curr" for b in RATIO_BASE_COLS]
    + [f"{c}_delta" for c in RAW_COLS] + [f"{b}_ICVratio_delta" for b in RATIO_BASE_COLS]
)


def step_features() -> None:
    lookup = build_lookup(pd.read_csv(D1D2_PATH, low_memory=False))
    complete = [f"{c}_prev" for c in RAW_COLS] + [f"{c}_curr" for c in RAW_COLS]

    train = engineer(attach_features(pd.read_csv(TRAIN_PAIRS_PATH, low_memory=False), lookup))
    n_before = len(train)
    train = train.dropna(subset=complete)
    print(f"Train pairs before MRI-derived feature check: {n_before:,}")
    print(f"Train pairs with complete structural features at both visits: {len(train):,} "
          f"({n_before - len(train):,} dropped) across {train['RID'].nunique():,} subjects")
    print("\nTrain label distribution:")
    print(train["label"].value_counts())
    train[["RID", "VISCODE", "prev_VISCODE", "label"] + FEATURE_COLS].to_csv(out(TRAIN_FEATURES), index=False)
    print(f"\nSaved {out(TRAIN_FEATURES)}")

    ev = engineer(attach_features(pd.read_csv(EVAL_PAIRS_PATH, low_memory=False), lookup))
    n_before = len(ev)
    ev = ev.dropna(subset=complete)
    print(f"\nEval pairs before MRI-derived feature check: {n_before:,}")
    print(f"Eval pairs with complete structural features at both visits: {len(ev):,} ({n_before - len(ev):,} dropped)")
    print("\nEval ground-truth distribution:")
    print(ev["true_progression"].value_counts())
    ev[["RID", "VISCODE", "prev_VISCODE", "true_progression"] + FEATURE_COLS].to_csv(out(EVAL_FEATURES), index=False)
    print(f"\nSaved {out(EVAL_FEATURES)}")


# ----------------------------------------------------------------- models
def make_hgb():
    return HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=SEED)


def make_logreg():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
    ])


def step_cv() -> None:
    df = pd.read_csv(src(TRAIN_FEATURES), low_memory=False)
    feature_cols = [c for c in df.columns if c not in ID_COLS_TRAIN]
    print(f"Using {len(feature_cols)} features.")

    ever = df.groupby("RID")["label"].apply(lambda s: (s == "progressed").any())
    rids, strata = ever.index.values, ever.values.astype(int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    results = {"hgb": [], "logreg": []}
    for fold, (tr, va) in enumerate(skf.split(rids, strata), start=1):
        train_split, val_split = df[df["RID"].isin(set(rids[tr]))], df[df["RID"].isin(set(rids[va]))]
        X_tr, y_tr = train_split[feature_cols].values, train_split["label"].map(LABEL_MAP).values
        X_va, y_va = val_split[feature_cols].values, val_split["label"].map(LABEL_MAP).values
        print(f"\n=== Fold {fold}/{N_FOLDS} === {len(tr)} train subj / {len(va)} val subj | "
              f"{len(X_tr)} train rows / {len(X_va)} val rows ({int(y_va.sum())} val positives)")

        hgb = make_hgb()
        hgb.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
        results["hgb"].append(roc_auc_score(y_va, hgb.predict_proba(X_va)[:, 1]))
        print(f"  HistGradientBoosting  val AUROC: {results['hgb'][-1]:.4f}")

        logreg = make_logreg().fit(X_tr, y_tr)
        results["logreg"].append(roc_auc_score(y_va, logreg.predict_proba(X_va)[:, 1]))
        print(f"  LogisticRegression    val AUROC: {results['logreg'][-1]:.4f}")

    print("\n" + "=" * 60)
    for name, label in [("hgb", "HistGradientBoosting"), ("logreg", "LogisticRegression")]:
        v = np.array(results[name])
        print(f"{label:22s} mean AUROC: {v.mean():.4f} +/- {v.std():.4f}  (folds: {np.round(v, 4).tolist()})")
    print("\nFor reference, the Siamese CNN (v3, imaging-only) scored 0.605 +/- 0.036 on the same style of 5-fold CV.")


def step_final() -> None:
    train_df = pd.read_csv(src(TRAIN_FEATURES), low_memory=False)
    eval_df = pd.read_csv(src(EVAL_FEATURES), low_memory=False)
    feature_cols = [c for c in train_df.columns if c not in ID_COLS_TRAIN]
    print(f"Using {len(feature_cols)} features.")
    print(f"Training rows: {len(train_df):,} ({train_df['RID'].nunique():,} subjects)")
    print(f"Eval rows: {len(eval_df):,}")
    print("\nEval ground-truth distribution:")
    print(eval_df["true_progression"].value_counts())

    X_tr, y_tr = train_df[feature_cols].values, train_df["label"].map(LABEL_MAP).values
    X_ev, y_ev = eval_df[feature_cols].values, eval_df["true_progression"].map(LABEL_MAP).values
    scores = {}

    print("\n" + "=" * 60 + "\nHistGradientBoostingClassifier\n" + "=" * 60)
    hgb = make_hgb()
    hgb.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    probs = hgb.predict_proba(X_ev)[:, 1]
    preds = (probs >= 0.5).astype(int)
    scores["HistGradientBoosting"] = roc_auc_score(y_ev, probs)
    print(f"D4 AUROC: {scores['HistGradientBoosting']:.4f}")
    print(f"D4 Macro F1 (threshold 0.5): {f1_score(y_ev, preds, average='macro'):.4f}")
    print(f"Predicted-positive rate: {preds.mean():.4f} | True base rate: {y_ev.mean():.4f}")
    perm = permutation_importance(hgb, X_ev, y_ev, n_repeats=20, random_state=SEED, scoring="roc_auc")
    print("\nTop 8 features by permutation importance (on D4):")
    for i in np.argsort(perm.importances_mean)[::-1][:8]:
        print(f"  {feature_cols[i]:28s} {perm.importances_mean[i]:+.4f} (+/- {perm.importances_std[i]:.4f})")

    print("\n" + "=" * 60 + "\nLogisticRegression\n" + "=" * 60)
    logreg = make_logreg().fit(X_tr, y_tr)
    probs = logreg.predict_proba(X_ev)[:, 1]
    preds = (probs >= 0.5).astype(int)
    scores["LogisticRegression"] = roc_auc_score(y_ev, probs)
    print(f"D4 AUROC: {scores['LogisticRegression']:.4f}")
    print(f"D4 Macro F1 (threshold 0.5): {f1_score(y_ev, preds, average='macro'):.4f}")
    print(f"Predicted-positive rate: {preds.mean():.4f} | True base rate: {y_ev.mean():.4f}")

    print("\n" + "=" * 60 + "\nSUMMARY\n" + "=" * 60)
    for k, v in scores.items():
        print(f"{k:22s} D4 AUROC: {v:.4f}")
    print("Siamese CNN (imaging-only)     D4 AUROC: 0.524  (for reference, from the earlier run)")


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "features", "cv", "final"], default="all",
                    help="'all' = features + cv (final scores D4, so it must be named)")
    ap.add_argument("--out-suffix", default="", help="append to output names, e.g. _check, to diff against originals")
    args = ap.parse_args()
    SUFFIX = args.out_suffix
    if args.step in ("all", "features"):
        step_features()
    if args.step in ("all", "cv"):
        step_cv()
    if args.step == "final":
        step_final()


if __name__ == "__main__":
    main()
