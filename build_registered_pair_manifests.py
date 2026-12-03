"""
Rebuild train_manifest_paired_progression.csv and
eval_manifest_paired_for_inference.csv with slice_path columns swapped to
point at the NEW (registered or heuristic-coronal) slices, keeping every
RID / VISCODE / prev_VISCODE / label exactly as before.

This is deliberately the ONLY thing that changes -- same pairs, same
subjects, same labels as the original imaging pipeline -- so any
performance difference after retraining is attributable to the slice
REPRESENTATION, not a different dataset.

Safety rules:
  - A pair is dropped (and reported) if either slice FILE is missing on disk.
    Training can then never crash on a missing .npy.
  - --drop-flagged also drops TRAIN pairs whose slice the registration QC
    flagged (qc_flag == 'low_ncc'). It never drops EVAL pairs: the D4 eval
    set must stay the same cohort as the baseline's, so flagged eval slices
    are only counted and reported.

Usage:
    python build_registered_pair_manifests.py slices_manifest_registered.csv registered
    python build_registered_pair_manifests.py slices_manifest_registered.csv registered_clean --drop-flagged
"""

import argparse
import os

import pandas as pd

TRAIN_PAIRS_PATH = "train_manifest_paired_progression.csv"
EVAL_PAIRS_PATH = "eval_manifest_paired_for_inference.csv"


def attach(df, lookup, flags):
    df = df.copy()
    df["curr_slice_path"] = df.apply(lambda r: lookup.get((r["RID"], r["VISCODE"])), axis=1)
    df["prev_slice_path"] = df.apply(lambda r: lookup.get((r["RID"], r["prev_VISCODE"])), axis=1)
    df["flagged"] = df.apply(
        lambda r: bool(flags.get((r["RID"], r["VISCODE"]), False) or flags.get((r["RID"], r["prev_VISCODE"]), False)),
        axis=1)
    return df


def drop_unavailable(df, name):
    n0 = len(df)
    df = df.dropna(subset=["curr_slice_path", "prev_slice_path"])
    n_no_slice = n0 - len(df)
    exists = df["curr_slice_path"].map(os.path.exists) & df["prev_slice_path"].map(os.path.exists)
    n_missing_file = int((~exists).sum())
    df = df[exists]
    print(f"{name} pairs: {n0:,} -> {len(df):,} "
          f"({n_no_slice} with no slice in the manifest, {n_missing_file} with a slice FILE missing on disk)")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new_slices_manifest")
    ap.add_argument("tag")
    ap.add_argument("--drop-flagged", action="store_true",
                    help="drop TRAIN pairs whose slice has qc_flag == 'low_ncc' (eval pairs are never dropped)")
    args = ap.parse_args()

    new_slices = pd.read_csv(args.new_slices_manifest, low_memory=False)
    lookup = new_slices.set_index(["RID", "VISCODE"])["slice_path"]
    if "qc_flag" in new_slices.columns:
        flags = (new_slices["qc_flag"].fillna("") != "").set_axis(
            pd.MultiIndex.from_frame(new_slices[["RID", "VISCODE"]]))
    else:
        flags = pd.Series(dtype=bool)

    # --- Train pairs ---
    train = attach(pd.read_csv(TRAIN_PAIRS_PATH, low_memory=False), lookup, flags)
    train = drop_unavailable(train, "Train")
    print(f"  pairs touching a QC-flagged slice: {int(train['flagged'].sum()):,}")
    if args.drop_flagged:
        n0 = len(train)
        train = train[~train["flagged"]]
        print(f"  --drop-flagged: {n0:,} -> {len(train):,}")
    print(f"  {len(train):,} pairs, {train['RID'].nunique():,} subjects")
    print(train["label"].value_counts())
    train_out = f"train_manifest_paired_progression_{args.tag}.csv"
    train[["RID", "VISCODE", "prev_VISCODE", "curr_slice_path", "prev_slice_path", "label"]].to_csv(train_out, index=False)
    print(f"Saved {train_out}\n")

    # --- Eval pairs (cohort kept identical to the baseline's) ---
    ev = attach(pd.read_csv(EVAL_PAIRS_PATH, low_memory=False), lookup, flags)
    ev = drop_unavailable(ev, "Eval")
    print(f"  eval pairs touching a QC-flagged slice (kept, for your information): {int(ev['flagged'].sum()):,}")
    print(ev["true_progression"].value_counts())
    eval_out = f"eval_manifest_paired_for_inference_{args.tag}.csv"
    ev[["RID", "VISCODE", "prev_VISCODE", "curr_slice_path", "prev_slice_path", "true_progression"]].to_csv(eval_out, index=False)
    print(f"Saved {eval_out}")


if __name__ == "__main__":
    main()
