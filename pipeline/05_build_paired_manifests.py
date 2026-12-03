"""
Step 5: build the image-PAIR manifests the Siamese CNN trains and is scored on.

Replaces: build_paired_progression_manifest.py, build_eval_pairs_manifest.py

Steps (no flag runs both):
  train  One row per consecutive visit pair (prev scan, curr scan) of every non-eval subject.
         Label = 'progressed' if the diagnosis at curr is worse than at prev (NL < MCI < Dementia).
         -> train_manifest_paired_progression.csv
  eval   One row per eval subject: their last two scans (from eval_last_two_scans.csv, built in
         step 3). Ground truth = diagnosis at the latest pre-D4 scan vs their real D4 diagnosis.
         -> eval_manifest_paired_for_inference.csv

Inputs : image_manifest_final.csv, TADPOLE_D1_D2.csv, phase0_targets.csv, slices_manifest.csv,
         eval_last_two_scans.csv
"""

import argparse
from pathlib import Path

import pandas as pd

MANIFEST_PATH = "image_manifest_final.csv"
D1D2_PATH = "TADPOLE_D1_D2.csv"
EVAL_TARGETS_PATH = "phase0_targets.csv"
SLICES_MANIFEST_PATH = "slices_manifest.csv"
EVAL_SCANS_PATH = "eval_last_two_scans.csv"
TRAIN_OUT = "train_manifest_paired_progression.csv"
EVAL_OUT = "eval_manifest_paired_for_inference.csv"

SEVERITY_ORDER = {"NL": 0, "MCI": 1, "Dementia": 2}

SUFFIX = ""


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def clean_diagnosis(df: pd.DataFrame, dx_col: str = "DX") -> pd.Series:
    return df[dx_col].apply(
        lambda v: v.split(" to ")[-1].strip() if isinstance(v, str) and " to " in v else v
    )


def step_train() -> None:
    manifest = pd.read_csv(MANIFEST_PATH, low_memory=False)
    d1d2 = pd.read_csv(D1D2_PATH, low_memory=False)
    eval_targets = pd.read_csv(EVAL_TARGETS_PATH, low_memory=False)
    slices = pd.read_csv(SLICES_MANIFEST_PATH, low_memory=False)

    d1d2["DX_clean"] = clean_diagnosis(d1d2)
    dx_lookup = d1d2[["RID", "VISCODE", "DX_clean"]].drop_duplicates()
    manifest = manifest.merge(dx_lookup, left_on=["RID", "matched_VISCODE"], right_on=["RID", "VISCODE"], how="left")

    eval_rids = set(eval_targets["RID"].unique())
    manifest = manifest[~manifest["RID"].isin(eval_rids)].copy().dropna(subset=["DX_clean"])
    manifest["matched_EXAMDATE"] = pd.to_datetime(manifest["matched_EXAMDATE"], errors="coerce")
    manifest = manifest.sort_values(["RID", "matched_EXAMDATE"])

    # Shift diagnosis AND visit code: the previous visit's identity is needed to locate its slice.
    manifest["prev_DX"] = manifest.groupby("RID")["DX_clean"].shift(1)
    manifest["prev_VISCODE"] = manifest.groupby("RID")["matched_VISCODE"].shift(1)
    manifest = manifest[manifest["prev_DX"].notna()].copy()  # drop first visits

    def transition_label(row):
        cur, prev = SEVERITY_ORDER.get(row["DX_clean"]), SEVERITY_ORDER.get(row["prev_DX"])
        if cur is None or prev is None:
            return None
        return "progressed" if cur > prev else "not_progressed"

    manifest["label"] = manifest.apply(transition_label, axis=1)
    manifest = manifest.dropna(subset=["label"])

    train_slices = slices[slices["split"] == "train"][["RID", "VISCODE", "slice_path"]]
    manifest = manifest.merge(
        train_slices.rename(columns={"VISCODE": "VISCODE_curr", "slice_path": "curr_slice_path"}),
        left_on=["RID", "matched_VISCODE"], right_on=["RID", "VISCODE_curr"], how="left")
    manifest = manifest.merge(
        train_slices.rename(columns={"VISCODE": "VISCODE_prev", "slice_path": "prev_slice_path"}),
        left_on=["RID", "prev_VISCODE"], right_on=["RID", "VISCODE_prev"], how="left")

    n_before = len(manifest)
    manifest = manifest.dropna(subset=["curr_slice_path", "prev_slice_path"])
    if n_before - len(manifest):
        print(f"[!] {n_before - len(manifest)} pairs had a missing slice on one side -- dropped.")

    output = manifest[["RID", "matched_VISCODE", "prev_VISCODE", "curr_slice_path", "prev_slice_path", "label"]]
    output = output.rename(columns={"matched_VISCODE": "VISCODE"})
    print(f"\nFinal paired manifest: {len(output):,} pairs, {output['RID'].nunique():,} subjects")
    print("\nLabel distribution:")
    print(output["label"].value_counts())
    output.to_csv(out(TRAIN_OUT), index=False)
    print(f"\nSaved {out(TRAIN_OUT)}")


def step_eval() -> None:
    last_two = pd.read_csv(EVAL_SCANS_PATH, low_memory=False)  # chronological, 2 rows per subject
    eval_targets = pd.read_csv(EVAL_TARGETS_PATH, low_memory=False)
    slices = pd.read_csv(SLICES_MANIFEST_PATH, low_memory=False)

    curr = last_two.groupby("RID", as_index=False).last()
    prev = last_two.groupby("RID", as_index=False).first()
    pairs = curr[["RID", "matched_VISCODE", "DX_clean"]].rename(columns={"matched_VISCODE": "VISCODE"})
    pairs["prev_VISCODE"] = prev["matched_VISCODE"].values

    eval_slices = slices[slices["split"] == "eval"][["RID", "VISCODE", "slice_path"]]
    pairs = pairs.merge(
        eval_slices.rename(columns={"VISCODE": "VISCODE_curr", "slice_path": "curr_slice_path"}),
        left_on=["RID", "VISCODE"], right_on=["RID", "VISCODE_curr"], how="left")
    pairs = pairs.merge(
        eval_slices.rename(columns={"VISCODE": "VISCODE_prev", "slice_path": "prev_slice_path"}),
        left_on=["RID", "prev_VISCODE"], right_on=["RID", "VISCODE_prev"], how="left")

    n_before = len(pairs)
    pairs = pairs.dropna(subset=["curr_slice_path", "prev_slice_path"])
    if n_before - len(pairs):
        print(f"[!] {n_before - len(pairs)} pairs had a missing extracted slice on one side -- dropped.")

    # Ground truth: DX at the latest pre-D4 scan vs the real D4 diagnosis.
    pairs = pairs.merge(eval_targets[["RID", "Diagnosis"]], on="RID", how="left")

    def progressed_truth(row):
        cur, prev_dx = SEVERITY_ORDER.get(row["Diagnosis"]), SEVERITY_ORDER.get(row["DX_clean"])
        if cur is None or prev_dx is None:
            return None
        return "progressed" if cur > prev_dx else "not_progressed"

    pairs["true_progression"] = pairs.apply(progressed_truth, axis=1)
    pairs = pairs.dropna(subset=["true_progression"])

    output = pairs[["RID", "VISCODE", "prev_VISCODE", "curr_slice_path", "prev_slice_path", "true_progression"]]
    print(f"\nFinal scoreable eval pairs: {len(output):,} subjects")
    print("\nGround-truth distribution (last known pre-D4 visit -> D4):")
    print(output["true_progression"].value_counts())
    output.to_csv(out(EVAL_OUT), index=False)
    print(f"\nSaved {out(EVAL_OUT)}")


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "train", "eval"], default="all")
    ap.add_argument("--out-suffix", default="", help="append to output names, e.g. _check, to diff against originals")
    args = ap.parse_args()
    SUFFIX = args.out_suffix
    if args.step in ("all", "train"):
        step_train()
    if args.step in ("all", "eval"):
        step_eval()


if __name__ == "__main__":
    main()
