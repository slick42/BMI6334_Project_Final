"""
Step 3: build the forecasting targets, then split scans into train and eval.

Replaces: phase0_build_target.py, build_training_splits.py, and the eval-pair scan selection that
used to be duplicated inside build_eval_pairs_manifest.py and extract_missing_eval_prev_slices.py.

Steps (run in this order; no flag runs all three):
  targets     D2 subjects that have a D4 row -> one D4 diagnosis per subject (their most recent
              valid D4 visit, harmonised CN/MCI/AD -> NL/MCI/Dementia) plus their full D1/D2
              history. Includes a leakage check (history must end before the target date).
              -> phase0_targets.csv, phase0_input_history.csv
  splits      Training set = every labeled scan of subjects NOT in the eval list.
              Eval set     = each eval subject's single most recent scan, with the D4 target.
              -> train_manifest_labeled.csv, eval_manifest_for_inference.csv
  eval-scans  Each eval subject's LAST TWO labeled scans (subjects with fewer than two cannot
              form a pair). Steps 4 and 5 both read this one file, so the pairing rule lives in
              exactly one place. -> eval_last_two_scans.csv

Inputs : TADPOLE_D1_D2.csv, TADPOLE_D3.csv, TADPOLE_D4_corr.csv, image_manifest_final.csv
"""

import argparse
from pathlib import Path

import pandas as pd

D1D2_PATH = "TADPOLE_D1_D2.csv"
D3_PATH = "TADPOLE_D3.csv"
D4_PATH = "TADPOLE_D4_corr.csv"
MANIFEST_PATH = "image_manifest_final.csv"

TARGETS_OUT = "phase0_targets.csv"
HISTORY_OUT = "phase0_input_history.csv"
TRAIN_OUT = "train_manifest_labeled.csv"
EVAL_OUT = "eval_manifest_for_inference.csv"
EVAL_SCANS_OUT = "eval_last_two_scans.csv"

D2_FLAG_COL = "D2"
SUBJECT_COL = "RID"
D4_DX_COL = "Diagnosis"
D4_DATE_COL = "CognitiveAssessmentDate"
# D4 labels diagnosis CN/MCI/AD; D1/D2's cleaned DX uses NL/MCI/Dementia. Harmonise onto D1/D2's.
DX_HARMONIZE_MAP = {"CN": "NL", "MCI": "MCI", "AD": "Dementia"}

SUFFIX = ""


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def src(name: str) -> str:
    """Read side of a within-step intermediate: the suffixed copy if it exists, else the original."""
    return out(name) if Path(out(name)).exists() else name


def clean_diagnosis(df: pd.DataFrame, dx_col: str = "DX") -> pd.Series:
    """'MCI to Dementia' -> 'Dementia' (the diagnosis at the visit, not the transition)."""
    return df[dx_col].apply(
        lambda v: v.split(" to ")[-1].strip() if isinstance(v, str) and " to " in v else v
    )


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "EXAMDATE" in df.columns:
        df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    return df


# ---------------------------------------------------------------- targets
def inspect_schema(d1d2, d3, d4) -> None:
    print("=" * 70 + "\nSCHEMA INSPECTION\n" + "=" * 70)
    print(f"\nTotal columns -- D1/D2: {d1d2.shape[1]}, D3: {d3.shape[1]}, D4: {d4.shape[1]}")
    print("\nD1/D2 columns containing 'D1' or 'D2':",
          [c for c in d1d2.columns if "D1" in c.upper() or "D2" in c.upper()])
    print("\nAll D4 columns:", list(d4.columns))
    print("\nD4 diagnosis-like columns:",
          [c for c in d4.columns if any(k in c.lower() for k in ["dx", "diag", "cog"])])
    print("\nFirst 5 rows of D4:")
    print(d4.head())


def identify_d2_subjects(d1d2: pd.DataFrame) -> set:
    if D2_FLAG_COL not in d1d2.columns:
        raise KeyError(f"'{D2_FLAG_COL}' not found in D1/D2 columns; update D2_FLAG_COL.")
    subjects = set(d1d2[d1d2[D2_FLAG_COL] == 1][SUBJECT_COL].unique())
    print(f"\nSubjects flagged as D2: {len(subjects):,}")
    return subjects


def confirm_d4_overlap(d2_subjects: set, d4: pd.DataFrame) -> pd.DataFrame:
    d4_subjects = set(d4[SUBJECT_COL].unique())
    overlap = d2_subjects & d4_subjects
    print(f"\nSubjects with a D4 ground-truth row: {len(d4_subjects):,}")
    print(f"D2 subjects also present in D4:       {len(overlap):,}")
    print(f"D2 subjects with NO D4 row (dropped):  {len(d2_subjects - d4_subjects):,}")
    return d4[d4[SUBJECT_COL].isin(overlap)].copy()


def build_target(matched_d4: pd.DataFrame) -> pd.DataFrame:
    """One target per subject: their most recent D4 row that has a non-null diagnosis."""
    df = matched_d4.copy()
    df[D4_DATE_COL] = pd.to_datetime(df[D4_DATE_COL], errors="coerce")
    n_subjects_before, n_rows_before = df[SUBJECT_COL].nunique(), len(df)

    valid = df.dropna(subset=[D4_DX_COL])
    resolved = valid.sort_values([SUBJECT_COL, D4_DATE_COL]).groupby(SUBJECT_COL, as_index=False).last()

    print(f"\nD4 rows before resolution: {n_rows_before} (for {n_subjects_before} unique subjects)")
    print(f"Subjects dropped (no valid diagnosis in any D4 row): {n_subjects_before - resolved[SUBJECT_COL].nunique()}")
    print(f"Final resolved target rows (one per subject): {len(resolved)}")

    resolved[D4_DX_COL] = resolved[D4_DX_COL].map(DX_HARMONIZE_MAP).fillna(resolved[D4_DX_COL])
    print("\n--- Final harmonized target distribution (NL / MCI / Dementia) ---")
    print(resolved[D4_DX_COL].value_counts(dropna=False))
    return resolved


def build_input_history(d1d2: pd.DataFrame, resolved_targets: pd.DataFrame) -> pd.DataFrame:
    subjects = set(resolved_targets[SUBJECT_COL].unique())
    history = d1d2[d1d2[SUBJECT_COL].isin(subjects)].copy().sort_values([SUBJECT_COL, "EXAMDATE"])

    # Leakage check: every subject's last D1/D2 visit must predate their D4 target date.
    last_hist = history.groupby(SUBJECT_COL)["EXAMDATE"].max()
    target_dates = resolved_targets.set_index(SUBJECT_COL)[D4_DATE_COL]
    cmp = pd.concat([last_hist, target_dates], axis=1, keys=["last_hist", "target"])
    violations = int((cmp["last_hist"] >= cmp["target"]).sum())
    print(f"\nLeakage check -- subjects whose D1/D2 history overlaps/post-dates their D4 target: "
          f"{violations} (should be 0)")
    print("\n--- Input history length (number of D1/D2 visits) for matched subjects ---")
    print(history.groupby(SUBJECT_COL)["VISCODE"].nunique().describe())
    return history


def step_targets(inspect: bool) -> None:
    d1d2, d3, d4 = load(D1D2_PATH), load(D3_PATH), load(D4_PATH)
    if inspect:
        inspect_schema(d1d2, d3, d4)
    print("\n" + "=" * 70 + "\nTARGET CONSTRUCTION\n" + "=" * 70)
    d2_subjects = identify_d2_subjects(d1d2)
    resolved = build_target(confirm_d4_overlap(d2_subjects, d4))
    history = build_input_history(d1d2, resolved)
    resolved.to_csv(out(TARGETS_OUT), index=False)
    history.to_csv(out(HISTORY_OUT), index=False)
    print(f"\nSaved {out(TARGETS_OUT)} and {out(HISTORY_OUT)}")


# ----------------------------------------------------------------- splits
def manifest_with_dx() -> pd.DataFrame:
    manifest = pd.read_csv(MANIFEST_PATH, low_memory=False)
    d1d2 = pd.read_csv(D1D2_PATH, low_memory=False)
    d1d2["DX_clean"] = clean_diagnosis(d1d2)
    dx_lookup = d1d2[["RID", "VISCODE", "DX_clean"]].drop_duplicates()
    return manifest.merge(dx_lookup, left_on=["RID", "matched_VISCODE"], right_on=["RID", "VISCODE"], how="left")


def step_splits() -> None:
    manifest = manifest_with_dx()
    eval_targets = pd.read_csv(src(TARGETS_OUT), low_memory=False)
    eval_rids = set(eval_targets["RID"].unique())
    print(f"Eval subjects: {len(eval_rids)}")
    print(f"Total scans in manifest: {len(manifest):,}")

    train = manifest[~manifest["RID"].isin(eval_rids)].copy()
    n_before = len(train)
    train = train.dropna(subset=["DX_clean"])
    print(f"\nTraining scans before label check: {n_before:,}")
    print(f"Training scans with a valid DX label: {len(train):,} ({n_before - len(train):,} dropped for missing diagnosis)")
    print(f"Training subjects: {train['RID'].nunique():,}")
    print("\nTraining label distribution:")
    print(train["DX_clean"].value_counts(dropna=False))
    train.to_csv(out(TRAIN_OUT), index=False)
    print(f"\nSaved {out(TRAIN_OUT)}")

    eval_scans = manifest[manifest["RID"].isin(eval_rids)].copy()
    eval_scans["matched_EXAMDATE"] = pd.to_datetime(eval_scans["matched_EXAMDATE"], errors="coerce")
    most_recent = eval_scans.sort_values(["RID", "matched_EXAMDATE"]).groupby("RID", as_index=False).last()
    print(f"\nEval subjects with at least one qualifying scan: {most_recent['RID'].nunique():,} / {len(eval_rids):,}")
    missing = eval_rids - set(most_recent["RID"].unique())
    if missing:
        print(f"[!] {len(missing)} eval subjects have NO qualifying scan at all.")
    eval_final = most_recent.merge(eval_targets[["RID", "Diagnosis"]], on="RID", how="left")
    eval_final.to_csv(out(EVAL_OUT), index=False)
    print(f"Saved {out(EVAL_OUT)}")


# ------------------------------------------------------------- eval-scans
def step_eval_scans() -> None:
    manifest = manifest_with_dx()
    eval_targets = pd.read_csv(src(TARGETS_OUT), low_memory=False)
    eval_rids = set(eval_targets["RID"].unique())

    scans = manifest[manifest["RID"].isin(eval_rids)].copy()
    scans["matched_EXAMDATE"] = pd.to_datetime(scans["matched_EXAMDATE"], errors="coerce")
    scans = scans.dropna(subset=["DX_clean"]).sort_values(["RID", "matched_EXAMDATE"])
    print(f"Eval subjects total: {len(eval_rids):,}")
    print(f"Eval scans with a valid DX label: {len(scans):,} across {scans['RID'].nunique():,} subjects")

    # tail() directly: the .apply(lambda g: g.tail(2)) form can drop the grouping column on newer pandas.
    last_two = scans.groupby("RID", group_keys=False).tail(2)
    n_per_subject = last_two.groupby("RID").size()
    pairable = n_per_subject[n_per_subject == 2].index
    print(f"\nEval subjects with 2+ qualifying scans (pairable): {len(pairable):,}")
    print(f"Eval subjects with only 1 qualifying scan (cannot pair, dropped): {int((n_per_subject < 2).sum()):,}")

    last_two = last_two[last_two["RID"].isin(pairable)]
    last_two[["RID", "matched_VISCODE", "matched_EXAMDATE", "DX_clean"]].to_csv(out(EVAL_SCANS_OUT), index=False)
    print(f"Saved {out(EVAL_SCANS_OUT)} ({len(last_two):,} scans)")


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "targets", "splits", "eval-scans"], default="all")
    ap.add_argument("--inspect-schema", action="store_true", help="print D1/D2/D3/D4 column details (targets step)")
    ap.add_argument("--out-suffix", default="", help="append to output names, e.g. _check, to diff against originals")
    args = ap.parse_args()
    SUFFIX = args.out_suffix

    if args.step in ("all", "targets"):
        step_targets(args.inspect_schema)
    if args.step in ("all", "splits"):
        step_splits()
    if args.step in ("all", "eval-scans"):
        step_eval_scans()


if __name__ == "__main__":
    main()
