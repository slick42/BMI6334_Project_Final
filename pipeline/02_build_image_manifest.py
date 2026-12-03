"""
Step 2: link every downloaded scan to its TADPOLE visit, then clean the list.

Replaces: build_image_manifest_D1.py, build_image_manifest.py, finalize_image_manifest.py
(build_image_manifest.py was the earlier version limited to the 197 eval subjects; the D1/D2
version covers the full cohort and writes the same file, so it is the only one kept.)

Steps:
  scan      Walk the extracted DICOM tree
                ADNI/<PTID>/<SeriesDescription>/<ScanDate_Timestamp>/<ImageID>/*.dcm
            and match each scan to the nearest D1/D2 visit (by RID and exam date)
            -> image_manifest.csv
  finalize  Show date-diff cutoff options, keep ONE scan per (subject, visit) (closest date,
            ties -> more DICOM files), drop matches farther than --max-date-diff days
            -> image_manifest_final.csv   (the file every later step reads)

Inputs : TADPOLE_D1_D2.csv, the extracted DICOM tree
Outputs: image_manifest.csv, image_manifest_final.csv

    python 02_build_image_manifest.py
    python 02_build_image_manifest.py --step finalize --max-date-diff 60
"""

import argparse
import re
from pathlib import Path

import pandas as pd

EXTRACTED_ROOT = Path("/home/wiseguy42/SBMI/BMI_6334/TADPOLE/ADNI_data/extracted/ADNI")
D1D2_PATH = "TADPOLE_D1_D2.csv"  # full cohort
MANIFEST_OUT = "image_manifest.csv"
FINAL_OUT = "image_manifest_final.csv"
DATE_DIFF_THRESHOLD_DAYS = 90

# Only date folders starting with YYYY-MM-DD are accepted; anything else is skipped and reported.
DATE_FOLDER_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})")

SUFFIX = ""


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def src(name: str) -> str:
    """Read side of a within-step intermediate: the suffixed copy if it exists, else the original."""
    return out(name) if Path(out(name)).exists() else name


# ------------------------------------------------------------------ scan
def build_full_history(d1d2_path: str) -> pd.DataFrame:
    """Full visit history (RID, VISCODE, EXAMDATE) for every D1-or-D2 subject."""
    df = pd.read_csv(d1d2_path, low_memory=False)
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    full = df[(df["D1"] == 1) | (df["D2"] == 1)][["RID", "VISCODE", "EXAMDATE"]].copy()
    print(f"Full D1/D2 history: {full['RID'].nunique():,} unique subjects, {len(full):,} visit rows")
    return full


def ptid_to_rid(ptid: str) -> int | None:
    """'021_S_0753' -> 753 (the PTID's numeric suffix is the RID used throughout TADPOLE)."""
    match = re.search(r"_S_(\d+)$", ptid)
    return int(match.group(1)) if match else None


def scan_image_folders(root: Path) -> pd.DataFrame:
    rows, skipped = [], []
    for ptid_dir in root.iterdir():
        if not ptid_dir.is_dir():
            continue
        rid = ptid_to_rid(ptid_dir.name)
        if rid is None:
            skipped.append(("bad_ptid", str(ptid_dir)))
            continue
        for series_dir in ptid_dir.iterdir():
            if not series_dir.is_dir():
                continue
            for date_dir in series_dir.iterdir():
                if not date_dir.is_dir():
                    continue
                date_match = DATE_FOLDER_PATTERN.match(date_dir.name)
                if not date_match:
                    skipped.append(("bad_date_folder", str(date_dir)))
                    continue
                for image_id_dir in date_dir.iterdir():
                    if not image_id_dir.is_dir():
                        continue
                    rows.append({
                        "RID": rid,
                        "PTID": ptid_dir.name,
                        "series_description": series_dir.name,
                        "scan_date": date_match.group(1),
                        "image_id": image_id_dir.name,
                        "n_dicom_files": len(list(image_id_dir.glob("*.dcm"))),
                        "folder_path": str(image_id_dir),
                    })
    print(f"\nScans found: {len(rows):,}")
    print(f"Skipped entries: {len(skipped):,}")
    if skipped:
        print("Sample of skipped entries (first 5):")
        for reason, path in skipped[:5]:
            print(f"  [{reason}] {path}")
    return pd.DataFrame(rows)


def attach_viscode(manifest: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    manifest["scan_date"] = pd.to_datetime(manifest["scan_date"], errors="coerce")

    # Sanity check: a low overlap means the PTID->RID assumption is wrong. STOP if it is.
    manifest_rids, history_rids = set(manifest["RID"].unique()), set(history["RID"].unique())
    print(f"\nRID overlap check: {len(manifest_rids & history_rids)} / {len(manifest_rids)} "
          f"manifest RIDs also appear in the full D1/D2 history")

    matched_rows, unmatched = [], []
    for _, scan in manifest.iterrows():
        candidates = history[history["RID"] == scan["RID"]].copy()
        if candidates.empty:
            unmatched.append(scan.to_dict())
            continue
        candidates["date_diff"] = (candidates["EXAMDATE"] - scan["scan_date"]).abs()
        best = candidates.loc[candidates["date_diff"].idxmin()]
        row = scan.to_dict()
        row["matched_VISCODE"] = best["VISCODE"]
        row["matched_EXAMDATE"] = best["EXAMDATE"]
        row["date_diff_days"] = best["date_diff"].days
        matched_rows.append(row)

    result = pd.DataFrame(matched_rows)
    print(f"\nScans matched to a visit: {len(result):,}")
    print(f"Scans with NO matching RID in history: {len(unmatched):,}")
    if not result.empty:
        loose = result[result["date_diff_days"] > 30]
        print(f"Matches more than 30 days from nearest visit date: {len(loose):,} (worth spot-checking these)")
        print("\nDate-diff distribution (days):")
        print(result["date_diff_days"].describe())
    return result


def step_scan(extracted_root: Path) -> None:
    manifest = scan_image_folders(extracted_root)
    if manifest.empty:
        print("No scans found -- check --extracted-root.")
        return
    result = attach_viscode(manifest, build_full_history(D1D2_PATH))
    result.to_csv(out(MANIFEST_OUT), index=False)
    print(f"\nSaved {out(MANIFEST_OUT)}")
    dupes = result.groupby(["RID", "matched_VISCODE"]).size()
    dupes = dupes[dupes > 1]
    if len(dupes) > 0:
        print(f"\n[!] {len(dupes)} (subject, visit) pairs have more than one matched scan "
              f"(e.g. MP-RAGE vs MPRAGE folders); the finalize step keeps one per visit.")


# -------------------------------------------------------------- finalize
def inspect_date_diffs(df: pd.DataFrame) -> None:
    print("=" * 60 + "\nDATE-DIFF CUTOFF OPTIONS\n" + "=" * 60)
    for cutoff in [14, 30, 60, 90, 180, 365]:
        kept = (df["date_diff_days"] <= cutoff).sum()
        print(f"  <= {cutoff:>4} days: keeps {kept:,} / {len(df):,} scans ({100 * kept / len(df):.1f}%)")
    print("\n--- Worst 10 matches (largest date_diff_days) ---")
    print(df.sort_values("date_diff_days", ascending=False).head(10)[
        ["RID", "PTID", "scan_date", "matched_VISCODE", "matched_EXAMDATE", "date_diff_days"]])


def dedupe_visits(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df_sorted = df.sort_values(["RID", "matched_VISCODE", "date_diff_days", "n_dicom_files"],
                               ascending=[True, True, True, False])
    deduped = df_sorted.drop_duplicates(subset=["RID", "matched_VISCODE"], keep="first")
    print(f"\nDeduplication: {before:,} scans -> {len(deduped):,} scans "
          f"({before - len(deduped):,} dropped as duplicates of a kept scan)")
    return deduped


def apply_threshold(df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    before = len(df)
    filtered = df[df["date_diff_days"] <= threshold].copy()
    print(f"\nThreshold filter (<= {threshold} days): {before:,} -> {len(filtered):,} scans "
          f"({before - len(filtered):,} dropped)")
    print(f"Unique subjects remaining: {filtered['RID'].nunique():,}")
    return filtered


def step_finalize(threshold: int) -> None:
    df = pd.read_csv(src(MANIFEST_OUT), low_memory=False)
    inspect_date_diffs(df)
    final = apply_threshold(dedupe_visits(df), threshold)
    final.to_csv(out(FINAL_OUT), index=False)
    print(f"\nSaved {out(FINAL_OUT)}")


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "scan", "finalize"], default="all")
    ap.add_argument("--extracted-root", type=Path, default=EXTRACTED_ROOT)
    ap.add_argument("--max-date-diff", type=int, default=DATE_DIFF_THRESHOLD_DAYS,
                    help="drop scans whose nearest visit is farther than this many days (default 90)")
    ap.add_argument("--out-suffix", default="", help="append to output names, e.g. _check, to diff against originals")
    args = ap.parse_args()
    SUFFIX = args.out_suffix

    if args.step in ("all", "scan"):
        step_scan(args.extracted_root)
    if args.step in ("all", "finalize"):
        step_finalize(args.max_date_diff)


if __name__ == "__main__":
    main()
