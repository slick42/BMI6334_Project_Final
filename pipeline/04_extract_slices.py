"""
Step 4: DICOM -> NIfTI -> one 224x224 axial slice per scan (the baseline's image input).

Replaces: convert_to_nifti.py, extract_slices.py, audit_and_fix_slices.py,
          extract_missing_eval_prev_slices.py, inspect_slices.py

Steps (no flag runs convert, slices, audit, eval-prev; check and inspect only run when named):
  convert    dcm2niix every scan in image_manifest_final.csv -> sub-<RID>_visit-<VISCODE>.nii.gz
             (safe to re-run; already-converted scans are skipped). Needs `dcm2niix` on PATH.
  slices     Middle axial slice of every train/eval scan: reorient to RAS, clip to the 1st-99th
             percentile, scale to [0,1], resize to 224x224 -> .npy + slices_manifest.csv
  audit      Find saved slices that are not exactly 224x224 and regenerate them.
  eval-prev  Extract the eval subjects' PREVIOUS scan (needed to form their image pair) for any
             scan in eval_last_two_scans.csv that has no slice yet; appends to slices_manifest.csv.
  check      Re-extract the first --limit scans in memory and confirm they match the saved .npy
             files exactly. Writes nothing. Use it to verify this script against old output.
  inspect    Side-by-side montage of slices from one or more slice manifests, to eyeball on your
             own machine (nothing is sent anywhere): --manifests a.csv b.csv --n 6 --save qc.png

Registered coronal slices are made by extract_slices_registered.py (kept separate for now).

Inputs : image_manifest_final.csv, train_manifest_labeled.csv, eval_manifest_for_inference.csv,
         eval_last_two_scans.csv
Outputs: NIfTI files, slice .npy files, slices_manifest.csv
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from skimage.transform import resize

NIFTI_DIR = Path("/home/wiseguy42/SBMI/BMI_6334/TADPOLE/ADNI_data/nifti")
SLICE_DIR = Path("/home/wiseguy42/SBMI/BMI_6334/TADPOLE/ADNI_data/slices")
TARGET_SIZE = (224, 224)

IMAGE_MANIFEST = "image_manifest_final.csv"
TRAIN_MANIFEST = "train_manifest_labeled.csv"
EVAL_MANIFEST = "eval_manifest_for_inference.csv"
EVAL_SCANS = "eval_last_two_scans.csv"
SLICES_MANIFEST = "slices_manifest.csv"
FAILURES_OUT = "conversion_failures.csv"

SUFFIX = ""


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def src(name: str) -> str:
    """Read side of a within-step intermediate: the suffixed copy if it exists, else the original."""
    return out(name) if Path(out(name)).exists() else name


def nifti_path_for(rid, viscode) -> Path:
    return NIFTI_DIR / f"sub-{rid}_visit-{viscode}.nii.gz"


def extract_middle_axial_slice(nifti_path: Path) -> np.ndarray:
    """Middle axial slice, percentile-clipped, scaled to [0,1], resized to 224x224."""
    img = nib.as_closest_canonical(nib.load(str(nifti_path)))  # RAS+: axis 2 is superior-inferior
    data = np.squeeze(img.get_fdata())  # drop stray singleton dims
    if data.ndim == 4:
        print(f"  [NOTE] {nifti_path.name}: 4D volume {data.shape}, keeping first 3D block")
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume after squeeze/selection, got shape {data.shape}")

    slice_2d = data[:, :, data.shape[2] // 2]
    p1, p99 = np.percentile(slice_2d, [1, 99])
    slice_2d = np.clip(slice_2d, p1, p99)
    slice_2d = (slice_2d - p1) / ((p99 - p1) if p99 > p1 else 1.0)
    return resize(slice_2d, TARGET_SIZE, anti_aliasing=True).astype(np.float32)


# ---------------------------------------------------------------- convert
def convert_one(folder_path: str, rid, viscode) -> bool:
    out_name = f"sub-{rid}_visit-{viscode}"
    final_path = NIFTI_DIR / f"{out_name}.nii.gz"
    if final_path.exists():
        return True
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(["dcm2niix", "-z", "y", "-f", out_name, "-o", tmp, folder_path],
                                capture_output=True, text=True)
        produced = list(Path(tmp).glob("*.nii.gz"))
        if result.returncode != 0 or not produced:
            print(f"  [FAILED] RID={rid} VISCODE={viscode}\n    stderr: {result.stderr.strip()[:300]}")
            return False
        if len(produced) > 1:
            print(f"  [WARN] RID={rid} VISCODE={viscode} produced {len(produced)} files -- keeping the first.")
        shutil.move(str(produced[0]), str(final_path))
        return True


def step_convert(limit: int | None) -> None:
    if shutil.which("dcm2niix") is None:
        raise SystemExit("dcm2niix not found on PATH (sudo apt install dcm2niix).")
    df = pd.read_csv(IMAGE_MANIFEST, low_memory=False)
    if limit:
        df = df.head(limit)
    NIFTI_DIR.mkdir(parents=True, exist_ok=True)
    n_ok, failures = 0, []
    for i, row in df.reset_index(drop=True).iterrows():
        if convert_one(row["folder_path"], row["RID"], row["matched_VISCODE"]):
            n_ok += 1
        else:
            failures.append((row["RID"], row["matched_VISCODE"], row["folder_path"]))
        if (i + 1) % 200 == 0:
            print(f"Progress: {i + 1}/{len(df)} ({n_ok} ok, {len(failures)} failed)")
    print(f"\nDone. {n_ok}/{len(df)} converted successfully, {len(failures)} failed.")
    if failures:
        pd.DataFrame(failures, columns=["RID", "VISCODE", "folder_path"]).to_csv(out(FAILURES_OUT), index=False)
        print(f"Saved {out(FAILURES_OUT)} with {len(failures)} failed scans for review.")


# ----------------------------------------------------------------- slices
def process_manifest(df: pd.DataFrame, split_label: str, label_col: str, stop_on_error: bool) -> list:
    rows, n_ok, n_failed = [], 0, 0
    for i, row in df.reset_index(drop=True).iterrows():
        rid, viscode = row["RID"], row["matched_VISCODE"]
        path = nifti_path_for(rid, viscode)
        if not path.exists():
            print(f"  [MISSING] {path}")
            n_failed += 1
            continue
        try:
            slice_2d = extract_middle_axial_slice(path)
        except Exception as e:
            print(f"  [FAILED] RID={rid} VISCODE={viscode}: {e}")
            if stop_on_error:
                raise
            n_failed += 1
            continue
        out_path = SLICE_DIR / split_label / f"sub-{rid}_visit-{viscode}.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, slice_2d)
        rows.append({"RID": rid, "VISCODE": viscode, "split": split_label,
                     "label": row.get(label_col), "slice_path": str(out_path)})
        n_ok += 1
        if (i + 1) % 500 == 0:
            print(f"  Progress: {i + 1}/{len(df)} ({n_ok} ok, {n_failed} failed)")
    print(f"{split_label}: {n_ok} ok, {n_failed} failed\n")
    return rows


def step_slices(stop_on_error: bool) -> None:
    train_df = pd.read_csv(TRAIN_MANIFEST, low_memory=False)
    eval_df = pd.read_csv(EVAL_MANIFEST, low_memory=False)
    print("=== Processing training scans ===")
    train_rows = process_manifest(train_df, "train", "DX_clean", stop_on_error)
    print("=== Processing eval scans ===")
    eval_rows = process_manifest(eval_df, "eval", "Diagnosis", stop_on_error)
    all_rows = pd.DataFrame(train_rows + eval_rows)
    all_rows.to_csv(out(SLICES_MANIFEST), index=False)
    print(f"Saved {out(SLICES_MANIFEST)} with {len(all_rows):,} total rows")


# ------------------------------------------------------------------ audit
def step_audit() -> None:
    df = pd.read_csv(src(SLICES_MANIFEST), low_memory=False)
    bad = []
    for _, row in df.iterrows():
        p = Path(row["slice_path"])
        if not p.exists():
            print(f"[MISSING FILE] {p}")
            continue
        if np.load(p).shape != TARGET_SIZE:
            bad.append(row)
    print(f"Scanned {len(df):,} slices. Found {len(bad):,} with a bad shape.\n")
    if not bad:
        print("Nothing to fix.")
        return
    n_fixed = n_failed = 0
    for row in bad:
        print(f"Regenerating RID={row['RID']} VISCODE={row['VISCODE']}")
        try:
            np.save(row["slice_path"], extract_middle_axial_slice(nifti_path_for(row["RID"], row["VISCODE"])))
            n_fixed += 1
        except Exception as e:
            print(f"  [STILL FAILED] {e}")
            n_failed += 1
    print(f"\nDone. Fixed {n_fixed}, still failed {n_failed}.")
    if n_failed:
        print("Remove still-failed rows from the manifest before training.")


# -------------------------------------------------------------- eval-prev
def step_eval_prev() -> None:
    """Extract the eval subjects' scans needed for pairing that were never sliced."""
    slices = pd.read_csv(src(SLICES_MANIFEST), low_memory=False)
    needed = pd.read_csv(EVAL_SCANS, low_memory=False)[["RID", "matched_VISCODE"]].drop_duplicates()
    print(f"Eval (RID, VISCODE) scans needed for pairing: {len(needed):,} across {needed['RID'].nunique():,} subjects")

    done = set(zip(slices.loc[slices["split"] == "eval", "RID"], slices.loc[slices["split"] == "eval", "VISCODE"]))
    needed_tuples = list(zip(needed["RID"], needed["matched_VISCODE"]))
    to_extract = [t for t in needed_tuples if t not in done]
    print(f"Already extracted: {len(needed_tuples) - len(to_extract):,}")
    print(f"Need to extract now: {len(to_extract):,}")

    new_rows, n_ok, n_failed = [], 0, 0
    for rid, viscode in to_extract:
        path = nifti_path_for(rid, viscode)
        if not path.exists():
            print(f"  [MISSING] {path}")
            n_failed += 1
            continue
        try:
            slice_2d = extract_middle_axial_slice(path)
        except Exception as e:
            print(f"  [FAILED] RID={rid} VISCODE={viscode}: {e}")
            n_failed += 1
            continue
        out_path = SLICE_DIR / "eval" / f"sub-{rid}_visit-{viscode}.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, slice_2d)
        new_rows.append({"RID": rid, "VISCODE": viscode, "split": "eval", "label": None, "slice_path": str(out_path)})
        n_ok += 1
    print(f"\nExtracted {n_ok} new slices, {n_failed} failed/missing")
    if new_rows:
        updated = pd.concat([slices, pd.DataFrame(new_rows)], ignore_index=True)
        updated.to_csv(out(SLICES_MANIFEST), index=False)
        print(f"Appended to {out(SLICES_MANIFEST)} -- now {len(updated):,} total rows")
    else:
        print("Nothing new to append.")


# ------------------------------------------------------------------ check
def step_check(limit: int) -> None:
    """Re-extract the first `limit` scans of the slices manifest and compare to the saved files."""
    df = pd.read_csv(SLICES_MANIFEST, low_memory=False).head(limit)
    n_same = n_diff = n_missing = 0
    for _, row in df.iterrows():
        p = Path(row["slice_path"])
        nii = nifti_path_for(row["RID"], row["VISCODE"])
        if not p.exists() or not nii.exists():
            n_missing += 1
            continue
        if np.array_equal(np.load(p), extract_middle_axial_slice(nii)):
            n_same += 1
        else:
            n_diff += 1
            print(f"  [DIFFERS] RID={row['RID']} VISCODE={row['VISCODE']}")
    print(f"Checked {len(df)} scans: {n_same} identical, {n_diff} different, {n_missing} missing files")


# ---------------------------------------------------------------- inspect
def step_inspect(manifests: list[str], n: int, rids: list[int] | None, save: str | None) -> None:
    import matplotlib.pyplot as plt

    lookups = [pd.read_csv(m, low_memory=False).drop_duplicates(["RID", "VISCODE"])
               .set_index(["RID", "VISCODE"])["slice_path"] for m in manifests]
    keys = lookups[0].index
    for lk in lookups[1:]:
        keys = keys.intersection(lk.index)
    keys = sorted(keys)
    if not keys:
        raise SystemExit("No (RID, VISCODE) present in all given manifests.")
    if rids:
        keys = [k for k in keys if k[0] in rids]
    elif len(keys) > n:
        step = len(keys) / n
        keys = [keys[int(i * step)] for i in range(n)]  # evenly spaced, so re-running shows the same scans

    fig, axes = plt.subplots(len(manifests), len(keys), figsize=(3.2 * len(keys), 3.4 * len(manifests)), squeeze=False)
    for col, key in enumerate(keys):
        for row, (m, lk) in enumerate(zip(manifests, lookups)):
            axes[row, col].imshow(np.load(lk.loc[key]), cmap="gray", origin="lower")
            axes[row, col].set_title(f"RID {key[0]} / {key[1]}\n{Path(m).stem}" if col == 0 else f"RID {key[0]} / {key[1]}",
                                     fontsize=8)
            axes[row, col].axis("off")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150)
        print(f"Saved figure to {save}")
    else:
        plt.show()


def main():
    global SUFFIX, NIFTI_DIR, SLICE_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "convert", "slices", "audit", "eval-prev", "check", "inspect"], default="all")
    ap.add_argument("--nifti-dir", type=Path, default=NIFTI_DIR)
    ap.add_argument("--slice-dir", type=Path, default=SLICE_DIR)
    ap.add_argument("--limit", type=int, default=None, help="convert/check: only the first N scans (check defaults to 50)")
    ap.add_argument("--stop-on-error", action="store_true", help="slices step: stop at the first failing scan (debugging)")
    ap.add_argument("--manifests", nargs="+", default=[SLICES_MANIFEST], help="inspect: slice manifests, one row each")
    ap.add_argument("--n", type=int, default=6, help="inspect: number of scans")
    ap.add_argument("--rids", type=int, nargs="+", default=None, help="inspect: specific RIDs")
    ap.add_argument("--save", default=None, help="inspect: save the figure instead of opening a window")
    ap.add_argument("--out-suffix", default="", help="append to output manifest names, e.g. _check (slice files are not renamed)")
    args = ap.parse_args()
    SUFFIX, NIFTI_DIR, SLICE_DIR = args.out_suffix, args.nifti_dir, args.slice_dir

    if args.step in ("all", "convert"):
        step_convert(args.limit)
    if args.step in ("all", "slices"):
        step_slices(args.stop_on_error)
    if args.step in ("all", "audit"):
        step_audit()
    if args.step in ("all", "eval-prev"):
        step_eval_prev()
    if args.step == "check":
        step_check(args.limit or 50)
    if args.step == "inspect":
        step_inspect(args.manifests, args.n, args.rids, args.save)


if __name__ == "__main__":
    main()
