"""
Step 1 of the baseline pipeline: decide which subjects/scans to download from ADNI.

Replaces: export_d1_subject_list.py, selectImgToDownloadD12BiasCorr.py

Steps (run one with --step, or both with no flag):
  subject-list  Unique D1 subjects (RID, PTID) -> d1_subject_list.csv, for uploading to
                LONI's advanced image search.
  image-ids     Image UIDs of every D1/D2 visit that has an MRI scan AND a ventricle volume
                that passed QC -> d12_image_uids.txt (comma-separated, ready to paste into
                LONI: search the IDs, add them to a collection, download as NIfTI/DICOM).

Inputs : TADPOLE_D1_D2.csv
Outputs: d1_subject_list.csv, d12_image_uids.txt

    python 01_select_subjects.py
    python 01_select_subjects.py --step image-ids
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

D1D2_PATH = "TADPOLE_D1_D2.csv"
D1_FLAG_COL = "D1"
IMAGE_UID_COL = "IMAGEUID_UCSFFSX_11_02_15_UCSFFSX51_08_01_16"
SUBJECT_LIST_OUT = "d1_subject_list.csv"
IMAGE_UIDS_OUT = "d12_image_uids.txt"

SUFFIX = ""  # set from --out-suffix; lets you regenerate outputs next to the originals and diff them


def out(name: str) -> str:
    p = Path(name)
    return str(p.with_name(p.stem + SUFFIX + p.suffix))


def subject_list(d1d2: pd.DataFrame) -> None:
    d1_rows = d1d2[d1d2[D1_FLAG_COL] == 1]
    subjects = d1_rows[["RID", "PTID"]].drop_duplicates().sort_values("RID")
    print(f"Unique D1 subjects: {len(subjects):,}")
    print(subjects.head())
    subjects.to_csv(out(SUBJECT_LIST_OUT), index=False)
    print(f"\nSaved {out(SUBJECT_LIST_OUT)}")


def image_ids(d1d2: pd.DataFrame) -> None:
    uids = pd.to_numeric(d1d2[IMAGE_UID_COL], errors="coerce")
    ventricles = pd.to_numeric(d1d2["Ventricles"], errors="coerce")
    has_mri = uids.notna()
    keep = has_mri & ventricles.notna()

    print(f"Visits in file:                          {len(d1d2):,}")
    print(f"  with an MRI image UID:                 {int(has_mri.sum()):,}")
    print(f"  with MRI and a ventricle volume (QC):  {int(keep.sum()):,}  <- these are downloaded")

    ids = uids[keep].astype(np.int64).astype(str).tolist()
    Path(out(IMAGE_UIDS_OUT)).write_text(",".join(ids) + "\n")
    print(f"\nSaved {out(IMAGE_UIDS_OUT)} ({len(ids):,} image UIDs).")
    print("Search for all these IDs on LONI, add them to a collection, then download them.")


def main():
    global SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "subject-list", "image-ids"], default="all")
    ap.add_argument("--out-suffix", default="", help="append to output names, e.g. _check, to compare against originals")
    args = ap.parse_args()
    SUFFIX = args.out_suffix

    d1d2 = pd.read_csv(D1D2_PATH, low_memory=False)
    if args.step in ("all", "subject-list"):
        subject_list(d1d2)
    if args.step in ("all", "image-ids"):
        image_ids(d1d2)


if __name__ == "__main__":
    main()
