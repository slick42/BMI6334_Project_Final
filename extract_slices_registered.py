"""
Extract an anatomically consistent CORONAL slice for every scan by affine-
registering it to the MNI152 template and cutting the same template plane
(default MNI y = -20 mm, roughly the hippocampal body) for every subject.

This is the ONLY registration/slice-extraction script. It replaces the
earlier extract_slices_registered.py and both heuristic_coronal scripts;
behaviour changes go in as flags here, not as new copies.

Pipeline per scan
  1. Read NIfTI, reorient to LPS axes.
  2. Build a low-resolution copy (REG_RESOLUTION_MM) and crop the neck away.
  3. Affine registration to the 2 mm MNI template with Mattes mutual
     information, evaluated ONLY inside the (dilated) template brain mask,
     so skull / scalp / neck in the subject scan do not drive the fit.
  4. Resample ONLY the one target plane from the full-resolution scan
     (not the whole volume), mask it with the template brain mask (removes
     skull / scalp / neck), robustly normalize, crop to a fixed template-
     defined box, pad to square, resize to 224x224.
  5. Record a quality score (NCC between the registered scan and the
     template inside the brain mask) so bad registrations can be found.

Speed notes: each worker is pinned to ONE thread (SimpleITK is multi-
threaded by default, so N workers x all threads oversubscribes the CPU and
was a likely cause of the slow ETA last time), registration runs at low
resolution, and only a single plane is resampled at full resolution.

Output orientation: array rows = superior at top, columns = patient right
on image right. Identical for every subject.

VOLUMES MODE (--volumes): same registration, but instead of one 224x224 slice per scan it saves a small
registered 3-D box (80 z x 48 y x 96 x voxels at 1 mm; MNI x -48..47, y about -51..-4, z -40..39, i.e. both
hippocampi and the lateral ventricles) as float16 .npy. Any set of coronal slices can then be cut from it at
training time with volume_to_slice(), so changing which slices the CNN sees never needs another registration.
Axes of the saved array are (z, y, x): z and y increase superior / anterior. Voxel (k, j, i) is MNI
z = -40 + k, y = VOLUME_Y_MIN + j. By default it processes every scan in the nifti folder (the sequence model
needs scans that are not in any pair), writes volumes_manifest_registered.csv, and keeps its own progress log, so
it never touches the single-slice outputs above.

Usage (run from the project directory):
    python extract_slices_registered.py --volumes --limit 20   # volumes mode, timing test
    python extract_slices_registered.py --volumes --workers 6  # volumes mode, full run
    python extract_slices_registered.py --limit 20          # timing test
    python extract_slices_registered.py --workers 6         # full run
    python extract_slices_registered.py --qc 8              # QC montage (PNG) + NCC distribution
    python extract_slices_registered.py --ncc-cut 0.3       # rewrite manifest, flagging NCC < 0.3
Re-running resumes: scans already finished (per PROGRESS_LOG) are skipped.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------- CONFIG ---------------------------------
NIFTI_DIR = Path("/home/wiseguy42/SBMI/BMI_6334/TADPOLE/ADNI_data/nifti")
SLICE_DIR = Path("/home/wiseguy42/SBMI/BMI_6334/TADPOLE/ADNI_data/slices_registered")

TRAIN_PAIRS_PATH = "train_manifest_paired_progression.csv"
EVAL_PAIRS_PATH = "eval_manifest_paired_for_inference.csv"
OUTPUT_MANIFEST = "slices_manifest_registered.csv"
PROGRESS_LOG = "registration_progress.csv"  # appended as scans finish -> resumable
QC_PNG = "registration_qc.png"

TARGET_MNI_Y_MM = -20.0     # MNI (RAS) coordinate of the coronal plane
REG_RESOLUTION_MM = 3.0     # resolution the affine fit runs at (2 = slower, a bit finer)
CROP_BELOW_VERTEX_MM = 165  # keep only this much head below the vertex (drops neck)
FIXED_MASK_DILATE_MM = 6    # dilate template brain mask for the registration metric
SLICE_MASK_DILATE_MM = 4    # dilate template brain mask for the saved slice (keeps CSF rim)
QC_MAD_K = 4.0              # scans whose NCC is > K robust-SDs below the median are flagged (still saved)
TARGET_SIZE = 224
SEED = 42

# volumes mode (--volumes)
VOLUME_DIR = SLICE_DIR.parent / "volumes_registered"
VOLUME_PROGRESS_LOG = "registration_progress_volumes.csv"
VOLUME_MANIFEST = "volumes_manifest_registered.csv"
BOX_HALF_X, BOX_HALF_Z = 48, 40          # mm either side of x = 0 and z = 0
BOX_Y_CENTER, BOX_HALF_Y = -27, 24       # coronal planes -51 .. -4 mm
VOLUME_Y_MIN = BOX_Y_CENTER - BOX_HALF_Y # MNI y of stored plane j = 0
VOLUME_Z_MIN = -BOX_HALF_Z
MODE = {"volumes": False}
# -----------------------------------------------------------------------

TEMPLATE_DIR = SLICE_DIR.parent / "_mni_template_cache"


# ----------------------------- templates ------------------------------
def ensure_templates():
    """Write the bundled nilearn MNI152 template + brain mask (1 mm and
    REG_RESOLUTION_MM) to a local cache once. No download is needed."""
    try:
        from nilearn.datasets import load_mni152_brain_mask, load_mni152_template
    except ImportError:
        sys.exit("nilearn is required:  pip install nilearn")
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for res in sorted({1, int(round(REG_RESOLUTION_MM))}):
        t_path = TEMPLATE_DIR / f"template_{res}mm.nii.gz"
        m_path = TEMPLATE_DIR / f"mask_{res}mm.nii.gz"
        if not t_path.exists():
            load_mni152_template(resolution=res).to_filename(str(t_path))
        if not m_path.exists():
            load_mni152_brain_mask(resolution=res).to_filename(str(m_path))
        paths[res] = (t_path, m_path)
    return paths


def mni_to_lps(x, y, z):
    """MNI/NIfTI coordinates are RAS+; SimpleITK physical space is LPS+.
    (The old script skipped this flip and cut MNI y=+20 instead of -20.)"""
    return (-x, -y, z)


# ----------------------------- worker state ---------------------------
_W = {}


def init_worker(reg_res: int):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)  # one thread per worker
    _W["sitk"] = sitk
    t1, m1 = TEMPLATE_DIR / "template_1mm.nii.gz", TEMPLATE_DIR / "mask_1mm.nii.gz"
    tr, mr = TEMPLATE_DIR / f"template_{reg_res}mm.nii.gz", TEMPLATE_DIR / f"mask_{reg_res}mm.nii.gz"
    _W["tpl_1"] = sitk.ReadImage(str(t1), sitk.sitkFloat32)
    _W["tpl_reg"] = sitk.ReadImage(str(tr), sitk.sitkFloat32)

    # Registration-metric mask: template brain mask, dilated.
    mask_reg = sitk.ReadImage(str(mr), sitk.sitkUInt8)
    r = max(1, int(round(FIXED_MASK_DILATE_MM / mask_reg.GetSpacing()[0])))
    _W["fixed_mask"] = sitk.BinaryDilate(mask_reg, [r] * 3)

    # Fixed output plane geometry (shared by every subject).
    _W.update(plane_geometry(sitk, _W["tpl_1"], sitk.ReadImage(str(m1), sitk.sitkUInt8)))
    if MODE["volumes"]:
        _W.update(volume_geometry(sitk, _W["tpl_1"], sitk.ReadImage(str(m1), sitk.sitkUInt8)))


def plane_geometry(sitk, tpl_1, mask_1):
    """Reference one-voxel-thick image for the target plane, the in-plane mask
    (dilated and raw), and the fixed crop box. Computed once, same for all."""
    j = tpl_1.TransformPhysicalPointToIndex(mni_to_lps(0.0, TARGET_MNI_Y_MM, 0.0))[1]
    size = list(tpl_1.GetSize())
    ref = sitk.Image([size[0], 1, size[2]], sitk.sitkFloat32)
    ref.SetSpacing(tpl_1.GetSpacing())
    ref.SetDirection(tpl_1.GetDirection())
    ref.SetOrigin(tpl_1.TransformIndexToPhysicalPoint((0, j, 0)))

    d = max(1, int(round(SLICE_MASK_DILATE_MM / tpl_1.GetSpacing()[0])))
    mask_d = sitk.BinaryDilate(mask_1, [d] * 3)
    raw2d = sitk.GetArrayFromImage(mask_1)[:, j, :] > 0     # (z, x)
    dil2d = sitk.GetArrayFromImage(mask_d)[:, j, :] > 0

    # Keep the CSF rim at the top and sides, but do NOT extend below the brain's inferior
    # edge: that is where neck / skull-base tissue sits and it is bright on T1.
    rows_idx = np.arange(raw2d.shape[0])[:, None]
    lowest = np.where(raw2d.any(axis=0), np.argmax(raw2d, axis=0), -1)[None, :]  # lowest brain row per column
    dil2d = dil2d & ~((lowest >= 0) & (rows_idx < lowest))

    rows, cols = np.where(dil2d)
    pad = 4
    box = (max(rows.min() - pad, 0), rows.max() + pad + 1, max(cols.min() - pad, 0), cols.max() + pad + 1)
    return {"plane_ref": ref, "plane_j": j, "mask_dil2d": dil2d, "mask_raw2d": raw2d, "crop_box": box}


def volume_geometry(sitk, tpl_1, mask_1):
    """Reference image for the saved 3-D box (1 mm, template axes), the in-box dilated brain mask, and whether the
    template's index axes must be flipped so that stored z and y increase superior / anterior."""
    d = tpl_1.GetDirection()
    for diag in (d[0], d[4], d[8]):
        assert abs(abs(diag) - 1.0) < 1e-6, "template axes are not aligned with x/y/z"
    ic, jc, kc = tpl_1.TransformPhysicalPointToIndex(mni_to_lps(0.0, float(BOX_Y_CENTER), 0.0))
    idx0 = (ic - BOX_HALF_X, jc - BOX_HALF_Y, kc - BOX_HALF_Z)
    ref = sitk.Image([2 * BOX_HALF_X, 2 * BOX_HALF_Y, 2 * BOX_HALF_Z], sitk.sitkFloat32)
    ref.SetSpacing(tpl_1.GetSpacing())
    ref.SetDirection(d)
    ref.SetOrigin(tpl_1.TransformIndexToPhysicalPoint(idx0))
    p0, pj, pk = (ref.TransformIndexToPhysicalPoint(i) for i in ((0, 0, 0), (0, 1, 0), (0, 0, 1)))
    flip_j = not (-(pj[1] - p0[1]) > 0)      # MNI y = -LPS y: want y to increase with j
    flip_k = not ((pk[2] - p0[2]) > 0)       # want z to increase with k
    dil = max(1, int(round(SLICE_MASK_DILATE_MM / tpl_1.GetSpacing()[0])))
    ident = sitk.Transform(3, sitk.sitkIdentity)
    raw = sitk.GetArrayFromImage(sitk.Resample(mask_1, ref, ident, sitk.sitkNearestNeighbor, 0)) > 0
    dilm = sitk.GetArrayFromImage(sitk.Resample(sitk.BinaryDilate(mask_1, [dil] * 3), ref, ident,
                                                sitk.sitkNearestNeighbor, 0)) > 0
    raw, dilm = (orient_volume(a, flip_j, flip_k) for a in (raw, dilm))
    # same rule as the single slices: keep the CSF rim, but nothing below the brain's inferior edge (neck / skull base)
    rows = np.arange(raw.shape[0])[:, None, None]
    lowest = np.where(raw.any(axis=0), np.argmax(raw, axis=0), -1)[None]
    dilm = dilm & ~((lowest >= 0) & (rows < lowest))
    return {"vol_ref": ref, "vol_mask": dilm, "flip_j": flip_j, "flip_k": flip_k}


def orient_volume(arr, flip_j, flip_k):
    """(k, j, i) array in template index order -> axes (z superior-up, y anterior-up, x)."""
    if flip_k:
        arr = arr[::-1]
    if flip_j:
        arr = arr[:, ::-1]
    return np.ascontiguousarray(arr)


def finish_volume(arr3d, mask3d):
    """Robust 1-99 percentile normalisation inside the dilated brain mask, zero outside; float16."""
    vals = arr3d[mask3d]
    p1, p99 = np.percentile(vals, [1, 99]) if vals.size else (0.0, 1.0)
    out = np.clip(arr3d, p1, p99)
    out = (out - p1) / ((p99 - p1) if p99 > p1 else 1.0)
    out[~mask3d] = 0.0
    return out.astype(np.float16)


def volume_to_slice(vol, y_mm, size=TARGET_SIZE):
    """Cut one coronal plane (MNI y = y_mm, nearest stored plane) from a saved volume -> size x size float32,
    superior at top, zero-padded to square. This is what the multi-slice CNN calls at training time."""
    from skimage.transform import resize

    j = int(np.clip(round(y_mm - VOLUME_Y_MIN), 0, vol.shape[1] - 1))
    sl = np.asarray(vol[:, j, :], dtype=np.float32)          # (z, x)
    h, w = sl.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = sl
    return resize(canvas[::-1, :], (size, size), anti_aliasing=True).astype(np.float32)


def finish_slice(arr2d, dil_mask2d, crop_box):
    """(z, x) array -> normalized, masked, cropped, squared, 224x224, superior at top."""
    from skimage.transform import resize

    vals = arr2d[dil_mask2d]
    p1, p99 = np.percentile(vals, [1, 99]) if vals.size else (0.0, 1.0)
    out = np.clip(arr2d, p1, p99)
    out = (out - p1) / ((p99 - p1) if p99 > p1 else 1.0)
    out[~dil_mask2d] = 0.0
    r0, r1, c0, c1 = crop_box
    out = out[r0:r1, c0:c1]
    h, w = out.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = out
    canvas = canvas[::-1, :]  # superior at top
    return resize(canvas, (TARGET_SIZE, TARGET_SIZE), anti_aliasing=True).astype(np.float32)


def finish_mask(mask2d, crop_box):
    from skimage.transform import resize

    r0, r1, c0, c1 = crop_box
    m = mask2d[r0:r1, c0:c1].astype(np.float32)
    h, w = m.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = m
    canvas = canvas[::-1, :]
    return resize(canvas, (TARGET_SIZE, TARGET_SIZE), order=0, anti_aliasing=False) > 0.5


# ----------------------------- registration ---------------------------
def read_scan(sitk, path):
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    if img.GetDimension() == 4:  # take first volume of a 4D file
        size = list(img.GetSize())
        size[3] = 0
        img = sitk.Extract(img, size, [0, 0, 0, 0])
    return sitk.DICOMOrient(img, "LPS")  # axis-aligned; index k = superior


def low_res_cropped(sitk, img, mm):
    """Smooth, resample to isotropic `mm`, and zero everything more than
    CROP_BELOW_VERTEX_MM below the top of the head (removes neck/shoulders)."""
    sm = sitk.SmoothingRecursiveGaussian(img, mm / 2.0)
    new_size = [max(1, int(round(sz * sp / mm))) for sz, sp in zip(img.GetSize(), img.GetSpacing())]
    lr = sitk.Resample(sm, new_size, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear,
                       img.GetOrigin(), (mm,) * 3, img.GetDirection(), 0.0, sitk.sitkFloat32)

    arr = sitk.GetArrayFromImage(lr)  # (k, j, i); k = superior after LPS orient
    from skimage.filters import threshold_otsu
    from scipy import ndimage

    thr = threshold_otsu(arr)
    head = ndimage.binary_opening(arr > thr, iterations=1)
    lab, n = ndimage.label(head)
    if n > 0:
        sizes = ndimage.sum(head, lab, range(1, n + 1))
        head = lab == (np.argmax(sizes) + 1)
        ks = np.where(head.any(axis=(1, 2)))[0]
        k_top = ks.max()
        k_cut = max(0, k_top - int(round(CROP_BELOW_VERTEX_MM / mm)))
        arr = arr.copy()
        arr[:k_cut] = 0.0
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(lr)
    return lr, out


def register(sitk, fixed, moving_for_init, moving_lr):
    init = sitk.CenteredTransformInitializer(
        fixed, moving_for_init, sitk.AffineTransform(3),
        sitk.CenteredTransformInitializerFilter.MOMENTS)

    reg = sitk.ImageRegistrationMethod()
    reg.SetNumberOfThreads(1)
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricFixedMask(_W["fixed_mask"])
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.25, SEED)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-4, numberOfIterations=150,
        gradientMagnitudeTolerance=1e-8, relaxationFactor=0.6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetInitialTransform(init, inPlace=False)
    tx = reg.Execute(fixed, moving_for_init)
    return tx, reg.GetMetricValue()


def ncc_in_mask(sitk, fixed, moving_lr, tx, mask):
    res = sitk.Resample(moving_lr, fixed, tx, sitk.sitkLinear, 0.0)
    a = sitk.GetArrayFromImage(fixed)[sitk.GetArrayFromImage(mask) > 0]
    b = sitk.GetArrayFromImage(res)[sitk.GetArrayFromImage(mask) > 0]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def process_scan(job):
    rid, viscode = job
    sitk = _W["sitk"]
    t0 = time.time()
    path = NIFTI_DIR / f"sub-{rid}_visit-{viscode}.nii.gz"
    if not path.exists():
        return {"RID": rid, "VISCODE": viscode, "status": "missing_file", "seconds": 0.0}
    try:
        full = read_scan(sitk, path)
        lr, lr_cropped = low_res_cropped(sitk, full, REG_RESOLUTION_MM)

        # The fit uses the neck-cropped copy; the transform then applies to anything
        # in the same physical space (so also to the full-resolution scan).
        tx, metric = register(sitk, _W["tpl_reg"], lr_cropped, lr)
        ncc = ncc_in_mask(sitk, _W["tpl_reg"], lr, tx, _W["fixed_mask"])

        if MODE["volumes"]:
            box = sitk.Resample(full, _W["vol_ref"], tx, sitk.sitkLinear, 0.0)
            arr = orient_volume(sitk.GetArrayFromImage(box), _W["flip_j"], _W["flip_k"])
            payload, out = finish_volume(arr, _W["vol_mask"]), VOLUME_DIR / f"sub-{rid}_visit-{viscode}.npy"
        else:
            plane = sitk.Resample(full, _W["plane_ref"], tx, sitk.sitkLinear, 0.0)
            arr2d = sitk.GetArrayFromImage(plane)[:, 0, :]  # (z, x)
            payload, out = finish_slice(arr2d, _W["mask_dil2d"], _W["crop_box"]), SLICE_DIR / f"sub-{rid}_visit-{viscode}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, payload)
        return {"RID": rid, "VISCODE": viscode, "status": "ok", "slice_path": str(out),
                "mi_metric": float(metric), "ncc": ncc, "seconds": time.time() - t0}
    except Exception as e:  # one bad scan must not kill an overnight run
        return {"RID": rid, "VISCODE": viscode, "status": "failed",
                "error": f"{e} | {traceback.format_exc(limit=2)}".replace("\n", " ")[:400],
                "seconds": time.time() - t0}


# ----------------------------- bookkeeping ----------------------------
def gather_all_nifti():
    """Every scan in the nifti folder, from file names sub-<RID>_visit-<VISCODE>.nii.gz."""
    import re
    rows = []
    for f in sorted(NIFTI_DIR.glob("sub-*_visit-*.nii.gz")):
        m = re.fullmatch(r"sub-(\d+)_visit-(.+)\.nii\.gz", f.name)
        if m:
            rows.append({"RID": int(m.group(1)), "VISCODE": m.group(2), "split": "all"})
    return pd.DataFrame(rows)


def gather_needed_scans(scan_list=None):
    if MODE["volumes"] and not scan_list:
        return gather_all_nifti()
    if scan_list:
        df = pd.read_csv(scan_list)[["RID", "VISCODE"]].drop_duplicates()
        df["split"] = "custom"
        return df.reset_index(drop=True)
    parts = []
    for path, split in [(TRAIN_PAIRS_PATH, "train"), (EVAL_PAIRS_PATH, "eval")]:
        p = pd.read_csv(path, low_memory=False)
        cur = p[["RID", "VISCODE"]]
        prev = p[["RID", "prev_VISCODE"]].rename(columns={"prev_VISCODE": "VISCODE"})
        s = pd.concat([cur, prev]).drop_duplicates()
        s["split"] = split
        parts.append(s)
    return pd.concat(parts).drop_duplicates(subset=["RID", "VISCODE"]).reset_index(drop=True)


def load_progress():
    if Path(PROGRESS_LOG).exists():
        return pd.read_csv(PROGRESS_LOG)
    return pd.DataFrame(columns=["RID", "VISCODE", "status", "slice_path", "mi_metric", "ncc", "seconds", "error"])


def append_progress(row: dict):
    cols = ["RID", "VISCODE", "status", "slice_path", "mi_metric", "ncc", "seconds", "error"]
    pd.DataFrame([{c: row.get(c, "") for c in cols}]).to_csv(
        PROGRESS_LOG, mode="a", header=not Path(PROGRESS_LOG).exists(), index=False)


def write_manifest(needed, ncc_cut=None):
    prog = load_progress()
    done = prog[prog["status"] == "ok"].drop_duplicates(["RID", "VISCODE"], keep="last").copy()
    split = needed.set_index(["RID", "VISCODE"])["split"]
    done["split"] = [split.get((r, v), "unknown") for r, v in zip(done["RID"], done["VISCODE"])]
    # QC flag. Default: a robust, data-relative rule (real-scan NCC is lower than synthetic NCC, so a
    # fixed number is arbitrary until you have looked at the montage). Once you have judged by eye where
    # misalignment starts, pass --ncc-cut X to flag everything below X instead.
    ncc = done["ncc"].astype(float)
    med = ncc.median()
    if ncc_cut is None:
        robust_sd = max(1.4826 * (ncc - med).abs().median(), 0.01)
        cut, how = med - QC_MAD_K * robust_sd, "robust rule"
    else:
        cut, how = ncc_cut, "--ncc-cut"
    done["qc_flag"] = np.where(ncc < cut, "low_ncc", "")
    out = done[["RID", "VISCODE", "split", "slice_path", "ncc", "qc_flag"]]
    if MODE["volumes"]:
        out = out.rename(columns={"slice_path": "volume_path"})
    out.to_csv(OUTPUT_MANIFEST, index=False)
    print(f"Wrote {OUTPUT_MANIFEST}: {len(done):,} scans | NCC median {med:.3f}, "
          f"{int((done['qc_flag'] != '').sum())} flagged low_ncc (< {cut:.3f}, {how}). Check them with --qc.")
    n_fail = int(prog["status"].isin(["failed", "missing_file"]).sum())
    if n_fail:
        print(f"{n_fail} scans failed/missing -- see 'error' column in {PROGRESS_LOG}.")


# ----------------------------- QC montage -----------------------------
def make_qc(n):
    """PNG: template reference + N random and N lowest-NCC registered slices,
    each with the template brain outline overlaid. Brain edges should hug the
    contour and the same structures should appear in the same place."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import SimpleITK as sitk

    ensure_templates()
    geo = plane_geometry(sitk, sitk.ReadImage(str(TEMPLATE_DIR / "template_1mm.nii.gz"), sitk.sitkFloat32),
                         sitk.ReadImage(str(TEMPLATE_DIR / "mask_1mm.nii.gz"), sitk.sitkUInt8))
    contour = finish_mask(geo["mask_raw2d"], geo["crop_box"])

    prog = load_progress()
    ok = prog[prog["status"] == "ok"].drop_duplicates(["RID", "VISCODE"], keep="last")
    if ok.empty:
        sys.exit(f"No finished scans in {PROGRESS_LOG} yet.")
    ncc = ok["ncc"].astype(float)
    k = min(n, len(ok))

    # Distribution of NCC, so you can see how much of the dataset sits in each range.
    print(f"NCC over {len(ok):,} scans:")
    print("  percentiles  " + "  ".join(f"p{q}={ncc.quantile(q / 100):.2f}" for q in (1, 5, 10, 25, 50, 75, 95)))
    print("  scans below  " + "  ".join(f"{t:g}: {int((ncc < t).sum())}" for t in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)))

    def nearest_to_quantile(q):  # the k scans whose NCC is closest to this percentile of the dataset
        target = ncc.quantile(q)
        return ok.iloc[(ncc - target).abs().argsort()[:k]]

    random_pick = ok.sample(k, random_state=SEED)
    worst_pick = ok.sort_values("ncc").head(k)

    tpl = sitk.ReadImage(str(TEMPLATE_DIR / "template_1mm.nii.gz"), sitk.sitkFloat32)
    plane = sitk.Resample(tpl, geo["plane_ref"], sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0)
    tpl_slice = finish_slice(sitk.GetArrayFromImage(plane)[:, 0, :], geo["mask_dil2d"], geo["crop_box"])

    # Rows run from "typical" to "worst" so you can see where misalignment starts.
    rows = [("random", random_pick),
            (f"~p25 NCC", nearest_to_quantile(0.25)),
            (f"~p5 NCC", nearest_to_quantile(0.05)),
            ("lowest NCC", worst_pick)]
    ncols = max(len(r[1]) for r in rows) + 1
    fig, axes = plt.subplots(len(rows), ncols, figsize=(2.6 * ncols, 3.3 * len(rows)))
    for ax in axes.ravel():
        ax.axis("off")
    for r, (label, df) in enumerate(rows):
        axes[r, 0].imshow(tpl_slice, cmap="gray")
        axes[r, 0].contour(contour, colors="lime", linewidths=0.8)
        axes[r, 0].set_title(f"MNI template\n(y={TARGET_MNI_Y_MM:g})", fontsize=8)
        for c, (_, row) in enumerate(df.iterrows(), start=1):
            axes[r, c].imshow(np.load(row["slice_path"]), cmap="gray")
            axes[r, c].contour(contour, colors="lime", linewidths=0.8)
            axes[r, c].set_title(f"{label}\nRID {row['RID']} {row['VISCODE']}\nNCC {row['ncc']:.2f}", fontsize=7)
    plt.tight_layout(h_pad=2.5)
    plt.savefig(QC_PNG, dpi=140)
    print(f"Saved {QC_PNG}. Open it locally; nothing is sent anywhere.")


# ----------------------------- main -----------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="process only the first N unfinished scans (timing test)")
    ap.add_argument("--workers", type=int, help="worker processes (default: cpu_count - 1)")
    ap.add_argument("--qc", type=int, metavar="N",
                    help="write a QC montage (N scans each from random / ~p25 / ~p5 / lowest NCC) and exit")
    ap.add_argument("--ncc-cut", type=float,
                    help="flag scans with NCC below this value in the manifest (default: robust rule). "
                         "Re-running with nothing left to process just rewrites the manifest.")
    ap.add_argument("--scan-list", help="CSV with RID,VISCODE to process instead of the pair manifests")
    ap.add_argument("--volumes", action="store_true",
                    help="save a registered 3-D box per scan (all nifti scans) instead of one slice; see docstring")
    args = ap.parse_args()

    if args.volumes:
        global PROGRESS_LOG, OUTPUT_MANIFEST
        MODE["volumes"], PROGRESS_LOG, OUTPUT_MANIFEST = True, VOLUME_PROGRESS_LOG, VOLUME_MANIFEST
        if args.qc:
            sys.exit("--qc works on the single slices; run it without --volumes.")

    if args.qc:
        make_qc(args.qc)
        return

    ensure_templates()
    needed = gather_needed_scans(args.scan_list)
    prog = load_progress()
    finished = set(zip(prog.loc[prog["status"] == "ok", "RID"],
                       prog.loc[prog["status"] == "ok", "VISCODE"]))
    todo = needed[[(r, v) not in finished for r, v in zip(needed["RID"], needed["VISCODE"])]]
    print(f"Scans needed: {len(needed):,} | already done: {len(needed) - len(todo):,} | to do: {len(todo):,}")
    if args.limit:
        todo = todo.head(args.limit)
        print(f"--limit: processing {len(todo):,} scans.")
    if todo.empty:
        write_manifest(needed, args.ncc_cut)
        return

    workers = args.workers or max(1, mp.cpu_count() - 1)
    jobs = list(zip(todo["RID"], todo["VISCODE"]))
    print(f"{workers} workers, 1 thread each, registration at {REG_RESOLUTION_MM:g} mm.\n")

    t_start = time.time()
    pool = mp.Pool(workers, initializer=init_worker, initargs=(int(round(REG_RESOLUTION_MM)),))
    try:
        for i, res in enumerate(pool.imap_unordered(process_scan, jobs), start=1):
            append_progress(res)
            if res["status"] in ("failed", "missing_file"):
                print(f"  [{res['status'].upper()}] RID={res['RID']} {res['VISCODE']}: {res.get('error', '')[:160]}")
            if i % 10 == 0 or i == len(jobs):
                el = time.time() - t_start
                print(f"  {i}/{len(jobs)} | {el / i:.1f}s per scan (wall, all workers) | "
                      f"ETA {(el / i) * (len(jobs) - i) / 60:.1f} min")
        pool.close()
    except KeyboardInterrupt:
        print("\nInterrupted -- progress is saved; re-run to resume.")
        pool.terminate()
    finally:
        pool.join()
        write_manifest(needed, args.ncc_cut)

    if args.limit:
        per = (time.time() - t_start) / max(1, len(jobs))
        print(f"\nEstimated full run for all {len(needed):,} scans at this rate: ~{per * len(needed) / 3600:.1f} h.")


if __name__ == "__main__":
    main()
