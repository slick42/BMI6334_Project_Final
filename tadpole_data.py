"""
TADPOLE-format data builder: turns TADPOLE_D1_D2.csv into (a) a clean visit table, (b) training
examples of the form "history up to visit i -> outcomes at a later visit j, h months ahead", and
(c) the 60-month forecast grid the challenge asks for. Imported by forecast_baselines.py and the
later forecaster; running it directly prints a summary of what it built.

Leakage rule, enforced in one place (history_features): features for an origin use ONLY visits dated
on or before that origin. Targets are visits strictly after it.

Outcomes (the three TADPOLE targets)
  dx    0 = CN (NL), 1 = MCI, 2 = AD (Dementia)      from DX, "A to B" -> B (the diagnosis AT the visit)
  adas  ADAS13
  vent  Ventricles / ICV (fraction of intracranial volume, the scale of D4 'Ventricles')

    python tadpole_data.py --d1d2 TADPOLE_D1_D2.csv
"""

import argparse

import numpy as np
import pandas as pd

DX_CODE = {"NL": 0, "MCI": 1, "Dementia": 2}
OUTCOMES = ["dx", "adas", "vent"]
BASE_SERIES = ["dx", "adas", "mmse", "cdrsb", "faq", "vent"]
# FreeSurfer regional volumes already in D1/D2, divided by ICV. A conventional-image-measure REFERENCE, not the project's model.
FS_COLS = {"fs_hippo": "Hippocampus", "fs_entorhinal": "Entorhinal", "fs_fusiform": "Fusiform",
           "fs_midtemp": "MidTemp", "fs_wholebrain": "WholeBrain"}
# The image model's own volume estimates for every scan (predict_cnn.py --scan-outputs -> results/scan_volumes_<tag>.csv):
# same quantities and units as the FreeSurfer columns above (ventricles / ICV etc.), available for scans FreeSurfer missed.
CV_COLS = {"cv_hippo": "hippocampus", "cv_entorhinal": "entorhinal", "cv_vent": "ventricles", "cv_wholebrain": "wholebrain"}
SERIES = BASE_SERIES + ["cnn"] + list(FS_COLS) + list(CV_COLS)   # variables tracked through time ("cnn" = image model output)
WANT_COLS = ["RID", "VISCODE", "EXAMDATE", "DX", "ADAS13", "MMSE", "CDRSB", "FAQ", "Ventricles", "ICV",
             "AGE", "APOE4", "PTGENDER", "D1", "D2"] + list(FS_COLS.values())
DAYS_PER_MONTH = 30.4375


# ------------------------------------------------------------------ visits
def load_visits(path: str, cnn_preds: str = None, image_manifest: str = None, scan_volumes: str = None) -> pd.DataFrame:
    """One row per (subject, exam date), sorted, with the columns above cleaned and renamed.

    cnn_preds + image_manifest (optional): attach the image model's P(progressed) to the visit it was computed
    at. cnn_preds has RID, VISCODE (the current scan's visit), p_progress; image_manifest (image_manifest_final.csv)
    maps (RID, matched_VISCODE) to the visit date.
    scan_volumes (optional): one or several (comma-separated) results/scan_volumes_<tag>.csv files; the image model's volume
    estimate for each scan is attached to the visit with the scan's date (several files are averaged, e.g. two stage-1 seeds)."""
    header = pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(path, usecols=[c for c in WANT_COLS if c in header], low_memory=False)
    df["date"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df = df.dropna(subset=["date"])
    dx = df["DX"].apply(lambda v: v.split(" to ")[-1].strip() if isinstance(v, str) else v)
    out = pd.DataFrame({"RID": df["RID"], "date": df["date"], "dx": dx.map(DX_CODE)})
    for src, dst in [("ADAS13", "adas"), ("MMSE", "mmse"), ("CDRSB", "cdrsb"), ("FAQ", "faq")]:
        out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df else np.nan
    ventricles = pd.to_numeric(df["Ventricles"], errors="coerce")
    out["vent"] = ventricles / pd.to_numeric(df["ICV"], errors="coerce")
    out["age_bl"] = pd.to_numeric(df["AGE"], errors="coerce") if "AGE" in df else np.nan
    out["apoe4"] = pd.to_numeric(df["APOE4"], errors="coerce") if "APOE4" in df else np.nan
    out["male"] = (df["PTGENDER"] == "Male").astype(float) if "PTGENDER" in df else np.nan
    out["D1"], out["D2"] = df.get("D1", np.nan), df.get("D2", np.nan)
    icv = pd.to_numeric(df["ICV"], errors="coerce")
    for dst, src in FS_COLS.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce") / icv if src in df else np.nan
    out["cnn"] = np.nan
    if cnn_preds:
        p = pd.read_csv(cnn_preds, low_memory=False)[["RID", "VISCODE", "p_progress"]]
        m = pd.read_csv(image_manifest, low_memory=False)[["RID", "matched_VISCODE", "matched_EXAMDATE"]]
        p = p.merge(m, left_on=["RID", "VISCODE"], right_on=["RID", "matched_VISCODE"], how="inner")
        p["date"] = pd.to_datetime(p["matched_EXAMDATE"], errors="coerce")
        p = p.dropna(subset=["date"]).drop_duplicates(["RID", "date"])
        out = out.merge(p[["RID", "date", "p_progress"]], on=["RID", "date"], how="left")
        out["cnn"] = out.pop("p_progress")
    for c in CV_COLS:
        out[c] = np.nan
    if scan_volumes:
        est = [f"est_{n}" for n in CV_COLS.values()]
        sv = pd.concat([pd.read_csv(f, low_memory=False) for f in scan_volumes.split(",")])
        sv["date"] = pd.to_datetime(sv["date"], errors="coerce")
        sv = sv.dropna(subset=["date"]).groupby(["RID", "date"], as_index=False)[est].mean()
        sv = sv.rename(columns=dict(zip(est, CV_COLS)))
        out = out.drop(columns=list(CV_COLS)).merge(sv, on=["RID", "date"], how="left")
    # several rows can share a date (e.g. re-exports): keep the one with the most data
    out["n_obs"] = out[BASE_SERIES].notna().sum(axis=1)   # base series only, so adding image columns never changes which duplicate row is kept
    out = out.sort_values(["RID", "date", "n_obs"]).drop_duplicates(["RID", "date"], keep="last")
    return out.drop(columns="n_obs").sort_values(["RID", "date"]).reset_index(drop=True)


def scan_values(pairs: pd.DataFrame, visits: pd.DataFrame, image_manifest: str, cols, tol_days: int = 60) -> pd.DataFrame:
    """For each scan pair, the visit-table values `cols` at the CURRENT and PREVIOUS scan's visit date.

    A scan is matched to its visit via image_manifest (RID, matched_VISCODE -> matched_EXAMDATE), then to the nearest
    visit-table row within tol_days that has any of `cols`. Returns a frame aligned row-for-row with `pairs` with
    columns <col>_cur, <col>_prev, date_cur, date_prev."""
    pairs = pairs.reset_index(drop=True)
    im = pd.read_csv(image_manifest, low_memory=False)[["RID", "matched_VISCODE", "matched_EXAMDATE"]].drop_duplicates()
    im["date"] = pd.to_datetime(im["matched_EXAMDATE"], errors="coerce")
    vs = visits[["RID", "date"] + list(cols)].dropna(subset=list(cols), how="all").sort_values("date")
    parts = []
    for vcol, suffix in (("VISCODE", "cur"), ("prev_VISCODE", "prev")):
        m = pairs[["RID", vcol]].merge(im, left_on=["RID", vcol], right_on=["RID", "matched_VISCODE"], how="left")
        m = m.dropna(subset=["date"]).drop_duplicates(["RID", vcol]).sort_values("date")
        m = pd.merge_asof(m[["RID", vcol, "date"]], vs, on="date", by="RID", direction="nearest",
                          tolerance=pd.Timedelta(days=tol_days))
        m = m.rename(columns={c: f"{c}_{suffix}" for c in list(cols) + ["date"]})
        parts.append(pairs.merge(m, on=["RID", vcol], how="left")[[f"{c}_{suffix}" for c in list(cols) + ["date"]]])
    return pd.concat(parts, axis=1)


def months_between(d0, d1) -> float:
    return (d1 - d0).days / DAYS_PER_MONTH


# ---------------------------------------------------------------- features
def history_features(h: pd.DataFrame) -> dict:
    """Features of one subject's history `h` (visits up to and including the origin, date-sorted)."""
    t0 = h["date"].iloc[-1]
    f = {"n_visits": len(h), "months_followed": months_between(h["date"].iloc[0], t0),
         "age": h["age_bl"].iloc[0] + (t0 - h["date"].iloc[0]).days / 365.25,
         "apoe4": h["apoe4"].iloc[0], "male": h["male"].iloc[0]}
    for v in SERIES:
        obs = h[["date", v]].dropna()
        if obs.empty:
            f.update({f"{v}_last": np.nan, f"{v}_since": np.nan, f"{v}_slope": np.nan, f"{v}_first": np.nan})
            continue
        last = obs.iloc[-1]
        f[f"{v}_last"] = last[v]
        f[f"{v}_since"] = months_between(last["date"], t0)       # how stale the last value is
        f[f"{v}_first"] = obs.iloc[0][v]
        if len(obs) >= 2:                                         # change per year over the last two observations
            prev = obs.iloc[-2]
            dt = max((last["date"] - prev["date"]).days / 365.25, 1 / 12)
            f[f"{v}_slope"] = (last[v] - prev[v]) / dt
        else:
            f[f"{v}_slope"] = np.nan
    return f


FEATURE_COLS = None  # set lazily from the first built table


def build_examples(visits: pd.DataFrame, max_horizon_months: float = 48.0, cutoff=None,
                   rids=None) -> pd.DataFrame:
    """All (origin i, later visit j) pairs: features(history <= i) + horizon + outcomes at j.

    cutoff : if given, BOTH origin and target must be dated <= cutoff (used by the pseudo-holdout so
             no information after the cutoff reaches training).
    rids   : optional subject whitelist."""
    rows = []
    for rid, g in visits.groupby("RID"):
        if rids is not None and rid not in rids:
            continue
        g = g.reset_index(drop=True)
        if cutoff is not None:
            g = g[g["date"] <= cutoff].reset_index(drop=True)
        for i in range(len(g) - 1):
            feats = history_features(g.iloc[: i + 1])
            for j in range(i + 1, len(g)):
                h = months_between(g["date"].iloc[i], g["date"].iloc[j])
                if h <= 0 or h > max_horizon_months:
                    continue
                if g.loc[j, OUTCOMES].isna().all():
                    continue
                rows.append({"RID": rid, "origin_date": g["date"].iloc[i], "horizon": h, **feats,
                             **{f"y_{o}": g.loc[j, o] for o in OUTCOMES}})
    return pd.DataFrame(rows)


def feature_columns(examples: pd.DataFrame, use_cnn: bool = False, use_fs: bool = False, use_cv: bool = False) -> list:
    """Model inputs: every history feature + horizon. Image-model score features (cnn_*) only if use_cnn;
    FreeSurfer features (fs_*) only if use_fs; image-model volume estimates (cv_*) only if use_cv."""
    return [c for c in examples.columns if c not in ("RID", "origin_date") and not c.startswith("y_")
            and (use_cnn or not c.startswith("cnn_")) and (use_fs or not c.startswith("fs_"))
            and (use_cv or not c.startswith("cv_"))]


# ------------------------------------------------------------ forecast grid
def forecast_grid(visits: pd.DataFrame, rids, cutoff, first_month: str, n_months: int = 60) -> pd.DataFrame:
    """One row per (subject, forecast month): features at the subject's last visit <= cutoff and the
    horizon (months from that visit to the forecast month). Month 1 = first_month ('YYYY-MM')."""
    months = pd.date_range(pd.Timestamp(first_month + "-01"), periods=n_months, freq="MS")
    rows = []
    for rid in rids:
        g = visits[(visits["RID"] == rid) & (visits["date"] <= cutoff)]
        if g.empty:
            continue
        feats = history_features(g.reset_index(drop=True))
        t0 = g["date"].iloc[-1]
        for k, m in enumerate(months, start=1):
            rows.append({"RID": rid, "Forecast Month": k, "Forecast Date": m.strftime("%Y-%m"),
                         "horizon": months_between(t0, m), **feats})
    return pd.DataFrame(rows)


def actual_visits(visits: pd.DataFrame, rids, start, end) -> pd.DataFrame:
    """Real visits in (start, end] in the layout tadpole_metrics.evaluate expects (pseudo-holdout truth)."""
    v = visits[visits["RID"].isin(rids) & (visits["date"] > start) & (visits["date"] <= end)]
    v = v[v[OUTCOMES].notna().any(axis=1)]
    d = v["date"].dt.strftime("%Y-%m-%d")
    return pd.DataFrame({"RID": v["RID"].values, "Diagnosis": v["dx"].values,
                         "CognitiveAssessmentDate": d.values, "ScanDate": d.values,
                         "ADAS13": v["adas"].values, "Ventricles": v["vent"].values})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d1d2", default="TADPOLE_D1_D2.csv")
    args = ap.parse_args()
    v = load_visits(args.d1d2)
    print(f"Visits: {len(v):,} across {v['RID'].nunique():,} subjects; dates {v['date'].min().date()} to {v['date'].max().date()}")
    print("Non-missing share per series:", {s: round(float(v[s].notna().mean()), 2) for s in SERIES if s != "cnn"})
    ex = build_examples(v)
    print(f"Training examples: {len(ex):,} from {ex['RID'].nunique():,} subjects, {len(feature_columns(ex))} features + horizon")
    print("Targets available:", {o: int(ex[f'y_{o}'].notna().sum()) for o in OUTCOMES})


if __name__ == "__main__":
    main()
