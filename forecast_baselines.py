"""
Non-imaging reference forecasters in the TADPOLE format, scored with the official metrics.

  persistence  "nothing changes": last known diagnosis (probability 1), last ADAS13 and ventricle
               value, 50% intervals from the spread of past changes at that horizon.
               (BenchmarkLastVisit-style; the floor any model has to beat.)
  gbm          gradient boosting on history features + horizon: 3-class diagnosis probabilities and
               25/50/75% quantiles of the change in ADAS13 and ventricles/ICV.
  gbm_cnn, gbm_cv, gbm_cnn_cv, gbm_fs, gbm_cnn_fs: the same model plus the image model's progression score (cnn), its
               per-scan volume estimates (cv), FreeSurfer volumes (fs), or combinations (see MODELS).

Each model emits a full TADPOLE forecast file (RID x 60 months) and is scored with tadpole_metrics.

Two modes
  pseudo  Development. Cuts the data at --cutoff: models train only on pairs dated <= cutoff and are
          scored on the real visits in the following --window months. Uses ONLY subjects that are not
          in D4, so D4 is never touched while you make design choices.
  d4      The real thing: train on every non-D4 subject's full history, forecast the 219 D4 subjects
          from 2018-01, score against TADPOLE_D4_corr.csv. Fine for untuned reference models; a model
          you tune should be scored on D4 once, at the very end.

    python forecast_baselines.py --mode pseudo --tag dev
    python forecast_baselines.py --mode d4 --tag ref
    # with image-model features and an imaging-subset comparison:
    python forecast_baselines.py --mode d4 --tag fusion --models persistence,gbm_min,gbm_min_cnn,gbm,gbm_cnn \
        --cnn-preds results/cnn_predictions_registered_v3.csv --subset-from eval_manifest_paired_for_inference_registered.csv
Outputs: results/forecasts/<tag>_<model>_<mode>.csv, results/tadpole_scores.csv

Bootstrap intervals for forecasts already scored on D4 (resamples D4 subjects; uses no new information):
    python forecast_baselines.py --compare final:gbm,final:persistence,final:gbm_cnn
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.utils.class_weight import compute_sample_weight

import tadpole_data as td
import tadpole_metrics as tm

D1D2_PATH = "TADPOLE_D1_D2.csv"
D4_PATH = "TADPOLE_D4_corr.csv"
RESULTS = Path("results")
HORIZON_BINS = [0, 6, 12, 24, 48.01]
QUANTILES = (0.25, 0.5, 0.75)
MIN_WIDTH = {"adas": 0.5, "vent": 5e-4}   # a 50% interval narrower than this is not meaningful, and WES weights by 1/width
SEED = 42


# ---------------------------------------------------------------- persistence
class Persistence:
    name = "persistence"

    def fit(self, ex: pd.DataFrame):
        self.prior = np.bincount(ex["y_dx"].dropna().astype(int), minlength=3) / ex["y_dx"].notna().sum()
        self.median = {o: ex[f"{o}_last"].median() for o in ("adas", "vent")}
        self.q = {}
        bins = pd.cut(ex["horizon"], HORIZON_BINS, right=False)
        for o in ("adas", "vent"):
            d = (ex[f"y_{o}"] - ex[f"{o}_last"]).groupby(bins, observed=False)
            self.q[o] = {b: (g.quantile(0.25), g.quantile(0.5), g.quantile(0.75)) for b, g in d if g.notna().sum() >= 20}
        return self

    def predict(self, grid: pd.DataFrame) -> dict:
        n = len(grid)
        p = np.tile(self.prior, (n, 1))
        last = grid["dx_last"].values
        has = ~np.isnan(last)
        p[has] = np.eye(3)[last[has].astype(int)]
        out = {"p": p}
        bins = pd.cut(grid["horizon"], HORIZON_BINS, right=False)
        for o in ("adas", "vent"):
            base = grid[f"{o}_last"].fillna(self.median[o]).values
            qs = np.array([self.q[o].get(b, next(iter(self.q[o].values()))) for b in bins])
            out[o] = np.column_stack([base + qs[:, 0], base + qs[:, 1], base + qs[:, 2]])
        return out


# ----------------------------------------------------------------------- GBM
class GBM:
    """minimal=True keeps only (horizon, last diagnosis, its age); cnn=True adds the image-model features.
    The four combinations form the ablation: dx-only vs dx+CNN, and full clinical vs full clinical+CNN."""

    def __init__(self, minimal: bool = False, cnn: bool = False, fs: bool = False, cv: bool = False):
        self.minimal, self.cnn, self.fs, self.cv = minimal, cnn, fs, cv

    def fit(self, ex: pd.DataFrame):
        if self.minimal:
            self.cols = ["horizon", "dx_last", "dx_since"] + (["cnn_last", "cnn_since"] if self.cnn else [])
        else:
            self.cols = td.feature_columns(ex, use_cnn=self.cnn, use_fs=self.fs, use_cv=self.cv)
        X = ex[self.cols].values
        m = ex["y_dx"].notna().values
        y = ex.loc[m, "y_dx"].astype(int).values
        self.clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                                  random_state=SEED)
        self.clf.fit(X[m], y, sample_weight=compute_sample_weight("balanced", y))
        self.median = {o: ex[f"{o}_last"].median() for o in ("adas", "vent")}
        self.reg = {}
        for o in ("adas", "vent"):
            base = ex[f"{o}_last"].fillna(self.median[o]).values
            delta = ex[f"y_{o}"].values - base
            m = ~np.isnan(delta)
            self.reg[o] = [HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=4, learning_rate=0.05,
                                                         max_iter=150, l2_regularization=1.0, random_state=SEED)
                           .fit(X[m], delta[m]) for q in QUANTILES]
        return self

    def predict(self, grid: pd.DataFrame) -> dict:
        X = grid[self.cols].values
        p = np.zeros((len(grid), 3))
        p[:, self.clf.classes_] = self.clf.predict_proba(X)
        out = {"p": p}
        for o in ("adas", "vent"):
            base = grid[f"{o}_last"].fillna(self.median[o]).values
            out[o] = np.column_stack([base + r.predict(X) for r in self.reg[o]])
        return out


MODELS = {"persistence": Persistence,
          "gbm_min": lambda: GBM(minimal=True), "gbm_min_cnn": lambda: GBM(minimal=True, cnn=True),
          "gbm": lambda: GBM(), "gbm_cnn": lambda: GBM(cnn=True),
          # FreeSurfer reference arms (conventional image measures): gbm_fs = clinical + FS; gbm_cnn_fs = clinical + FS + CNN
          "gbm_fs": lambda: GBM(fs=True), "gbm_cnn_fs": lambda: GBM(cnn=True, fs=True),
          # the image model's per-scan volume estimates (--scan-volumes): gbm_cv = clinical + volumes; gbm_cnn_cv adds the progression score
          "gbm_cv": lambda: GBM(cv=True), "gbm_cnn_cv": lambda: GBM(cnn=True, cv=True)}


# ----------------------------------------------------------------- output
def to_forecast_file(grid: pd.DataFrame, pred: dict) -> pd.DataFrame:
    f = grid[["RID", "Forecast Month", "Forecast Date"]].copy().reset_index(drop=True)
    p = np.clip(pred["p"], 1e-4, None)
    f["CN relative probability"], f["MCI relative probability"], f["AD relative probability"] = p.T
    for o, col in (("adas", "ADAS13"), ("vent", "Ventricles_ICV")):
        q = np.sort(pred[o], axis=1)                       # lo <= median <= hi
        lo, mid, hi = q[:, 0], q[:, 1], q[:, 2]
        if o == "adas":
            lo, mid, hi = (np.clip(x, 0, 85) for x in (lo, mid, hi))
        else:
            lo, mid, hi = (np.clip(x, 1e-4, None) for x in (lo, mid, hi))
        hi = np.maximum(hi, lo + MIN_WIDTH[o])             # floor on width: a near-zero width would dominate WES (1/width)
        f[col], f[f"{col} 50% CI lower"], f[f"{col} 50% CI upper"] = mid, lo, hi
    return f


def run(mode, tag, models, cutoff, window, d1d2, d4_path, cnn_preds=None, image_manifest=None, subset_from=None,
        subgroups=False, scan_volumes=None):
    if any("cnn" in m for m in models) and not (cnn_preds and image_manifest):
        raise SystemExit("models with cnn need --cnn-preds and --image-manifest")
    if any(m.endswith("_cv") for m in models) and not scan_volumes:
        raise SystemExit("models ending in _cv need --scan-volumes results/scan_volumes_<tag>.csv (from predict_cnn.py --scan-outputs)")
    visits = td.load_visits(d1d2, cnn_preds, image_manifest, scan_volumes)
    if scan_volumes:
        print("Image-model volume estimates, share of visits with a value: " +
              ", ".join(f"{c} {visits[c].notna().mean():.0%}" for c in td.CV_COLS) +
              " | FreeSurfer for comparison: " + ", ".join(f"{c} {visits[c].notna().mean():.0%}" for c in ("fs_hippo", "fs_wholebrain")))
    if any(m.endswith("_fs") for m in models):
        coverage = {c: round(float(visits[c].notna().mean()), 2) for c in td.FS_COLS}
        print("FreeSurfer non-missing share per visit:", coverage)
        if max(coverage.values()) == 0:
            raise SystemExit("FreeSurfer models need these columns in D1/D2: " + ", ".join(td.FS_COLS.values()))
    d4 = pd.read_csv(d4_path, low_memory=False)
    d4_rids = set(d4["RID"].unique())
    dev_rids = set(visits["RID"].unique()) - d4_rids       # development never touches D4 subjects

    if mode == "pseudo":
        cutoff = pd.Timestamp(cutoff)
        ex = td.build_examples(visits, cutoff=cutoff, rids=dev_rids)
        # score on subjects that have history before the cutoff AND real visits in the window
        end = cutoff + pd.DateOffset(months=window)
        truth = td.actual_visits(visits, dev_rids, cutoff, end)
        have_hist = set(visits[(visits["date"] <= cutoff)]["RID"].unique())
        truth = truth[truth["RID"].isin(have_hist)]
        eval_rids = sorted(truth["RID"].unique())
        first_month = (cutoff + pd.Timedelta(days=1)).strftime("%Y-%m")
        grid = td.forecast_grid(visits, eval_rids, cutoff, first_month)
        print(f"[pseudo] cutoff {cutoff.date()}, window {window} months | train examples {len(ex):,} "
              f"({ex['RID'].nunique():,} subjects) | scored subjects {len(eval_rids):,}, visits {len(truth):,}")
    else:
        ex = td.build_examples(visits, rids=dev_rids)
        eval_rids = sorted(d4_rids)
        grid = td.forecast_grid(visits, eval_rids, pd.Timestamp("2017-12-31"), "2018-01")
        truth = d4
        missing = sorted(set(eval_rids) - set(grid["RID"]))
        print(f"[d4] train examples {len(ex):,} ({ex['RID'].nunique():,} non-D4 subjects) | "
              f"forecasting {grid['RID'].nunique()} / {len(eval_rids)} D4 subjects; "
              f"{len(missing)} D4 subjects have no D1/D2 history and cannot be forecast")
        if missing:
            truth = d4[~d4["RID"].isin(missing)]

    subset_rids = set(pd.read_csv(subset_from, low_memory=False)["RID"].unique()) if subset_from else None
    groups = {}                                              # name -> (subject set or None, truth-row mask or None)
    if subgroups:
        # Where clinical history is weakest, imaging has the most room to help. Subjects are grouped by their state at the
        # forecast origin (known before any outcome); 'far15' keeps only outcome visits 15+ months after the last visit.
        g1 = grid.drop_duplicates("RID").set_index("RID")
        groups["mci"] = (set(g1.index[g1["dx_last"] == 1]), None)                  # last known diagnosis is MCI
        groups["stale12"] = (set(g1.index[g1["dx_since"] >= 12]), None)            # last diagnosis 12+ months old at origin
        origin = visits[visits["date"] <= (cutoff if mode == "pseudo" else pd.Timestamp("2017-12-31"))].groupby("RID")["date"].max()
        when = pd.to_datetime(truth["CognitiveAssessmentDate"], errors="coerce").fillna(pd.to_datetime(truth["ScanDate"], errors="coerce"))
        months_out = (when - truth["RID"].map(origin)).dt.days / td.DAYS_PER_MONTH
        groups["far15"] = (None, (months_out >= 15).values)
    (RESULTS / "forecasts").mkdir(parents=True, exist_ok=True)
    rows = []
    for name in models:
        pred = MODELS[name]().fit(ex).predict(grid)
        fc = to_forecast_file(grid, pred)
        path = RESULTS / "forecasts" / f"{tag}_{name}_{mode}.csv"
        fc.to_csv(path, index=False)
        cut = str(cutoff.date()) if mode == "pseudo" else "2018-01"
        rows.append({"tag": tag, "mode": mode, "model": name, "subset": "all", "cutoff": cut, **tm.evaluate(truth, fc)})
        if subset_rids is not None:                         # same models, same forecasts, imaging-subset subjects only
            ts, fs = truth[truth["RID"].isin(subset_rids)], fc[fc["RID"].isin(subset_rids)]
            if len(ts):
                rows.append({"tag": tag, "mode": mode, "model": name, "subset": "imaging", "cutoff": cut, **tm.evaluate(ts, fs)})
        for gname, (g_rids, g_mask) in groups.items():
            ts = truth[truth["RID"].isin(g_rids)] if g_rids is not None else truth[g_mask]
            fs = fc[fc["RID"].isin(g_rids)] if g_rids is not None else fc
            if len(ts):
                rows.append({"tag": tag, "mode": mode, "model": name, "subset": gname, "cutoff": cut, **tm.evaluate(ts, fs)})
    out = pd.DataFrame(rows)
    show = ["model", "subset", "n_diag", "mAUC", "BCA", "ADAS13_MAE", "ADAS13_WES", "ADAS13_CPA", "Ventricles_MAE", "Ventricles_WES", "Ventricles_CPA"]
    print("\n" + out[show].round(3).to_string(index=False))
    first = out.iloc[0]
    print(f"(first block scored: diagnosis {first['n_diag']}, ADAS13 {first['n_ADAS13']}, ventricles {first['n_Ventricles']}; "
          f"ventricle MAE/WES in % ICV; subset 'imaging' = only the subjects in --subset-from)")
    log = RESULTS / "tadpole_scores.csv"
    if log.exists():
        out = pd.concat([pd.read_csv(log), out], ignore_index=True)
    out.to_csv(log, index=False)
    print(f"Logged to {log}")


COMPARE_METRICS = ["mAUC", "BCA", "ADAS13_MAE", "ADAS13_WES", "ADAS13_CPA", "Ventricles_MAE", "Ventricles_WES", "Ventricles_CPA"]


def compare(specs, d4_path, n_boot, seed=0):
    """Bootstrap intervals for already-scored D4 forecasts (no refitting, no new D4 information used for any choice).

    specs: 'tag:model' strings naming results/forecasts/<tag>_<model>_d4.csv; the FIRST is the reference. D4 subjects are
    resampled with replacement (all of a subject's visits together), the same resamples for every arm, so each difference
    to the reference is paired."""
    truth = pd.read_csv(d4_path, low_memory=False)
    arms = {}
    for s in specs:
        tag, model = s.split(":")
        fc = pd.read_csv(RESULTS / "forecasts" / f"{tag}_{model}_d4.csv", low_memory=False)
        arms[s] = tm.match_rows(truth[truth["RID"].isin(set(fc["RID"]))], fc)
    ref = specs[0]
    base = arms[ref]
    for s, m in arms.items():
        if len(m) != len(base) or (m["RID"].values != base["RID"].values).any():
            raise SystemExit(f"{s} does not cover the same D4 visits as {ref}")
    members = {r: np.where(base["RID"].values == r)[0] for r in pd.unique(base["RID"])}
    keys = list(members)
    rng = np.random.default_rng(seed)
    draws = {s: [] for s in arms}
    for _ in range(n_boot):
        ix = np.concatenate([members[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        try:
            res = {s: tm.summarize(m.iloc[ix].reset_index(drop=True)) for s, m in arms.items()}
        except Exception:      # a resample missing a diagnosis class cannot be scored; skip it
            continue
        for s in arms:
            draws[s].append(res[s])
    draws = {s: pd.DataFrame(v) for s, v in draws.items()}
    print(f"{len(keys)} D4 subjects, {len(base)} visits, {len(draws[ref])} bootstrap resamples; reference = {ref}")
    rows = []
    for s, m in arms.items():
        pt = tm.summarize(m)
        for k in COMPARE_METRICS:
            lo, hi = np.percentile(draws[s][k].dropna(), [2.5, 97.5])
            row = {"arm": s, "metric": k, "value": pt[k], "ci_lo": lo, "ci_hi": hi}
            if s != ref:
                d = (draws[s][k] - draws[ref][k]).dropna()
                row.update({"d_vs_ref": pt[k] - tm.summarize(base)[k], "d_lo": np.percentile(d, 2.5), "d_hi": np.percentile(d, 97.5)})
            rows.append(row)
    out = pd.DataFrame(rows)
    for k in COMPARE_METRICS:
        print(f"\n=== {k} ===")
        print(out[out["metric"] == k].drop(columns="metric").dropna(axis=1, how="all").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "d4_compare.csv", index=False)
    print(f"\nSaved {RESULTS / 'd4_compare.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["pseudo", "d4"], default="pseudo")
    ap.add_argument("--tag")
    ap.add_argument("--compare", help="comma-separated tag:model forecasts already scored in d4 mode (first = reference): "
                    "prints bootstrap 95%% intervals and paired differences; scores nothing new")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", default="persistence,gbm")
    ap.add_argument("--cutoff", default="2015-06-30", help="pseudo mode: last date visible to the models")
    ap.add_argument("--window", type=int, default=15, help="pseudo mode: months of future visits to score (D4 spans ~15)")
    ap.add_argument("--d1d2", default=D1D2_PATH)
    ap.add_argument("--d4", default=D4_PATH)
    ap.add_argument("--cnn-preds", help="results/cnn_predictions_<tag>.csv from predict_cnn.py (for gbm_cnn / gbm_min_cnn)")
    ap.add_argument("--image-manifest", default="image_manifest_final.csv", help="maps (RID, VISCODE) of a scan to its visit date")
    ap.add_argument("--scan-volumes", help="results/scan_volumes_<tag>.csv from predict_cnn.py --scan-outputs (several, comma-separated, are averaged); "
                    "needed by gbm_cv / gbm_cnn_cv")
    ap.add_argument("--subgroups", action="store_true",
                    help="also score on subgroups where clinical history is weakest: mci, stale12, far15")
    ap.add_argument("--subset-from", help="manifest whose RIDs define the imaging subset; every model is also scored on just those subjects")
    args = ap.parse_args()
    if args.compare:
        return compare(args.compare.split(","), args.d4, args.n_boot)
    if not args.tag:
        ap.error("--tag is required (unless --compare)")
    run(args.mode, args.tag, args.models.split(","), args.cutoff, args.window, args.d1d2, args.d4,
        args.cnn_preds, args.image_manifest if args.cnn_preds else None, args.subset_from, args.subgroups, args.scan_volumes)


if __name__ == "__main__":
    main()
