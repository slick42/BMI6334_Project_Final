"""
TADPOLE scoring: mAUC, BCA (diagnosis), MAE, WES, CPA (ADAS-Cog13 and ventricles).

Re-implements the organizers' evalOneSubmission.py (github.com/noxtoby/TADPOLE, evaluation/) so our
numbers are computed the way the challenge computed them, including how a forecast is matched to
a real visit: the forecast month whose date is NEAREST the assessment date (ventricles are matched
to the MRI scan date, which can differ from the cognitive assessment date).

Definitions (Marinescu et al., TADPOLE results paper, Table 2)
  mAUC  = 1/(L(L-1)) * sum over ordered class pairs (i,j) of A(i|j), where A(i|j) is the AUC of
          P(class i) separating true-i from true-j subjects (Hand & Till). Rank-based.
  BCA   = mean over classes of 0.5*(sensitivity + specificity), argmax class as the hard label.
          A class with no positives (or no negatives) gets 0.5 for that term, as in the official code.
  MAE   = mean |forecast - actual|
  WES   = sum(w*|forecast - actual|) / sum(w),  w = 1 / (CI_upper - CI_lower)
  CPA   = |coverage - 0.5|,  coverage = fraction of actuals strictly inside the 50% interval

Forecast file (one row per subject per forecast month; at least 60 months per subject):
  RID, Forecast Month, Forecast Date (YYYY-MM),
  CN relative probability, MCI relative probability, AD relative probability,
  ADAS13, ADAS13 50% CI lower, ADAS13 50% CI upper,
  Ventricles_ICV, Ventricles_ICV 50% CI lower, Ventricles_ICV 50% CI upper
Target file (one row per real visit): RID, Diagnosis (0/1/2 or CN/MCI/AD), CognitiveAssessmentDate,
  ScanDate, ADAS13, Ventricles   (Ventricles in the same units as the forecast's Ventricles_ICV).

    python tadpole_metrics.py --selftest
    python tadpole_metrics.py --targets D4.csv --forecast TADPOLE_Submission_X.csv
"""

import argparse
from itertools import permutations

import numpy as np
import pandas as pd

DIAG_MAP = {"CN": 0, "MCI": 1, "AD": 2}
PROB_COLS = ["CN relative probability", "MCI relative probability", "AD relative probability"]


# ------------------------------------------------------------------ metrics
def mauc(y_true, probs) -> float:
    """Multiclass AUC (Hand & Till 2001), as 1/(L(L-1)) * sum_{i != j} A(i|j)."""
    y_true, probs = np.asarray(y_true, int), np.asarray(probs, float)
    L = probs.shape[1]
    total, n_pairs = 0.0, 0
    for i, j in permutations(range(L), 2):
        mask = (y_true == i) | (y_true == j)
        yi = y_true[mask] == i
        n_i, n_j = int(yi.sum()), int((~yi).sum())
        if n_i == 0 or n_j == 0:
            continue  # pair not present in the data: skipped (averaged over the pairs that exist)
        ranks = pd.Series(probs[mask, i]).rank(method="average").values  # ties share the mean rank
        total += (ranks[yi].sum() - n_i * (n_i + 1) / 2) / (n_i * n_j)
        n_pairs += 1
    return total / n_pairs if n_pairs else float("nan")


def bca(y_true, y_pred, n_classes: int = 3) -> float:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    per_class = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c)); tn = np.sum((y_pred != c) & (y_true != c))
        fp = np.sum((y_pred == c) & (y_true != c)); fn = np.sum((y_pred != c) & (y_true == c))
        sens = 0.5 if tp + fn == 0 else tp / (tp + fn)
        spec = 0.5 if tn + fp == 0 else tn / (tn + fp)
        per_class.append(0.5 * (sens + spec))
    return float(np.mean(per_class))


def mae(pred, actual) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(actual, float))))


def wes(pred, lo, hi, actual) -> float:
    w = 1.0 / (np.asarray(hi, float) - np.asarray(lo, float))
    return float(np.sum(w * np.abs(np.asarray(pred, float) - np.asarray(actual, float))) / np.sum(w))


def coverage(lo, hi, actual) -> float:
    actual = np.asarray(actual, float)
    return float(np.mean((np.asarray(lo) < actual) & (np.asarray(hi) > actual)))


def cpa(lo, hi, actual) -> float:
    return abs(coverage(lo, hi, actual) - 0.5)


# ----------------------------------------------------------------- matching
def _nearest(dates: pd.Series, when: pd.Timestamp) -> int:
    return int(np.argmin(np.abs((dates - when).dt.days.values)))


def match_rows(targets: pd.DataFrame, forecast: pd.DataFrame, min_months: int = 60) -> pd.DataFrame:
    """One row per real visit: the true values and the forecast matched to it (nearest forecast month, as the official
    script does). Split out of evaluate() so the same rows can be resampled for bootstrap intervals."""
    fc = forecast.copy()
    fc["Forecast Date"] = pd.to_datetime(fc["Forecast Date"], format="%Y-%m")
    tg = targets.copy().reset_index(drop=True)
    if not pd.api.types.is_numeric_dtype(tg["Diagnosis"]):
        tg["Diagnosis"] = tg["Diagnosis"].map(DIAG_MAP)
    for c in ["CognitiveAssessmentDate", "ScanDate"]:
        tg[c] = pd.to_datetime(tg[c])

    rows = []
    for _, t in tg.iterrows():
        f = fc[fc["RID"] == t["RID"]].reset_index(drop=True)
        if len(f) == 0:
            raise ValueError(f"RID {t['RID']} missing from the forecast")
        if len(f) < min_months:
            raise ValueError(f"RID {t['RID']} has only {len(f)} forecast months (need >= {min_months})")
        a = f.iloc[_nearest(f["Forecast Date"], t["CognitiveAssessmentDate"])]
        v = f.iloc[_nearest(f["Forecast Date"], t["ScanDate"])]
        p = a[PROB_COLS].astype(float).values
        rows.append(dict(
            RID=t["RID"], diag=t["Diagnosis"], p=p / p.sum(),
            adas_true=t["ADAS13"], adas=a["ADAS13"], adas_lo=a["ADAS13 50% CI lower"], adas_hi=a["ADAS13 50% CI upper"],
            vent_true=t["Ventricles"], vent=v["Ventricles_ICV"],
            vent_lo=v["Ventricles_ICV 50% CI lower"], vent_hi=v["Ventricles_ICV 50% CI upper"]))
    return pd.DataFrame(rows)


def summarize(m: pd.DataFrame, ventricle_scale: float = 100.0) -> dict:
    """All TADPOLE metrics from matched rows (see match_rows)."""
    out = {"n_rows": len(m)}
    d = m[m["diag"].notna()]
    probs = np.vstack(d["p"].values)
    out.update(n_diag=len(d), mAUC=mauc(d["diag"].values, probs), BCA=bca(d["diag"].values, probs.argmax(1)))
    for name, true, est, lo, hi in [("ADAS13", "adas_true", "adas", "adas_lo", "adas_hi"),
                                    ("Ventricles", "vent_true", "vent", "vent_lo", "vent_hi")]:
        k = m[m[true].notna()]
        out[f"n_{name}"] = len(k)
        s = ventricle_scale if name == "Ventricles" else 1.0
        out[f"{name}_MAE"] = s * mae(k[est], k[true])
        out[f"{name}_WES"] = s * wes(k[est], k[lo], k[hi], k[true])
        out[f"{name}_CPA"] = cpa(k[lo], k[hi], k[true])
    return out


def evaluate(targets: pd.DataFrame, forecast: pd.DataFrame, min_months: int = 60,
            ventricle_scale: float = 100.0) -> dict:
    """Score a forecast file against real visits, exactly as the official script does.

    Ventricles are a fraction of ICV (e.g. 0.028); the TADPOLE paper reports them in % of ICV, so
    Ventricles_MAE / _WES are multiplied by ventricle_scale (default 100 -> % ICV; use 1 for the
    raw fraction the official script prints). CPA is unaffected by scale."""
    return summarize(match_rows(targets, forecast, min_months), ventricle_scale)


# ----------------------------------------------------------------- self-test
def selftest() -> None:
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)

    # mAUC: perfect separation = 1; matches sklearn's one-vs-one macro AUC on random data.
    y = np.repeat([0, 1, 2], 20)
    perfect = np.eye(3)[y]
    assert abs(mauc(y, perfect) - 1.0) < 1e-12
    for _ in range(5):
        y = rng.integers(0, 3, 200)
        p = rng.dirichlet(np.ones(3), 200)
        ref = roc_auc_score(y, p, multi_class="ovo", average="macro")
        assert abs(mauc(y, p) - ref) < 1e-9, (mauc(y, p), ref)
    assert abs(mauc(y, np.full((200, 3), 1 / 3)) - 0.5) < 1e-9   # uninformative -> 0.5
    print("mAUC: perfect=1, uninformative=0.5, matches sklearn one-vs-one macro AUC")

    # BCA: perfect = 1; all-one-class = 0.5; official default 0.5 for classes absent from the truth.
    y = np.repeat([0, 1, 2], 10)
    assert bca(y, y) == 1.0
    assert abs(bca(y, np.zeros(30, int)) - 0.5) < 1e-12
    assert abs(bca(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) - (1 + 1 + 0.75) / 3) < 1e-12  # class 2: sens 0.5 (default), spec 1
    print("BCA: perfect=1, constant prediction=0.5, absent-class default 0.5")

    # MAE / WES / CPA on hand-made numbers.
    pred, act = np.array([10.0, 20.0, 30.0]), np.array([12.0, 20.0, 27.0])
    assert abs(mae(pred, act) - 5 / 3) < 1e-12
    lo, hi = pred - 2, pred + 2                                  # equal widths -> WES == MAE
    assert abs(wes(pred, lo, hi, act) - mae(pred, act)) < 1e-12
    lo2, hi2 = np.array([9, 19, 29.0]), np.array([11, 21, 31.0])  # widths 2; actuals 12, 20, 27
    assert abs(coverage(lo2, hi2, act) - 1 / 3) < 1e-12           # only 20 is inside
    assert abs(cpa(lo2, hi2, act) - (0.5 - 1 / 3)) < 1e-12
    widths = np.array([1.0, 1.0, 100.0])                          # w = [1, 1, 0.01]; errors = [2, 0, 3]
    assert abs(wes(pred, pred - widths / 2, pred + widths / 2, act) - (2 + 0 + 0.03) / 2.01) < 1e-12
    print("MAE / WES / CPA match hand calculations")

    # Matching: nearest forecast month to the visit date; ventricles matched to the scan date.
    months = pd.date_range("2018-01-01", periods=60, freq="MS")
    fc = pd.DataFrame({
        "RID": 1, "Forecast Month": np.arange(1, 61), "Forecast Date": months.strftime("%Y-%m"),
        "CN relative probability": 0.1, "MCI relative probability": 0.1, "AD relative probability": 0.8,
        "ADAS13": np.arange(60, dtype=float), "ADAS13 50% CI lower": np.arange(60) - 1.0,
        "ADAS13 50% CI upper": np.arange(60) + 1.0,
        "Ventricles_ICV": 100.0 + np.arange(60), "Ventricles_ICV 50% CI lower": 99.0 + np.arange(60),
        "Ventricles_ICV 50% CI upper": 101.0 + np.arange(60)})
    tg = pd.DataFrame({"RID": [1], "Diagnosis": ["AD"], "CognitiveAssessmentDate": ["2019-03-10"],
                       "ScanDate": ["2019-07-02"], "ADAS13": [14.0], "Ventricles": [119.0]})
    r = evaluate(tg, fc)
    assert r["ADAS13_MAE"] == 0.0 and r["Ventricles_MAE"] == 100.0, r      # |118-119| = 1 -> x100 (% ICV)
    assert evaluate(tg, fc, ventricle_scale=1.0)["Ventricles_MAE"] == 1.0   # 2019-03 is month index 14 (ADAS13 = 14); 2019-07 is index 18 (ventricles 118, true 119)
    print("Matching: assessment date -> nearest month for diagnosis/ADAS13, scan date -> nearest month for ventricles")
    print("\nAll self-tests passed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--targets")
    ap.add_argument("--forecast")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.targets and args.forecast):
        ap.error("give --targets and --forecast, or --selftest")
    res = evaluate(pd.read_csv(args.targets), pd.read_csv(args.forecast))
    for k, v in res.items():
        print(f"{k:16s} {v:.4f}" if isinstance(v, float) else f"{k:16s} {v}")


if __name__ == "__main__":
    main()
