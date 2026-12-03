"""
A small sequence head over a subject's WHOLE scan history, on top of the frozen anatomy encoder.

The Siamese CNN compares two scans (previous, current). This script asks whether also seeing the scans BEFORE the
previous one helps. The encoder is not trained here: each scan is represented by the 512-number embedding the stage-1
(anatomy) encoder produces for it (predict_cnn.py --scan-outputs), and only a ~20-50k-parameter head is trained, so a run
takes seconds. The head is trained on the same pairs, same label and same 5 subject-level folds as the CNN, and writes
predictions in the same format, so image_only_eval.py and predict_cnn.py --average-of work on its output.

History modes (--history). For a pair (previous scan P, current scan C):
  pair    P and C only: [P, C, C-P]. Same information as the CNN; the CONTROL for the other two modes.
  first   P and C plus the subject's FIRST scan F in the history: adds [F, C-F].
  all     P and C, F, plus a GRU run over every scan dated on or before C (oldest to newest, at most --max-history),
          and the number of scans. This is the 'all previous scans' model.
  --time  adds how long ago the earlier scans were (years before C), to every mode. Off by default, because the interval
          alone already carries signal (interval_only AUROC 0.557) and 'pair' has no interval; compare like with like:
          pair vs first vs all, then pair+time vs all+time.

Leak-free by construction: a pair's history contains only scans dated on or before its current scan, and fold k's head
is trained and scored on fold k's embeddings (from the encoder that never saw fold k's validation subjects), with its
validation subjects held out of the head as well. Early stopping uses the validation fold, as the CNN did, so per-fold
numbers are slightly optimistic; the pooled out-of-fold AUROC from image_only_eval.py is the number to quote.

    python train_sequence_head.py --scan-outputs f_s1 --history all --tag seq_all \\
        --manifest train_manifest_paired_progression_registered.csv \\
        --eval-manifest eval_manifest_paired_for_inference_registered.csv
Writes results/cnn_predictions_<tag>.csv directly (no predict_cnn.py step).
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.nn.utils.rnn import pack_padded_sequence

RESULTS = Path("results")
KEYS = ["RID", "VISCODE", "prev_VISCODE"]
DAYS_PER_YEAR = 365.25


# ------------------------------------------------------------------ data
def load_scans(tag):
    z = np.load(RESULTS / f"scan_outputs_{tag}.npz")
    scans = pd.DataFrame({"RID": z["rid"], "VISCODE": z["viscode"].astype(str),
                          "date": pd.to_datetime(pd.Series(z["date"].astype(str)), errors="coerce"), "fold": z["fold"]})
    return scans, z["emb_all"]


def build_histories(pairs, scans, max_history):
    """For each pair: the scans dated on or before its current scan (most recent max_history, oldest first, current
    last, previous always included), as row numbers into `scans`, plus years-before-current for each, padded with -1."""
    key = {(r, v): i for i, (r, v) in enumerate(zip(scans["RID"], scans["VISCODE"]))}
    dated = scans.dropna(subset=["date"]).assign(i=lambda d: d.index).sort_values(["RID", "date", "i"])
    groups = {r: (g["i"].values, g["date"].values) for r, g in dated.groupby("RID")}
    dates = scans["date"].values
    N = len(pairs)
    hist = np.full((N, max_history), -1, np.int64)
    years = np.zeros((N, max_history), np.float32)
    lens = np.zeros(N, np.int64)
    prev_i = np.zeros(N, np.int64)
    t_prev = np.zeros(N, np.float32)
    for n, (rid, cur, prv) in enumerate(zip(pairs["RID"], pairs["VISCODE"], pairs["prev_VISCODE"])):
        ci, pi = key[(rid, cur)], key[(rid, prv)]
        others = []
        if rid in groups and not pd.isna(dates[ci]):
            ids, d = groups[rid]
            others = [int(i) for i in ids[d <= dates[ci]] if i != ci]      # never anything after the current scan
        if pi not in others:
            others.append(pi)
        keep = others[-(max_history - 1):]
        if pi not in keep:
            keep = [pi] + keep[1:]
        seq = keep + [ci]
        hist[n, :len(seq)] = seq
        lens[n] = len(seq)
        prev_i[n] = pi
        off = np.array([(dates[ci] - dates[i]) / np.timedelta64(1, "D") / DAYS_PER_YEAR for i in seq], dtype="float64")
        years[n, :len(seq)] = np.nan_to_num(off)
        t_prev[n] = np.nan_to_num((dates[ci] - dates[pi]) / np.timedelta64(1, "D") / DAYS_PER_YEAR)
    return hist, years, lens, prev_i, t_prev


# ----------------------------------------------------------------- model
class SeqHead(nn.Module):
    def __init__(self, history, use_time, d=32, dropout=0.5, d_in=512):
        super().__init__()
        self.history, self.use_time = history, use_time
        self.proj = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(dropout))
        n_feat = 3 * d + (1 if use_time else 0)
        if history in ("first", "all"):
            n_feat += 2 * d + (1 if use_time else 0)
        if history == "all":
            self.gru = nn.GRU(d + (1 if use_time else 0), d, batch_first=True)
            n_feat += d + 1
        self.cls = nn.Sequential(nn.Linear(n_feat, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, E, lens, T, Ep, tp):
        """E (B, L, 512) history embeddings oldest->newest (padded), lens (B,), T (B, L) years before the current scan,
        Ep (B, 512) previous scan, tp (B,) years from previous to current."""
        B = E.shape[0]
        ar = torch.arange(B)
        h = self.proj(E)
        hc, hp = h[ar, lens - 1], self.proj(Ep)
        feats = [hp, hc, hc - hp]
        if self.use_time:
            feats.append(tp[:, None])
        if self.history in ("first", "all"):
            hf = h[:, 0]
            feats += [hf, hc - hf]
            if self.use_time:
                feats.append(T[:, :1])
        if self.history == "all":
            x = h
            if self.use_time:
                step = torch.zeros_like(T)
                step[:, 1:] = (T[:, :-1] - T[:, 1:]).clamp(min=0)     # years between consecutive scans
                x = torch.cat([h, step[..., None]], dim=2)
            _, hn = self.gru(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
            feats += [hn[-1], torch.log(lens.float())[:, None]]
        return self.cls(torch.cat(feats, dim=1))


def batch(emb, hist, years, lens, prev_i, t_prev, ix):
    h = torch.from_numpy(hist[ix])
    return (emb[h.clamp(min=0)], torch.from_numpy(lens[ix]), torch.from_numpy(years[ix]),
            emb[torch.from_numpy(prev_i[ix])], torch.from_numpy(t_prev[ix]))


@torch.no_grad()
def predict(model, emb, data, ix, bs=512):
    model.eval()
    out = []
    for s in range(0, len(ix), bs):
        out.append(torch.softmax(model(*batch(emb, *data, ix[s:s + bs])), dim=1)[:, 1].numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit_head(emb, data, y, tr, va, args, seed):
    torch.manual_seed(seed)
    model = SeqHead(args.history, args.time, args.dim, args.dropout)
    cnt = np.bincount(y[tr], minlength=2)
    w = torch.tensor(len(tr) / (2 * np.maximum(cnt, 1)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    yt = torch.from_numpy(np.array(y))
    best, best_state, stale = float("inf"), None, 0
    rng = np.random.default_rng(seed)
    for ep in range(args.max_epochs):
        model.train()
        order = rng.permutation(tr)
        for s in range(0, len(order), args.batch_size):
            ix = order[s:s + args.batch_size]
            if len(ix) < 2:
                continue
            opt.zero_grad()
            crit(model(*batch(emb, *data, ix)), yt[ix]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(crit(model(*batch(emb, *data, va)), yt[va]))
        if loss < best - 1e-4:
            best, best_state, stale = loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), best


def load_pairs(path, scans_key, restrict_to=None, labelled=True):
    df = pd.read_csv(path, low_memory=False)
    if restrict_to:
        df = df.merge(pd.read_csv(restrict_to, low_memory=False)[KEYS].drop_duplicates(), on=KEYS, how="inner")
    df = df.drop_duplicates(KEYS).reset_index(drop=True)
    n0 = len(df)
    ok = [(r, v) in scans_key and (r, p) in scans_key for r, v, p in zip(df["RID"], df["VISCODE"], df["prev_VISCODE"])]
    df = df[ok].reset_index(drop=True)
    if n0 != len(df):
        print(f"{path}: dropped {n0 - len(df):,} of {n0:,} pairs with a scan that has no volume")
    if labelled:
        df["y"] = (df["label"] == "progressed").astype(int)
    return df


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-outputs", required=True, help="tag of the stage-1 run whose predict_cnn.py --scan-outputs file to use")
    ap.add_argument("--manifest", default="train_manifest_paired_progression_registered.csv")
    ap.add_argument("--eval-manifest", help="also score these pairs (average over the fold models), e.g. the D4 pairs")
    ap.add_argument("--restrict-to", help="same value the CNN runs used, if any")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--history", choices=["pair", "first", "all"], default="all")
    ap.add_argument("--time", action="store_true", help="also feed the time between scans")
    ap.add_argument("--max-history", type=int, default=8, help="most scans of one subject the 'all' head sees")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3, help="heads per fold with different seeds, probabilities averaged")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42, help="fixes the folds (keep equal to the CNN runs)")
    ap.add_argument("--init-seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    scans, emb_all = load_scans(args.scan_outputs)
    key = {(r, v) for r, v in zip(scans["RID"], scans["VISCODE"])}
    df = load_pairs(args.manifest, key, args.restrict_to)
    ever = df.groupby("RID")["y"].max()
    fold_of = {}
    for k, (_, va) in enumerate(StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(
            ever.index.values, ever.values), start=1):
        fold_of.update({r: k for r in ever.index.values[va]})
    df["fold"] = df["RID"].map(fold_of)
    sc_fold = scans.groupby("RID")["fold"].first()
    if (df["RID"].map(sc_fold).values != df["fold"].values).any():
        raise SystemExit("The folds rebuilt here differ from the ones the scan-outputs file was made with "
                         "(different --manifest / --restrict-to / --seed). Re-run predict_cnn.py --scan-outputs with the same arguments.")
    y = df["y"].values
    print(f"{len(df):,} pairs, {df['RID'].nunique():,} subjects, {int(y.sum()):,} progressed | history '{args.history}'"
          + (" + time" if args.time else ""))

    data = build_histories(df, scans, args.max_history)
    n_extra = int((data[2] > 2).sum())
    print(f"scans in a pair's history: mean {data[2].mean():.2f}, max {data[2].max()}; "
          f"{n_extra:,} pairs ({n_extra / len(df):.0%}) have scans earlier than the previous one")
    ev = ev_data = None
    if args.eval_manifest:
        ev = load_pairs(args.eval_manifest, key, labelled=False)
        ev_data = build_histories(ev, scans, args.max_history)
    ev_p = np.zeros(len(ev)) if ev is not None else None

    oof = np.full(len(df), np.nan)
    rows = []
    for k in range(1, args.folds + 1):
        emb = torch.from_numpy(emb_all[k - 1].astype(np.float32))
        tr_scans = scans["fold"].values != k
        tr_scans &= scans["fold"].values > 0
        mu, sd = emb[torch.from_numpy(tr_scans)].mean(0), emb[torch.from_numpy(tr_scans)].std(0).clamp(min=1e-6)
        emb = (emb - mu) / sd
        tr, va = np.where(df["fold"].values != k)[0], np.where(df["fold"].values == k)[0]
        ps, ev_k, losses = [], [], []
        for r in range(args.repeats):
            model, loss = fit_head(emb, data, y, tr, va, args, args.init_seed * 1000 + k * 10 + r)
            ps.append(predict(model, emb, data, va))
            losses.append(loss)
            if ev is not None:
                ev_k.append(predict(model, emb, ev_data, np.arange(len(ev))))
        oof[va] = np.mean(ps, axis=0)
        if ev is not None:
            ev_p += np.mean(ev_k, axis=0) / args.folds
        auc = roc_auc_score(y[va], oof[va]) if len(set(y[va])) == 2 else float("nan")
        rows.append({"fold": k, "val_loss": float(np.mean(losses)), "val_auroc": auc})
        print(f"  fold {k}: {len(tr):,} train / {len(va):,} val pairs | val loss {np.mean(losses):.4f} | val AUROC {auc:.4f}")

    pooled = roc_auc_score(y, oof)
    res = pd.DataFrame(rows)
    print(f"\nPer-fold val AUROC {res['val_auroc'].mean():.4f} +/- {res['val_auroc'].std():.4f} | "
          f"pooled out-of-fold AUROC {pooled:.4f}")

    out = df[KEYS].assign(p_progress=oof, source="oof", fold=df["fold"].values)
    if ev is not None:
        out = pd.concat([out, ev[KEYS].assign(p_progress=ev_p, source="eval", fold=0)], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"cnn_predictions_{args.tag}.csv"
    out.to_csv(path, index=False)
    print(f"Saved {path} ({len(out):,} rows)")

    log = RESULTS / "sequence_head_runs.csv"
    new = pd.DataFrame([{"tag": args.tag, "scan_outputs": args.scan_outputs, "history": args.history, "time": args.time,
                         "max_history": args.max_history, "dim": args.dim, "repeats": args.repeats, "n_pairs": len(df),
                         "mean_history": round(float(data[2].mean()), 2), "pooled_auroc": round(pooled, 4),
                         "fold_auroc_mean": round(res["val_auroc"].mean(), 4)}])
    if log.exists():
        new = pd.concat([pd.read_csv(log), new], ignore_index=True)
    new.to_csv(log, index=False)
    print(f"Logged to {log}")


if __name__ == "__main__":
    main()
