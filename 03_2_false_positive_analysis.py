# %% [markdown]
# # Stage 3.2 - Where do the payload-agnostic false alarms come from?
#
# Hypothesis: during an attack episode the spoofed ID is crowded, so REGULAR
# messages of that same ID look like attacks to a model that only sees timing and
# frequency. The full model avoids this because it can tell them apart by value.
#
# Every false positive (regular message flagged as attack) of the test block is put
# into exactly one bucket:
#   1. inside an episode, SAME ID as the injected one   <- the hypothesis
#   2. inside an episode, other ID
#   3. within 1 s AFTER an episode ended   <- rolling windows (1 s / 50 msgs) still
#                                              remember the burst
#   4. everywhere else
#
# How to read it:
#   bucket 1 dominates -> hypothesis confirmed; a "k flags in a row" rule will NOT
#                         remove these, a feature separating the two senders would
#   bucket 3 dominates -> window lag; shorter windows / an alert rule can fix it
#   bucket 4 dominates -> ordinary model noise
#
# Needs: models/lgbm_<attack>.txt (03), models/lgbm_agnostic_<attack>.txt (03_1),
#        reports/metrics.csv, data/features/*

# %%
import lightgbm as lgb
from sklearn.metrics import precision_recall_curve

from common import *

REPORTS = Path("reports")
WARMUP, SPLIT, EPISODE_GAP, TRAIL = 50, (0.70, 0.15, 0.15), 1.0, 1.0
INJECTED_ID_SHARE = 0.02      # an ID is "the injected ID" if >= 2% of attack msgs use it

FEATURE_COLS = json.load(open(FEAT / "feature_cols.json"))
CUT = json.load(open(FEAT / "baseline_meta.json"))["baseline_cut_timestamp"]
PAYLOAD_COLS = (["bit_flips", "bytes_changed", "abs_diff_sum", "abs_diff_max",
                 "byte_mean", "byte_std", "zero_bytes", "hist_dev_sum", "hist_dev_max"]
                + [f"b{i}_absdiff" for i in range(8)])
AGNOSTIC_COLS = [c for c in FEATURE_COLS if c not in PAYLOAD_COLS]


def block_split(df, fr=SPLIT):
    n = len(df)
    a, b = int(n * fr[0]), int(n * (fr[0] + fr[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def best_threshold(y, proba):          # same rule as 03 / 03_1 (chosen on validation)
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def assign_buckets(ts, y, cid):
    """Return boolean masks for the four buckets + the injected IDs."""
    att = np.flatnonzero(y == 1)
    t = ts[att]
    brk = np.concatenate([[True], np.diff(t) > EPISODE_GAP])
    starts = t[brk]
    ends = t[np.concatenate([brk[1:], [True]])]
    idx = np.searchsorted(starts, ts, side="right") - 1
    valid = idx >= 0
    end_of = ends[np.clip(idx, 0, None)]
    in_ep = valid & (ts <= end_of)
    after = valid & ~in_ep & (ts - end_of <= TRAIL)
    share = pd.Series(cid[att]).value_counts(normalize=True)
    inj = share[share >= INJECTED_ID_SHARE].index.to_numpy()
    same = np.isin(cid, inj)
    return {"1 in episode, same ID": in_ep & same,
            "2 in episode, other ID": in_ep & ~same,
            "3 within 1 s after episode": after,
            "4 elsewhere": ~in_ep & ~after}, inj


# %% [markdown]
# ## Run

# %%
normal = pd.read_parquet(FEAT / "normal_features.parquet")
normal_free = (normal[normal.timestamp >= CUT].sort_values("timestamp", kind="stable")
               .reset_index(drop=True))
_, n_va, _ = block_split(normal_free)
metrics = pd.read_csv(REPORTS / "metrics.csv")

rows = []
for atk in ATTACKS:
    name = atk.lower()
    att = pd.read_parquet(FEAT / f"{name}_features.parquet")
    att = att.sort_values("timestamp", kind="stable").iloc[WARMUP:].reset_index(drop=True)
    _, a_va, a_te = block_split(att)
    val = pd.concat([a_va, n_va], ignore_index=True)
    test = a_te.reset_index(drop=True)
    y, ts, cid = test.label.to_numpy(), test.timestamp.to_numpy(), test.can_id.to_numpy()
    buckets, inj = assign_buckets(ts, y, cid)

    preds = {}
    ag = lgb.Booster(model_file=str(Path("models") / f"lgbm_agnostic_{name}.txt"))
    thr_ag = best_threshold(val.label.to_numpy(), ag.predict(val[AGNOSTIC_COLS]))
    preds["payload-agnostic"] = (ag.predict(test[AGNOSTIC_COLS]) >= thr_ag).astype(int)
    full = lgb.Booster(model_file=str(Path("models") / f"lgbm_{name}.txt"))
    thr_full = metrics[(metrics.attack == atk) & (metrics.test_set == "attack recording")].threshold.iloc[0]
    preds["full"] = (full.predict(test[FEATURE_COLS]) >= thr_full).astype(int)

    print(f"\n=== {atk}  (injected ID(s): {[f'0x{i:03x}' for i in inj] or 'none (random IDs)'}) ===")
    out = []
    for b, mask in buckets.items():
        row = {"bucket": b, "regular msgs": int(((y == 0) & mask).sum())}
        for m, pred in preds.items():
            row[f"FP {m}"] = int(((pred == 1) & (y == 0) & mask).sum())
        out.append(row)
    tab = pd.DataFrame(out)
    for m in preds:
        tab[f"share of FP {m}"] = (tab[f"FP {m}"] / max(tab[f"FP {m}"].sum(), 1)).round(3)
    tab["flag rate agnostic"] = (tab["FP payload-agnostic"] / tab["regular msgs"].clip(lower=1)).round(4)
    print(tab.to_string(index=False))
    tab.insert(0, "attack", atk)
    rows.append(tab)

pd.concat(rows).to_csv(REPORTS / "false_positive_breakdown.csv", index=False)
print("\nsaved reports/false_positive_breakdown.csv")
