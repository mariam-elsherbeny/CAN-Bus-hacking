# %% [markdown]
# # Stage 4b - Alert rule on top of message flags
#
# The model flags single messages. A live system needs ALERTS. Rule:
#
#     raise an alert when at least K flagged messages fall within T seconds.
#
# Alert "runs" closer than HOLD seconds are merged into one alert.
# K and T are chosen on the VALIDATION block (never on test), then reported on the
# test block. Run for both detectors (full and payload-agnostic).
#
# Metrics (per attack):
#   episodes caught  : share of attack episodes with an alert inside them
#   alert latency    : first injected message of an episode -> first alert inside it
#   false alerts     : alert runs that do not touch any episode (plus GRACE after it)
#   per hour         : false alerts / attack-free time of the evaluated blocks
#                      (extrapolated from a few minutes, so a rough indicator)
#
# Also writes models/detectors.json, the config the FastAPI service loads.
#
# Needs: models/lgbm_<attack>.txt (03), models/lgbm_agnostic_<attack>.txt (03_1),
#        reports/metrics.csv, data/features/*

# %%
import lightgbm as lgb
from sklearn.metrics import precision_recall_curve

from common import *

REPORTS = Path("reports")
WARMUP, SPLIT = 50, (0.70, 0.15, 0.15)
EPISODE_GAP = 1.0      # s between injected messages that separates two episodes
HOLD = 1.0             # s; alert runs closer than this are one alert
GRACE = 1.0            # s after an episode in which an alert is still "about" that episode
KS = [1, 2, 3, 5, 10, 20]
TS = [0.005, 0.02, 0.05, 0.1]          # seconds

FEATURE_COLS = json.load(open(FEAT / "feature_cols.json"))
CUT = json.load(open(FEAT / "baseline_meta.json"))["baseline_cut_timestamp"]
PAYLOAD_COLS = (["bit_flips", "bytes_changed", "abs_diff_sum", "abs_diff_max",
                 "byte_mean", "byte_std", "zero_bytes", "hist_dev_sum", "hist_dev_max"]
                + [f"b{i}_absdiff" for i in range(8)])
AGNOSTIC_COLS = [c for c in FEATURE_COLS if c not in PAYLOAD_COLS]


# %% [markdown]
# ## Helpers

# %%
def block_split(df, fr=SPLIT):
    n = len(df)
    a, b = int(n * fr[0]), int(n * (fr[0] + fr[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def best_threshold(y, proba):          # same rule as 03 / 03_1
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def episode_spans(ts, y):
    att = np.flatnonzero(y == 1)
    if len(att) == 0:
        return np.empty(0), np.empty(0)
    t = ts[att]
    brk = np.concatenate([[True], np.diff(t) > EPISODE_GAP])
    return t[brk], t[np.concatenate([brk[1:], [True]])]


def alert_on(ts, pred, k, window):
    """True for every message that has >= k flagged messages in (t - window, t]."""
    f = ts[pred == 1]
    if len(f) == 0:
        return np.zeros(len(ts), bool)
    cnt = np.searchsorted(f, ts, "right") - np.searchsorted(f, ts - window, "right")
    return cnt >= k


def alert_runs(ts, on):
    t = ts[on]
    if len(t) == 0:
        return np.empty((0, 2))
    brk = np.concatenate([[True], np.diff(t) > HOLD])
    return np.c_[t[brk], t[np.concatenate([brk[1:], [True]])]]


def evaluate(ts, y, pred, k, window):
    on = alert_on(ts, pred, k, window)
    runs = alert_runs(ts, on)
    es, ee = episode_spans(ts, y)
    lat = np.full(len(es), np.nan)
    for j, (s, e) in enumerate(zip(es, ee)):
        lo, hi = np.searchsorted(ts, s, "left"), np.searchsorted(ts, e, "right")
        hit = np.flatnonzero(on[lo:hi])
        if len(hit):
            lat[j] = ts[lo + hit[0]] - s
    n_false = 0
    for rs, re_ in runs:
        i = np.searchsorted(es, re_, "right") - 1
        if not (i >= 0 and ee[i] + GRACE >= rs):
            n_false += 1
    clean = (ts[-1] - ts[0]) - float(np.sum(ee - es + GRACE))
    return lat, n_false, max(clean, 0.0)


def run_config(segments, k, window):
    lats, n_false, clean = [], 0, 0.0
    for ts, y, pred in segments:
        lat, nf, cl = evaluate(ts, y, pred, k, window)
        lats.append(lat)
        n_false += nf
        clean += cl
    lat = np.concatenate(lats) * 1000
    ok = lat[~np.isnan(lat)]
    return {"K": k, "T_ms": window * 1000, "episodes": len(lat),
            "caught": float(np.mean(~np.isnan(lat))) if len(lat) else np.nan,
            "latency_median_ms": float(np.median(ok)) if len(ok) else np.nan,
            "latency_p95_ms": float(np.quantile(ok, 0.95)) if len(ok) else np.nan,
            "latency_max_ms": float(ok.max()) if len(ok) else np.nan,
            "false_alerts": n_false, "clean_s": clean,
            "false_alerts_per_hour": n_false / clean * 3600 if clean > 0 else np.nan}


def sweep(segments):
    grid = [(1, 0.1)] + [(k, w) for k in KS if k > 1 for w in TS]
    return pd.DataFrame([run_config(segments, k, w) for k, w in grid])


def choose(val_sweep):
    """Highest share of episodes caught, then fewest false alerts, then lowest p95
    latency, then the more conservative (larger K, smaller T)."""
    key = val_sweep.apply(lambda r: (-round(r.caught, 6), r.false_alerts,
                                     round(r.latency_p95_ms, 3) if r.latency_p95_ms == r.latency_p95_ms else 1e9,
                                     -r.K, r.T_ms), axis=1)
    return val_sweep.loc[key.idxmin()]


# %% [markdown]
# ## Run for every attack and both detectors

# %%
normal = pd.read_parquet(FEAT / "normal_features.parquet")
normal_free = (normal[normal.timestamp >= CUT].sort_values("timestamp", kind="stable")
               .reset_index(drop=True))
_, n_va, n_te = block_split(normal_free)
metrics = pd.read_csv(REPORTS / "metrics.csv")

chosen_rows, sweep_rows, detector_cfg = [], [], {}
MODELS = Path("models")
for atk in ATTACKS:
    name = atk.lower()
    att = pd.read_parquet(FEAT / f"{name}_features.parquet")
    att = att.sort_values("timestamp", kind="stable").iloc[WARMUP:].reset_index(drop=True)
    _, a_va, a_te = block_split(att)
    a_va, a_te = a_va.reset_index(drop=True), a_te.reset_index(drop=True)

    detectors = {}
    ag = lgb.Booster(model_file=str(Path("models") / f"lgbm_agnostic_{name}.txt"))
    proba_va = {"att": ag.predict(a_va[AGNOSTIC_COLS]), "norm": ag.predict(n_va[AGNOSTIC_COLS])}
    thr = best_threshold(np.r_[a_va.label.to_numpy(), n_va.label.to_numpy()],
                         np.r_[proba_va["att"], proba_va["norm"]])
    detectors["payload-agnostic"] = (thr, ag, AGNOSTIC_COLS)
    full = lgb.Booster(model_file=str(Path("models") / f"lgbm_{name}.txt"))
    thr_full = metrics[(metrics.attack == atk) & (metrics.test_set == "attack recording")].threshold.iloc[0]
    detectors["full"] = (float(thr_full), full, FEATURE_COLS)

    for dname, (thr, booster, cols) in detectors.items():
        segs = {}
        for split, a_df, n_df in [("val", a_va, n_va), ("test", a_te, n_te)]:
            segs[split] = [
                (a_df.timestamp.to_numpy(), a_df.label.to_numpy(),
                 (booster.predict(a_df[cols]) >= thr).astype(int)),
                (n_df.timestamp.to_numpy(), n_df.label.to_numpy(),
                 (booster.predict(n_df[cols]) >= thr).astype(int)),
            ]
        sv, st = sweep(segs["val"]), sweep(segs["test"])
        best = choose(sv)
        t_row = st[(st.K == best.K) & (st.T_ms == best.T_ms)].iloc[0]
        ref = st[st.K == 1].iloc[0]                 # no rule: every flag is an alert
        for split, sw in [("val", sv), ("test", st)]:
            sweep_rows.append(sw.assign(attack=atk, detector=dname, split=split))
        chosen_rows.append({"attack": atk, "detector": dname, "rule": f"K={int(best.K)}, T={best.T_ms:g} ms",
                            **{k: t_row[k] for k in ["caught", "latency_median_ms", "latency_p95_ms",
                                                     "latency_max_ms", "false_alerts", "clean_s",
                                                     "false_alerts_per_hour"]},
                            "no_rule_false_alerts": int(ref.false_alerts),
                            "no_rule_false_per_hour": ref.false_alerts_per_hour})
        detector_cfg.setdefault(name, {})[dname] = {
            "model": f"models/lgbm_{name}.txt" if dname == "full" else f"models/lgbm_agnostic_{name}.txt",
            "threshold": float(thr), "k": int(best.K), "t_ms": float(best.T_ms),
            "features": list(cols)}
        print(f"done {atk} / {dname}")

# %% [markdown]
# ## Summary (test block, rule chosen on validation)

# %%
res = pd.DataFrame(chosen_rows)
res.to_csv(REPORTS / "alert_rule.csv", index=False)
pd.concat(sweep_rows).to_csv(REPORTS / "alert_rule_sweep.csv", index=False)
pd.set_option("display.width", 220)
print("\n--- alerts, test block ---")
print(res[["attack", "detector", "rule", "caught", "latency_median_ms", "latency_p95_ms",
           "latency_max_ms", "false_alerts", "false_alerts_per_hour"]].round(2).to_string(index=False))
print("\n--- same without a rule (every flagged message is an alert, merged within 1 s) ---")
print(res[["attack", "detector", "no_rule_false_alerts", "no_rule_false_per_hour", "clean_s"]]
      .round(1).to_string(index=False))
print("\nfull sweeps saved to reports/alert_rule_sweep.csv")

# the prediction service (api.py) reads everything it needs from this file
json.dump(detector_cfg, open(MODELS / "detectors.json", "w"), indent=2)
print("saved models/detectors.json (model path, threshold, K, T and feature list per detector)")
