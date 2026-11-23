# %% [markdown]
# # Stage 3.1 - Payload-agnostic detector (timing / frequency / identity only)
#
# "Payload-agnostic" = the model never looks at the data bytes of a message, so it
# cannot recognise an attack by a specific fake value. It only sees WHEN messages
# arrive, HOW OFTEN each ID appears, and WHICH ID / data length they use.
#
# Why: Stage 3 showed Gear/RPM episodes are caught on the very first injected
# message because all injected messages carry one fixed payload. A real spoofer
# can vary the value. This run measures what is left when that shortcut is removed:
# how much F1 drops and how much later (in ms) the alert comes.
#
# Needs from earlier stages: data/features/*, reports/metrics.csv and
# reports/episodes_<attack>.csv (written by 03_train_baseline.py = the "full" model).
# Same split, same settings, same threshold rule as 03_train_baseline.py.

# %%
import warnings

import lightgbm as lgb
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score)

from common import *

warnings.filterwarnings("ignore", module="lightgbm")

MODELS, REPORTS = Path("models"), Path("reports")
WARMUP, SPLIT, EPISODE_GAP = 50, (0.70, 0.15, 0.15), 1.0

FEATURE_COLS = json.load(open(FEAT / "feature_cols.json"))
CUT = json.load(open(FEAT / "baseline_meta.json"))["baseline_cut_timestamp"]

# features computed from payload content -> removed
PAYLOAD_COLS = (["bit_flips", "bytes_changed", "abs_diff_sum", "abs_diff_max",
                 "byte_mean", "byte_std", "zero_bytes", "hist_dev_sum", "hist_dev_max"]
                + [f"b{i}_absdiff" for i in range(8)])
AGNOSTIC_COLS = [c for c in FEATURE_COLS if c not in PAYLOAD_COLS]
print(f"{len(FEATURE_COLS)} features -> {len(AGNOSTIC_COLS)} payload-agnostic:")
print(", ".join(AGNOSTIC_COLS))


# %% [markdown]
# ## Helpers (same logic as 03_train_baseline.py)

# %%
def block_split(df, fr=SPLIT):
    n = len(df)
    a, b = int(n * fr[0]), int(n * (fr[0] + fr[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def best_threshold(y, proba):
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def episode_report(ts, y, pred, gap=EPISODE_GAP):
    att = np.flatnonzero(y == 1)
    t_att = ts[att]
    ep = np.concatenate([[0], np.cumsum(np.diff(t_att) > gap)])
    rows = []
    for e in range(ep.max() + 1):
        te = t_att[ep == e]
        s, en = te[0], te[-1]
        lo, hi = np.searchsorted(ts, s, "left"), np.searchsorted(ts, en, "right")
        alerts = np.flatnonzero(pred[lo:hi] == 1)
        rows.append((s, en, len(alerts) > 0, ts[lo + alerts[0]] - s if len(alerts) else np.nan))
    return pd.DataFrame(rows, columns=["start", "end", "detected", "latency_s"])


def latency_summary(eps):
    lat = eps.latency_s.dropna() * 1000
    return {"episodes": len(eps), "episodes_detected": eps.detected.mean(),
            "latency_median_ms": lat.median(), "latency_p95_ms": lat.quantile(0.95),
            "latency_max_ms": lat.max()}


# %% [markdown]
# ## Train payload-agnostic models and compare with the full ones

# %%
normal = pd.read_parquet(FEAT / "normal_features.parquet")
normal_free = (normal[normal.timestamp >= CUT].sort_values("timestamp", kind="stable")
               .reset_index(drop=True))
n_tr, n_va, _ = block_split(normal_free)
full_metrics = pd.read_csv(REPORTS / "metrics.csv")
full_metrics = full_metrics[full_metrics.test_set == "attack recording"].set_index("attack")

rows, eps_full, eps_ag, top_feats = [], {}, {}, {}
for atk in ATTACKS:
    name = atk.lower()
    print(f"\n=== {atk} ===")
    att = pd.read_parquet(FEAT / f"{name}_features.parquet")
    att = att.sort_values("timestamp", kind="stable").iloc[WARMUP:].reset_index(drop=True)
    a_tr, a_va, a_te = block_split(att)
    train = pd.concat([a_tr, n_tr], ignore_index=True)
    val = pd.concat([a_va, n_va], ignore_index=True)
    test = a_te.reset_index(drop=True)

    model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               n_jobs=-1, verbose=-1)
    model.fit(train[AGNOSTIC_COLS], train.label,
              eval_set=[(val[AGNOSTIC_COLS], val.label)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    model.booster_.save_model(str(MODELS / f"lgbm_agnostic_{name}.txt"))

    thr = best_threshold(val.label.to_numpy(), model.predict_proba(val[AGNOSTIC_COLS])[:, 1])
    y, ts = test.label.to_numpy(), test.timestamp.to_numpy()
    proba = model.predict_proba(test[AGNOSTIC_COLS])[:, 1]
    pred = (proba >= thr).astype(int)

    eps = episode_report(ts, y, pred)
    eps.to_csv(REPORTS / f"episodes_agnostic_{name}.csv", index=False)
    eps_ag[atk] = eps
    dur_min = (ts[-1] - ts[0]) / 60
    rows.append({"attack": atk, "model": "payload-agnostic",
                 "precision": precision_score(y, pred, zero_division=0),
                 "recall": recall_score(y, pred, zero_division=0),
                 "f1": f1_score(y, pred, zero_division=0),
                 "pr_auc": average_precision_score(y, proba),
                 "false_alarms_per_min": ((pred == 1) & (y == 0)).sum() / dur_min,
                 **latency_summary(eps)})

    f = full_metrics.loc[atk]
    ep_path = REPORTS / f"episodes_{name}.csv"
    if ep_path.exists():
        eps_full[atk] = pd.read_csv(ep_path)
        full_lat = latency_summary(eps_full[atk])
    else:
        full_lat = {"episodes": f.episodes, "episodes_detected": f.episodes_detected,
                    "latency_median_ms": f.latency_median_ms,
                    "latency_p95_ms": f.latency_p95_ms, "latency_max_ms": np.nan}
    rows.append({"attack": atk, "model": "full",
                 "precision": f.precision, "recall": f.recall, "f1": f.f1,
                 "pr_auc": f.pr_auc, "false_alarms_per_min": f.false_alarms_per_min,
                 **full_lat})

    imp = pd.Series(model.booster_.feature_importance("gain"), index=AGNOSTIC_COLS)
    top_feats[atk] = (imp / imp.sum()).nlargest(5)


# %% [markdown]
# ## Results

# %%
res = pd.DataFrame(rows).sort_values(["attack", "model"], key=lambda s: s.map(
    {a: i for i, a in enumerate(ATTACKS)} | {"full": 0, "payload-agnostic": 1}))
res.to_csv(REPORTS / "payload_agnostic.csv", index=False)
pd.set_option("display.width", 220)
print("\n--- full vs payload-agnostic (attack-recording test block) ---")
print(res[["attack", "model", "precision", "recall", "f1", "episodes_detected",
           "latency_median_ms", "latency_p95_ms", "latency_max_ms",
           "false_alarms_per_min"]].round(3).to_string(index=False))
print("\n--- top 5 features of the payload-agnostic models ---")
for atk, imp in top_feats.items():
    print(atk, "->", ", ".join(f"{k} ({v:.0%})" for k, v in imp.items()))


# %% [markdown]
# ## Latency plot: share of episodes alerted within t ms of the first injected message

# %%
fig, axes = plt.subplots(1, len(ATTACKS), figsize=(4 * len(ATTACKS), 3.5), sharey=True)
for ax, atk in zip(np.atleast_1d(axes), ATTACKS):
    for label, eps, color in [("full", eps_full.get(atk), "#4c9f70"),
                              ("payload-agnostic", eps_ag.get(atk), "#d9534f")]:
        if eps is None:
            continue
        lat = np.sort(eps.latency_s.dropna().to_numpy() * 1000)
        ax.step(np.r_[0, lat], np.r_[0, np.arange(1, len(lat) + 1)] / len(eps),
                where="post", color=color, label=label)
    ax.set_title(atk)
    ax.set_xlabel("ms after first injected message")
    ax.set_ylim(0, 1.02)
np.atleast_1d(axes)[0].set_ylabel("share of episodes alerted")
np.atleast_1d(axes)[0].legend()
plt.tight_layout()
plt.savefig(FIG / "latency_payload_agnostic.png", dpi=150)
plt.show()
