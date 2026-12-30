"""python train.py. learns on hospital A, sets the thresholds there, then opens hospital B once."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from alarms import count, news2, threshold_for
from data import features, load

HERE = Path(__file__).parent
BUDGET = 2     # false alarms a day for one nurse
SOON = 12      # the model learns to spot sepsis starting in the next 12 hours


def steps(score):
    """thresholds to draw the curve with. NEWS2 only has whole numbers, so it gets those."""
    whole = np.unique(score)
    return whole[whole >= 3] if len(whole) < 30 else np.quantile(score, np.linspace(0.8, 0.9995, 40))


def draw(curve):
    ink, soft, yellow = "#10302a", "#7d9a8f", "#e0a800"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig, ax = plt.subplots(figsize=(8, 5))
    looks = {"gradient boosting": dict(color=ink, linewidth=2.5), "logistic regression": dict(color=soft, linewidth=2), "NEWS2, as much as the data allows": dict(color=yellow, linewidth=2, marker="o")}
    for name, points in curve.items():
        points = [p for p in points if p["false_a_nurse_a_day"] <= 8.5]
        x, y = [p["false_a_nurse_a_day"] for p in points], [p["share"] * 100 for p in points]
        ax.plot(x, y, label=name, **looks[name])
    ax.axvline(BUDGET, color=ink, linestyle=":", linewidth=1)
    ax.text(BUDGET + 0.08, 3, "my budget", fontsize=10)
    ax.set(xlabel="false alarms a day for a nurse with 8 patients", ylabel="patients with sepsis warned about, in every 100", xlim=(0, 8), ylim=(0, 85))
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(HERE / "figures/curve.png", dpi=160)


def main():
    a = load("A")
    # split by patient, so nobody is in both halves
    patients = np.random.default_rng(0).permutation(a["patient"].unique().astype(str))
    learn = a["patient"].isin(patients[: int(len(patients) * 0.75)])
    x, soon = features(a), (a["onset"] - a["hour"] <= SOON).to_numpy()

    models = {
        "gradient boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=300, l2_regularization=5, random_state=0),
        "logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    tune = a[~learn].reset_index(drop=True)
    scores = {}
    for name, model in models.items():
        model.fit(x[learn], soon[learn])
        scores[name] = model.predict_proba(x[~learn])[:, 1]
    scores["NEWS2, as much as the data allows"] = news2(tune)
    thresholds = {name: threshold_for(tune, score, BUDGET) for name, score in scores.items()}
    result = {"hospital A, patients it did not learn from": {n: count(tune, s, thresholds[n]) for n, s in scores.items()}}

    b = load("B")
    xb, soon_b = features(b), (b["onset"] - b["hour"] <= SOON).to_numpy()
    scores_b = {name: model.predict_proba(xb)[:, 1] for name, model in models.items()} | {"NEWS2, as much as the data allows": news2(b)}
    result["hospital B, never seen before"] = {n: count(b, s, thresholds[n]) for n, s in scores_b.items()}
    result["thresholds"] = thresholds
    result["ranking at hospital B"] = {n: {"auc": roc_auc_score(soon_b, s), "average precision": average_precision_score(soon_b, s)} for n, s in scores_b.items()}
    result["hours that are soon, hospital B"] = float(soon_b.mean())

    # what if each hospital sets its own threshold first? it needs some patients to do that with, so half of B sets it and half gets scored
    patients = np.random.default_rng(1).permutation(b["patient"].unique().astype(str))
    setting = b["patient"].isin(patients[: len(patients) // 2]).to_numpy()
    own = {}
    for n, s in scores_b.items():
        t = threshold_for(b[setting].reset_index(drop=True), s[setting], BUDGET)
        own[n] = count(b[~setting].reset_index(drop=True), s[~setting], t)
    result["hospital B, after setting its own threshold"] = own
    # a whole number score cannot land exactly on a budget, so the fair way to compare is the whole curve
    result["curve"] = {n: [{k: c[k] for k in ("false_a_nurse_a_day", "share", "hours_early", "right")} for c in (count(b, s, t) for t in steps(s))] for n, s in scores_b.items()}
    (HERE / "results.json").write_text(json.dumps(result, indent=1, default=float))
    draw(result["curve"])
    joblib.dump(models["gradient boosting"], HERE / "data/model.joblib")
    np.savez_compressed(HERE / "data/scores_b.npz", **{n.split(",")[0]: s for n, s in scores_b.items()})
    return result


if __name__ == "__main__":
    for part, methods in main().items():
        if part == "curve":
            continue
        print(f"\n{part}")
        for name, r in methods.items() if isinstance(methods, dict) else [("", methods)]:
            print(f"  {name:36}", {k: round(v, 3) for k, v in r.items()} if isinstance(r, dict) else round(r, 4))
