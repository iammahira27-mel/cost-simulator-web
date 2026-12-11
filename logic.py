"""Core maths of the simulator. No Streamlit here, so it is easy to test."""

import numpy as np
import pandas as pd

THRESHOLDS = np.round(np.linspace(0, 1, 101), 2)  # 0.00, 0.01, ... 1.00

# Made-up business scenarios. rate = share of real positives,
# a and b = Beta distribution shapes used to generate model scores.
SCENARIOS = {
    "Card fraud": dict(
        positive="fraud", negative="legitimate", fp_cost=3, fn_cost=150,
        rate=0.08, pos_shape=(6, 2), neg_shape=(2, 7),
        story="A flagged payment is blocked until the customer confirms it.",
    ),
    "Customer churn": dict(
        positive="will leave", negative="will stay", fp_cost=20, fn_cost=200,
        rate=0.20, pos_shape=(5, 3), neg_shape=(2.5, 5),
        story="A flagged customer is offered a discount to stay.",
    ),
    "Quality control": dict(
        positive="defective", negative="good", fp_cost=8, fn_cost=60,
        rate=0.10, pos_shape=(6, 3), neg_shape=(2, 6),
        story="A flagged item is pulled off the line for manual inspection.",
    ),
    "Medical screening": dict(
        positive="ill", negative="healthy", fp_cost=50, fn_cost=1000,
        rate=0.05, pos_shape=(5, 2), neg_shape=(2, 5),
        story="A flagged patient is sent for a follow-up test.",
    ),
}


def make_sample(name, n=1000, seed=42):
    """Create reproducible (actual, score) data for one scenario."""
    s = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    n_pos = int(round(n * s["rate"]))
    actual = np.r_[np.ones(n_pos, int), np.zeros(n - n_pos, int)]
    score = np.r_[rng.beta(*s["pos_shape"], n_pos),
                  rng.beta(*s["neg_shape"], n - n_pos)]
    return actual, score


def confusion(actual, score, threshold):
    """Count TP, FP, FN, TN. A score >= threshold is predicted positive."""
    actual = np.asarray(actual).astype(bool)
    flagged = np.asarray(score) >= threshold
    return dict(
        tp=int(np.sum(actual & flagged)),
        fp=int(np.sum(~actual & flagged)),
        fn=int(np.sum(actual & ~flagged)),
        tn=int(np.sum(~actual & ~flagged)),
    )


def _divide(top, bottom):
    return top / bottom if bottom else 0.0


def metrics(c):
    """Standard classification metrics from the four counts."""
    return {
        "Accuracy": _divide(c["tp"] + c["tn"], sum(c.values())),
        "Precision": _divide(c["tp"], c["tp"] + c["fp"]),
        "Recall": _divide(c["tp"], c["tp"] + c["fn"]),
        "F1 score": _divide(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
    }


def total_cost(c, fp_cost, fn_cost):
    """Business cost of the mistakes. Correct answers cost nothing here."""
    return c["fp"] * fp_cost + c["fn"] * fn_cost


def cost_curve(actual, score, fp_cost, fn_cost):
    """Total cost at every threshold from 0 to 1."""
    costs = [total_cost(confusion(actual, score, t), fp_cost, fn_cost)
             for t in THRESHOLDS]
    return pd.DataFrame({"threshold": THRESHOLDS, "cost": costs})


def best_threshold(curve):
    """Cheapest threshold. On a tie, pick the one closest to 0.5."""
    cheapest = curve[curve["cost"] == curve["cost"].min()]["threshold"]
    return float(min(cheapest, key=lambda t: abs(t - 0.5)))


def clean_upload(df, actual_col, score_col, positive_label):
    """Turn two columns of a user's table into (actual, score) arrays."""
    if actual_col == score_col:
        raise ValueError("Pick two different columns.")
    data = df[[actual_col, score_col]].dropna()
    if data.empty:
        raise ValueError("No rows have both values.")
    labels = data[actual_col].astype(str)
    if labels.nunique() != 2:
        raise ValueError("The actual column must contain exactly two classes.")
    score = pd.to_numeric(data[score_col], errors="coerce")
    if score.isna().any() or not score.between(0, 1).all():
        raise ValueError("Every score must be a number between 0 and 1.")
    actual = (labels == str(positive_label)).astype(int)
    return actual.to_numpy(), score.to_numpy(float)
