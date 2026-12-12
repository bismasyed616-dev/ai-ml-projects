"""Train, compare and evaluate credit-default models. Run: python -m src.train"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .models import GBMModel, LogisticModel
from .data import SENSITIVE, TARGET, load_raw, model_features
from .metrics import (average_precision, brier, calibration_bins, permutation_importance, precision_recall,
                      roc_auc, stratified_split)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SEED = 42
# Business assumption (documented in README): a missed defaulter costs ~5x a wrongly flagged good customer.
COST_FN, COST_FP = 5.0, 1.0


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    costs = [COST_FN * ((p < t) & (y == 1)).sum() + COST_FP * ((p >= t) & (y == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load_raw()
    y = df[TARGET].to_numpy()
    X = model_features(df)
    sex = df[SENSITIVE].to_numpy()

    tr_all, te = stratified_split(y, 0.2, SEED)
    sub_tr, sub_val = stratified_split(y[tr_all], 0.2, SEED)
    tr, val = tr_all[sub_tr], tr_all[sub_val]
    X_tr, X_val, X_te, y_tr, y_val, y_te = X.iloc[tr], X.iloc[val], X.iloc[te], y[tr], y[val], y[te]

    logit = LogisticModel().fit(X_tr, y_tr)
    gbm = GBMModel().fit(X_tr, y_tr, X_val, y_val)
    candidates = {"logistic_regression": logit, "lightgbm": gbm}
    results = {n: {"val_auc": roc_auc(y_val, m.predict(X_val))} for n, m in candidates.items()}
    results["lightgbm"]["boosting_rounds"] = int(gbm.best_rounds)
    print(results)

    # Selection and threshold use validation data only; the test set is touched once.
    best = max(results, key=lambda k: results[k]["val_auc"])
    model = candidates[best]
    thr = best_threshold(y_val, model.predict(X_val))
    p_te = model.predict(X_te)
    pred = (p_te >= thr).astype(int)
    prec, rec, f1 = precision_recall(y_te, pred)
    base_cost = COST_FN * y_te.sum()  # baseline: approve everyone
    model_cost = COST_FN * ((pred == 0) & (y_te == 1)).sum() + COST_FP * ((pred == 1) & (y_te == 0)).sum()
    test = {"roc_auc": roc_auc(y_te, p_te), "pr_auc": average_precision(y_te, p_te), "brier": brier(y_te, p_te),
            "threshold": thr, "precision": prec, "recall": rec, "f1": f1,
            "cost_ratio_vs_approve_all": float(model_cost / base_cost), "default_rate": float(y_te.mean()),
            "logistic_baseline_test_auc": roc_auc(y_te, logit.predict(X_te))}

    s_te = sex[te]
    fairness = {}
    for g, label in ((1, "male"), (2, "female")):
        m = s_te == g
        fairness[label] = {"n": int(m.sum()), "auc": roc_auc(y_te[m], p_te[m]), "flag_rate": float(pred[m].mean()),
                           "actual_default_rate": float(y_te[m].mean()),
                           "recall": precision_recall(y_te[m], pred[m])[1]}

    imp = permutation_importance(model.predict, X_te, y_te, roc_auc, n_repeats=3, seed=SEED)
    top = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:10])

    out = {"selected": best, "validation": results, "test": test, "fairness_by_sex": fairness,
           "top_features_permutation_auc_drop": top,
           "assumptions": {"cost_false_negative": COST_FN, "cost_false_positive": COST_FP},
           "n_train": len(tr), "n_val": len(val), "n_test": len(te)}
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=2))

    frac, mean_pred = calibration_bins(y_te, p_te)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(mean_pred, frac, "o-", label=best); ax[0].plot([0, 1], [0, 1], "--", c="gray")
    ax[0].set(title="Calibration (test set)", xlabel="Predicted probability", ylabel="Observed default rate")
    ax[0].legend()
    names = list(top)[::-1]
    ax[1].barh(names, [top[n] for n in names]); ax[1].set(title="Permutation importance (AUC drop)")
    plt.tight_layout(); plt.savefig(REPORTS / "model_report.png", dpi=130)

    # Refit on train+val with the chosen number of rounds for deployment.
    X_full, y_full = X.iloc[tr_all], y[tr_all]
    final = GBMModel().fit(X_full, y_full, rounds=gbm.best_rounds) if best == "lightgbm" else LogisticModel().fit(X_full, y_full)
    joblib.dump({"model": final, "features": list(X.columns), "threshold": thr, "name": best}, ROOT / "model.joblib")
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
