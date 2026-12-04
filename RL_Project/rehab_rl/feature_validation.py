"""Supervised sanity check of the movement features (subject-level split).

Do the extracted features carry information about real clinical scores?
Models are fitted on TRAIN subjects only and scored on VAL and TEST subjects,
so no subject appears on both sides.

    * Ridge regression and random forest: features (+ exercise one-hot) -> TS_norm
    * Logistic regression: features -> healthy (CG) vs patient (GPP)
    * Mean-predictor / majority-class baselines for reference

Run:  .venv/bin/python -m rehab_rl.feature_validation
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import FEATURES_CSV, RESULTS
from .features import FEATURES

PCT = [f + "_pct" for f in FEATURES]


def design(df: pd.DataFrame) -> np.ndarray:
    ex = pd.get_dummies(df.exercise).reindex(columns=[f"Es{i}" for i in range(1, 6)], fill_value=0)
    return np.hstack([df[PCT].to_numpy(float), ex.to_numpy(float)])


def run() -> dict:
    df = pd.read_csv(FEATURES_CSV)
    tr = df[df.split == "train"]
    out = {"correlations": [], "regression": [], "classification": []}

    for f in FEATURES:
        rho = spearmanr(df[f + "_pct"], df.TS_norm)
        out["correlations"].append(dict(feature=f, spearman_rho=rho.statistic, p_value=rho.pvalue,
                                        healthy_median=df[df.healthy == 1][f + "_pct"].median(),
                                        patient_median=df[df.healthy == 0][f + "_pct"].median()))

    models = {
        "Mean baseline": None,
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0),
    }
    for name, m in models.items():
        if m is not None:
            m.fit(design(tr), tr.TS_norm)
        for split in ("val", "test"):
            s = df[df.split == split]
            pred = np.full(len(s), tr.TS_norm.mean()) if m is None else m.predict(design(s))
            out["regression"].append(dict(model=name, split=split, MAE=mean_absolute_error(s.TS_norm, pred),
                                          R2=r2_score(s.TS_norm, pred),
                                          spearman=np.nan if m is None else spearmanr(pred, s.TS_norm).statistic))

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(design(tr), tr.healthy)
    for split in ("val", "test"):
        s = df[df.split == split]
        p = clf.predict_proba(design(s))[:, 1]
        out["classification"].append(dict(model="Logistic regression", split=split,
                                          AUC=roc_auc_score(s.healthy, p),
                                          balanced_acc=balanced_accuracy_score(s.healthy, p > 0.5)))
        out["classification"].append(dict(model="Majority baseline", split=split, AUC=0.5, balanced_acc=0.5))

    RESULTS.mkdir(exist_ok=True)
    tables = {k: pd.DataFrame(v) for k, v in out.items()}
    for k, t in tables.items():
        t.to_csv(RESULTS / f"feature_validation_{k}.csv", index=False)
    return tables


if __name__ == "__main__":
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.round(3).to_string(index=False))
