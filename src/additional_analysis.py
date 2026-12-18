"""Additional analysis: why does no method beat the Framingham formula?

Run:  python src/additional_analysis.py      (laptop CPU, under 1 minute)

Three tests on the full test set (636 patients, 97 CHD events). The LLMs are
not part of these tests. Every model is fitted on the TRAINING split only;
the test set is used for scoring only.

1. Recalibration and hybrid  -> results/additional/recalibration_hybrid.csv
   * Framingham (original formula)
   * Framingham recalibrated: logistic regression on logit(Framingham risk)
   * Logistic Regression on the 15 measurements (ML only)
   * Hybrid: Logistic Regression on the 15 measurements + logit(Framingham)
   AUC with a 95% bootstrap range (2,000 resamples of the test set, seed 42),
   the AUC difference against the original formula, Brier score, and mean
   predicted risk against the observed CHD rate.

2. Learning curve            -> results/additional/learning_curve.csv
   Logistic Regression trained on 10/25/50/75/100% of the training split.
   Each fraction below 100% is the mean over 20 random subsets (seeds 0-19).

3. Measurement sets          -> results/additional/feature_sets.csv
   Logistic Regression with 2, 7, 10 and 15 measurements.

Missing Framingham inputs are filled with TRAINING medians, so every test
patient gets a score (src/framingham_score.py instead leaves them out).
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from framingham_score import REQUIRED, frs_risk
from preprocessing import FEATURES, TARGET, build_preprocessor, load_split

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "additional"
N_BOOT = 2000


def framingham(df: pd.DataFrame, medians: pd.Series) -> np.ndarray:
    filled = df.assign(**{c: df[c].fillna(medians[c]) for c in REQUIRED})
    return frs_risk(filled).clip(1e-4, 1 - 1e-4).to_numpy()


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def recalibration_and_hybrid(train, test) -> pd.DataFrame:
    medians = train[REQUIRED].median()
    for d in (train, test):
        d["frs_logit"] = logit(framingham(d, medians))

    recal = LogisticRegression(max_iter=1000).fit(train[["frs_logit"]], train[TARGET])

    ml = Pipeline([("pre", build_preprocessor(scale=True)),
                   ("clf", LogisticRegression(max_iter=1000, C=0.5))])
    ml.fit(train[FEATURES], train[TARGET])

    hybrid_cols = FEATURES + ["frs_logit"]
    hybrid = Pipeline([
        ("pre", ColumnTransformer([("f", build_preprocessor(scale=True), FEATURES),
                                   ("s", "passthrough", ["frs_logit"])])),
        ("clf", LogisticRegression(max_iter=1000, C=0.5)),
    ])
    hybrid.fit(train[hybrid_cols], train[TARGET])

    probs = {
        "Framingham (original formula)": framingham(test, medians),
        "Framingham recalibrated": recal.predict_proba(test[["frs_logit"]])[:, 1],
        "Logistic Regression (ML only)": ml.predict_proba(test[FEATURES])[:, 1],
        "Hybrid: Framingham + ML": hybrid.predict_proba(test[hybrid_cols])[:, 1],
    }

    y = test[TARGET].to_numpy()
    rng = np.random.default_rng(42)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    base = probs["Framingham (original formula)"]

    rows = []
    for name, p in probs.items():
        aucs = [roc_auc_score(y[i], p[i]) for i in samples]
        diffs = [a - roc_auc_score(y[i], base[i]) for a, i in zip(aucs, samples)]
        rows.append({
            "method": name,
            "n": len(y),
            "events": int(y.sum()),
            "roc_auc": roc_auc_score(y, p),
            "auc_low_95": np.percentile(aucs, 2.5),
            "auc_high_95": np.percentile(aucs, 97.5),
            "auc_diff_vs_framingham": roc_auc_score(y, p) - roc_auc_score(y, base),
            "diff_low_95": np.percentile(diffs, 2.5),
            "diff_high_95": np.percentile(diffs, 97.5),
            "brier": brier_score_loss(y, p),
            "mean_predicted_risk": p.mean(),
            "observed_rate": y.mean(),
        })
    return pd.DataFrame(rows)


def learning_curve(train, test) -> pd.DataFrame:
    rows = []
    for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
        seeds = range(20) if frac < 1 else [0]
        aucs = []
        for seed in seeds:
            sub = train.sample(frac=frac, random_state=seed) if frac < 1 else train
            model = Pipeline([("pre", build_preprocessor(scale=True)),
                              ("clf", LogisticRegression(max_iter=1000))])
            model.fit(sub[FEATURES], sub[TARGET])
            aucs.append(roc_auc_score(test[TARGET],
                                      model.predict_proba(test[FEATURES])[:, 1]))
        rows.append({"training_patients": int(frac * len(train)),
                     "subsets": len(aucs),
                     "mean_roc_auc": float(np.mean(aucs)),
                     "min_roc_auc": float(np.min(aucs)),
                     "max_roc_auc": float(np.max(aucs))})
    return pd.DataFrame(rows)


FEATURE_SETS = {
    "Age and sex": ["age", "male"],
    "Framingham inputs": REQUIRED,
    "Framingham inputs + cholesterol, cigarettes per day, glucose":
        REQUIRED + ["totChol", "cigsPerDay", "glucose"],
    "All 15 measurements": FEATURES,
}


def feature_sets(train, test) -> pd.DataFrame:
    rows = []
    for name, cols in FEATURE_SETS.items():
        model = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=1000))])
        model.fit(train[cols], train[TARGET])
        rows.append({"measurement_set": name,
                     "measurements": len(cols),
                     "roc_auc": roc_auc_score(test[TARGET],
                                              model.predict_proba(test[cols])[:, 1])})
    return pd.DataFrame(rows)


def main() -> None:
    train, test = load_split("train"), load_split("test")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("recalibration_hybrid", recalibration_and_hybrid),
                     ("learning_curve", learning_curve),
                     ("feature_sets", feature_sets)):
        table = fn(train.copy(), test.copy())
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
