from __future__ import annotations
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, fbeta_score
from .features import CATEGORICAL


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    category=UserWarning,
)


def optional_model_skip_message(name: str, exc: Exception) -> str:
    message = str(exc)
    if "libomp.dylib" in message:
        return f"Skipping {name}: missing OpenMP runtime libomp.dylib. On macOS, install it with `brew install libomp`."
    return f"Skipping {name}: {exc.__class__.__name__}: {message.splitlines()[0]}"


def build_preprocessor(x: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    cats = [c for c in CATEGORICAL if c in x.columns]
    nums = [c for c in x.columns if c not in cats]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), nums),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cats),
    ], verbose_feature_names_out=False)


def candidate_models(x: pd.DataFrame) -> dict[str, Pipeline]:
    """Tuned, reproducible candidate models for the supplied small tabular dataset."""
    models = {
        "logistic_regression": Pipeline([
            ("preprocessor", build_preprocessor(x, True)),
            ("model", LogisticRegression(max_iter=2500, C=1.0, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", build_preprocessor(x, False)),
            ("model", RandomForestClassifier(n_estimators=150, min_samples_leaf=4, max_features=1.0,
                class_weight="balanced_subsample", random_state=42, n_jobs=1)),
        ]),
        "extra_trees": Pipeline([
            ("preprocessor", build_preprocessor(x, False)),
            ("model", ExtraTreesClassifier(n_estimators=200, min_samples_leaf=3, max_features=0.8,
                class_weight="balanced", random_state=42, n_jobs=1)),
        ]),
    }
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        print(optional_model_skip_message("xgboost", exc))
    else:
        models["xgboost"] = Pipeline([
            ("preprocessor", build_preprocessor(x, False)),
            ("model", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.04,
                min_child_weight=3, subsample=0.85, colsample_bytree=0.85,
                reg_alpha=0.15, reg_lambda=3.0, eval_metric="logloss", random_state=42, n_jobs=1)),
        ])

    try:
        from lightgbm import LGBMClassifier
    except Exception as exc:
        print(optional_model_skip_message("lightgbm", exc))
    else:
        models["lightgbm"] = Pipeline([
            ("preprocessor", build_preprocessor(x, False)),
            ("model", LGBMClassifier(n_estimators=180, learning_rate=0.03, num_leaves=15,
                max_depth=5, min_child_samples=30, subsample=0.85, colsample_bytree=0.85,
                reg_alpha=0.2, reg_lambda=2.0, class_weight="balanced",
                verbosity=-1, random_state=42, n_jobs=1)),
        ])
    return models


def rank_percentile(p: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(p)).rank(method="average", pct=True).to_numpy()


def ensemble_probability(probabilities: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    return sum((w / total) * rank_percentile(probabilities[name]) for name, w in weights.items())


def capture_at_fraction(y, p, fraction: float = 0.25) -> float:
    y = np.asarray(y); p = np.asarray(p)
    n = max(1, int(np.ceil(len(y) * fraction)))
    idx = np.argsort(-p)[:n]
    return float(y[idx].sum() / max(y.sum(), 1))


def evaluate(y, p, threshold: float = 0.5) -> dict[str, float]:
    pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "capture_at_25": capture_at_fraction(y, p),
    }


def choose_threshold(y, p) -> float:
    best = (0.5, -1.0)
    for t in np.linspace(0.05, 0.90, 342):
        score = fbeta_score(y, np.asarray(p) >= t, beta=2, zero_division=0)
        if score > best[1]:
            best = (float(t), float(score))
    return best[0]


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
