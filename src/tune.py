"""Optional reproducible tuning entry point.

The final checked-in hyperparameters were selected on the provided validation split.
Run this module to inspect the documented search spaces before extending the study
with Optuna or RandomizedSearchCV. The test split must remain untouched until the
final model is selected.
"""
SEARCH_SPACES = {
    "logistic_regression": {"C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]},
    "random_forest": {
        "n_estimators": [150, 300, 500],
        "min_samples_leaf": [2, 4, 8],
        "max_features": [0.6, 0.8, 1.0],
    },
    "xgboost": {
        "n_estimators": [150, 250, 350],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.02, 0.04, 0.07],
        "min_child_weight": [3, 5, 8],
        "subsample": [0.75, 0.85, 1.0],
        "colsample_bytree": [0.75, 0.85, 1.0],
    },
    "lightgbm": {
        "num_leaves": [7, 15, 31],
        "max_depth": [3, 5, 7],
        "min_child_samples": [20, 30, 50],
        "learning_rate": [0.02, 0.03, 0.05],
    },
}

if __name__ == "__main__":
    from pprint import pprint
    pprint(SEARCH_SPACES)
