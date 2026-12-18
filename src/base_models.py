"""
base_models.py

Initial models to retrieve baselines for each task. Metrics for each task, and their respective models, can be found in `metrics.py`.
"""

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def logistic_grid(seed: int = 0) -> list[dict]:
    grid = []
    for c in (1e-4, 1e-3, 1e-2, 1e-1):
        for class_weight in (None, "balanced"):
            params = {"C": c, "class_weight": class_weight}

            def build(c=c, class_weight=class_weight):
                estimator = LogisticRegression(
                    C=c,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=400,
                    random_state=seed,
                )
                return Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", OneVsRestClassifier(estimator, n_jobs=-1)),
                    ]
                )

            grid.append({"params": params, "build": build})
    return grid


def boosting_grid_classifier(seed: int = 0) -> list[dict]:
    grid = []
    for learning_rate in (0.05, 0.1):
        for max_depth in (3, None):
            params = {
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "min_samples_leaf": 20,
                "l2_regularization": 0.1,
                "class_weight": "balanced",
            }

            def build(learning_rate=learning_rate, max_depth=max_depth):
                estimator = HistGradientBoostingClassifier(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    max_iter=200,
                    min_samples_leaf=20,
                    l2_regularization=0.1,
                    class_weight="balanced",
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=12,
                    random_state=seed,
                )
                return OneVsRestClassifier(estimator, n_jobs=-1)

            grid.append({"params": params, "build": build})
    return grid


def random_forest_grid_classifier(seed: int = 0) -> list[dict]:
    grid = []
    for max_depth in (12, None):
        params = {
            "n_estimators": 100,
            "max_depth": max_depth,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
        }

        def build(params=params):
            estimator = RandomForestClassifier(**params, random_state=seed)
            return OneVsRestClassifier(estimator, n_jobs=-1)

        grid.append({"params": params, "build": build})
    return grid


def mlp_grid(seed: int = 0) -> list[dict]:
    grid = []
    for hidden in ((256,), (512, 128)):
        for alpha in (1e-4, 1e-3):
            params = {"hidden_layer_sizes": list(hidden), "alpha": alpha}

            def build(hidden=hidden, alpha=alpha):
                estimator = MLPClassifier(
                    hidden_layer_sizes=hidden,
                    alpha=alpha,
                    activation="relu",
                    solver="adam",
                    batch_size=256,
                    learning_rate_init=1e-3,
                    max_iter=60,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=8,
                    random_state=seed
                )
                return Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", estimator),
                    ]
                )

            grid.append({"params": params, "build": build})
    return grid


# Task 2: odor profile regression


def t2_ridge_grid() -> list[dict]:
    grid = []
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        params = {"ridge__alpha": alpha}

        def build(alpha=alpha):
            return make_pipeline(StandardScaler(), Ridge(alpha=alpha))

        grid.append({"params": params, "build": build})
    return grid


def boosting_grid_regressor(seed: int = 0) -> list[dict]:
    grid = []
    for learning_rate in (0.05, 0.1):
        for min_samples_leaf in (5, 15):
            params = {
                "estimator__learning_rate": learning_rate,
                "estimator__min_samples_leaf": min_samples_leaf,
            }

            def build(learning_rate=learning_rate, min_samples_leaf=min_samples_leaf):
                return MultiOutputRegressor(HistGradientBoostingRegressor(
                    learning_rate=learning_rate,
                    min_samples_leaf=min_samples_leaf,
                    max_iter=80,
                    max_leaf_nodes=15,
                    max_bins=32,
                    l2_regularization=0.1,
                    early_stopping=False,
                    random_state=seed,
                ))

            grid.append({"params": params, "build": build})
    return grid


def random_forest_grid_regressor(seed: int = 0) -> list[dict]:
    grid = []
    for max_depth in (12, None):
        params = {
            "n_estimators": 100,
            "max_depth": max_depth,
            "min_samples_leaf": 2,
        }

        def build(params=params):
            return RandomForestRegressor(**params, random_state=seed, n_jobs=-1)

        grid.append({"params": params, "build": build})
    return grid


def t2_mlp_grid(seed: int = 0) -> list[dict]:
    grid = []
    for alpha in (0.001, 0.1):
        for hidden in ((64,), (128,)):
            params = {
                "mlpregressor__alpha": alpha,
                "mlpregressor__hidden_layer_sizes": hidden,
            }

            def build(alpha=alpha, hidden=hidden):
                return make_pipeline(StandardScaler(), MLPRegressor(
                    hidden_layer_sizes=hidden,
                    alpha=alpha,
                    batch_size=32,
                    max_iter=300,
                    random_state=seed,
                ))

            grid.append({"params": params, "build": build})
    return grid


# Task 4: mixture distance regression


def t4_ridge_grid() -> list[dict]:
    grid = []
    for alpha in (0.1, 1.0, 10.0, 100.0):
        params = {"alpha": alpha}

        def build(alpha=alpha):
            return Ridge(alpha=alpha, solver="lsqr")

        grid.append({"params": params, "build": build})
    return grid
