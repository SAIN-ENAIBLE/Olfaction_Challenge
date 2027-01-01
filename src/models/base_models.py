"""
base_models.py

Initial models to retrieve baselines for each task. Metrics for each task, and their respective models, can be found in `metrics.py`.
"""

from functools import partial
from itertools import product

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.training_config import load_training_config


def _grid(settings: dict, build, *, prefix: str = "") -> list[dict]:
    search = settings["grid"]
    fixed = settings.get("fixed", {})
    candidates = []
    for values in product(*search.values()):
        params = dict(zip(search, values))
        candidates.append({
            "params": {f"{prefix}{name}": value for name, value in params.items()},
            "build": partial(build, **{**fixed, **params}),
        })
    return candidates


def _seeded_grid(task: str, model: str, build, seed: int | None, *, prefix: str = "") -> list[dict]:
    settings = load_training_config(task)["baseline"]
    return _grid(
        settings["models"][model],
        partial(build, random_state=settings["seed"] if seed is None else seed),
        prefix=prefix,
    )


def logistic_grid(seed: int | None = None) -> list[dict]:
    def build(**params):
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", OneVsRestClassifier(LogisticRegression(**params), n_jobs=-1)),
            ]
        )

    return _seeded_grid("t1", "logistic_regression", build, seed)


def boosting_grid_classifier(seed: int | None = None) -> list[dict]:
    def build(**params):
        return OneVsRestClassifier(HistGradientBoostingClassifier(**params), n_jobs=-1)

    return _seeded_grid("t1", "gradient_boosting", build, seed)


def random_forest_grid_classifier(seed: int | None = None) -> list[dict]:
    def build(**params):
        return OneVsRestClassifier(RandomForestClassifier(**params), n_jobs=-1)

    return _seeded_grid("t1", "random_forest", build, seed)


def mlp_classifier(seed: int | None = None) -> list[dict]:
    def build(hidden_layer_sizes, **params):
        estimator = MLPClassifier(hidden_layer_sizes=tuple(hidden_layer_sizes), **params)
        return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])

    return _seeded_grid("t1", "mlp", build, seed)


# Task 2: odor profile regression


def profile_ridge_grid() -> list[dict]:
    def build(**params):
        return make_pipeline(StandardScaler(), Ridge(**params))

    return _grid(load_training_config("t2")["baseline"]["models"]["ridge"], build, prefix="ridge__")


def boosting_grid_regressor(seed: int | None = None) -> list[dict]:
    def build(**params):
        return MultiOutputRegressor(HistGradientBoostingRegressor(**params))

    return _seeded_grid("t2", "gradient_boosting", build, seed, prefix="estimator__")


def random_forest_grid_regressor(seed: int | None = None) -> list[dict]:
    def build(**params):
        return RandomForestRegressor(**params, n_jobs=-1)

    return _seeded_grid("t2", "random_forest", build, seed)


def mlp_regressor(seed: int | None = None) -> list[dict]:
    def build(hidden_layer_sizes, **params):
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=tuple(hidden_layer_sizes), **params))

    candidates = _seeded_grid("t2", "mlp", build, seed, prefix="mlpregressor__")
    for candidate in candidates:
        params = candidate["params"]
        params["mlpregressor__hidden_layer_sizes"] = tuple(params["mlpregressor__hidden_layer_sizes"])
    return candidates


def knn_regressor(n_train: int, *, fingerprint: str = "morgan") -> list[dict]:
    settings = load_training_config("t2")["baseline"]["models"]["knn"]
    distance = settings["representations"][fingerprint]
    grid = {**settings["grid"], **{name: [value] for name, value in distance.items()}}
    candidates = _grid({"grid": grid}, KNeighborsRegressor)
    eligible = [spec for spec in candidates if spec["params"]["n_neighbors"] <= n_train]
    if not eligible:
        raise ValueError(f"No configured KNN candidate can fit {n_train} training molecules")
    return eligible


# Task 4: mixture distance regression


def mixture_ridge_grid() -> list[dict]:
    return _grid(load_training_config("t4")["baseline"]["models"]["ridge"], Ridge)
