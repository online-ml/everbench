from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any

from river import (
    active,
    bandit,
    base,
    compose,
    conf,
    drift,
    dummy,
    ensemble,
    facto,
    forest,
    imblearn,
    linear_model,
    metrics,
    model_selection,
    multiclass,
    naive_bayes,
    neighbors,
    neural_net,
    optim,
    preprocessing,
    rules,
    stats,
    tree,
)

from everbench.weather import AIRPORT_LAGS, AIRPORTS, BUOYS, METAR_FIELDS, WAVE_FIELDS, WAVE_LAGS, lag_feature_names

SEED = 42
CLASSIFICATION = "airport-visibility"
REGRESSION = "buoy-wave-height"
WEATHER_TASKS = (REGRESSION, CLASSIFICATION)


def model_features(
    *, event: dict, mode: str, station_keys: tuple[str, ...], columns: tuple[str, ...], compact: bool
) -> dict[str, float]:
    measurements = event["measurements"]
    if mode == "bins":
        return {
            f"{column}={math.floor(value / width)}": 1.0
            for column, value in measurements.items()
            for width in (2 if column in {"visibility_mi", "dewpoint_spread_c"} else 5,)
        } | {f"station={event['station']}": 1.0}
    hour = datetime.fromisoformat(event["observed_at"]).hour
    angle = math.tau * hour / 24
    if compact:
        return {
            **{name: value for name, value in measurements.items() if name != "pressure_hpa"},
            "pressure_hpa": measurements.get("pressure_hpa", 1013.25) - 1013.25,
            "hour_sin": math.sin(angle),
            "hour_cos": math.cos(angle),
            f"station_{event['station']}": 1.0,
        }
    return {
        **{column: measurements.get(column, 0.0) for column in columns if column != "pressure_hpa"},
        **{f"missing_{column}": float(column not in measurements) for column in columns},
        **{f"station_{station}": float(station == event["station"]) for station in station_keys},
        "pressure_hpa": measurements.get("pressure_hpa", 1013.25) - 1013.25,
        "hour_sin": math.sin(angle),
        "hour_cos": math.cos(angle),
    }


@dataclass(kw_only=True)
class WeatherRegressor:
    model: Any
    columns: tuple[str, ...]
    station_keys: tuple[str, ...]
    mode: str
    compact: bool = False
    residual: bool = True
    multi_target: bool = False
    max_labels: int | None = None
    learned: int = 0

    def predict_one(self, *, event_id: str, event: dict) -> float:
        current = event["measurements"]["wave_height_m"]
        if not self.learned:
            return current
        inputs = model_features(
            event=event, mode=self.mode, station_keys=self.station_keys, columns=self.columns, compact=self.compact
        )
        output = self.model.predict_one(inputs)
        prediction = float(output["wave_height_m"] if self.multi_target else output)
        if not math.isfinite(prediction):
            raise ValueError("regressor produced a non-finite forecast")
        return max(0.0, prediction + current if self.residual else prediction)

    def learn_one(self, *, event_id: str, event: dict, label: float) -> None:
        target = label - event["measurements"]["wave_height_m"] if self.residual else label
        inputs = model_features(
            event=event, mode=self.mode, station_keys=self.station_keys, columns=self.columns, compact=self.compact
        )
        if self.learned == self.max_labels:
            self.model = self.model.clone()
            self.learned = 0
        self.model.learn_one(inputs, {"wave_height_m": target} if self.multi_target else target)
        self.learned += 1


@dataclass(kw_only=True)
class WeatherClassifier:
    model: Any
    columns: tuple[str, ...]
    station_keys: tuple[str, ...]
    mode: str
    compact: bool = False
    hard_predictions: bool = False
    max_labels: int | None = None
    positives: int = 0
    observed: int = 0

    def predict_proba_one(self, *, event_id: str, event: dict) -> dict[bool, float]:
        inputs = model_features(
            event=event, mode=self.mode, station_keys=self.station_keys, columns=self.columns, compact=self.compact
        )
        prior = (self.positives + 0.5) / (self.observed + 1)
        if self.hard_predictions:
            predicted = self.model.predict_one(inputs)
            probability = prior if predicted is None else 0.3 * prior + 0.7 * float(predicted)
        else:
            probabilities = self.model.predict_proba_one(inputs)
            probability = probabilities.get(True, 0.0) if probabilities else prior
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("classifier produced an invalid probability")
        probability = 0.02 * prior + 0.98 * probability
        return {False: 1 - probability, True: probability}

    def learn_one(self, *, event_id: str, event: dict, label: bool) -> None:
        inputs = model_features(
            event=event, mode=self.mode, station_keys=self.station_keys, columns=self.columns, compact=self.compact
        )
        if self.observed and self.max_labels is not None and self.observed % self.max_labels == 0:
            self.model = self.model.clone()
        self.model.learn_one(inputs, label)
        self.positives += label
        self.observed += 1


class SelectiveClassifier(base.Classifier):
    def __init__(self) -> None:
        self.sampler = active.EntropySampler(linear_model.LogisticRegression(), seed=SEED)

    def predict_proba_one(self, x: dict, **kwargs: Any) -> dict:  # noqa: PLR0917
        return self.sampler.classifier.predict_proba_one(x, **kwargs)

    def learn_one(self, x: dict, y: base.typing.ClfTarget) -> None:  # noqa: PLR0917
        _, requested = self.sampler.predict_proba_one(x)
        if requested:
            self.sampler.learn_one(x, y)


class Persistence:
    def predict_one(self, *, event_id: str, event: dict) -> float:
        return event["measurements"]["wave_height_m"]


class ConditionalVisibility:
    def __init__(self) -> None:
        self.counts: dict[bool, list[int]] = defaultdict(lambda: [0, 0])

    def predict_proba_one(self, *, event_id: str, event: dict) -> dict[bool, float]:
        prev = event["measurements"]["visibility_mi"] < 3
        negative, positive = self.counts[prev]
        probability = (positive + 0.5) / (negative + positive + 1)
        return {False: 1 - probability, True: probability}

    def learn_one(self, *, event_id: str, event: dict, label: bool) -> None:
        prev = event["measurements"]["visibility_mi"] < 3
        self.counts[prev][label] += 1


def small_classifier() -> tree.HoeffdingTreeClassifier:
    return tree.HoeffdingTreeClassifier(grace_period=50, max_depth=10)


def small_regressor() -> tree.HoeffdingTreeRegressor:
    return tree.HoeffdingTreeRegressor(grace_period=50, max_depth=10, leaf_prediction="mean")


def classifier_pair() -> list:
    return [linear_model.LogisticRegression(), small_classifier()]


def regressor_pair() -> list:
    return [linear_model.LinearRegression(optimizer=optim.Adam(0.01)), small_regressor()]


def factor_model(*, cls: type) -> Any:
    return cls(
        n_factors=4,
        seed=SEED,
        clip_gradient=2,
        weight_optimizer=optim.Adam(0.003),
        latent_optimizer=optim.Adam(0.003),
    )


def knn(*, cls: type) -> Any:
    return cls(n_neighbors=15, engine=neighbors.LazySearch(window_size=256))


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    make: Callable[[], Any]
    mode: str = "raw"
    compact: bool = False
    residual: bool = True
    multi_target: bool = False
    hard_predictions: bool = False
    max_labels: int | None = None


REGRESSORS = {
    "AMFRegressor": ModelSpec(make=partial(forest.AMFRegressor, n_estimators=5, seed=SEED), max_labels=2000),
    "AMRules": ModelSpec(make=partial(rules.AMRules, pred_type="mean")),
    "ARFRegressor": ModelSpec(
        make=partial(forest.ARFRegressor, n_models=5, leaf_prediction="mean", seed=SEED, max_depth=10), mode="standard"
    ),
    "BaggingRegressor": ModelSpec(make=lambda: ensemble.BaggingRegressor(small_regressor(), n_models=5, seed=SEED)),
    "BayesianLinearRegression": ModelSpec(make=linear_model.BayesianLinearRegression),
    "ChebyshevOverSampler": ModelSpec(make=lambda: imblearn.ChebyshevOverSampler(small_regressor())),
    "ChebyshevUnderSampler": ModelSpec(make=lambda: imblearn.ChebyshevUnderSampler(small_regressor(), seed=SEED)),
    "EWARegressor": ModelSpec(make=lambda: ensemble.EWARegressor(regressor_pair()), mode="standard"),
    "BanditRegressor": ModelSpec(
        make=lambda: model_selection.BanditRegressor(regressor_pair(), metrics.MAE(), bandit.UCB(1, seed=SEED)),
    ),
    "GreedyRegressor": ModelSpec(
        make=lambda: model_selection.GreedyRegressor(regressor_pair(), metrics.MAE()), mode="standard"
    ),
    "HardSamplingRegressor": ModelSpec(
        make=lambda: imblearn.HardSamplingRegressor(small_regressor(), size=64, p=0.1, seed=SEED)
    ),
    "HoeffdingAdaptiveTreeRegressor": ModelSpec(
        make=partial(
            tree.HoeffdingAdaptiveTreeRegressor, grace_period=50, max_depth=10, leaf_prediction="mean", seed=SEED
        )
    ),
    "HoeffdingTreeRegressor": ModelSpec(make=small_regressor),
    "iSOUPTreeRegressor": ModelSpec(
        make=partial(tree.iSOUPTreeRegressor, grace_period=50, max_depth=10, leaf_prediction="mean"),
        multi_target=True,
    ),
    "KNNRegressor": ModelSpec(make=partial(knn, cls=neighbors.KNNRegressor), mode="standard"),
    "LinearRegression": ModelSpec(
        make=lambda: linear_model.LinearRegression(optimizer=optim.Adam(0.01)), mode="standard"
    ),
    "MLPRegressor": ModelSpec(
        make=lambda: neural_net.MLPRegressor(
            hidden_dims=(12,),
            activations=(neural_net.activations.ReLU, neural_net.activations.Identity),
            optimizer=optim.Adam(0.003),
            seed=SEED,
        ),
    ),
    "OXTRegressor": ModelSpec(
        make=partial(forest.OXTRegressor, n_models=5, leaf_prediction="mean", seed=SEED, max_depth=10)
    ),
    "PARegressor": ModelSpec(make=partial(linear_model.PARegressor, C=0.1, mode=2)),
    "PredClipper": ModelSpec(
        make=lambda: preprocessing.PredClipper(small_regressor(), y_min=0, y_max=25), residual=False
    ),
    "RegressionJackknife": ModelSpec(make=lambda: conf.RegressionJackknife(small_regressor(), window_size=256)),
    "SGTRegressor": ModelSpec(
        make=lambda: tree.SGTRegressor(
            grace_period=50, max_depth=10, feature_quantizer=tree.splitter.DynamicQuantizer()
        ),
        mode="standard",
    ),
    "SRPRegressor": ModelSpec(
        make=lambda: ensemble.SRPRegressor(model=small_regressor(), n_models=5, seed=SEED), mode="standard"
    ),
    "StatisticRegressor": ModelSpec(make=lambda: dummy.StatisticRegressor(stats.Mean()), residual=False),
    "SuccessiveHalvingRegressor": ModelSpec(
        make=lambda: model_selection.SuccessiveHalvingRegressor(regressor_pair(), metrics.MAE(), budget=500),
    ),
    "TargetMinMaxScaler": ModelSpec(
        make=lambda: preprocessing.TargetMinMaxScaler(small_regressor()), residual=False, mode="standard"
    ),
    "TargetStandardScaler": ModelSpec(
        make=lambda: preprocessing.TargetStandardScaler(small_regressor()), residual=False, mode="standard"
    ),
    "TargetTransformRegressor": ModelSpec(
        make=lambda: compose.TargetTransformRegressor(small_regressor(), math.log1p, math.expm1), residual=False
    ),
    **{
        cls.__name__: ModelSpec(make=partial(factor_model, cls=cls), mode="standard", compact=True)
        for cls in (facto.FMRegressor, facto.FFMRegressor, facto.FwFMRegressor, facto.HOFMRegressor)
    },
}


CLASSIFIERS = {
    "ALMAClassifier": ModelSpec(make=linear_model.ALMAClassifier),
    "AMFClassifier": ModelSpec(make=partial(forest.AMFClassifier, n_estimators=5, seed=SEED), max_labels=5000),
    "ARFClassifier": ModelSpec(
        make=partial(forest.ARFClassifier, n_models=5, max_depth=10, seed=SEED), max_labels=5000
    ),
    "BanditClassifier": ModelSpec(
        make=lambda: model_selection.BanditClassifier(classifier_pair(), metrics.Accuracy(), bandit.UCB(1, seed=SEED)),
    ),
    "BernoulliNB": ModelSpec(make=naive_bayes.BernoulliNB, mode="bins"),
    "ComplementNB": ModelSpec(make=naive_bayes.ComplementNB, mode="bins"),
    "DriftRetrainingClassifier": ModelSpec(
        make=lambda: drift.DriftRetrainingClassifier(small_classifier()), mode="standard"
    ),
    "EntropySampler": ModelSpec(make=SelectiveClassifier),
    "ExtremelyFastDecisionTreeClassifier": ModelSpec(
        make=partial(tree.ExtremelyFastDecisionTreeClassifier, grace_period=50, max_depth=10)
    ),
    "GaussianNB": ModelSpec(make=naive_bayes.GaussianNB),
    "HardSamplingClassifier": ModelSpec(
        make=lambda: imblearn.HardSamplingClassifier(small_classifier(), size=64, p=0.1, seed=SEED), mode="standard"
    ),
    "HoeffdingAdaptiveTreeClassifier": ModelSpec(
        make=partial(tree.HoeffdingAdaptiveTreeClassifier, grace_period=50, max_depth=10, seed=SEED)
    ),
    "HoeffdingTreeClassifier": ModelSpec(make=small_classifier),
    "KNNClassifier": ModelSpec(make=partial(knn, cls=neighbors.KNNClassifier), mode="standard"),
    "LASTClassifier": ModelSpec(make=partial(tree.LASTClassifier, max_depth=10)),
    "LogisticRegression": ModelSpec(
        make=lambda: linear_model.LogisticRegression(optimizer=optim.Adam(0.01)), mode="standard"
    ),
    "MultinomialNB": ModelSpec(make=naive_bayes.MultinomialNB, mode="bins"),
    "NoChangeClassifier": ModelSpec(make=dummy.NoChangeClassifier),
    "OneVsOneClassifier": ModelSpec(
        make=lambda: multiclass.OneVsOneClassifier(linear_model.LogisticRegression()),
        mode="standard",
        hard_predictions=True,
    ),
    "OneVsRestClassifier": ModelSpec(
        make=lambda: multiclass.OneVsRestClassifier(linear_model.LogisticRegression()), mode="standard"
    ),
    "OutputCodeClassifier": ModelSpec(
        make=lambda: multiclass.OutputCodeClassifier(linear_model.LogisticRegression(), code_size=8, seed=SEED),
        hard_predictions=True,
    ),
    "PAClassifier": ModelSpec(make=partial(linear_model.PAClassifier, C=0.1, mode=2)),
    "Perceptron": ModelSpec(make=linear_model.Perceptron),
    "PriorClassifier": ModelSpec(make=dummy.PriorClassifier),
    "RandomOverSampler": ModelSpec(
        make=lambda: imblearn.RandomOverSampler(small_classifier(), desired_dist={False: 0.8, True: 0.2}, seed=SEED),
        mode="standard",
    ),
    "RandomUnderSampler": ModelSpec(
        make=lambda: imblearn.RandomUnderSampler(small_classifier(), desired_dist={False: 0.8, True: 0.2}, seed=SEED)
    ),
    "RandomSampler": ModelSpec(
        make=lambda: imblearn.RandomSampler(small_classifier(), desired_dist={False: 0.8, True: 0.2}, seed=SEED),
        mode="standard",
    ),
    "SGTClassifier": ModelSpec(
        make=lambda: tree.SGTClassifier(
            max_depth=10, grace_period=50, feature_quantizer=tree.splitter.DynamicQuantizer()
        )
    ),
    "SoftmaxRegression": ModelSpec(
        make=lambda: linear_model.SoftmaxRegression(optimizer=optim.Adam(0.01)), mode="standard"
    ),
    "SRPClassifier": ModelSpec(
        make=lambda: ensemble.SRPClassifier(model=small_classifier(), n_models=5, seed=SEED),
        mode="standard",
        max_labels=5000,
    ),
    "StackingClassifier": ModelSpec(
        make=lambda: ensemble.StackingClassifier(classifier_pair(), linear_model.LogisticRegression()), mode="standard"
    ),
    "SuccessiveHalvingClassifier": ModelSpec(
        make=lambda: model_selection.SuccessiveHalvingClassifier(classifier_pair(), metrics.Accuracy(), budget=500),
    ),
    "VotingClassifier": ModelSpec(make=lambda: ensemble.VotingClassifier(classifier_pair()), hard_predictions=True),
    **{
        cls.__name__: ModelSpec(make=partial(cls, model=small_classifier(), n_models=5, seed=SEED), max_labels=5000)
        for cls in (
            ensemble.AdaBoostClassifier,
            ensemble.ADWINBaggingClassifier,
            ensemble.ADWINBoostingClassifier,
            ensemble.BaggingClassifier,
            ensemble.BOLEClassifier,
            ensemble.LeveragingBaggingClassifier,
        )
    },
    **{
        cls.__name__: ModelSpec(make=partial(factor_model, cls=cls), compact=True)
        for cls in (facto.FMClassifier, facto.FFMClassifier, facto.FwFMClassifier, facto.HOFMClassifier)
    },
}


def roster(*, task_name: str) -> dict[str, ModelSpec]:
    return REGRESSORS if task_name == REGRESSION else CLASSIFIERS


def make_model(*, task_name: str, name: str, mode: str | None = None, residual: bool | None = None) -> Any:
    if name == "Persistence":
        return Persistence()
    if name == "ConditionalVisibility":
        return ConditionalVisibility()
    spec = roster(task_name=task_name)[name]
    mode = mode or spec.mode
    estimator = spec.make()
    if mode == "standard":
        estimator = preprocessing.StandardScaler() | estimator
    if task_name == REGRESSION:
        return WeatherRegressor(
            model=estimator,
            columns=(
                *WAVE_FIELDS.values(),
                "wind_sin",
                "wind_cos",
                "waves_sin",
                "waves_cos",
                *lag_feature_names(lags=WAVE_LAGS),
            ),
            station_keys=BUOYS,
            mode=mode,
            compact=spec.compact,
            residual=spec.residual if residual is None else residual,
            multi_target=spec.multi_target,
            max_labels=spec.max_labels,
        )
    return WeatherClassifier(
        model=estimator,
        columns=(
            *METAR_FIELDS.values(),
            "wind_sin",
            "wind_cos",
            "dewpoint_spread_c",
            *lag_feature_names(lags=AIRPORT_LAGS),
        ),
        station_keys=AIRPORTS,
        mode=mode,
        compact=spec.compact,
        hard_predictions=spec.hard_predictions,
        max_labels=spec.max_labels,
    )


def names(*, task_name: str) -> tuple[str, ...]:
    baseline = "Persistence" if task_name == REGRESSION else "ConditionalVisibility"
    return (baseline, *sorted(roster(task_name=task_name)))
