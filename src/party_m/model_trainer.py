"""Entrenamiento supervisado sin fuga temporal: solo usa variables disponibles al pedir.

Diseño orientado a objetos: `BaseModelTask` define el procedimiento común (plantilla) y cada
subclase aporta lo que cambia según el tipo de problema: los modelos candidatos y cómo se miden.
Agregar un modelo nuevo es añadir una entrada en `candidates()`, sin tocar el resto del flujo.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .model_evaluator import ModelEvaluator
from .preprocessing import TARGET_CLASS, TARGET_REGRESSION, ModelingDataset, ModelingDatasetBuilder


@dataclass
class TaskResult:
    """Resultado comparable de una tarea de modelado."""

    task: str
    status: str
    metrics: pd.DataFrame                      # una fila por modelo, medido en el conjunto de prueba
    best_model: Optional[str] = None
    cross_validation: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions: dict[str, np.ndarray] = field(default_factory=dict)   # predicción en prueba por modelo
    pipelines: dict[str, Pipeline] = field(default_factory=dict)       # modelos ya entrenados
    extras: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "task": self.task,
            "status": self.status,
            "best_model": self.best_model,
            "metrics": self.metrics.round(4).to_dict(orient="records"),
            "cross_validation": self.cross_validation.round(4).to_dict(orient="records"),
            "notes": self.notes,
        }


class BaseModelTask(ABC):
    """Procedimiento común de una tarea supervisada: preparar, validar, entrenar y medir."""

    task_name = "base"
    target = ""
    min_rows = 200

    def __init__(self, random_state: int = 42, cv_splits: int = 4, evaluator: Optional[ModelEvaluator] = None):
        self.random_state = random_state
        self.cv_splits = cv_splits
        self.evaluator = evaluator or ModelEvaluator()

    @abstractmethod
    def candidates(self) -> dict[str, Any]:
        """Modelos a comparar. El primero siempre es la línea base sin aprendizaje."""

    @abstractmethod
    def _predict(self, pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
        """Devuelve la predicción en la forma que requiere la tarea (probabilidad o valor)."""

    @abstractmethod
    def _cv_scores(self, y_true, prediction) -> dict[str, float]:
        """Métricas que se promedian en la validación cruzada temporal."""

    def _pipeline(self, dataset: ModelingDataset, estimator) -> Pipeline:
        # El preprocesador va dentro del Pipeline: así se ajusta solo con los datos de entrenamiento
        # de cada partición y la prueba nunca influye en medias, escalas ni categorías.
        preprocessor = ModelingDatasetBuilder.make_preprocessor(dataset.numeric_features, dataset.categorical_features)
        return Pipeline([("preprocesar", preprocessor), ("modelo", clone(estimator))])

    def cross_validate(self, dataset: ModelingDataset) -> pd.DataFrame:
        """Validación cruzada que respeta el tiempo: siempre se entrena con el pasado y se valida con lo que sigue."""
        features, target = dataset.train[dataset.features], dataset.train[self.target]
        splitter = TimeSeriesSplit(n_splits=self.cv_splits)
        rows = []
        for name, estimator in self.candidates().items():
            fold_scores = []
            for train_index, valid_index in splitter.split(features):
                pipeline = self._pipeline(dataset, estimator)
                pipeline.fit(features.iloc[train_index], target.iloc[train_index])
                fold_scores.append(self._cv_scores(target.iloc[valid_index], self._predict(pipeline, features.iloc[valid_index])))
            scores = pd.DataFrame(fold_scores)
            row = {"modelo": name, "particiones": len(scores)}
            for column in scores:
                row[f"{column}_media"] = scores[column].mean()
                row[f"{column}_desv"] = scores[column].std(ddof=0)
            rows.append(row)
        return pd.DataFrame(rows)

    def run(self, dataset: ModelingDataset) -> TaskResult:
        if len(dataset.train) < self.min_rows or len(dataset.test) < 20:
            return TaskResult(self.task_name, "SKIPPED", pd.DataFrame(), notes=["No hay suficientes filas para una partición temporal."])
        return self._run(dataset)

    @abstractmethod
    def _run(self, dataset: ModelingDataset) -> TaskResult:
        """Entrenamiento final y medición en el conjunto de prueba."""


class ClassificationTask(BaseModelTask):
    """¿La línea llegará incompleta? Es la pregunta natural porque casi todas las líneas llegan completas o no llegan."""

    task_name = "clasificacion_linea_incompleta"
    target = TARGET_CLASS

    def candidates(self) -> dict[str, Any]:
        return {
            # Línea base: a todas las líneas les asigna el mismo riesgo (la frecuencia histórica).
            "linea_base": DummyClassifier(strategy="prior"),
            # Modelo lineal: sencillo y fácil de explicar; sirve de piso para los no lineales.
            "regresion_logistica": LogisticRegression(max_iter=1000, class_weight="balanced"),
            # Bosque aleatorio: captura combinaciones (producto que falla en cierta región, etc.).
            "bosque_aleatorio": RandomForestClassifier(
                n_estimators=150, min_samples_leaf=20, max_features="sqrt", class_weight="balanced",
                n_jobs=-1, random_state=self.random_state,
            ),
            # Gradient boosting por histogramas: corrige errores de forma secuencial.
            "gradient_boosting": HistGradientBoostingClassifier(
                max_depth=6, learning_rate=0.08, max_iter=200, class_weight="balanced", random_state=self.random_state,
            ),
        }

    def _predict(self, pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
        return pipeline.predict_proba(features)[:, 1]

    def _cv_scores(self, y_true, prediction) -> dict[str, float]:
        metrics = self.evaluator.evaluate_classification(y_true, prediction, 0.5)
        return {"f1": metrics["f1"], "roc_auc": metrics["roc_auc"], "precision_promedio": metrics["precision_promedio"]}

    def _run(self, dataset: ModelingDataset) -> TaskResult:
        train, test = dataset.train, dataset.test
        features = dataset.features
        cv = self.cross_validate(dataset)

        # Validación interna: el último 20 % del entrenamiento sirve para escoger el umbral de alerta.
        # Escogerlo con la prueba sería hacer trampa, porque la prueba simula el futuro.
        split = int(len(train) * 0.8)
        fit_part, valid_part = train.iloc[:split], train.iloc[split:]

        rows, predictions, pipelines = [], {}, {}
        for name, estimator in self.candidates().items():
            threshold_model = self._pipeline(dataset, estimator).fit(fit_part[features], fit_part[self.target])
            valid_probability = self._predict(threshold_model, valid_part[features])
            threshold = self.evaluator.best_f1_threshold(valid_part[self.target], valid_probability)
            validation = self.evaluator.evaluate_classification(valid_part[self.target], valid_probability, threshold)

            pipeline = self._pipeline(dataset, estimator).fit(train[features], train[self.target])
            probability = self._predict(pipeline, test[features])
            tuned = self.evaluator.evaluate_classification(test[self.target], probability, threshold)
            default = self.evaluator.evaluate_classification(test[self.target], probability, 0.5)
            # Brecha de generalización: el mismo modelo medido en lo que ya vio (entrenamiento),
            # en la validación interna y en la prueba. Una caída grande entre el primero y los otros
            # dos indica que memorizó en lugar de aprender.
            fitted = self.evaluator.evaluate_classification(train[self.target], self._predict(pipeline, train[features]), threshold)
            rows.append({
                "modelo": name, **tuned,
                "f1_umbral_0.5": default["f1"], "recall_umbral_0.5": default["recall"], "precision_umbral_0.5": default["precision"],
                "roc_auc_entrenamiento": fitted["roc_auc"], "f1_entrenamiento": fitted["f1"],
                "roc_auc_validacion": validation["roc_auc"], "f1_validacion": validation["f1"],
            })
            predictions[name], pipelines[name] = probability, pipeline

        metrics = pd.DataFrame(rows)
        # El mejor modelo se elige con la validación cruzada (pasado), no con la prueba.
        learned = cv[cv["modelo"] != "linea_base"]
        best = str(learned.loc[learned["precision_promedio_media"].idxmax(), "modelo"])
        best_threshold = float(metrics.loc[metrics["modelo"] == best, "umbral"].iloc[0])

        # Importancia por permutación: cuánto empeora el modelo si se revuelve una variable.
        sample = test.sample(min(len(test), 6000), random_state=self.random_state)
        importance = permutation_importance(
            pipelines[best], sample[features], sample[self.target], scoring="average_precision",
            n_repeats=5, random_state=self.random_state, n_jobs=-1,
        )
        importance_frame = (
            pd.DataFrame({"variable": features, "importancia": importance.importances_mean, "desviacion": importance.importances_std})
            .sort_values("importancia", ascending=False)
            .reset_index(drop=True)
        )
        return TaskResult(
            task=self.task_name,
            status="OK",
            metrics=metrics,
            best_model=best,
            cross_validation=cv,
            predictions=predictions,
            pipelines=pipelines,
            extras={
                "threshold": best_threshold,
                "threshold_table": self.evaluator.threshold_table(test[self.target], predictions[best]),
                "importance": importance_frame,
                "y_test": test[self.target].to_numpy(),
            },
            notes=[
                "Clase positiva = línea incompleta (recibió menos de lo solicitado).",
                "Umbral de alerta elegido en validación interna (último 20 % del entrenamiento) maximizando F1.",
                "Mejor modelo elegido por precisión promedio en validación cruzada temporal.",
            ],
        )


class RegressionTask(BaseModelTask):
    """Enfoque alterno heredado del Avance 2: estimar el porcentaje recibido de cada línea."""

    task_name = "regresion_fill_rate"
    target = TARGET_REGRESSION

    def candidates(self) -> dict[str, Any]:
        return {
            "linea_base_mediana": DummyRegressor(strategy="median"),
            "ridge": Ridge(alpha=1.0),
            "gradient_boosting": HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=200, random_state=self.random_state),
        }

    def _predict(self, pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
        # Un porcentaje recibido no puede salir de 0 a 1.
        return np.clip(pipeline.predict(features), 0.0, 1.0)

    def _cv_scores(self, y_true, prediction) -> dict[str, float]:
        return self.evaluator.evaluate_regression(y_true, prediction)

    def _run(self, dataset: ModelingDataset) -> TaskResult:
        train, test = dataset.train, dataset.test
        features = dataset.features
        cv = self.cross_validate(dataset)
        rows, predictions, pipelines = [], {}, {}
        for name, estimator in self.candidates().items():
            pipeline = self._pipeline(dataset, estimator).fit(train[features], train[self.target])
            prediction = self._predict(pipeline, test[features])
            metrics = self.evaluator.evaluate_regression(test[self.target], prediction)
            # Para comparar enfoques: ¿qué tan bien ordena el riesgo si usamos 1 - predicción como alerta?
            ranking = self.evaluator.evaluate_classification(test[TARGET_CLASS], 1 - prediction, 0.5)
            fitted = self.evaluator.evaluate_regression(train[self.target], self._predict(pipeline, train[features]))
            rows.append({"modelo": name, **metrics, "roc_auc_como_alerta": ranking["roc_auc"],
                         "rmse_entrenamiento": fitted["rmse"], "r2_entrenamiento": fitted["r2"]})
            predictions[name], pipelines[name] = prediction, pipeline
        learned = cv[cv["modelo"] != "linea_base_mediana"]
        best = str(learned.loc[learned["rmse_media"].idxmin(), "modelo"])
        return TaskResult(
            task=self.task_name,
            status="OK",
            metrics=pd.DataFrame(rows),
            best_model=best,
            cross_validation=cv,
            predictions=predictions,
            pipelines=pipelines,
            extras={"y_test": test[self.target].to_numpy()},
            notes=["Objetivo = fill rate acotado a [0, 1]. Mejor modelo elegido por RMSE en validación cruzada temporal."],
        )


class ModelTrainer:
    """Fachada: el orquestador pide tareas por nombre sin conocer sus detalles."""

    def __init__(self, random_state: int = 42, cv_splits: int = 4):
        self.random_state = random_state
        self.cv_splits = cv_splits
        self.evaluator = ModelEvaluator()

    def train_classification(self, dataset: ModelingDataset) -> TaskResult:
        return ClassificationTask(self.random_state, self.cv_splits, self.evaluator).run(dataset)

    def train_regression(self, dataset: ModelingDataset) -> TaskResult:
        return RegressionTask(self.random_state, self.cv_splits, self.evaluator).run(dataset)
