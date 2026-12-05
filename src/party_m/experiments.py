"""Pruebas con distintos datos y parámetros para saber qué tan estable es el resultado.

Todas las pruebas se miden en la validación interna (último 20 % del entrenamiento), nunca en el
conjunto de prueba: así el número final del reporte no queda contaminado por haber probado variantes.
"""

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline

from .model_evaluator import ModelEvaluator
from .preprocessing import TARGET_CLASS, ModelingDatasetBuilder


@dataclass
class Experiment:
    grupo: str
    nombre: str
    estimator: Any
    history_lag_days: int = 7
    use_history: bool = True
    channel: Optional[str] = None   # None = todos los canales
    # RETRO DE LA PROFESORA: permite repetir el entrenamiento sin los pedidos cerrados sin ninguna entrega.
    exclude_undelivered_orders: bool = False


class ExperimentRunner:
    def __init__(self, history_window_days: int = 30, test_fraction: float = 0.2, random_state: int = 42):
        self.history_window_days = history_window_days
        self.test_fraction = test_fraction
        self.random_state = random_state
        self.evaluator = ModelEvaluator()

    def _forest(self, **changes) -> RandomForestClassifier:
        params = {"n_estimators": 150, "min_samples_leaf": 20, "max_features": "sqrt", "class_weight": "balanced", "n_jobs": -1, "random_state": self.random_state}
        params.update(changes)
        return RandomForestClassifier(**params)

    def _boosting(self, **changes) -> HistGradientBoostingClassifier:
        params = {"max_depth": 6, "learning_rate": 0.08, "max_iter": 200, "class_weight": "balanced", "random_state": self.random_state}
        params.update(changes)
        return HistGradientBoostingClassifier(**params)

    def plan(self) -> list[Experiment]:
        return [
            # A) ¿Cuánto aporta el historial? Mismo modelo con y sin esas variables.
            Experiment("variables", "solo datos del pedido (sin historial)", self._forest(), use_history=False),
            Experiment("variables", "con historial (configuración final)", self._forest()),
            # B) ¿Cuántos días hay que esperar para usar un pedido como historial?
            Experiment("rezago_historial", "rezago de 3 días", self._forest(), history_lag_days=3),
            Experiment("rezago_historial", "rezago de 14 días", self._forest(), history_lag_days=14),
            # C) Hiperparámetros del bosque aleatorio.
            Experiment("bosque_aleatorio", "hojas de 5 líneas (más flexible)", self._forest(min_samples_leaf=5)),
            Experiment("bosque_aleatorio", "hojas de 50 líneas (más rígido)", self._forest(min_samples_leaf=50)),
            Experiment("bosque_aleatorio", "300 árboles", self._forest(n_estimators=300)),
            # D) Hiperparámetros del gradient boosting.
            Experiment("gradient_boosting", "profundidad 3, tasa 0.05", self._boosting(max_depth=3, learning_rate=0.05)),
            Experiment("gradient_boosting", "profundidad 6, tasa 0.08", self._boosting()),
            Experiment("gradient_boosting", "profundidad 10, tasa 0.15", self._boosting(max_depth=10, learning_rate=0.15)),
            # E) Distintos datos: ¿el modelo funciona igual en cada canal por separado?
            Experiment("datos", "solo canal CEDIS", self._forest(), channel="CEDIS"),
            Experiment("datos", "solo canal CERVECERIA", self._forest(), channel="CERVECERIA"),
            # F) RETRO DE LA PROFESORA: ¿cambia el resultado si los pedidos cerrados sin ninguna entrega no se
            #    cuentan como incumplimiento observado? Por qué se prueba: ella pidió no mezclar todos
            #    los casos; esta prueba mide cuánto pesa esa mezcla (ROC-AUC 0.722 con ellos, 0.758 sin ellos).
            Experiment("etiqueta", "sin pedidos cerrados sin entrega", self._forest(), exclude_undelivered_orders=True),
        ]

    def run(self, order_lines: pd.DataFrame, tiendas: pd.DataFrame, productos: pd.DataFrame) -> pd.DataFrame:
        rows, cache = [], {}
        for experiment in self.plan():
            key = (experiment.history_lag_days, experiment.use_history, experiment.channel, experiment.exclude_undelivered_orders)
            if key not in cache:
                lines = order_lines if experiment.channel is None else order_lines[order_lines["id_canal"] == experiment.channel]
                if experiment.exclude_undelivered_orders and "pedido_sin_entrega" in lines:
                    lines = lines[~lines["pedido_sin_entrega"]]
                builder = ModelingDatasetBuilder(experiment.history_lag_days, self.history_window_days, self.test_fraction, experiment.use_history)
                cache[key] = builder.build(lines, tiendas, productos)
            dataset = cache[key]
            split = int(len(dataset.train) * 0.8)
            fit_part, valid_part = dataset.train.iloc[:split], dataset.train.iloc[split:]
            pipeline = Pipeline([
                ("preprocesar", ModelingDatasetBuilder.make_preprocessor(dataset.numeric_features, dataset.categorical_features)),
                ("modelo", experiment.estimator),
            ]).fit(fit_part[dataset.features], fit_part[TARGET_CLASS])
            probability = pipeline.predict_proba(valid_part[dataset.features])[:, 1]
            metrics = self.evaluator.evaluate_classification(valid_part[TARGET_CLASS], probability, 0.5)
            rows.append({
                "grupo": experiment.grupo,
                "configuracion": experiment.nombre,
                "filas_entrenamiento": len(fit_part),
                "filas_validacion": len(valid_part),
                "tasa_incompletas_validacion": float(valid_part[TARGET_CLASS].mean()),
                "roc_auc": metrics["roc_auc"],
                "precision_promedio": metrics["precision_promedio"],
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
            })
        return pd.DataFrame(rows)
