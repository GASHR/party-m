"""Métricas de evaluación separadas de la lógica de entrenamiento.

Cada tipo de problema tiene su método para que todos los modelos de una misma tarea se midan
con el mismo contrato y los resultados sean comparables.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)


class ModelEvaluator:
    """Calcula métricas reproducibles para comparar predicciones y línea base."""

    # ------------------------------------------------------------------ regresión
    def evaluate(self, y_true, prediction) -> dict[str, float]:
        return {
            "mae": float(mean_absolute_error(y_true, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
            "r2": float(r2_score(y_true, prediction)),
        }

    def evaluate_regression(self, y_true, prediction) -> dict[str, float]:
        """Alias explícito de `evaluate` para leerlo junto a los otros tipos de problema."""
        return self.evaluate(y_true, prediction)

    # ------------------------------------------------------------------ clasificación
    def evaluate_classification(self, y_true, probability, threshold: float = 0.5) -> dict[str, float]:
        """Métricas de una alerta binaria: 1 = la línea no llegará completa.

        `probability` es el riesgo estimado; `threshold` es el punto a partir del cual se alerta.
        ROC-AUC y precisión promedio no dependen del umbral: miden qué tan bien ordena el modelo.
        """
        y_true = np.asarray(y_true).astype(int)
        probability = np.asarray(probability, dtype=float)
        predicted = (probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
        has_both_classes = len(np.unique(y_true)) == 2
        return {
            "umbral": float(threshold),
            "exactitud": float(accuracy_score(y_true, predicted)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, probability)) if has_both_classes else float("nan"),
            "precision_promedio": float(average_precision_score(y_true, probability)) if has_both_classes else float("nan"),
            "vn": int(tn), "fp": int(fp), "fn": int(fn), "vp": int(tp),
        }

    def threshold_table(self, y_true, probability, thresholds=None) -> pd.DataFrame:
        """Recorre umbrales para mostrar el intercambio entre alertas emitidas y fallas detectadas."""
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2) if thresholds is None else thresholds
        rows = []
        for threshold in thresholds:
            metrics = self.evaluate_classification(y_true, probability, float(threshold))
            alerts = metrics["vp"] + metrics["fp"]
            rows.append({
                "umbral": float(threshold),
                "alertas": alerts,
                "pct_lineas_alertadas": alerts / max(len(np.asarray(y_true)), 1),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })
        return pd.DataFrame(rows)

    def best_f1_threshold(self, y_true, probability) -> float:
        """Umbral que maximiza F1. Se calcula en validación, nunca en la prueba final."""
        table = self.threshold_table(y_true, probability, np.round(np.arange(0.05, 0.96, 0.01), 2))
        return float(table.loc[table["f1"].idxmax(), "umbral"])

    # ------------------------------------------------------------------ agrupamiento
    def evaluate_clustering(self, matrix, labels) -> dict[str, float]:
        """Calidad de una segmentación sin etiquetas: cohesión interna contra separación entre grupos."""
        labels = np.asarray(labels)
        if len(np.unique(labels)) < 2:
            return {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
        return {
            "silhouette": float(silhouette_score(matrix, labels)),
            "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
        }
