"""Gráficas de desempeño de los modelos, cada una con su lectura para negocio."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from .figures import ACCENT, MODEL_PALETTE, NEUTRAL, PRIMARY, RISK, SECONDARY, FigureRecord, apply_style, pct, plt, save_figure, sns
from .model_trainer import TaskResult
from .segmentation import SegmentationResult

# Nombres legibles para ejes y leyendas.
MODEL_LABELS = {
    "linea_base": "Línea base",
    "regresion_logistica": "Regresión logística",
    "bosque_aleatorio": "Bosque aleatorio",
    "gradient_boosting": "Gradient boosting",
    "linea_base_mediana": "Línea base (mediana)",
    "ridge": "Ridge",
}
VARIABLE_LABELS = {
    "hist_tienda_producto_tasa": "Historial tienda-producto (tasa)",
    "hist_tienda_producto_lineas": "Historial tienda-producto (líneas)",
    "hist_producto_tasa": "Historial del producto (tasa)",
    "hist_producto_lineas": "Historial del producto (líneas)",
    "rec_producto_tasa": "Producto, últimos 30 días (tasa)",
    "hist_region_producto_tasa": "Historial producto en la región (tasa)",
    "hist_region_producto_lineas": "Historial producto en la región (líneas)",
    "rec_region_producto_tasa": "Producto en la región, últimos 30 días",
    "hist_tienda_tasa": "Historial de la tienda (tasa)",
    "hist_tienda_lineas": "Historial de la tienda (líneas)",
    "rec_tienda_tasa": "Tienda, últimos 30 días (tasa)",
    "hist_canal_tasa": "Historial del canal (tasa)",
    "hist_canal_lineas": "Historial del canal (líneas)",
    "log_cantidad": "Cantidad solicitada (log)",
    "log_precio": "Precio unitario (log)",
    "log_importe_linea": "Importe de la línea (log)",
    "lineas_en_pedido": "Líneas en el pedido",
    "log_unidades_pedido": "Unidades del pedido (log)",
    "participacion_linea": "Peso de la línea en el pedido",
    "mes_pedido": "Mes del pedido",
    "dia_semana_pedido": "Día de la semana",
    "hora_pedido": "Hora del pedido",
    "antiguedad_tienda_dias": "Antigüedad de la tienda (días)",
    "cantidad_atipica": "Cantidad atípica",
    "id_canal": "Canal",
    "aux_categoria_linea": "Categoría de la línea",
    "aux_unidad_captura": "Unidad de captura",
    "region": "Región",
    "subcategoria": "Subcategoría",
    "tipo_envase": "Tipo de envase",
}


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


class ModelVisualizer:
    """Convierte resultados de modelos en figuras interpretables."""

    def __init__(self, figures_dir: str | Path):
        self.figures_dir = Path(figures_dir)
        apply_style()

    # ------------------------------------------------------------------ clasificación
    def classification_comparison(self, result: TaskResult) -> FigureRecord:
        metrics = result.metrics.copy()
        metrics["modelo_legible"] = metrics["modelo"].map(label)
        long = metrics.melt(id_vars="modelo_legible", value_vars=["precision", "recall", "f1", "roc_auc"], var_name="metrica", value_name="valor")
        long["metrica"] = long["metrica"].map({"precision": "Precisión", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"})
        fig, ax = plt.subplots(figsize=(10, 5.5))
        sns.barplot(data=long, x="metrica", y="valor", hue="modelo_legible", ax=ax, palette=MODEL_PALETTE[: metrics["modelo"].nunique()])
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax.set_title("Comparación de modelos de clasificación en el conjunto de prueba")
        ax.set_xlabel("Métrica (clase positiva: línea incompleta)")
        ax.set_ylabel("Valor de la métrica")
        ax.set_ylim(0, 1.1)
        ax.legend(title="Modelo", loc="upper right", ncol=2)
        best = metrics.set_index("modelo").loc[result.best_model]
        base = metrics.set_index("modelo").loc["linea_base"]
        return save_figure(
            fig, self.figures_dir, "comparacion_modelos_clasificacion.png", "Comparación de modelos de clasificación en el conjunto de prueba",
            f"{label(result.best_model)} obtiene el mejor equilibrio: F1 de {best['f1']:.2f} y ROC-AUC de {best['roc_auc']:.2f}, contra "
            f"F1 de {base['f1']:.2f} y ROC-AUC de {base['roc_auc']:.2f} de la línea base, que equivale a alertar todas las líneas. "
            "La línea base tiene recall perfecto solo porque alerta todo; su precisión es la frecuencia natural del problema. "
            "Los tres modelos entrenados ordenan mejor el riesgo, y la ventaja del bosque aleatorio sobre la regresión logística es moderada.",
            group="modelos",
        )

    def confusion_matrix(self, result: TaskResult) -> FigureRecord:
        row = result.metrics.set_index("modelo").loc[result.best_model]
        matrix = np.array([[row["vn"], row["fp"]], [row["fn"], row["vp"]]], dtype=float)
        annotations = np.array([[f"{value:,.0f}\n({value / matrix.sum():.1%})" for value in line] for line in matrix])
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        sns.heatmap(matrix, annot=annotations, fmt="", cmap="Greens", cbar=False, ax=ax, linewidths=1, annot_kws={"fontsize": 12})
        ax.set_title(f"Matriz de confusión — {label(result.best_model)} (umbral {row['umbral']:.2f})")
        ax.set_xlabel("Predicción del modelo")
        ax.set_ylabel("Resultado real")
        ax.set_xticklabels(["Completa", "Incompleta (alerta)"])
        ax.set_yticklabels(["Completa", "Incompleta"], rotation=90, va="center")
        return save_figure(
            fig, self.figures_dir, "matriz_confusion.png", f"Matriz de confusión del modelo {label(result.best_model)}",
            f"De {int(row['vp'] + row['fn']):,} líneas que realmente llegaron incompletas, el modelo anticipó {int(row['vp']):,} "
            f"(recall de {pct(row['recall'])}) y dejó pasar {int(row['fn']):,}. A cambio emitió {int(row['fp']):,} alertas sobre líneas que sí "
            f"llegaron completas: de cada 10 alertas, cerca de {row['precision'] * 10:.0f} son fallas reales (precisión de {pct(row['precision'])}). "
            "La exactitud global no es la métrica adecuada aquí, porque predecir siempre «completa» acertaría en 8 de cada 10 líneas sin detectar ninguna falla.",
            group="modelos",
        )

    def roc_pr_curves(self, result: TaskResult) -> FigureRecord:
        y_true = result.extras["y_test"]
        prevalence = float(np.mean(y_true))
        fig, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(12, 5))
        for color, (name, probability) in zip(MODEL_PALETTE, result.predictions.items()):
            auc = result.metrics.set_index("modelo").loc[name]
            false_positive, true_positive, _ = roc_curve(y_true, probability)
            roc_axis.plot(false_positive, true_positive, color=color, linewidth=2, label=f"{label(name)} (AUC {auc['roc_auc']:.2f})")
            precision, recall, _ = precision_recall_curve(y_true, probability)
            pr_axis.plot(recall, precision, color=color, linewidth=2, label=f"{label(name)} (AP {auc['precision_promedio']:.2f})")
        roc_axis.plot([0, 1], [0, 1], linestyle=":", color="black", linewidth=1)
        roc_axis.set_title("Curva ROC")
        roc_axis.set_xlabel("Tasa de falsos positivos")
        roc_axis.set_ylabel("Tasa de verdaderos positivos (recall)")
        roc_axis.legend(loc="lower right", fontsize=8)
        pr_axis.axhline(prevalence, linestyle=":", color="black", linewidth=1)
        pr_axis.set_title("Curva precisión-recall")
        pr_axis.set_xlabel("Recall (fallas detectadas)")
        pr_axis.set_ylabel("Precisión (alertas correctas)")
        pr_axis.set_ylim(0, 1.02)
        pr_axis.legend(loc="upper right", fontsize=8)
        fig.suptitle("Capacidad de los modelos para ordenar el riesgo", fontweight="bold")
        best = result.metrics.set_index("modelo").loc[result.best_model]
        return save_figure(
            fig, self.figures_dir, "curvas_roc_pr.png", "Curvas ROC y precisión-recall de los modelos",
            f"Todas las curvas entrenadas quedan por encima de la diagonal del azar. {label(result.best_model)} alcanza ROC-AUC de "
            f"{best['roc_auc']:.2f} y precisión promedio de {best['precision_promedio']:.2f}, el doble de la frecuencia natural de fallas "
            f"({prevalence:.2f}, línea punteada). En la curva precisión-recall se ve que las alertas más seguras del modelo son muy confiables, "
            "pero la precisión cae conforme se intenta detectar más fallas: el modelo sirve para priorizar, no para detectar todo.",
            group="modelos",
        )

    def threshold_tradeoff(self, result: TaskResult) -> FigureRecord:
        table = result.extras["threshold_table"]
        threshold = result.extras["threshold"]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(table["umbral"], table["precision"], color=PRIMARY, marker="o", label="Precisión")
        ax.plot(table["umbral"], table["recall"], color=SECONDARY, marker="o", label="Recall")
        ax.plot(table["umbral"], table["f1"], color=ACCENT, marker="o", label="F1")
        ax.plot(table["umbral"], table["pct_lineas_alertadas"], color=NEUTRAL, linestyle="--", label="Líneas alertadas")
        ax.axvline(threshold, color=RISK, linestyle=":", linewidth=2, label=f"Umbral elegido ({threshold:.2f})")
        ax.set_title(f"Efecto del umbral de alerta — {label(result.best_model)}")
        ax.set_xlabel("Umbral de probabilidad para emitir una alerta")
        ax.set_ylabel("Proporción")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.legend(loc="center right")
        strict = table.iloc[(table["umbral"] - 0.70).abs().argmin()]
        chosen = result.metrics.set_index("modelo").loc[result.best_model]
        alerted_share = (chosen["vp"] + chosen["fp"]) / (chosen["vp"] + chosen["fp"] + chosen["vn"] + chosen["fn"])
        return save_figure(
            fig, self.figures_dir, "umbral_alerta.png", "Efecto del umbral de alerta sobre precisión, recall y carga de trabajo",
            f"El umbral es una decisión de negocio, no técnica. Con el umbral elegido ({threshold:.2f}) se alerta {pct(alerted_share)} "
            f"de las líneas y se detecta {pct(chosen['recall'])} de las fallas. Si el equipo solo puede revisar pocas líneas, un umbral de "
            f"{strict['umbral']:.2f} reduce las alertas a {pct(strict['pct_lineas_alertadas'])} de las líneas con precisión de {pct(strict['precision'])}, "
            f"aunque solo cubre {pct(strict['recall'])} de las fallas.",
            group="modelos",
        )

    def feature_importance(self, result: TaskResult, top: int = 12) -> FigureRecord:
        importance = result.extras["importance"].head(top).copy()
        importance["variable_legible"] = importance["variable"].map(lambda name: VARIABLE_LABELS.get(name, name))
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.barh(importance["variable_legible"][::-1], importance["importancia"][::-1], xerr=importance["desviacion"][::-1], color=PRIMARY, ecolor=NEUTRAL)
        ax.set_title(f"Variables que más aportan — {label(result.best_model)}")
        ax.set_xlabel("Pérdida de precisión promedio al revolver la variable (importancia por permutación)")
        ax.set_ylabel("Variable")
        names = importance["variable_legible"].tolist()
        history_share = importance.loc[importance["variable"].str.startswith(("hist_", "rec_")), "importancia"].sum() / max(importance["importancia"].sum(), 1e-9)
        return save_figure(
            fig, self.figures_dir, "importancia_variables.png", "Variables con mayor aporte al modelo de clasificación",
            f"Las tres variables más importantes son {names[0]}, {names[1]} y {names[2]}. Las variables de historial concentran "
            f"{pct(history_share, 0)} de la importancia de este grupo: lo que mejor anticipa una falla es que ese producto ya haya fallado "
            "antes, sobre todo en la misma tienda o región y en las últimas semanas. El tamaño, el precio y la fecha del pedido aportan poco. "
            "La importancia indica asociación útil para predecir, no la causa de la falla.",
            group="modelos",
        )

    # ------------------------------------------------------------------ regresión
    def regression_diagnostics(self, result: TaskResult) -> FigureRecord:
        y_true = result.extras["y_test"]
        prediction = result.predictions[result.best_model]
        outcome = np.where(y_true >= 1, "Llegó completa", np.where(y_true <= 0, "No llegó", "Llegó parcial"))
        frame = pd.DataFrame({"prediccion": prediction, "Resultado real": outcome})
        fig, (hist_axis, bar_axis) = plt.subplots(1, 2, figsize=(12, 5))
        sns.histplot(data=frame[frame["Resultado real"] != "Llegó parcial"], x="prediccion", hue="Resultado real", bins=30, stat="density", common_norm=False,
                     palette={"Llegó completa": PRIMARY, "No llegó": RISK}, ax=hist_axis, alpha=0.5)
        hist_axis.set_title(f"Predicción de {label(result.best_model)} según el resultado real")
        hist_axis.set_xlabel("Fill rate predicho")
        hist_axis.set_ylabel("Densidad de líneas")
        hist_axis.xaxis.set_major_formatter(PercentFormatter(1.0))
        metrics = result.metrics.copy()
        metrics["modelo_legible"] = metrics["modelo"].map(label)
        long = metrics.melt(id_vars="modelo_legible", value_vars=["mae", "rmse", "r2"], var_name="metrica", value_name="valor")
        long["metrica"] = long["metrica"].str.upper().replace({"R2": "R²"})
        sns.barplot(data=long, x="metrica", y="valor", hue="modelo_legible", ax=bar_axis, palette=MODEL_PALETTE[: metrics["modelo"].nunique()])
        for container in bar_axis.containers:
            bar_axis.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        bar_axis.axhline(0, color="black", linewidth=0.8)
        bar_axis.set_title("Métricas de regresión en prueba")
        bar_axis.set_xlabel("Métrica")
        bar_axis.set_ylabel("Valor")
        bar_axis.legend(title="Modelo", fontsize=8)
        best = metrics.set_index("modelo").loc[result.best_model]
        base = metrics.set_index("modelo").iloc[0]
        return save_figure(
            fig, self.figures_dir, "regresion_diagnostico.png", "Diagnóstico del enfoque de regresión sobre el fill rate",
            f"El mejor regresor ({label(result.best_model)}) alcanza R² de {best['r2']:.2f} y RMSE de {best['rmse']:.2f}: explica muy poca "
            f"variación. Además su MAE ({best['mae']:.2f}) es peor que el de la línea base ({base['mae']:.2f}), porque la mediana (100 %) acierta "
            "exacto en la mayoría de las líneas. Las predicciones de líneas que llegaron y que no llegaron se traslapan ampliamente. "
            "Esto confirma que estimar un porcentaje no es el planteamiento adecuado para un resultado de todo o nada.",
            group="modelos",
        )

    # ------------------------------------------------------------------ segmentación
    def cluster_selection(self, result: SegmentationResult) -> FigureRecord:
        table = result.k_selection
        fig, (silhouette_axis, inertia_axis) = plt.subplots(1, 2, figsize=(12, 4.8))
        silhouette_axis.plot(table["k"], table["silhouette"], color=PRIMARY, marker="o", linewidth=2)
        silhouette_axis.axvline(result.best_k, color=RISK, linestyle=":", linewidth=2, label=f"k elegido = {result.best_k}")
        silhouette_axis.set_title("Coeficiente silhouette por número de grupos")
        silhouette_axis.set_xlabel("Número de grupos (k)")
        silhouette_axis.set_ylabel("Silhouette (más alto es mejor)")
        silhouette_axis.legend()
        inertia_axis.plot(table["k"], table["inercia"], color=SECONDARY, marker="o", linewidth=2)
        inertia_axis.set_title("Método del codo (inercia)")
        inertia_axis.set_xlabel("Número de grupos (k)")
        inertia_axis.set_ylabel("Inercia (suma de distancias al centro)")
        fig.suptitle("Selección del número de segmentos de tiendas", fontweight="bold")
        best = table.set_index("k").loc[result.best_k]
        comparison = result.comparison.set_index("enfoque")["silhouette"]
        return save_figure(
            fig, self.figures_dir, "segmentacion_seleccion_k.png", "Selección del número de segmentos de tiendas",
            f"El silhouette más alto se obtiene con k = {result.best_k} ({best['silhouette']:.2f}); con más grupos baja y aparecen grupos de muy "
            f"pocas tiendas. La inercia no muestra un codo marcado. Un silhouette de {best['silhouette']:.2f} indica una estructura real pero con "
            f"traslape: los segmentos son una guía de trato, no fronteras rígidas. El agrupamiento jerárquico con el mismo k obtiene "
            f"{comparison.get('jerarquico_ward', float('nan')):.2f}, por lo que la estructura no depende del algoritmo.",
            group="segmentacion",
        )

    def cluster_map(self, result: SegmentationResult) -> FigureRecord:
        profiles = result.profiles.copy()
        profiles["Segmento"] = "Segmento " + profiles["segmento"].astype(str)
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(data=profiles.sort_values("segmento"), x="pca_1", y="pca_2", hue="Segmento", size="unidades_solicitadas", sizes=(25, 400),
                        palette=[PRIMARY, ACCENT, SECONDARY, RISK, NEUTRAL][: result.best_k], alpha=0.75, ax=ax)
        variance = result.explained_variance
        ax.set_title("Tiendas segmentadas (proyección PCA)")
        ax.set_xlabel(f"Componente principal 1 ({variance[0]:.0%} de la varianza)")
        ax.set_ylabel(f"Componente principal 2 ({variance[1]:.0%} de la varianza)")
        handles, labels = ax.get_legend_handles_labels()
        keep = [index for index, text in enumerate(labels) if text.startswith("Segmento")]
        ax.legend([handles[i] for i in keep], [labels[i] for i in keep], title="Segmento (tamaño = unidades solicitadas)", loc="best")
        return save_figure(
            fig, self.figures_dir, "segmentacion_pca.png", "Tiendas segmentadas en el plano de componentes principales",
            f"Cada punto es una tienda y su tamaño representa las unidades que pidió. Los dos componentes resumen {sum(variance):.0%} de la "
            "variación de las ocho variables del perfil. Los segmentos se separan sobre todo a lo largo del primer componente, asociado con "
            "el volumen y la frecuencia de compra; en la frontera hay tiendas intermedias, coherente con el silhouette moderado.",
            group="segmentacion",
        )

    def cluster_profile(self, result: SegmentationResult) -> FigureRecord:
        summary = result.segment_summary.set_index("segmento")
        columns = {
            "pedidos_promedio": "Pedidos por tienda",
            "skus_promedio": "Productos distintos",
            "unidades_por_pedido": "Unidades por pedido",
            "fill_rate_ponderado": "Fill rate ponderado",
            "pct_lineas_incompletas": "Líneas incompletas",
            "participacion_volumen": "Parte del volumen",
            "participacion_faltante": "Parte del faltante",
        }
        table = summary[list(columns)].rename(columns=columns)
        # Se colorea por columna (valor relativo al máximo) y se anota el valor real.
        relative = table / table.max()
        annotations = table.copy().astype(object)
        for column in table:
            is_share = column in ("Fill rate ponderado", "Líneas incompletas", "Parte del volumen", "Parte del faltante")
            annotations[column] = [f"{value:.0%}" if is_share else f"{value:,.0f}" for value in table[column]]
        fig, ax = plt.subplots(figsize=(10, 1.6 + 0.9 * len(table)))
        sns.heatmap(relative, annot=annotations.to_numpy(), fmt="", cmap="Greens", cbar=False, linewidths=1, ax=ax, annot_kws={"fontsize": 11})
        ax.set_title("Perfil de los segmentos de tiendas")
        ax.set_xlabel("Indicador (color relativo al valor más alto de la columna)")
        ax.set_ylabel("Segmento")
        ax.set_yticklabels([f"Segmento {index} ({int(summary.loc[index, 'tiendas'])} tiendas)" for index in table.index], rotation=0)
        ax.tick_params(axis="x", rotation=25)
        first, last = summary.iloc[0], summary.sort_values("fill_rate_ponderado").iloc[0]
        return save_figure(
            fig, self.figures_dir, "segmentacion_perfil.png", "Perfil de los segmentos de tiendas",
            f"El segmento 1 reúne {int(first['tiendas'])} tiendas que compran con frecuencia ({first['pedidos_promedio']:.0f} pedidos en promedio) y "
            f"concentra {pct(first['participacion_volumen'], 0)} del volumen con fill rate de {pct(first['fill_rate_ponderado'], 0)}. El segmento "
            f"{int(last.name)} agrupa {int(last['tiendas'])} tiendas de compra esporádica ({last['pedidos_promedio']:.0f} pedidos) con el peor "
            f"cumplimiento ({pct(last['fill_rate_ponderado'], 0)}): aporta {pct(last['participacion_volumen'], 0)} del volumen pero "
            f"{pct(last['participacion_faltante'], 0)} del faltante. Son tiendas con poca historia, donde además el modelo predictivo tiene menos información.",
            group="segmentacion",
        )

    def all_figures(self, classification: TaskResult, regression: TaskResult, segmentation: SegmentationResult) -> list[FigureRecord]:
        records: list[FigureRecord] = []
        if classification.status == "OK":
            records += [
                self.classification_comparison(classification), self.confusion_matrix(classification), self.roc_pr_curves(classification),
                self.threshold_tradeoff(classification), self.feature_importance(classification),
            ]
        if regression.status == "OK":
            records.append(self.regression_diagnostics(regression))
        if segmentation.status == "OK":
            records += [self.cluster_selection(segmentation), self.cluster_map(segmentation), self.cluster_profile(segmentation)]
        return records
