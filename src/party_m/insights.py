"""Traducción de resultados técnicos a decisiones: qué vigilar, a quién atender y con qué límites."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .figures import pct
from .model_trainer import TaskResult
from .preprocessing import TARGET_CLASS, ModelingDataset
from .segmentation import SegmentationResult


@dataclass
class DecisionReport:
    """Salidas pensadas para un usuario de negocio."""

    alert_impact: dict = field(default_factory=dict)                          # qué logra la alerta en el periodo de prueba
    open_orders: pd.DataFrame = field(default_factory=pd.DataFrame)           # pedidos abiertos ordenados por riesgo
    open_lines: pd.DataFrame = field(default_factory=pd.DataFrame)            # detalle por línea de los pedidos abiertos
    risky_products: pd.DataFrame = field(default_factory=pd.DataFrame)        # productos que más unidades dejan de surtir
    test_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)      # predicción por línea en el periodo de prueba
    recommendations: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "alert_impact": self.alert_impact,
            "open_orders_scored": len(self.open_orders),
            "open_lines_scored": len(self.open_lines),
            "recommendations": self.recommendations,
        }


class DecisionAdvisor:
    """Genera tablas accionables y recomendaciones redactadas a partir de las cifras obtenidas."""

    def __init__(self, top_products: int = 20):
        self.top_products = top_products

    # ------------------------------------------------------------------ tablas
    @staticmethod
    def _alert_impact(dataset: ModelingDataset, classification: TaskResult) -> tuple[dict, pd.DataFrame]:
        """Mide la alerta en unidades, que es como el negocio siente el faltante."""
        test = dataset.test.copy()
        threshold = classification.extras["threshold"]
        test["riesgo"] = classification.predictions[classification.best_model]
        test["alerta"] = test["riesgo"] >= threshold
        test["unidades_faltantes"] = (test["cantidad_solicitada"] - test["cantidad_recibida_acumulada"]).clip(lower=0)
        missing_total = float(test["unidades_faltantes"].sum())
        missing_alerted = float(test.loc[test["alerta"], "unidades_faltantes"].sum())
        # Comparación justa: revisar al azar el mismo número de líneas capturaría esa misma proporción del faltante.
        alerted_share = float(test["alerta"].mean())
        top_decile = test.sort_values("riesgo", ascending=False).head(max(len(test) // 10, 1))
        impact = {
            "modelo": classification.best_model,
            "umbral": threshold,
            "lineas_prueba": int(len(test)),
            "lineas_alertadas": int(test["alerta"].sum()),
            "pct_lineas_alertadas": alerted_share,
            "unidades_faltantes_prueba": missing_total,
            "unidades_faltantes_alertadas": missing_alerted,
            "pct_faltante_capturado": missing_alerted / missing_total if missing_total else float("nan"),
            "tasa_falla_decil_mayor_riesgo": float(top_decile[TARGET_CLASS].mean()),
            "tasa_falla_general": float(test[TARGET_CLASS].mean()),
        }
        columns = ["id_pedido", "id_linea", "id_tienda", "id_producto", "id_canal", "fecha_pedido", "cantidad_solicitada",
                   "cantidad_recibida_acumulada", TARGET_CLASS, "riesgo", "alerta"]
        return impact, test[columns]

    @staticmethod
    def _score_open_orders(dataset: ModelingDataset, classification: TaskResult, productos: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Aplica el modelo a los pedidos que siguen abiertos: es el uso operativo del framework."""
        if dataset.open_lines.empty:
            return pd.DataFrame(), pd.DataFrame()
        lines = dataset.open_lines.copy()
        pipeline = classification.pipelines[classification.best_model]
        lines["riesgo"] = pipeline.predict_proba(lines[dataset.features])[:, 1]
        lines["alerta"] = lines["riesgo"] >= classification.extras["threshold"]
        lines["unidades_en_riesgo"] = lines["riesgo"] * lines["cantidad_solicitada"]
        if productos is not None and "descripcion" in productos:
            lines = lines.merge(productos[["id_producto", "descripcion"]].drop_duplicates("id_producto"), on="id_producto", how="left")
        orders = lines.groupby(["id_pedido", "id_tienda", "id_canal", "estado_pedido"], as_index=False).agg(
            fecha_pedido=("fecha_pedido", "min"),
            lineas=("id_linea", "size"),
            unidades_solicitadas=("cantidad_solicitada", "sum"),
            lineas_alertadas=("alerta", "sum"),
            riesgo_promedio=("riesgo", "mean"),
            unidades_en_riesgo=("unidades_en_riesgo", "sum"),
        ).sort_values("unidades_en_riesgo", ascending=False)
        detail_columns = [column for column in ["id_pedido", "id_linea", "id_tienda", "id_producto", "descripcion", "id_canal", "estado_pedido",
                                                 "fecha_pedido", "cantidad_solicitada", "riesgo", "alerta", "unidades_en_riesgo"] if column in lines]
        return orders.reset_index(drop=True), lines[detail_columns].sort_values("riesgo", ascending=False).reset_index(drop=True)

    def _risky_products(self, order_lines: pd.DataFrame, productos: pd.DataFrame | None) -> pd.DataFrame:
        eligible = order_lines[order_lines["linea_elegible_modelo"]]
        table = eligible.groupby("id_producto", as_index=False).agg(
            lineas=("id_linea", "size"),
            tiendas=("id_tienda", "nunique"),
            unidades_solicitadas=("cantidad_solicitada", "sum"),
            unidades_recibidas=("cantidad_recibida_acumulada", "sum"),
            pct_lineas_incompletas=(TARGET_CLASS, "mean"),
        )
        table["unidades_faltantes"] = (table["unidades_solicitadas"] - table["unidades_recibidas"]).clip(lower=0)
        table["fill_rate"] = (table["unidades_recibidas"] / table["unidades_solicitadas"]).clip(upper=1.0)
        table["participacion_faltante"] = table["unidades_faltantes"] / table["unidades_faltantes"].sum()
        if productos is not None and "descripcion" in productos:
            catalog = [column for column in ("descripcion", "categoria", "subcategoria") if column in productos]
            table = table.merge(productos[["id_producto"] + catalog].drop_duplicates("id_producto"), on="id_producto", how="left")
        table = table.sort_values("unidades_faltantes", ascending=False).reset_index(drop=True)
        table["participacion_faltante_acumulada"] = table["participacion_faltante"].cumsum()
        return table

    # ------------------------------------------------------------------ recomendaciones
    def build(self, order_lines: pd.DataFrame, dataset: ModelingDataset, classification: TaskResult, regression: TaskResult,
              segmentation: SegmentationResult, opportunities: pd.DataFrame, productos: pd.DataFrame | None = None) -> DecisionReport:
        report = DecisionReport()
        products = self._risky_products(order_lines, productos)
        report.risky_products = products.head(self.top_products)
        recommendations: list[dict] = []

        if classification.status == "OK":
            impact, predictions = self._alert_impact(dataset, classification)
            report.alert_impact, report.test_predictions = impact, predictions
            report.open_orders, report.open_lines = self._score_open_orders(dataset, classification, productos)
            best = classification.metrics.set_index("modelo").loc[classification.best_model]
            lift = impact["tasa_falla_decil_mayor_riesgo"] / impact["tasa_falla_general"]
            recommendations.append({
                "prioridad": 1,
                "decision": "Usar el modelo como lista de priorización diaria, no como pronóstico exacto",
                "evidencia": f"En el periodo de prueba, el 10 % de líneas con mayor riesgo falló {pct(impact['tasa_falla_decil_mayor_riesgo'])} de las veces, "
                             f"{lift:.1f} veces la tasa general ({pct(impact['tasa_falla_general'])}). ROC-AUC {best['roc_auc']:.2f}.",
                "accion": "Antes de liberar la ruta, el área de abasto revisa existencias de las líneas con mayor riesgo y avisa a la tienda o propone un sustituto.",
                "limite": f"De cada 10 alertas con el umbral actual, unas {best['precision'] * 10:.0f} son fallas reales; no debe usarse para cancelar líneas en automático.",
            })
            recommendations.append({
                "prioridad": 2,
                "decision": "Fijar el umbral de alerta según la capacidad de revisión del equipo",
                "evidencia": f"Con umbral {impact['umbral']:.2f} se alerta {pct(impact['pct_lineas_alertadas'])} de las líneas y se cubre "
                             f"{pct(impact['pct_faltante_capturado'])} de las unidades faltantes.",
                "accion": "Empezar con un umbral alto (0.65 a 0.70) que genera pocas alertas muy confiables y bajarlo conforme el equipo absorba la carga.",
                "limite": "El umbral se eligió maximizando F1; si una falla cuesta mucho más que una revisión, conviene bajarlo, y eso requiere estimar ambos costos.",
            })
            if not report.open_orders.empty:
                top_order = report.open_orders.iloc[0]
                recommendations.append({
                    "prioridad": 3,
                    "decision": "Atender primero los pedidos abiertos con más unidades en riesgo",
                    "evidencia": f"Se calificaron {len(report.open_lines):,} líneas de {len(report.open_orders):,} pedidos abiertos; "
                                 f"{int(report.open_lines['alerta'].sum()):,} líneas superan el umbral. El pedido {top_order['id_pedido']} acumula "
                                 f"{top_order['unidades_en_riesgo']:,.0f} unidades esperadas en riesgo.",
                    "accion": "Usar pedidos_abiertos_riesgo.csv como lista de seguimiento del día.",
                    "limite": "Son estimaciones sobre pedidos sin resultado: no se pueden verificar hasta que cierren.",
                })

        concentration = products.head(self.top_products)
        recommendations.append({
            "prioridad": 4,
            "decision": "Concentrar la negociación de inventario en pocos productos",
            "evidencia": f"Los {len(concentration)} productos con más faltante concentran {pct(concentration['participacion_faltante'].sum())} de las unidades no surtidas "
                         f"(de {len(products):,} productos pedidos).",
            "accion": "Revisar con el proveedor o el CEDIS la disponibilidad de esos productos y definir inventario de seguridad o sustitutos.",
            "limite": "El faltante en unidades favorece a productos de alto volumen; debe leerse junto con su porcentaje de líneas incompletas.",
        })

        if segmentation.status == "OK":
            summary = segmentation.segment_summary
            weak = summary.sort_values("fill_rate_ponderado").iloc[0]
            strong = summary.sort_values("participacion_volumen", ascending=False).iloc[0]
            recommendations.append({
                "prioridad": 5,
                "decision": "Dar un trato distinto a cada segmento de tiendas",
                "evidencia": f"Segmento {int(weak['segmento'])}: {int(weak['tiendas'])} tiendas, fill rate {pct(weak['fill_rate_ponderado'])}, "
                             f"{weak['pedidos_promedio']:.0f} pedidos promedio. Segmento {int(strong['segmento'])}: {int(strong['tiendas'])} tiendas, "
                             f"{pct(strong['participacion_volumen'])} del volumen, fill rate {pct(strong['fill_rate_ponderado'])}.",
                "accion": f"Acompañar a las tiendas del segmento {int(weak['segmento'])} (confirmar pedidos y causas de no entrega) y proteger el surtido del segmento {int(strong['segmento'])}, donde está el volumen.",
                "limite": f"Silhouette de {segmentation.k_selection.set_index('k').loc[segmentation.best_k, 'silhouette']:.2f}: hay tiendas intermedias; el segmento orienta, no etiqueta de forma definitiva.",
            })

        if regression.status == "OK":
            best_regression = regression.metrics.set_index("modelo").loc[regression.best_model]
            recommendations.append({
                "prioridad": 6,
                "decision": "No usar la regresión del fill rate por línea para decidir",
                "evidencia": f"El mejor regresor explica muy poco (R² {best_regression['r2']:.2f}, RMSE {best_regression['rmse']:.2f}) porque el resultado es de todo o nada.",
                "accion": "Reportar el fill rate como indicador agregado (canal, región, mes) y usar la clasificación para la alerta por línea.",
                "limite": "La regresión podría retomarse a nivel agregado, por ejemplo fill rate semanal por producto, con más historia.",
            })

        if opportunities is not None and not opportunities.empty:
            counts = opportunities["categoria_oportunidad"].value_counts()
            recommendations.append({
                "prioridad": 7,
                "decision": "Validar en campo las señales de venta sin abastecimiento registrado",
                "evidencia": f"{counts.get('VENTA_SIN_ABASTECIMIENTO_REGISTRADO', 0):,} combinaciones tienda-producto venden sin pedido registrado y "
                             f"{counts.get('NO_SURTIDO_CON_POTENCIAL', 0):,} se pidieron, no se surtieron y aun así registran venta.",
                "accion": "Tomar una muestra de esas combinaciones y confirmar con la tienda el origen del producto antes de concluir compra externa.",
                "limite": "Las ventas cubren solo una parte de las tiendas y no se cuenta con inventario inicial ni otras entradas.",
            })

        report.recommendations = recommendations
        return report
