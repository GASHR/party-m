"""Construcción de variables, etiqueta de cumplimiento y análisis de oportunidades.

Cambios por la retroalimentación de la profesora al avance anterior. Ella pidió, antes de
entrenar: (1) distinguir pedidos cerrados sin entrega, pedidos abiertos y registros incompletos,
(2) no convertir todos esos casos en incumplimiento observado, (3) conservar su estado y
(4) definir criterios de elegibilidad. En este archivo cada cambio está marcado con
"RETRO DE LA PROFESORA" y explica qué punto atiende y por qué.
"""

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

from .data_loader import DataBundle


@dataclass
class FeatureResult:
    order_lines: pd.DataFrame
    opportunities: pd.DataFrame
    analysis_start: Optional[pd.Timestamp]
    analysis_end: Optional[pd.Timestamp]


class FeatureBuilder:
    # Este set contiene los estados que sí representan una recepción válida para el fill rate.
    VALID_RECEIPT_STATUSES = {"RECIBIDA_COMPLETA", "RECIBIDA_PARCIAL", "SOBREENTREGA"}
    # Estado con el que la recepción deja constancia de que la línea no se entregó.
    NO_DELIVERY_STATUS = "NO_ENTREGADA"

    def __init__(
        self,
        receipt_window_days: Optional[int] = None,
        min_sales_quantity: float = 0.0,
        closure_policy: str = "first_valid_delivery",
        closed_statuses: Optional[Iterable[str]] = None,
    ):
        # Estos parámetros permiten cambiar reglas sin modificar la lógica principal.
        self.receipt_window_days = receipt_window_days
        self.min_sales_quantity = min_sales_quantity
        self.closure_policy = closure_policy
        # Estados en los que el pedido ya terminó. Si no se indican, todos se consideran cerrados.
        self.closed_statuses = set(closed_statuses) if closed_statuses is not None else None

    def build_order_lines(self, bundle: DataBundle) -> pd.DataFrame:
        # Copiamos pedidos y recepciones porque aquí se crearán nuevas columnas.
        orders = bundle.pedidos.copy()
        receipts = bundle.recepciones.copy()
        # Las cantidades se dejan como decimales simples para que los cálculos no arrastren tipos anulables.
        for column in ("cantidad_solicitada", "cantidad_cancelada", "cantidad_ajustada"):
            if column in orders:
                orders[column] = pd.to_numeric(orders[column], errors="coerce").astype(float)
        receipts["cantidad_recibida"] = pd.to_numeric(receipts["cantidad_recibida"], errors="coerce").astype(float)

        # Esta lista define la llave de una línea: un pedido puede tener varias líneas.
        key = ["id_pedido", "id_linea"]

        # RETRO DE LA PROFESORA (punto 1, registros incompletos): antes de filtrar guardamos qué líneas
        # tienen algún registro de recepción y cuáles tienen una no entrega explícita.
        # Por qué: "no se entregó" (la recepción lo dice) y "no sabemos qué pasó" (no hay registro)
        # son situaciones distintas. Antes las dos quedaban con cantidad cero y se contaban igual.
        receipt_keys = receipts[key].drop_duplicates().assign(tiene_registro_recepcion=True)
        explicit_no_delivery = receipts.loc[receipts["estado_recepcion"] == self.NO_DELIVERY_STATUS, key].drop_duplicates().assign(no_entrega_registrada=True)

        # Ignoramos estados que no representan una entrega válida.
        receipts = receipts[receipts["estado_recepcion"].isin(self.VALID_RECEIPT_STATUSES)].copy()

        # Incorporamos la fecha del pedido para revisar la secuencia de eventos.
        receipts = receipts.merge(orders[key + ["fecha_pedido"]], on=key, how="left", suffixes=("", "_pedido"))
        receipts = receipts[receipts["fecha_pedido"].notna() & receipts["fecha_recepcion"].notna()]
        # Ajuste del proyecto final: la comparación se hace por día y no por hora. Algunas
        # recepciones solo traen la fecha (00:00:00) y parecían "anteriores" a un pedido
        # capturado ese mismo día por la tarde, por lo que se descartaban entregas reales.
        receipts = receipts[receipts["fecha_recepcion"].dt.normalize() >= receipts["fecha_pedido"].dt.normalize()]
        receipts = receipts.sort_values(key + ["fecha_recepcion", "id_recepcion"])

        # Regla de negocio: la primera entrega válida cierra la línea. Si es
        # parcial, el faltante no se convierte en un resurtido automático.
        later_receipts = receipts[receipts.duplicated(key, keep="first")]
        post_closure = later_receipts.groupby(key, as_index=False).agg(
            cantidad_recibida_posterior_al_cierre=("cantidad_recibida", "sum"),
            recepciones_posteriores_al_cierre=("id_recepcion", "nunique"),
        )
        if self.receipt_window_days is not None:
            # Si se configura una ventana, solo consideramos entregas dentro del plazo.
            deadline = receipts["fecha_pedido"] + pd.to_timedelta(self.receipt_window_days, unit="D")
            receipts = receipts[receipts["fecha_recepcion"] <= deadline]

        # Conservamos la primera entrega válida de cada línea como cierre.
        received = receipts.drop_duplicates(key, keep="first").rename(columns={
            "cantidad_recibida": "cantidad_recibida_acumulada",
            "fecha_recepcion": "fecha_cierre_linea",
            "estado_recepcion": "estado_cierre_linea",
        })
        received = received[key + ["cantidad_recibida_acumulada", "fecha_cierre_linea", "estado_cierre_linea"]]
        result = orders.merge(received, on=key, how="left")
        result = result.merge(post_closure, on=key, how="left")

        # Cuando no hay recepción, la línea conserva cantidad cero y estado informativo.
        result["cantidad_recibida_acumulada"] = result["cantidad_recibida_acumulada"].fillna(0.0)
        result["cantidad_recibida_posterior_al_cierre"] = pd.to_numeric(result["cantidad_recibida_posterior_al_cierre"], errors="coerce").fillna(0.0)
        result["recepciones_posteriores_al_cierre"] = pd.to_numeric(result["recepciones_posteriores_al_cierre"], errors="coerce").fillna(0).astype(int)
        result["fecha_cierre_linea"] = result["fecha_cierre_linea"].fillna(result["fecha_pedido"])
        result = result.merge(receipt_keys, on=key, how="left").merge(explicit_no_delivery, on=key, how="left")
        result["tiene_registro_recepcion"] = result["tiene_registro_recepcion"].eq(True)
        result["no_entrega_registrada"] = result["no_entrega_registrada"].eq(True)
        sin_entrega = result["estado_cierre_linea"].isna()
        # RETRO DE LA PROFESORA (punto 3, conservar el estado): antes todas las líneas sin entrega quedaban
        # con la misma etiqueta "SIN_ENTREGA_REGISTRADA". Ahora el estado de cierre dice cuál de tres
        # casos es: NO_ENTREGADA (la recepción lo registra), RECEPCION_NO_VALIDA (hay registro pero
        # no sirve) o SIN_REGISTRO_RECEPCION (no existe registro). Así no se pierde la diferencia.
        result.loc[sin_entrega & result["no_entrega_registrada"], "estado_cierre_linea"] = self.NO_DELIVERY_STATUS
        result.loc[sin_entrega & ~result["no_entrega_registrada"] & result["tiene_registro_recepcion"], "estado_cierre_linea"] = "RECEPCION_NO_VALIDA"
        result["estado_cierre_linea"] = result["estado_cierre_linea"].fillna("SIN_REGISTRO_RECEPCION")
        result["cierre_por_evento"] = self.closure_policy == "first_valid_delivery"

        # Las líneas canceladas o con cantidad inválida no se usan para el modelo.
        result["pedido_cancelado"] = result["estado_pedido"].fillna("").str.contains("CANCELADO", case=False, na=False)
        result["cantidad_solicitada_valida"] = result["cantidad_solicitada"].gt(0)
        # Ajuste del proyecto final: un pedido que sigue en reparto o en espera de pago todavía
        # no tiene resultado. Contarlo como "no surtido" castigaba de forma artificial al último mes.
        # RETRO DE LA PROFESORA (puntos 1 y 2, pedidos abiertos): un pedido abierto no es un incumplimiento
        # observado, solo es un pedido que aún no termina. Por eso se marca aparte y no entrena.
        estado = result["estado_pedido"].fillna("")
        result["pedido_cerrado"] = estado.isin(self.closed_statuses) if self.closed_statuses is not None else True
        result["pedido_abierto"] = ~result["pedido_cerrado"] & ~result["pedido_cancelado"]
        # RETRO DE LA PROFESORA (puntos 1 y 2, registros incompletos): el pedido está cerrado, pero la línea
        # no tiene ni una entrega válida ni una no entrega registrada. Por qué se excluye: no hay
        # evidencia de que no llegó; tratarla como falla sería inventar un incumplimiento.
        result["registro_incompleto"] = (
            result["pedido_cerrado"] & ~result["pedido_cancelado"] & sin_entrega & ~result["no_entrega_registrada"]
        )
        # RETRO DE LA PROFESORA (punto 1, pedidos cerrados sin entrega): ninguna línea del pedido recibió
        # producto, es decir, el pedido completo no llegó. Por qué se marca aparte: sí es un
        # incumplimiento observado, pero de otro tipo (falla el pedido, no un producto). Con la
        # marca se puede medir el modelo con y sin estos casos (ver experiments.py).
        entregado_en_pedido = result["cantidad_recibida_acumulada"].gt(0).groupby(result["id_pedido"]).transform("any")
        result["pedido_sin_entrega"] = result["pedido_cerrado"] & ~result["pedido_cancelado"] & ~entregado_en_pedido

        # RETRO DE LA PROFESORA (punto 4, criterios de elegibilidad): una línea entrena y evalúa solo si
        # cumple las cuatro condiciones: cantidad válida, pedido no cancelado, pedido cerrado y
        # resultado registrado. La cuarta condición es la que se agregó por la retroalimentación.
        result["linea_elegible_modelo"] = (
            result["cantidad_solicitada_valida"] & ~result["pedido_cancelado"] & result["pedido_cerrado"] & ~result["registro_incompleto"]
        )
        # El fill rate usa únicamente la cantidad de la primera entrega válida;
        # un pedido posterior se mantiene como una necesidad independiente.
        result["fill_rate"] = result["cantidad_recibida_acumulada"].div(result["cantidad_solicitada"].where(result["cantidad_solicitada"].gt(0)))
        result["sobreentrega"] = result["fill_rate"].gt(1.0)
        # Etiquetas para los modelos: el porcentaje acotado a 100 % (regresión) y la bandera
        # de línea incompleta (clasificación). Ambas son resultados, nunca predictores.
        result["fill_rate_acotado"] = result["fill_rate"].clip(lower=0.0, upper=1.0)
        result["linea_incompleta"] = result["fill_rate"].lt(1.0)
        result["situacion_linea"] = self._situation(result)
        result["dias_entrega"] = (result["fecha_cierre_linea"] - result["fecha_pedido"]).dt.total_seconds() / 86400

        # Estas columnas se agregan como variables de calendario para análisis posterior.
        result["mes_pedido"] = result["fecha_pedido"].dt.month
        result["dia_semana_pedido"] = result["fecha_pedido"].dt.dayofweek
        result["anio_pedido"] = result["fecha_pedido"].dt.year
        result["hora_pedido"] = result["fecha_pedido"].dt.hour
        # La región de la tienda es un atributo estable del catálogo y sirve para comparar zonas.
        if "region" in bundle.tiendas.columns and "region" not in result.columns:
            result = result.merge(bundle.tiendas[["id_tienda", "region"]].drop_duplicates("id_tienda"), on="id_tienda", how="left")
        return result

    @staticmethod
    def _situation(lines: pd.DataFrame) -> pd.Series:
        """Estado único de cada línea. Se conserva en la tabla aunque la línea no entre al modelo.

        RETRO DE LA PROFESORA (punto 3, conservar el estado): antes solo había banderas sueltas
        (cancelado, abierto, elegible). Esta columna resume en un solo valor qué le pasó a cada
        línea, para poder contarlas en el reporte y no borrar ninguna fila.

        El orden importa: cada regla solo se aplica a las líneas que no cayeron en una anterior.
        """
        situation = pd.Series("ENTREGADA_COMPLETA", index=lines.index, dtype="object")
        rules = [
            ("CANCELADA", lines["pedido_cancelado"]),
            ("CANTIDAD_INVALIDA", ~lines["cantidad_solicitada_valida"]),
            ("ABIERTA", lines["pedido_abierto"]),
            ("REGISTRO_INCOMPLETO", lines["registro_incompleto"]),
            ("NO_ENTREGADA_PEDIDO_COMPLETO", lines["pedido_sin_entrega"]),
            ("NO_ENTREGADA_EN_PEDIDO_ENTREGADO", lines["cantidad_recibida_acumulada"].le(0)),
            ("ENTREGADA_PARCIAL", lines["fill_rate"].lt(1.0)),
        ]
        assigned = pd.Series(False, index=lines.index)
        for name, mask in rules:
            mask = mask.fillna(False) & ~assigned
            situation[mask] = name
            assigned |= mask
        return situation

    def build_opportunities(self, bundle: DataBundle, order_lines: pd.DataFrame) -> tuple[pd.DataFrame, Optional[pd.Timestamp], Optional[pd.Timestamp]]:
        # Sin ventas no podemos construir las señales de oportunidad comercial.
        if bundle.ventas is None or bundle.ventas.empty:
            return pd.DataFrame(), None, None

        sales = bundle.ventas.copy()

        # Comparamos ventas y pedidos solo en el periodo que ambas fuentes comparten.
        sales_start, sales_end = sales["fecha_venta"].min(), sales["fecha_venta"].max()
        order_start, order_end = order_lines["fecha_pedido"].min(), order_lines["fecha_pedido"].max()
        analysis_start = max(sales_start, order_start)
        analysis_end = min(sales_end, order_end)
        sales = sales[sales["fecha_venta"].between(analysis_start, analysis_end)].copy()

        # Estas listas de columnas indican cómo resumir ventas y pedidos por tienda-producto.
        sales_group = sales.groupby(["id_tienda", "id_producto"], as_index=False).agg(
            cantidad_vendida=("cantidad_vendida", "sum"),
            importe_venta=("importe_venta", "sum"),
            dias_con_venta=("fecha_venta", "nunique"),
        )
        requested_group = order_lines.groupby(["id_tienda", "id_producto"], as_index=False).agg(
            cantidad_solicitada=("cantidad_solicitada", "sum"),
            cantidad_recibida=("cantidad_recibida_acumulada", "sum"),
            lineas_pedido=("id_linea", "count"),
        )
        result = sales_group.merge(requested_group, on=["id_tienda", "id_producto"], how="outer")
        # Esta lista contiene las columnas que deben quedar en cero cuando no hay coincidencia.
        numeric_columns = [
            "cantidad_vendida",
            "importe_venta",
            "dias_con_venta",
            "cantidad_solicitada",
            "cantidad_recibida",
            "lineas_pedido",
        ]
        for column in numeric_columns:
            if column in result:
                result[column] = result[column].fillna(0.0)

        # Agregamos información descriptiva del catálogo cuando existe coincidencia.
        catalog = bundle.productos[[column for column in ["id_producto", "descripcion", "categoria", "subcategoria"] if column in bundle.productos]].drop_duplicates("id_producto")
        result = result.merge(catalog, on="id_producto", how="left")
        result["catalogo_producto"] = result["descripcion"].notna() if "descripcion" in result else False
        result["fill_rate"] = result["cantidad_recibida"].div(result["cantidad_solicitada"].where(result["cantidad_solicitada"].gt(0)))
        result["categoria_oportunidad"] = "SIN_CLASIFICAR"
        # Estas categorías son señales para revisión: no prueban por sí solas
        # una compra externa ni una demanda insatisfecha.
        potential = (result["cantidad_vendida"] > self.min_sales_quantity) & (result["cantidad_solicitada"] > 0) & (result["cantidad_recibida"] <= 0)
        supplied_without_consumption = (result["cantidad_recibida"] > 0) & (result["cantidad_vendida"] <= self.min_sales_quantity)
        external_candidate = (result["cantidad_vendida"] > self.min_sales_quantity) & (result["cantidad_solicitada"] <= 0) & (result["cantidad_recibida"] <= 0)
        result.loc[potential, "categoria_oportunidad"] = "NO_SURTIDO_CON_POTENCIAL"
        result.loc[supplied_without_consumption, "categoria_oportunidad"] = "ABASTECIDO_SIN_CONSUMO"
        result.loc[external_candidate, "categoria_oportunidad"] = "VENTA_SIN_ABASTECIMIENTO_REGISTRADO"
        return result.sort_values(["categoria_oportunidad", "cantidad_vendida"], ascending=[True, False]), analysis_start, analysis_end

    def build(self, bundle: DataBundle) -> FeatureResult:
        # Esta función coordina la construcción de líneas y oportunidades.
        order_lines = self.build_order_lines(bundle)
        opportunities, start, end = self.build_opportunities(bundle, order_lines)
        return FeatureResult(order_lines, opportunities, start, end)
