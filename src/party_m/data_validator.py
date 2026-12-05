#Reglas de calidad de datos observables y trazables.

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .data_loader import DataBundle


@dataclass
class QualityIssue:
    severity: str
    dataset: str
    rule: str
    message: str
    count: int = 0


@dataclass
class DataQualityReport:
    issues: list[QualityIssue] = field(default_factory=list)
    dataset_summary: list[dict[str, Any]] = field(default_factory=list)

    #Contamos Errores
    @property
    def errors(self) -> int:
        return sum(issue.severity == "ERROR" for issue in self.issues)
    #Contamos advertencias
    @property
    def warnings(self) -> int:
        return sum(issue.severity == "WARNING" for issue in self.issues)
    
    #Convertimos  las incidencias en un Dataframe de pandas
    #Porque las incidencias están guardadas como objetos y necesitamos 
    #convertirlas en una tabla para reportarlas.
    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([issue.__dict__ for issue in self.issues])
    #Construimos  un resumen general de la validacion
    def summary(self) -> dict[str, Any]:
        return {
            "datasets": self.dataset_summary,
            "issues": len(self.issues),
            "errors": self.errors,
            "warnings": self.warnings,
        }


class DataValidator:
    #Validamos la estructura, llaves, rangos, integridad referencial sin limpiar silenciosamente.

    # Este diccionario define las columnas mínimas que debe tener cada fuente.
    # Cada valor es un conjunto porque solo interesa comprobar si la columna existe.
    REQUIRED_COLUMNS = {
        "pedidos": {"id_pedido", "id_linea", "id_tienda", "id_producto", "id_canal", "fecha_pedido", "cantidad_solicitada", "estado_pedido"},
        "recepciones": {"id_recepcion", "id_pedido", "id_linea", "id_tienda", "id_producto", "fecha_recepcion", "cantidad_recibida", "estado_recepcion"},
        "tiendas": {"id_tienda", "estatus"},
        "productos": {"id_producto", "estatus"},
        "ventas": {"id_tienda", "id_producto", "fecha_venta", "cantidad_vendida", "importe_venta"},
    }

    @staticmethod
    def _numeric(series: pd.Series) -> pd.Series:
        #Convertimos una serie a número y transformamos  valores inválidos en nulos.
        return pd.to_numeric(series, errors="coerce")

    def _issue(self, report: DataQualityReport, severity: str, dataset: str, rule: str, message: str, count: int) -> None:
        # Solo se registra una incidencia cuando se encontró al menos un caso.
        if count:
            report.issues.append(QualityIssue(severity, dataset, rule, message, int(count)))

    def validate(self, bundle: DataBundle) -> DataQualityReport:
        #Revisamos las fuentes y devuelvemos errores o advertencias sin modificar el bundle.

        # El reporte concentra los hallazgos de todas las fuentes.
        report = DataQualityReport()
        # Este diccionario permite recorrer todas las fuentes con el mismo proceso.
        frames = {"pedidos": bundle.pedidos, "recepciones": bundle.recepciones, "tiendas": bundle.tiendas, "productos": bundle.productos}
        if bundle.ventas is not None:
            frames["ventas"] = bundle.ventas

        # Primero se validamos que cada archivo tenga las columnas mínimas.
        for name, frame in frames.items():
            report.dataset_summary.append({"dataset": name, "rows": len(frame), "columns": len(frame.columns)})
            missing_columns = self.REQUIRED_COLUMNS[name] - set(frame.columns)
            self._issue(report, "ERROR", name, "schema", f"Faltan columnas obligatorias: {sorted(missing_columns)}", len(missing_columns))

        # Este diccionario indica qué columnas se revisan por valores faltantes.
        required_nulls = {
            "pedidos": ["id_pedido", "id_linea", "id_tienda", "id_producto", "fecha_pedido", "cantidad_solicitada"],
            "recepciones": ["id_recepcion", "id_pedido", "id_linea", "fecha_recepcion", "cantidad_recibida"],
            "ventas": ["id_tienda", "id_producto", "fecha_venta", "cantidad_vendida"],
        }

        # Después identificamos los valores nulos o cadenas vacías en campos esenciales.
        for name, columns in required_nulls.items():
            frame = frames.get(name)
            if frame is None:
                continue
            for column in columns:
                if column in frame:
                    count = int(frame[column].isna().sum() + (frame[column].astype("string").str.strip() == "").sum())
                    self._issue(report, "WARNING", name, "required_values", f"Valores faltantes en {column}", count)

        orders = bundle.pedidos
        # Esta lista representa la llave única de cada línea de pedido.
        order_key = ["id_pedido", "id_linea"]
        if set(order_key).issubset(orders.columns):
            # Una línea se identifica por pedido y número de línea; no debe repetirse.
            self._issue(report, "ERROR", "pedidos", "unique_order_line", "Líneas de pedido duplicadas", int(orders.duplicated(order_key).sum()))
            requested = self._numeric(orders.get("cantidad_solicitada", pd.Series(dtype=float)))
            # Las cantidades solicitadas deben ser positivas para calcular el fill rate.
            self._issue(report, "ERROR", "pedidos", "positive_quantity", "Cantidad solicitada menor o igual a cero", int((requested <= 0).sum()))

        receipts = bundle.recepciones
        if {"id_recepcion", "id_linea"}.issubset(receipts.columns):
            # Se verifica que cada detalle de recepción represente un evento único.
            self._issue(report, "ERROR", "recepciones", "unique_receipt_detail", "Evento de recepción duplicado", int(receipts.duplicated(["id_recepcion", "id_linea"]).sum()))
        received = self._numeric(receipts.get("cantidad_recibida", pd.Series(dtype=float)))
        # No se permiten cantidades recibidas negativas.
        self._issue(report, "ERROR", "recepciones", "non_negative_quantity", "Cantidad recibida negativa", int((received < 0).sum()))

        if {"id_pedido", "id_linea"}.issubset(receipts.columns) and set(order_key).issubset(orders.columns):
            # Se comparan las llaves para detectar recepciones sin pedido y pedidos sin recepción.
            order_keys = set(zip(orders["id_pedido"], orders["id_linea"]))
            receipt_keys = set(zip(receipts["id_pedido"], receipts["id_linea"]))
            self._issue(report, "WARNING", "recepciones", "referential_integrity", "Recepciones sin línea de pedido", len(receipt_keys - order_keys))
            self._issue(report, "WARNING", "pedidos", "receipt_coverage", "Líneas de pedido sin recepción", len(order_keys - receipt_keys))

            # Las fechas permiten detectar recepciones registradas antes del pedido.
            order_date_map = orders.set_index(order_key)["fecha_pedido"].to_dict()
            before_order = 0
            for row in receipts[["id_pedido", "id_linea", "fecha_recepcion"]].itertuples(index=False):
                order_date = order_date_map.get((row.id_pedido, row.id_linea))
                if order_date is not None and pd.notna(row.fecha_recepcion) and str(row.fecha_recepcion) < str(order_date):
                    before_order += 1
            self._issue(report, "WARNING", "recepciones", "chronology", "Recepciones con fecha anterior al pedido", before_order)

        # Finalmente se valida la integridad entre pedidos, ventas y catálogo de productos.
        if "id_producto" in orders.columns and "id_producto" in bundle.productos.columns:
            missing_products = set(orders["id_producto"].dropna()) - set(bundle.productos["id_producto"].dropna())
            self._issue(report, "WARNING", "pedidos", "product_catalog", "Productos de pedidos ausentes del catálogo", len(missing_products))
        if bundle.ventas is not None and "id_producto" in bundle.ventas.columns and "id_producto" in bundle.productos.columns:
            missing_sales_products = set(bundle.ventas["id_producto"].dropna()) - set(bundle.productos["id_producto"].dropna())
            self._issue(report, "WARNING", "ventas", "sales_product_catalog", "Productos de ventas ausentes del catálogo", len(missing_sales_products))

        return report
