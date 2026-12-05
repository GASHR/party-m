"""Limpieza explícita aplicada sobre copias; las fuentes crudas no se alteran.

En el Avance 2 este módulo solo normalizaba tipos. Para el proyecto final se agregaron
cuatro tratamientos más (duplicados, inconsistencias, faltantes y atípicos) y una
bitácora (`CleaningReport`) que deja constancia de cuántas filas tocó cada regla.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .data_loader import DataBundle


@dataclass
class CleaningAction:
    """Una regla de limpieza aplicada y el número de registros que afectó."""

    dataset: str
    step: str
    rule: str
    affected: int
    detail: str = ""


@dataclass
class CleaningReport:
    """Bitácora de la limpieza: nada se corrige sin dejar rastro."""

    actions: list[CleaningAction] = field(default_factory=list)

    def add(self, dataset: str, step: str, rule: str, affected: int, detail: str = "") -> None:
        # Se registran también las reglas con cero casos: saber que no hubo duplicados es un resultado.
        self.actions.append(CleaningAction(dataset, step, rule, int(affected), detail))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([action.__dict__ for action in self.actions])

    def summary(self) -> dict[str, Any]:
        frame = self.to_frame()
        if frame.empty:
            return {"rules": 0, "affected_by_step": {}}
        return {
            "rules": len(frame),
            "rules_with_changes": int((frame["affected"] > 0).sum()),
            "affected_by_step": frame.groupby("step")["affected"].sum().astype(int).to_dict(),
        }


class DataCleaner:
    # Este diccionario relaciona cada fuente con las columnas que deben convertirse a fecha.
    DATE_COLUMNS = {
        "pedidos": ["fecha_pedido"],
        "recepciones": ["fecha_recepcion", "aux_fecha_recibido_encabezado", "aux_fecha_pedido"],
        "tiendas": ["fecha_apertura", "aux_fecha_alta_cat", "aux_fecha_primer_pedido", "aux_fecha_ultimo_pedido"],
        "productos": ["aux_vigencia_inicio_min", "aux_vigencia_fin_max"],
        "ventas": ["fecha_venta"],
    }
    # Este diccionario relaciona cada fuente con las columnas numéricas que se usarán en cálculos.
    NUMERIC_COLUMNS = {
        "pedidos": ["cantidad_solicitada", "cantidad_cancelada", "cantidad_ajustada", "aux_precio_unitario", "aux_cantidad_reconstruida"],
        "recepciones": ["cantidad_recibida", "aux_cantidad_solicitada", "aux_faltante_aclaraciones"],
        "ventas": ["cantidad_vendida", "importe_venta", "aux_importe_total_amount", "aux_descuentos"],
    }
    # Llave que identifica un registro único en cada fuente (para detectar duplicados).
    KEY_COLUMNS = {
        "pedidos": ["id_pedido", "id_linea"],
        "recepciones": ["id_recepcion", "id_linea"],
        "tiendas": ["id_tienda"],
        "productos": ["id_producto"],
    }
    # Columnas de texto que se homologan a mayúsculas para que "Cedis" y "CEDIS" sean lo mismo.
    LABEL_COLUMNS = {
        "pedidos": ["id_canal", "estado_pedido", "aux_categoria_linea", "aux_unidad_captura"],
        "recepciones": ["estado_recepcion", "aux_canal"],
        "tiendas": ["region", "estatus", "aux_territorio"],
        "productos": ["categoria", "subcategoria", "tipo_envase", "estatus"],
    }
    # Etiquetas que significan lo mismo pero llegaron escritas distinto.
    LABEL_EQUIVALENCES = {"MERCADERIAS": "MERCADERIA"}
    # Estados de recepción que sí representan mercancía entregada.
    DELIVERED_STATUSES = {"RECIBIDA_COMPLETA", "RECIBIDA_PARCIAL", "SOBREENTREGA"}

    def __init__(self, outlier_iqr_factor: float = 1.5, winsor_quantile: float = 0.999):
        self.outlier_iqr_factor = outlier_iqr_factor
        self.winsor_quantile = winsor_quantile
        # La bitácora se reinicia en cada llamada a clean().
        self.report = CleaningReport()

    # ------------------------------------------------------------------ paso 1: tipos
    @staticmethod
    def _clean_frame(frame: pd.DataFrame, date_columns: list[str], numeric_columns: list[str]) -> pd.DataFrame:
        # Trabajamos sobre una copia para no alterar los archivos originales.
        clean = frame.copy()

        # Quitamos espacios y convertimos cadenas vacías o marcadores en nulos.
        for column in clean.columns:
            clean[column] = clean[column].astype("string").str.strip()
            clean[column] = clean[column].replace({"": pd.NA, "NA": pd.NA, "NULL": pd.NA})

        # Esta lista contiene las columnas de fecha de la fuente que estamos procesando.
        # Las fechas inválidas se convierten en NaT y se reportan posteriormente.
        for column in date_columns:
            if column in clean:
                clean[column] = pd.to_datetime(clean[column], errors="coerce")

        # Esta lista contiene cantidades e importes que deben quedar como números.
        # Los valores inválidos se convierten en NaN.
        for column in numeric_columns:
            if column in clean:
                # Se fuerza decimal: si todos los valores son enteros pandas crearía una columna
                # entera y después no aceptaría topes ni medianas con decimales.
                clean[column] = pd.to_numeric(clean[column], errors="coerce").astype("Float64")
        return clean

    def _normalize_types(self, name: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Aplica la conversión de tipos y registra cuántos valores no se pudieron convertir."""
        date_columns = self.DATE_COLUMNS.get(name, [])
        numeric_columns = self.NUMERIC_COLUMNS.get(name, [])
        clean = self._clean_frame(frame, date_columns, numeric_columns)
        for column in date_columns + numeric_columns:
            if column in clean:
                # Un valor que tenía texto y quedó nulo es un valor que no se pudo interpretar.
                had_text = frame[column].astype("string").str.strip().replace({"": pd.NA, "NA": pd.NA, "NULL": pd.NA}).notna()
                invalid = int((had_text & clean[column].isna()).sum())
                if invalid:
                    self.report.add(name, "tipos", f"valor_no_convertible:{column}", invalid, "Se dejó como nulo para tratarlo después")
        return clean

    # ------------------------------------------------------------------ paso 2: duplicados
    def _drop_duplicates(self, name: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Quita filas repetidas: primero las idénticas y después las que repiten la llave."""
        exact = int(frame.duplicated().sum())
        result = frame.drop_duplicates()
        self.report.add(name, "duplicados", "fila_identica", exact, "Se conserva la primera aparición")

        key = [column for column in self.KEY_COLUMNS.get(name, []) if column in result]
        if key:
            repeated = int(result.duplicated(key).sum())
            result = result.drop_duplicates(key, keep="first")
            self.report.add(name, "duplicados", "llave_repetida:" + "+".join(key), repeated, "Se conserva la primera aparición")
        return result.reset_index(drop=True)

    # ------------------------------------------------------------------ paso 3: inconsistencias
    def _fix_inconsistencies(self, name: str, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame

        # a) Etiquetas: mismas categorías escritas con distinta capitalización o en plural.
        for column in self.LABEL_COLUMNS.get(name, []):
            if column not in result:
                continue
            before = result[column]
            after = before.str.upper().replace(self.LABEL_EQUIVALENCES)
            changed = int((before.fillna("") != after.fillna("")).sum())
            result[column] = after
            if changed:
                self.report.add(name, "inconsistencias", f"etiqueta_homologada:{column}", changed, "Mayúsculas y equivalencias (p. ej. MERCADERIAS -> MERCADERIA)")

        # b) Códigos de producto: el mismo código de barras aparece con y sin ceros a la izquierda.
        if "id_producto" in result:
            before = result["id_producto"]
            stripped = before.str.lstrip("0")
            # Si el código era solo ceros se respeta el original para no dejarlo vacío.
            after = stripped.where(stripped.str.len() > 0, before)
            changed = int((before.fillna("") != after.fillna("")).sum())
            result["id_producto"] = after
            if changed:
                self.report.add(name, "inconsistencias", "codigo_producto_sin_ceros_izquierda", changed, "Evita que un mismo producto cuente como dos")

        # c) Códigos de tienda: "6046 - L" y "6046-L" son la misma tienda.
        if "id_tienda" in result:
            before = result["id_tienda"]
            after = before.str.replace(r"\s*-\s*", "-", regex=True).str.upper()
            changed = int((before.fillna("") != after.fillna("")).sum())
            result["id_tienda"] = after
            if changed:
                self.report.add(name, "inconsistencias", "codigo_tienda_homologado", changed, "Se quitan espacios alrededor del guion")

        # d) Cantidades negativas: no tienen sentido físico; se anulan para que no resten unidades.
        for column in ("cantidad_solicitada", "cantidad_cancelada", "cantidad_recibida", "cantidad_vendida"):
            if column in result:
                negative = result[column] < 0
                if negative.any():
                    result.loc[negative, column] = np.nan
                self.report.add(name, "inconsistencias", f"cantidad_negativa:{column}", int(negative.sum()), "Se convierte en nulo")

        # e) Al homologar códigos pueden aparecer llaves repetidas en los catálogos.
        if name in ("productos", "tiendas"):
            key = self.KEY_COLUMNS[name]
            repeated = int(result.duplicated(key).sum())
            if repeated:
                result = result.drop_duplicates(key, keep="first").reset_index(drop=True)
                self.report.add(name, "duplicados", "llave_repetida_tras_homologar", repeated, "Mismo código con y sin ceros a la izquierda")
        return result

    # ------------------------------------------------------------------ paso 4: faltantes
    def _impute_missing(self, values: dict[str, pd.DataFrame]) -> None:
        orders = values["pedidos"]
        receipts = values["recepciones"]

        # a) Precio unitario en cero o vacío: se toma la mediana del mismo producto y,
        #    si el producto nunca tuvo precio, la mediana de su categoría.
        if "aux_precio_unitario" in orders:
            price = orders["aux_precio_unitario"].where(orders["aux_precio_unitario"] > 0)
            missing = price.isna()
            by_product = price.groupby(orders["id_producto"]).transform("median")
            group = orders["aux_categoria_linea"] if "aux_categoria_linea" in orders else orders["id_canal"]
            by_category = price.groupby(group).transform("median")
            orders["aux_precio_unitario"] = price.fillna(by_product).fillna(by_category).fillna(price.median())
            orders["precio_imputado"] = missing
            self.report.add("pedidos", "faltantes", "precio_unitario_cero_o_vacio", int(missing.sum()), "Mediana del producto; si no existe, de la categoría")

        # b) Unidad de captura vacía: se etiqueta explícitamente en lugar de dejar el hueco.
        if "aux_unidad_captura" in orders:
            missing = orders["aux_unidad_captura"].isna()
            orders["aux_unidad_captura"] = orders["aux_unidad_captura"].fillna("NO_CAPTURADA")
            self.report.add("pedidos", "faltantes", "unidad_captura_vacia", int(missing.sum()), "Etiqueta NO_CAPTURADA")

        # c) Recepciones entregadas pero sin fecha: la mercancía sí llegó, así que no deben contarse
        #    como no surtidas. Se estima la fecha con el tiempo de entrega típico de su canal.
        if {"fecha_recepcion", "estado_recepcion"}.issubset(receipts.columns):
            order_dates = orders.drop_duplicates(["id_pedido", "id_linea"]).set_index(["id_pedido", "id_linea"])["fecha_pedido"]
            receipt_index = pd.MultiIndex.from_frame(receipts[["id_pedido", "id_linea"]])
            order_date = pd.Series(order_dates.reindex(receipt_index).to_numpy(), index=receipts.index)
            lead_days = (receipts["fecha_recepcion"] - order_date).dt.total_seconds() / 86400
            channel = receipts["aux_canal"] if "aux_canal" in receipts else pd.Series("TODOS", index=receipts.index)
            typical = lead_days.where(lead_days >= 0).groupby(channel).transform("median").fillna(lead_days.where(lead_days >= 0).median())
            delivered = receipts["estado_recepcion"].isin(self.DELIVERED_STATUSES)
            to_impute = delivered & receipts["fecha_recepcion"].isna() & order_date.notna() & typical.notna()
            receipts["fecha_recepcion_imputada"] = to_impute
            if to_impute.any():
                receipts.loc[to_impute, "fecha_recepcion"] = (order_date[to_impute] + pd.to_timedelta(typical[to_impute], unit="D")).dt.floor("s")
            self.report.add("recepciones", "faltantes", "entrega_sin_fecha", int(to_impute.sum()), "Fecha estimada = pedido + mediana de días de entrega del canal")
            not_delivered_without_date = int((~delivered & receipts["fecha_recepcion"].isna()).sum())
            self.report.add("recepciones", "faltantes", "no_entregada_sin_fecha", not_delivered_without_date, "Se conserva sin fecha: no hubo entrega que fechar")

        # d) Catálogos: los huecos descriptivos se etiquetan para no perder la fila en los cruces.
        for name, column, label in (("productos", "subcategoria", "SIN_SUBCATEGORIA"), ("tiendas", "region", "SIN_REGION")):
            frame = values.get(name)
            if frame is not None and column in frame:
                missing = frame[column].isna()
                frame[column] = frame[column].fillna(label)
                self.report.add(name, "faltantes", f"{column}_vacia", int(missing.sum()), f"Etiqueta {label}")

    # ------------------------------------------------------------------ paso 5: atípicos
    def _flag_outliers(self, name: str, frame: pd.DataFrame, column: str) -> None:
        """Marca y acota valores extremos sin borrar filas.

        Las cantidades de pedido son muy asimétricas (muchas líneas chicas y pocas enormes),
        por eso el rango intercuartílico se calcula sobre el logaritmo. La fila se conserva:
        un pedido grande es real, solo evitamos que domine el entrenamiento.
        """
        if column not in frame or frame[column].notna().sum() < 4:
            return
        log_value = np.log1p(frame[column].clip(lower=0))
        q1, q3 = log_value.quantile(0.25), log_value.quantile(0.75)
        upper = q3 + self.outlier_iqr_factor * (q3 - q1)
        is_outlier = log_value > upper
        cap = frame[column].quantile(self.winsor_quantile)
        frame[f"{column}_atipica"] = is_outlier.fillna(False)
        frame[f"{column}_acotada"] = frame[column].clip(upper=cap)
        self.report.add(name, "atipicos", f"{column}_fuera_de_rango_iqr", int(is_outlier.sum()), f"Marcadas (no eliminadas). Límite en unidades: {np.expm1(upper):,.0f}")
        self.report.add(name, "atipicos", f"{column}_acotada_p{self.winsor_quantile * 100:g}", int((frame[column] > cap).sum()), f"Columna auxiliar acotada a {cap:,.0f} unidades")

    # ------------------------------------------------------------------ orquestación
    def clean(self, bundle: DataBundle) -> DataBundle:
        # Aplicamos la misma limpieza a cada fuente disponible del DataBundle.
        self.report = CleaningReport()
        values = {}
        # Esta tupla fija el orden y los nombres de las fuentes que revisaremos.
        for name in ("pedidos", "recepciones", "tiendas", "productos", "ventas"):
            frame = getattr(bundle, name)
            if frame is not None:
                clean = self._normalize_types(name, frame)
                clean = self._drop_duplicates(name, clean)
                clean = self._fix_inconsistencies(name, clean)
                values[name] = clean

        # Los faltantes se tratan al final porque una imputación necesita cruzar pedidos y recepciones.
        self._impute_missing(values)
        self._flag_outliers("pedidos", values["pedidos"], "cantidad_solicitada")
        if "ventas" in values:
            self._flag_outliers("ventas", values["ventas"], "cantidad_vendida")

        # Devolvemos un nuevo contenedor con datos limpios, sin modificar el original.
        return DataBundle(**values)
