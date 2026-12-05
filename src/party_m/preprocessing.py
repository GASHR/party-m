"""Preprocesamiento para modelado: variables conocidas al pedir, historial sin fuga y partición temporal.

La regla que gobierna este módulo es una sola: para predecir una línea solo se puede usar
información que ya existía cuando la tienda levantó el pedido. Por eso el historial de un
producto o de una tienda se calcula con pedidos de al menos `history_lag_days` días antes.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_CLASS = "linea_incompleta"      # 1 = la línea no llegó completa (clasificación)
TARGET_REGRESSION = "fill_rate_acotado"  # proporción recibida entre 0 y 1 (regresión)


@dataclass
class ModelingDataset:
    """Contrato de salida: tablas listas para entrenar, probar y calificar pedidos abiertos."""

    train: pd.DataFrame
    test: pd.DataFrame
    open_lines: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]
    cutoff: pd.Timestamp
    notes: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    def summary(self) -> dict:
        return {
            "train_rows": len(self.train),
            "test_rows": len(self.test),
            "open_rows": len(self.open_lines),
            "cutoff": str(self.cutoff.date()),
            "train_incomplete_rate": float(self.train[TARGET_CLASS].mean()) if len(self.train) else None,
            "test_incomplete_rate": float(self.test[TARGET_CLASS].mean()) if len(self.test) else None,
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "notes": self.notes,
        }


class ModelingDatasetBuilder:
    """Convierte las líneas conciliadas en una tabla de modelado sin fuga de información."""

    # Variables que existen en el momento de capturar el pedido.
    BASE_NUMERIC = [
        "log_cantidad", "log_precio", "log_importe_linea", "lineas_en_pedido", "log_unidades_pedido",
        "participacion_linea", "mes_pedido", "dia_semana_pedido", "hora_pedido", "antiguedad_tienda_dias",
        "cantidad_atipica",
    ]
    # Historial previo: qué tan seguido falló antes el producto, la tienda, la pareja y el canal.
    HISTORY_KEYS = {
        "producto": ["id_producto"],
        "tienda": ["id_tienda"],
        "tienda_producto": ["id_tienda", "id_producto"],
        "region_producto": ["region", "id_producto"],   # los faltantes de inventario suelen ser regionales
        "canal": ["id_canal"],
    }
    # Grupos para los que además se mide el comportamiento reciente (últimos `history_window_days`).
    RECENT_KEYS = ("producto", "tienda", "region_producto")
    CATEGORICAL = ["id_canal", "aux_categoria_linea", "aux_unidad_captura", "region", "subcategoria", "tipo_envase"]

    def __init__(self, history_lag_days: int = 7, history_window_days: int = 30, test_fraction: float = 0.2, use_history: bool = True):
        self.history_lag_days = history_lag_days
        self.history_window_days = history_window_days
        self.test_fraction = test_fraction
        self.use_history = use_history

    # ------------------------------------------------------------------ variables del pedido
    @staticmethod
    def _order_time_features(lines: pd.DataFrame) -> pd.DataFrame:
        data = lines.copy()
        quantity_column = "cantidad_solicitada_acotada" if "cantidad_solicitada_acotada" in data else "cantidad_solicitada"
        quantity = pd.to_numeric(data[quantity_column], errors="coerce").astype(float)
        price = pd.to_numeric(data["aux_precio_unitario"], errors="coerce").astype(float) if "aux_precio_unitario" in data else pd.Series(np.nan, index=data.index)

        # El logaritmo comprime la cola larga de cantidades e importes.
        data["log_cantidad"] = np.log1p(quantity)
        data["log_precio"] = np.log1p(price)
        data["log_importe_linea"] = np.log1p(quantity * price)

        # Tamaño del pedido completo: se conoce en cuanto la tienda termina de capturarlo.
        by_order = quantity.groupby(data["id_pedido"])
        data["lineas_en_pedido"] = by_order.transform("size").astype(float)
        order_units = by_order.transform("sum")
        data["log_unidades_pedido"] = np.log1p(order_units)
        data["participacion_linea"] = (quantity / order_units.where(order_units > 0)).fillna(0.0)

        # Antigüedad: días desde el primer pedido que se le conoce a la tienda.
        first_order = data.groupby("id_tienda")["fecha_pedido"].transform("min")
        data["antiguedad_tienda_dias"] = (data["fecha_pedido"] - first_order).dt.total_seconds() / 86400
        flag = data["cantidad_solicitada_atipica"] if "cantidad_solicitada_atipica" in data else False
        data["cantidad_atipica"] = pd.Series(flag, index=data.index).fillna(False).astype(float)
        for column in ("mes_pedido", "dia_semana_pedido", "hora_pedido"):
            data[column] = data[column].astype(float)
        return data

    # ------------------------------------------------------------------ historial sin fuga
    def _history(self, data: pd.DataFrame, known: pd.DataFrame, keys: list[str], name: str, with_recent: bool) -> None:
        """Agrega a `data` la tasa histórica de líneas incompletas del grupo `keys`.

        `known` son las líneas con resultado definitivo. Se acumulan por día y a cada línea se le
        pega el acumulado vigente `history_lag_days` antes de su pedido, de modo que nunca ve
        su propio resultado ni el de pedidos demasiado recientes para conocerse.
        """
        daily = (
            known.groupby(keys + ["dia_pedido"], as_index=False)
            .agg(lineas=(TARGET_CLASS, "size"), incompletas=(TARGET_CLASS, "sum"))
            .sort_values("dia_pedido")
        )
        daily["acum_lineas"] = daily.groupby(keys)["lineas"].cumsum().astype(float)
        daily["acum_incompletas"] = daily.groupby(keys)["incompletas"].cumsum().astype(float)
        lookup = daily[keys + ["dia_pedido", "acum_lineas", "acum_incompletas"]].rename(columns={"dia_pedido": "dia_historial"})

        def accumulated_at(days_back: int) -> pd.DataFrame:
            left = data[keys].copy()
            left["fila"] = np.arange(len(data))
            left["corte"] = data["dia_pedido"] - pd.to_timedelta(days_back, unit="D")
            left = left.sort_values("corte")
            merged = pd.merge_asof(left, lookup, left_on="corte", right_on="dia_historial", by=keys, allow_exact_matches=True)
            return merged.sort_values("fila")[["acum_lineas", "acum_incompletas"]].fillna(0.0).reset_index(drop=True)

        current = accumulated_at(self.history_lag_days)
        lines = current["acum_lineas"].to_numpy()
        incomplete = current["acum_incompletas"].to_numpy()
        data[f"hist_{name}_lineas"] = np.log1p(lines)
        # Sin historial la tasa queda vacía; el imputador la reemplaza y el conteo en cero avisa al modelo.
        data[f"hist_{name}_tasa"] = np.where(lines > 0, incomplete / np.where(lines > 0, lines, 1), np.nan)

        if with_recent:
            older = accumulated_at(self.history_lag_days + self.history_window_days)
            recent_lines = lines - older["acum_lineas"].to_numpy()
            recent_incomplete = incomplete - older["acum_incompletas"].to_numpy()
            data[f"rec_{name}_tasa"] = np.where(recent_lines > 0, recent_incomplete / np.where(recent_lines > 0, recent_lines, 1), np.nan)

    # ------------------------------------------------------------------ armado y partición
    def build(self, order_lines: pd.DataFrame, tiendas: Optional[pd.DataFrame] = None, productos: Optional[pd.DataFrame] = None) -> ModelingDataset:
        # RETRO DE LA PROFESORA (punto 2): aquí se decide qué líneas llegan al modelo. Entran las elegibles
        # (para entrenar y probar) y las de pedidos abiertos (solo para calificarlas). Los registros
        # incompletos y los cancelados no entran, porque no tienen un resultado confiable.
        open_mask = order_lines["pedido_abierto"] if "pedido_abierto" in order_lines else False
        universe = order_lines[(order_lines["linea_elegible_modelo"] | open_mask) & order_lines["cantidad_solicitada_valida"]].copy()
        universe = universe.sort_values(["fecha_pedido", "id_pedido", "id_linea"]).reset_index(drop=True)
        universe["dia_pedido"] = universe["fecha_pedido"].dt.normalize()
        universe[TARGET_CLASS] = universe[TARGET_CLASS].astype(int)

        data = self._order_time_features(universe)

        # Atributos estables de catálogo. No se usa el estatus del producto ni de la tienda porque
        # es una fotografía actual: un producto dado de baja después revelaría el futuro.
        if tiendas is not None and "region" in tiendas and "region" not in data:
            data = data.merge(tiendas[["id_tienda", "region"]].drop_duplicates("id_tienda"), on="id_tienda", how="left")
        if "region" in data:
            data["region"] = data["region"].astype("object").where(data["region"].notna(), "SIN_DATO")
        if productos is not None:
            catalog_columns = [column for column in ("subcategoria", "tipo_envase") if column in productos]
            data = data.merge(productos[["id_producto"] + catalog_columns].drop_duplicates("id_producto"), on="id_producto", how="left")

        numeric = list(self.BASE_NUMERIC)
        notes = ["Partición cronológica por fecha de pedido; todas las líneas de un pedido quedan del mismo lado."]
        if self.use_history:
            known = data[data["linea_elegible_modelo"]]
            for name, keys in self.HISTORY_KEYS.items():
                if not set(keys).issubset(data.columns):
                    continue
                with_recent = name in self.RECENT_KEYS
                self._history(data, known, keys, name, with_recent)
                numeric += [f"hist_{name}_tasa", f"hist_{name}_lineas"] + ([f"rec_{name}_tasa"] if with_recent else [])
            notes.append(f"Historial calculado solo con pedidos de al menos {self.history_lag_days} días antes; ventana reciente de {self.history_window_days} días.")
        else:
            notes.append("Configuración sin variables de historial (solo datos del propio pedido).")

        categorical = [column for column in self.CATEGORICAL if column in data]
        for column in categorical:
            data[column] = data[column].astype("object").where(data[column].notna(), "SIN_DATO")
        data[numeric] = data[numeric].astype(float)

        closed = data[data["linea_elegible_modelo"]]
        # RETRO DE LA PROFESORA (punto 2): las líneas de pedidos abiertos se guardan aparte. El modelo les
        # calcula un riesgo, pero nunca aprende de ellas ni se evalúa con ellas.
        open_lines = data[~data["linea_elegible_modelo"]].copy()
        # El corte es una fecha: lo anterior entrena y lo posterior prueba, como ocurriría en operación.
        cutoff = closed["dia_pedido"].quantile(1 - self.test_fraction, interpolation="nearest")
        train = closed[closed["dia_pedido"] < cutoff].copy()
        test = closed[closed["dia_pedido"] >= cutoff].copy()
        return ModelingDataset(train, test, open_lines, numeric, categorical, pd.Timestamp(cutoff), notes)

    # ------------------------------------------------------------------ transformador de scikit-learn
    @staticmethod
    def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
        """Imputa, escala y codifica. Se ajusta solo con entrenamiento dentro de cada Pipeline."""
        numeric_steps = Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ])
        categorical_steps = Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="SIN_DATO")),
            # Las categorías con menos de 50 líneas se agrupan para no crear columnas casi vacías.
            ("codificar", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)),
        ])
        return ColumnTransformer([
            ("numericas", numeric_steps, numeric),
            ("categoricas", categorical_steps, categorical),
        ])
