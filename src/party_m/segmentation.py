"""Modelo no supervisado: segmentación de tiendas por su comportamiento de abastecimiento.

El modelo supervisado dice qué línea está en riesgo; la segmentación dice a qué tipo de tienda
conviene darle un trato distinto. No hay etiqueta que predecir: los grupos salen de los datos.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .model_evaluator import ModelEvaluator


@dataclass
class SegmentationResult:
    status: str
    profiles: pd.DataFrame = field(default_factory=pd.DataFrame)        # una fila por tienda con su segmento
    k_selection: pd.DataFrame = field(default_factory=pd.DataFrame)     # métricas por número de grupos
    comparison: pd.DataFrame = field(default_factory=pd.DataFrame)      # K-Means contra jerárquico
    segment_summary: pd.DataFrame = field(default_factory=pd.DataFrame) # promedio de cada segmento
    best_k: Optional[int] = None
    explained_variance: list[float] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "status": self.status,
            "stores": len(self.profiles),
            "best_k": self.best_k,
            "k_selection": self.k_selection.round(4).to_dict(orient="records"),
            "comparison": self.comparison.round(4).to_dict(orient="records"),
            "segments": self.segment_summary.round(4).to_dict(orient="records"),
            "pca_explained_variance": [round(value, 4) for value in self.explained_variance],
            "notes": self.notes,
        }


class StoreSegmenter:
    """Agrupa tiendas con K-Means y contrasta el resultado con un agrupamiento jerárquico."""

    # Variables del perfil de tienda. Las de volumen entran en logaritmo por su cola larga.
    FEATURES = [
        "log_unidades", "log_pedidos", "unidades_por_pedido_log", "skus_distintos_log",
        "pct_lineas_incompletas", "fill_rate_ponderado", "participacion_cerveza", "participacion_cedis",
    ]

    def __init__(self, k_min: int = 2, k_max: int = 8, min_lines: int = 30, random_state: int = 42):
        self.k_min = k_min
        self.k_max = k_max
        self.min_lines = min_lines
        self.random_state = random_state
        self.evaluator = ModelEvaluator()

    def build_profiles(self, order_lines: pd.DataFrame) -> pd.DataFrame:
        """Resume cada tienda con sus líneas de resultado definitivo."""
        lines = order_lines[order_lines["linea_elegible_modelo"]].copy()
        lines["unidades_cerveza"] = lines["cantidad_solicitada"].where(lines["aux_categoria_linea"] == "CERVEZA", 0.0)
        lines["unidades_cedis"] = lines["cantidad_solicitada"].where(lines["id_canal"] == "CEDIS", 0.0)
        profile = lines.groupby("id_tienda").agg(
            lineas=("id_linea", "size"),
            pedidos=("id_pedido", "nunique"),
            unidades_solicitadas=("cantidad_solicitada", "sum"),
            unidades_recibidas=("cantidad_recibida_acumulada", "sum"),
            skus_distintos=("id_producto", "nunique"),
            pct_lineas_incompletas=("linea_incompleta", "mean"),
            unidades_cerveza=("unidades_cerveza", "sum"),
            unidades_cedis=("unidades_cedis", "sum"),
        ).reset_index()
        profile = profile[profile["lineas"] >= self.min_lines].copy()
        # Fill rate ponderado: suma de unidades, no promedio de porcentajes. Se acota por las sobreentregas.
        profile["fill_rate_ponderado"] = (profile["unidades_recibidas"] / profile["unidades_solicitadas"]).clip(upper=1.0)
        profile["participacion_cerveza"] = profile["unidades_cerveza"] / profile["unidades_solicitadas"]
        profile["participacion_cedis"] = profile["unidades_cedis"] / profile["unidades_solicitadas"]
        profile["unidades_faltantes"] = (profile["unidades_solicitadas"] - profile["unidades_recibidas"]).clip(lower=0.0)
        profile["log_unidades"] = np.log1p(profile["unidades_solicitadas"])
        profile["log_pedidos"] = np.log1p(profile["pedidos"])
        profile["unidades_por_pedido_log"] = np.log1p(profile["unidades_solicitadas"] / profile["pedidos"])
        profile["skus_distintos_log"] = np.log1p(profile["skus_distintos"])
        return profile.reset_index(drop=True)

    def fit(self, order_lines: pd.DataFrame) -> SegmentationResult:
        profiles = self.build_profiles(order_lines)
        k_max = min(self.k_max, len(profiles) - 1)
        if len(profiles) < 10 or k_max < self.k_min:
            return SegmentationResult("SKIPPED", notes=["No hay suficientes tiendas con historial para segmentar."])

        # K-Means mide distancias: sin escalar, las variables de mayor magnitud decidirían todo.
        matrix = StandardScaler().fit_transform(profiles[self.FEATURES])

        # 1) ¿Cuántos grupos? Se prueba un rango y se mide cada opción.
        rows, labels_by_k = [], {}
        for k in range(self.k_min, k_max + 1):
            model = KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit(matrix)
            labels_by_k[k] = model.labels_
            rows.append({"k": k, "inercia": float(model.inertia_), **self.evaluator.evaluate_clustering(matrix, model.labels_),
                         "tienda_min_por_grupo": int(np.bincount(model.labels_).min())})
        k_selection = pd.DataFrame(rows)
        # Se elige el mayor silhouette entre las opciones cuyos grupos tienen tamaño útil para operar.
        usable = k_selection[k_selection["tienda_min_por_grupo"] >= 5]
        best_k = int((usable if not usable.empty else k_selection).sort_values("silhouette", ascending=False).iloc[0]["k"])

        # 2) Mismo número de grupos con otro algoritmo, para ver si la estructura depende del método.
        hierarchical = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(matrix)
        comparison = pd.DataFrame([
            {"enfoque": "kmeans", "k": best_k, **self.evaluator.evaluate_clustering(matrix, labels_by_k[best_k])},
            {"enfoque": "jerarquico_ward", "k": best_k, **self.evaluator.evaluate_clustering(matrix, hierarchical)},
        ])

        # 3) PCA solo para dibujar: reduce las 8 variables a 2 ejes.
        pca = PCA(n_components=2, random_state=self.random_state)
        coordinates = pca.fit_transform(matrix)
        profiles["segmento"] = labels_by_k[best_k]
        profiles["pca_1"], profiles["pca_2"] = coordinates[:, 0], coordinates[:, 1]

        # Los segmentos se renumeran por volumen para que el 1 sea siempre el de mayor compra.
        order = profiles.groupby("segmento")["unidades_solicitadas"].sum().sort_values(ascending=False).index
        profiles["segmento"] = profiles["segmento"].map({old: new + 1 for new, old in enumerate(order)})

        segment_summary = profiles.groupby("segmento").agg(
            tiendas=("id_tienda", "size"),
            unidades_solicitadas=("unidades_solicitadas", "sum"),
            unidades_faltantes=("unidades_faltantes", "sum"),
            pedidos_promedio=("pedidos", "mean"),
            unidades_por_pedido=("unidades_solicitadas", lambda s: s.sum() / profiles.loc[s.index, "pedidos"].sum()),
            skus_promedio=("skus_distintos", "mean"),
            pct_lineas_incompletas=("pct_lineas_incompletas", "mean"),
            participacion_cerveza=("participacion_cerveza", "mean"),
            participacion_cedis=("participacion_cedis", "mean"),
        ).reset_index()
        total_requested = segment_summary["unidades_solicitadas"].sum()
        segment_summary["fill_rate_ponderado"] = 1 - segment_summary["unidades_faltantes"] / segment_summary["unidades_solicitadas"]
        segment_summary["participacion_volumen"] = segment_summary["unidades_solicitadas"] / total_requested
        segment_summary["participacion_faltante"] = segment_summary["unidades_faltantes"] / segment_summary["unidades_faltantes"].sum()

        return SegmentationResult(
            status="OK",
            profiles=profiles,
            k_selection=k_selection,
            comparison=comparison,
            segment_summary=segment_summary,
            best_k=best_k,
            explained_variance=[float(value) for value in pca.explained_variance_ratio_],
            feature_columns=list(self.FEATURES),
            notes=[
                f"Tiendas con al menos {self.min_lines} líneas de resultado definitivo.",
                "Variables estandarizadas; k elegido por silhouette entre opciones con grupos de 5 o más tiendas.",
            ],
        )
