"""Configuración externa y reproducible del pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# Estados en los que el pedido ya terminó su ciclo y, por lo tanto, su resultado es definitivo.
# Los demás estados (en reparto, espera de pago, atendiendo...) siguen abiertos: todavía no
# sabemos si se van a surtir, así que no se pueden usar como ejemplos de incumplimiento.
DEFAULT_CLOSED_STATUSES = (
    "ENTREGADO",
    "ENTREGADO_SALDO_REINTEGRADO",
    "NO_ENTREGADO",
    "EVIDENCIA_INVALIDA",
    "RECIBIDO_ACLARACIONES",
    "RECEPCION_PARCIAL",
)


@dataclass(frozen=True)
class PipelineConfig:
    data_dir: Path = Path("data/raw")
    output_dir: Path = Path("outputs")
    receipt_window_days: Optional[int] = None
    closure_policy: str = "first_valid_delivery"
    min_sales_quantity: float = 0.0
    random_state: int = 42
    # --- Parámetros agregados para el proyecto final ---
    closed_order_statuses: tuple[str, ...] = DEFAULT_CLOSED_STATUSES
    history_lag_days: int = 7          # días de espera antes de usar el resultado de un pedido como historial
    history_window_days: int = 30      # ventana reciente para medir el comportamiento del producto y la tienda
    test_fraction: float = 0.2         # proporción final del calendario reservada para prueba
    cv_splits: int = 4                 # particiones de la validación cruzada temporal
    outlier_iqr_factor: float = 1.5    # multiplicador del rango intercuartílico para marcar atípicos
    winsor_quantile: float = 0.999     # percentil superior para acotar cantidades extremas
    cluster_k_min: int = 2
    cluster_k_max: int = 8
    min_store_lines: int = 30          # líneas mínimas para incluir una tienda en la segmentación
    run_experiments: bool = True       # pruebas con distintos parámetros (tarda un poco más)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Carga configuración sin ocultar valores inválidos."""
        config_path = Path(path)
        with config_path.open(encoding="utf-8") as file:
            values = yaml.safe_load(file) or {}

        receipt_window = values.get("receipt_window_days")
        if receipt_window is not None:
            receipt_window = int(receipt_window)
            if receipt_window <= 0:
                raise ValueError("receipt_window_days debe ser positivo o null")

        test_fraction = float(values.get("test_fraction", 0.2))
        if not 0.05 <= test_fraction <= 0.5:
            raise ValueError("test_fraction debe estar entre 0.05 y 0.5")
        k_min = int(values.get("cluster_k_min", 2))
        k_max = int(values.get("cluster_k_max", 8))
        if k_min < 2 or k_max < k_min:
            raise ValueError("cluster_k_min debe ser >= 2 y cluster_k_max >= cluster_k_min")
        history_lag = int(values.get("history_lag_days", 7))
        if history_lag < 1:
            raise ValueError("history_lag_days debe ser al menos 1 para no usar resultados del mismo día")

        return cls(
            data_dir=Path(values.get("data_dir", "data/raw")),
            output_dir=Path(values.get("output_dir", "outputs")),
            receipt_window_days=receipt_window,
            closure_policy=str(values.get("closure_policy", "first_valid_delivery")),
            min_sales_quantity=float(values.get("min_sales_quantity", 0.0)),
            random_state=int(values.get("random_state", 42)),
            closed_order_statuses=tuple(values.get("closed_order_statuses", DEFAULT_CLOSED_STATUSES)),
            history_lag_days=history_lag,
            history_window_days=int(values.get("history_window_days", 30)),
            test_fraction=test_fraction,
            cv_splits=int(values.get("cv_splits", 4)),
            outlier_iqr_factor=float(values.get("outlier_iqr_factor", 1.5)),
            winsor_quantile=float(values.get("winsor_quantile", 0.999)),
            cluster_k_min=k_min,
            cluster_k_max=k_max,
            min_store_lines=int(values.get("min_store_lines", 30)),
            run_experiments=bool(values.get("run_experiments", True)),
        )
