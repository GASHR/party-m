import numpy as np
import pandas as pd
import pytest

from src.party_m.model_evaluator import ModelEvaluator
from src.party_m.model_trainer import ModelTrainer
from src.party_m.preprocessing import TARGET_CLASS, ModelingDatasetBuilder
from src.party_m.segmentation import StoreSegmenter


def synthetic_lines(n_days: int = 120, seed: int = 7) -> pd.DataFrame:
    """Líneas sintéticas donde el producto P_MALO falla casi siempre: el historial debe detectarlo."""
    rng = np.random.default_rng(seed)
    rows = []
    for date in pd.date_range("2026-01-01", periods=n_days, freq="D"):
        day = (date - pd.Timestamp("2026-01-01")).days
        for store in range(12):
            order = f"{store}-{day}"
            for line, product in enumerate(["P_BUENO", "P_MALO", "P_MEDIO"], start=1):
                fail_probability = {"P_BUENO": 0.05, "P_MALO": 0.85, "P_MEDIO": 0.30}[product]
                failed = rng.random() < fail_probability
                requested = float(rng.integers(6, 60)) * (4 if store < 4 else 1)
                rows.append({
                    "id_pedido": order, "id_linea": str(line), "id_tienda": f"T{store}", "id_producto": product,
                    "id_canal": "CEDIS" if store % 2 else "CERVECERIA", "aux_categoria_linea": "CERVEZA" if product == "P_BUENO" else "MERCADERIA",
                    "fecha_pedido": date.replace(hour=10), "cantidad_solicitada": requested,
                    "cantidad_recibida_acumulada": 0.0 if failed else requested, "aux_precio_unitario": 20.0,
                    "linea_incompleta": failed, "fill_rate_acotado": 0.0 if failed else 1.0,
                    "linea_elegible_modelo": True, "pedido_abierto": False, "cantidad_solicitada_valida": True,
                    "mes_pedido": date.month, "dia_semana_pedido": date.dayofweek, "hora_pedido": 10,
                })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def dataset():
    return ModelingDatasetBuilder(history_lag_days=7, history_window_days=30, test_fraction=0.2).build(synthetic_lines())


def test_split_is_chronological_and_keeps_orders_together(dataset):
    assert dataset.train["fecha_pedido"].max() < dataset.test["fecha_pedido"].min()
    assert set(dataset.train["id_pedido"]).isdisjoint(dataset.test["id_pedido"])


def test_history_never_uses_recent_or_future_outcomes():
    lines = synthetic_lines(n_days=30)
    builder = ModelingDatasetBuilder(history_lag_days=7, test_fraction=0.2)
    base = pd.concat([builder.build(lines).train, builder.build(lines).test])
    # Se invierte el resultado de los últimos 7 días: ninguna variable de historial debe cambiar,
    # porque esos pedidos son demasiado recientes para conocerse al momento de pedir.
    changed = lines.copy()
    recent = changed["fecha_pedido"] >= changed["fecha_pedido"].max().normalize() - pd.to_timedelta(6, unit="D")
    changed.loc[recent, "linea_incompleta"] = ~changed.loc[recent, "linea_incompleta"]
    other = pd.concat([builder.build(changed).train, builder.build(changed).test])
    history = [column for column in base if column.startswith(("hist_", "rec_"))]
    pd.testing.assert_frame_equal(base[history].reset_index(drop=True), other[history].reset_index(drop=True))


def test_first_days_have_no_history(dataset):
    first_day = dataset.train[dataset.train["fecha_pedido"] < pd.Timestamp("2026-01-02")]
    assert first_day["hist_producto_tasa"].isna().all()
    assert (first_day["hist_producto_lineas"] == 0).all()


def test_classification_beats_baseline_on_learnable_signal(dataset):
    result = ModelTrainer(random_state=1, cv_splits=3).train_classification(dataset)
    metrics = result.metrics.set_index("modelo")
    assert result.status == "OK"
    assert metrics.loc[result.best_model, "roc_auc"] > 0.75
    assert metrics.loc["linea_base", "roc_auc"] == pytest.approx(0.5)
    assert result.extras["importance"].iloc[0]["variable"].startswith(("hist_", "rec_"))


def test_evaluator_classification_metrics_match_manual_count():
    metrics = ModelEvaluator().evaluate_classification([1, 1, 0, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.3], threshold=0.5)
    assert (metrics["vp"], metrics["fp"], metrics["fn"], metrics["vn"]) == (1, 1, 1, 2)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)


def test_segmenter_separates_big_and_small_stores():
    result = StoreSegmenter(k_min=2, k_max=4, min_lines=10, random_state=1).fit(synthetic_lines())
    assert result.status == "OK"
    profiles = result.profiles.set_index("id_tienda")
    # Las tiendas T0 a T3 piden cuatro veces más: deben quedar juntas y separadas de las chicas.
    assert profiles.loc[["T0", "T1", "T2", "T3"], "segmento"].nunique() == 1
    assert profiles.loc["T0", "segmento"] != profiles.loc["T8", "segmento"]
    assert 0 < result.k_selection["silhouette"].max() <= 1
