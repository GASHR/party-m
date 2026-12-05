import pandas as pd

from src.party_m.data_loader import DataBundle
from src.party_m.feature_builder import FeatureBuilder


def sample_bundle():
    orders = pd.DataFrame({
        "id_pedido": ["1", "2"], "id_linea": ["1", "1"], "id_tienda": ["T1", "T1"],
        "id_producto": ["P1", "P2"], "id_canal": ["CEDIS", "CEDIS"],
        "fecha_pedido": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "cantidad_solicitada": [100.0, 50.0], "cantidad_cancelada": [0.0, 0.0],
        "cantidad_ajustada": [0.0, 0.0], "estado_pedido": ["ENTREGADO", "ENTREGADO"],
        "aux_categoria_linea": ["CERVEZA", "BOTANAS"],
    })
    receipts = pd.DataFrame({
        "id_recepcion": ["R1"], "id_pedido": ["1"], "id_linea": ["1"], "id_tienda": ["T1"],
        "id_producto": ["P1"], "fecha_recepcion": pd.to_datetime(["2026-01-03"]),
        "cantidad_recibida": [60.0], "estado_recepcion": ["RECIBIDA_PARCIAL"],
    })
    stores = pd.DataFrame({"id_tienda": ["T1"], "estatus": ["ACTIVA"]})
    products = pd.DataFrame({"id_producto": ["P1", "P2"], "descripcion": ["Uno", "Dos"], "categoria": ["A", "B"]})
    sales = pd.DataFrame({
        "id_tienda": ["T1", "T1"], "id_producto": ["P1", "P2"],
        "fecha_venta": pd.to_datetime(["2026-01-02", "2026-01-02"]),
        "cantidad_vendida": [10.0, 5.0], "importe_venta": [100.0, 50.0],
    })
    return DataBundle(orders, receipts, stores, products, sales)


def test_fill_rate_uses_received_quantity_and_keeps_unreceived_at_zero():
    result = FeatureBuilder().build_order_lines(sample_bundle())
    assert result.loc[result["id_pedido"] == "1", "fill_rate"].iloc[0] == 0.6
    assert result.loc[result["id_pedido"] == "2", "cantidad_recibida_acumulada"].iloc[0] == 0


def test_opportunity_categories_are_explicit():
    bundle = sample_bundle()
    features = FeatureBuilder().build(bundle)
    categories = set(features.opportunities["categoria_oportunidad"])
    assert "NO_SURTIDO_CON_POTENCIAL" in categories or "VENTA_SIN_ABASTECIMIENTO_REGISTRADO" in categories


def test_first_valid_delivery_closes_line_and_does_not_accumulate_later_delivery():
    bundle = sample_bundle()
    bundle.recepciones = pd.concat([
        bundle.recepciones,
        pd.DataFrame({
            "id_recepcion": ["R2"], "id_pedido": ["1"], "id_linea": ["1"], "id_tienda": ["T1"],
            "id_producto": ["P1"], "fecha_recepcion": pd.to_datetime(["2026-01-04"]),
            "cantidad_recibida": [40.0], "estado_recepcion": ["RECIBIDA_COMPLETA"],
        }),
    ], ignore_index=True)
    result = FeatureBuilder().build_order_lines(bundle)
    line = result.loc[result["id_pedido"] == "1"].iloc[0]
    assert line["cantidad_recibida_acumulada"] == 60.0
    assert line["cantidad_recibida_posterior_al_cierre"] == 40.0
    assert line["recepciones_posteriores_al_cierre"] == 1


def test_line_situation_separates_open_undelivered_and_incomplete_records():
    """RETRO DE LA PROFESORA: no todo lo que no llegó es incumplimiento observado.

    La prueba arma un caso de cada situación (entregada, no entregada, pedido sin entrega, abierta,
    registro incompleto y cancelada) y comprueba que cada una recibe su estado y que solo las que
    tienen resultado registrado quedan como elegibles para el modelo.
    """
    orders = pd.DataFrame({
        "id_pedido": ["A", "A", "B", "C", "D", "E"], "id_linea": ["1", "2", "1", "1", "1", "1"],
        "id_tienda": ["T1"] * 6, "id_producto": ["P1", "P2", "P1", "P1", "P1", "P1"], "id_canal": ["CEDIS"] * 6,
        "fecha_pedido": pd.to_datetime(["2026-01-01"] * 6),
        "cantidad_solicitada": [10.0] * 6, "cantidad_cancelada": [0.0] * 6, "cantidad_ajustada": [0.0] * 6,
        "estado_pedido": ["ENTREGADO", "ENTREGADO", "NO_ENTREGADO", "EN_REPARTO", "ENTREGADO", "CANCELADO"],
    })
    receipts = pd.DataFrame({
        "id_recepcion": ["R1", "R2", "R3"], "id_pedido": ["A", "A", "B"], "id_linea": ["1", "2", "1"],
        "id_tienda": ["T1"] * 3, "id_producto": ["P1", "P2", "P1"],
        "fecha_recepcion": pd.to_datetime(["2026-01-03"] * 3),
        "cantidad_recibida": [10.0, 0.0, 0.0],
        "estado_recepcion": ["RECIBIDA_COMPLETA", "NO_ENTREGADA", "NO_ENTREGADA"],
    })
    bundle = DataBundle(orders, receipts, pd.DataFrame({"id_tienda": ["T1"]}), pd.DataFrame({"id_producto": ["P1", "P2"]}), None)
    result = FeatureBuilder(closed_statuses=["ENTREGADO", "NO_ENTREGADO"]).build_order_lines(bundle)
    situation = result.set_index(["id_pedido", "id_linea"])["situacion_linea"].to_dict()
    assert situation == {
        ("A", "1"): "ENTREGADA_COMPLETA",
        ("A", "2"): "NO_ENTREGADA_EN_PEDIDO_ENTREGADO",   # incumplimiento observado: hay registro de no entrega
        ("B", "1"): "NO_ENTREGADA_PEDIDO_COMPLETO",       # pedido cerrado sin entrega
        ("C", "1"): "ABIERTA",                            # todavía sin resultado
        ("D", "1"): "REGISTRO_INCOMPLETO",                # cerrado pero sin registro: no se sabe qué pasó
        ("E", "1"): "CANCELADA",
    }
    eligible = result.set_index("id_pedido")["linea_elegible_modelo"]
    assert eligible.loc["A"].all() and eligible.loc["B"]
    assert not eligible.loc["C"] and not eligible.loc["D"] and not eligible.loc["E"]
