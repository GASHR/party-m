import pandas as pd

from src.party_m.data_loader import DataBundle
from src.party_m.data_validator import DataValidator


def test_validator_detects_missing_receipt_coverage_and_negative_quantity():
    orders = pd.DataFrame({
        "id_pedido": ["1", "2"], "id_linea": ["1", "1"], "id_tienda": ["T1", "T1"],
        "id_producto": ["P1", "P2"], "id_canal": ["CEDIS", "CEDIS"],
        "fecha_pedido": ["2026-01-01", "2026-01-02"], "cantidad_solicitada": [10, 20],
        "estado_pedido": ["ENTREGADO", "ENTREGADO"],
    })
    receipts = pd.DataFrame({
        "id_recepcion": ["R1"], "id_pedido": ["1"], "id_linea": ["1"], "id_tienda": ["T1"],
        "id_producto": ["P1"], "fecha_recepcion": ["2026-01-03"], "cantidad_recibida": [-1],
        "estado_recepcion": ["RECIBIDA_PARCIAL"],
    })
    stores = pd.DataFrame({"id_tienda": ["T1"], "estatus": ["ACTIVA"]})
    products = pd.DataFrame({"id_producto": ["P1", "P2"], "estatus": ["ACTIVO", "ACTIVO"]})
    report = DataValidator().validate(DataBundle(orders, receipts, stores, products))
    rules = {issue.rule for issue in report.issues}
    assert "receipt_coverage" in rules
    assert "non_negative_quantity" in rules
