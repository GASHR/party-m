import pandas as pd

from src.party_m.data_cleaner import DataCleaner
from src.party_m.data_loader import DataBundle


def raw_bundle():
    """Datos crudos mínimos con un problema de cada tipo; todo llega como texto, igual que del CSV."""
    orders = pd.DataFrame({
        "id_pedido": ["1", "1", "2", "3"], "id_linea": ["1", "1", "1", "1"],
        "id_tienda": ["6046 - L", "6046 - L", "6046-L", "T2"], "id_producto": ["0075", "0075", "75", "P9"],
        "id_canal": ["cedis", "cedis", "CEDIS", "CEDIS"],
        "fecha_pedido": ["2026-01-01 10:00:00", "2026-01-01 10:00:00", "2026-01-02 10:00:00", "fecha-mala"],
        "cantidad_solicitada": ["10", "10", "12", "5000"], "cantidad_cancelada": ["0", "0", "0", "0"],
        "estado_pedido": ["ENTREGADO"] * 4, "aux_categoria_linea": ["MERCADERIAS", "MERCADERIAS", "MERCADERIA", "MERCADERIA"],
        "aux_precio_unitario": ["20", "20", "0", "15"],
    })
    receipts = pd.DataFrame({
        "id_recepcion": ["R1", "R2"], "id_pedido": ["1", "2"], "id_linea": ["1", "1"], "id_tienda": ["6046 - L", "6046-L"],
        "id_producto": ["0075", "75"], "fecha_recepcion": ["2026-01-03 00:00:00", ""], "cantidad_recibida": ["10", "12"],
        "estado_recepcion": ["RECIBIDA_COMPLETA", "RECIBIDA_COMPLETA"], "aux_canal": ["CEDIS", "CEDIS"],
    })
    stores = pd.DataFrame({"id_tienda": ["6046 - L", "T2"], "estatus": ["ACTIVA", "ACTIVA"], "region": ["norte 1", None]})
    products = pd.DataFrame({"id_producto": ["0075", "75", "P9"], "estatus": ["ACTIVO"] * 3, "categoria": ["MERCADERIA"] * 3, "subcategoria": ["DULCES", "DULCES", None]})
    return DataBundle(orders.astype("string"), receipts.astype("string"), stores.astype("string"), products.astype("string"))


def rule_count(cleaner, rule_prefix):
    frame = cleaner.report.to_frame()
    return int(frame.loc[frame["rule"].str.startswith(rule_prefix), "affected"].sum())


def test_cleaner_removes_duplicates_and_logs_them():
    cleaner = DataCleaner()
    clean = cleaner.clean(raw_bundle())
    assert len(clean.pedidos) == 3
    assert rule_count(cleaner, "fila_identica") == 1


def test_cleaner_homologates_labels_and_codes():
    cleaner = DataCleaner()
    clean = cleaner.clean(raw_bundle())
    assert set(clean.pedidos["aux_categoria_linea"]) == {"MERCADERIA"}
    assert set(clean.pedidos["id_canal"]) == {"CEDIS"}
    assert set(clean.pedidos["id_tienda"]) == {"6046-L", "T2"}
    # "0075" y "75" son el mismo producto: el catálogo queda con una sola fila para ese código.
    assert clean.productos["id_producto"].tolist().count("75") == 1


def test_cleaner_imputes_price_and_missing_delivery_date():
    cleaner = DataCleaner()
    clean = cleaner.clean(raw_bundle())
    order_two = clean.pedidos[clean.pedidos["id_pedido"] == "2"].iloc[0]
    assert order_two["aux_precio_unitario"] == 20  # mediana del mismo producto
    assert bool(order_two["precio_imputado"])
    receipt_two = clean.recepciones[clean.recepciones["id_pedido"] == "2"].iloc[0]
    assert pd.notna(receipt_two["fecha_recepcion"])
    assert bool(receipt_two["fecha_recepcion_imputada"])


def test_cleaner_flags_outliers_without_dropping_rows():
    orders = pd.DataFrame({
        "id_pedido": [str(i) for i in range(40)], "id_linea": ["1"] * 40, "id_tienda": ["T1"] * 40, "id_producto": ["P1"] * 40,
        "id_canal": ["CEDIS"] * 40, "fecha_pedido": ["2026-01-01"] * 40,
        "cantidad_solicitada": ["12"] * 20 + ["24"] * 19 + ["90000"], "estado_pedido": ["ENTREGADO"] * 40,
    }).astype("string")
    base = raw_bundle()
    cleaner = DataCleaner()
    clean = cleaner.clean(DataBundle(orders, base.recepciones, base.tiendas, base.productos))
    assert len(clean.pedidos) == 40
    assert int(clean.pedidos["cantidad_solicitada_atipica"].sum()) == 1
    assert clean.pedidos["cantidad_solicitada_acotada"].max() < 90000


def test_cleaner_does_not_modify_raw_bundle():
    bundle = raw_bundle()
    before = bundle.pedidos.copy()
    DataCleaner().clean(bundle)
    pd.testing.assert_frame_equal(bundle.pedidos, before)
