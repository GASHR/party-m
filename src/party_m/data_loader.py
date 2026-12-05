"""Carga de archivos csv para separar entre datos crudos y procesados."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class DataBundle:
    pedidos: pd.DataFrame
    recepciones: pd.DataFrame
    tiendas: pd.DataFrame
    productos: pd.DataFrame
    ventas: Optional[pd.DataFrame] = None


class DataLoader:
    """Leemos archvio por archivo separado y conservando los identificadores como texto en un diccionario"""

    REQUIRED_FILES = {
        "pedidos": "pedidos.csv",
        "recepciones": "recepciones.csv",
        "tiendas": "tiendas.csv",
        "productos": "productos.csv",
    }
    #recibimos y guardamos la ruta de los archivos
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    #leemos el archivo con pandas si no existe mandamos el mensaje que no se encontro el archivo
    def _read_csv(self, filename: str) -> pd.DataFrame:
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo requerido: {path}")
        return pd.read_csv(path, encoding="utf-8-sig", dtype="string", low_memory=False)

    #carga los archivos del directorio, e intenta agruparlo en un objeto DataBundle para trabajar
    #con ellos de manera organizada
    def load(self) -> DataBundle:
        loaded = {
            name: self._read_csv(filename)
            for name, filename in self.REQUIRED_FILES.items()
        }
        sales_path = self.data_dir / "ventas.csv"
        ventas = self._read_csv("ventas.csv") if sales_path.exists() else None
        return DataBundle(ventas=ventas, **loaded)
