"""Utilidades compartidas por los módulos que dibujan: estilo único y registro de figuras."""

import os
from dataclasses import dataclass
from pathlib import Path

# Guardamos la configuración de Matplotlib dentro de outputs para no contaminar el proyecto.
MPLCONFIGDIR = Path("outputs/.matplotlib").resolve()
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
import matplotlib

matplotlib.use("Agg")  # sin ventana: las figuras se guardan como archivo
import matplotlib.pyplot as plt
import seaborn as sns

# Paleta única para todo el reporte: verde institucional para lo principal y ámbar para el riesgo.
PRIMARY = "#005B4D"
SECONDARY = "#4F81BD"
RISK = "#C0504D"
NEUTRAL = "#8C8C8C"
ACCENT = "#E0A030"
MODEL_PALETTE = [NEUTRAL, SECONDARY, PRIMARY, ACCENT]


@dataclass
class FigureRecord:
    """Una figura siempre viaja con su título y su lectura: no hay gráfica sin interpretación."""

    path: Path
    title: str
    interpretation: str
    group: str = "exploracion"


def apply_style() -> None:
    sns.set_theme(style="whitegrid", font_scale=0.95)
    plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 100, "savefig.dpi": 160})


def save_figure(fig, directory: str | Path, filename: str, title: str, interpretation: str, group: str = "exploracion") -> FigureRecord:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    path = target / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return FigureRecord(path, title, interpretation, group)


def pct(value: float, decimals: int = 1) -> str:
    """Formatea una proporción como porcentaje legible."""
    return f"{value * 100:.{decimals}f} %"
