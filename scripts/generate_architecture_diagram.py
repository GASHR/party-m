"""Dibuja el diagrama de arquitectura del framework (outputs/figures/arquitectura_framework.png)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.party_m.figures import plt

EDGE = "#005B4D"
COLORS = {"fuente": "#DDEBF7", "datos": "#E2EFDA", "negocio": "#FFF2CC", "analisis": "#FCE4D6", "modelo": "#E4DFEC", "salida": "#D9EAD3"}

# (texto, color, columna, fila)
BOXES = [
    ("CSV crudos\ndata/raw", "fuente", 0, 2.2), ("DataLoader\ncarga", "datos", 1, 2.2), ("DataValidator\nestructura y calidad", "datos", 2, 2.2),
    ("DataCleaner\nlimpieza + bitácora", "datos", 3, 2.2), ("FeatureBuilder\nreglas de negocio", "negocio", 4, 2.2), ("ExploratoryAnalyzer\nvisualización", "analisis", 5, 2.2),
    ("ModelingDatasetBuilder\npreprocesamiento\ny partición temporal", "negocio", 0, 0.4),
    ("ClassificationTask\nRegressionTask\nStoreSegmenter", "modelo", 1, 0.4), ("ModelEvaluator\nExperimentRunner", "modelo", 2, 0.4),
    ("ModelVisualizer\ngráficas + lectura", "analisis", 3, 0.4), ("DecisionAdvisor\nrecomendaciones", "salida", 4, 0.4), ("ReportGenerator\ntablas, reportes\ny modelo", "salida", 5, 0.4),
]
WIDTH, HEIGHT, STEP = 2.5, 0.85, 3.0


def draw() -> Path:
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(-0.3, 5 * STEP + WIDTH + 0.3)
    ax.set_ylim(-1.05, 3.6)
    ax.axis("off")
    centers = []
    for text, kind, column, row in BOXES:
        x, y = column * STEP, row
        ax.add_patch(FancyBboxPatch((x, y), WIDTH, HEIGHT, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=COLORS[kind], edgecolor=EDGE, linewidth=1.6))
        ax.text(x + WIDTH / 2, y + HEIGHT / 2, text, ha="center", va="center", fontsize=9, color="#1F1F1F")
        centers.append((x, y))
    arrow = {"arrowstyle": "->", "mutation_scale": 16, "color": EDGE, "linewidth": 1.6}
    for index in range(len(BOXES) - 1):
        (x0, y0), (x1, y1) = centers[index], centers[index + 1]
        if y0 == y1:
            ax.add_patch(FancyArrowPatch((x0 + WIDTH, y0 + HEIGHT / 2), (x1, y1 + HEIGHT / 2), **arrow))
        else:
            # Cambio de renglón: la tabla de líneas baja al preprocesamiento.
            start_x, middle_y, end_x = centers[4][0] + WIDTH / 2, 1.85, x1 + WIDTH / 2
            ax.plot([start_x, start_x, end_x], [centers[4][1], middle_y, middle_y], color=EDGE, linewidth=1.6)
            ax.add_patch(FancyArrowPatch((end_x, middle_y), (end_x, y1 + HEIGHT), **arrow))
    ax.text(0, 3.25, "Datos y exploración", fontsize=11, fontweight="bold", color=EDGE)
    ax.text(STEP, 1.42, "Modelado, evaluación y decisión", fontsize=11, fontweight="bold", color=EDGE)
    ax.add_patch(FancyBboxPatch((0, -0.85), 5 * STEP + WIDTH, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#F2F2F2", edgecolor=EDGE, linewidth=1.2, linestyle="--"))
    ax.text((5 * STEP + WIDTH) / 2, -0.55, "PartyMPipeline (orquestador)   ·   PipelineConfig ← config/settings.yaml   ·   logging → outputs/logs   ·   pytest → tests/",
            ha="center", va="center", fontsize=10, color="#1F1F1F")
    ax.set_title("Arquitectura modular del framework Party-M", fontsize=14, fontweight="bold", color=EDGE)
    target = ROOT / "outputs" / "figures" / "arquitectura_framework.png"
    fig.savefig(target, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


if __name__ == "__main__":
    print(f"Diagrama guardado en {draw().relative_to(ROOT)}")
