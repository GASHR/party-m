"""Salidas interpretables y archivos de trazabilidad de la ejecución."""

import json
from pathlib import Path
from typing import Any

import pandas as pd


def markdown_table(frame: pd.DataFrame, decimals: int = 3, max_rows: int = 30) -> str:
    """Convierte un DataFrame en tabla Markdown sin depender de librerías adicionales."""
    if frame is None or frame.empty:
        return "_Sin datos._"

    def fmt(value) -> str:
        if isinstance(value, bool):
            return "sí" if value else "no"
        if isinstance(value, float):
            if pd.isna(value):
                return ""
            return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.{decimals}f}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value).replace("|", "/")

    shown = frame.head(max_rows)
    lines = ["| " + " | ".join(str(column) for column in shown.columns) + " |", "|" + "|".join("---" for _ in shown.columns) + "|"]
    for row in shown.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(value.item() if hasattr(value, "item") else value) for value in row) + " |")
    if len(frame) > max_rows:
        lines.append(f"\n_Se muestran {max_rows} de {len(frame):,} filas._")
    return "\n".join(lines)


class ReportGenerator:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.reports_dir = self.output_dir / "reports"
        self.models_dir = self.output_dir / "models"
        self.processed_dir = self.output_dir.parent / "data" / "processed" if self.output_dir.name == "outputs" else self.output_dir / "processed"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def save_frame(self, frame: pd.DataFrame, filename: str) -> Path:
        path = self.processed_dir / filename
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def save_report_frame(self, frame: pd.DataFrame, filename: str) -> Path:
        path = self.reports_dir / filename
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def save_json(self, value: dict[str, Any], filename: str = "summary.json") -> Path:
        path = self.reports_dir / filename
        with path.open("w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2, default=str)
        return path

    def save_markdown(self, title: str, sections: list[tuple[str, str]], filename: str = "run_report.md") -> Path:
        path = self.reports_dir / filename
        lines = [f"# {title}", "", "Ejecución generada por el framework Party-M.", ""]
        for heading, content in sections:
            lines.extend([f"## {heading}", "", content, ""])
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def save_model(self, pipeline, filename: str = "modelo_clasificacion.joblib") -> Path:
        """Guarda el modelo entrenado (preprocesamiento incluido) para reutilizarlo sin reentrenar."""
        import joblib

        self.models_dir.mkdir(parents=True, exist_ok=True)
        path = self.models_dir / filename
        joblib.dump(pipeline, path, compress=3)  # comprimido: de ~44 MB a unos pocos MB
        return path

    def save_figure_notes(self, records, filename: str = "figuras_interpretacion.md") -> Path:
        """Deja por escrito la lectura de cada figura junto a su archivo."""
        titles = {"exploracion": "Exploración de datos", "modelos": "Desempeño de los modelos", "segmentacion": "Segmentación de tiendas"}
        lines = ["# Interpretación de las visualizaciones", ""]
        for group, title in titles.items():
            selected = [record for record in records if record.group == group]
            if not selected:
                continue
            lines += [f"## {title}", ""]
            for record in selected:
                lines += [f"### {record.title}", "", f"Archivo: `{record.path.as_posix()}`", "", record.interpretation, ""]
        path = self.reports_dir / filename
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def save_recommendations(self, recommendations: list[dict], filename: str = "recomendaciones.md") -> Path:
        lines = ["# Recomendaciones para la toma de decisiones", "", "Cada recomendación indica la evidencia que la sostiene y su límite.", ""]
        for item in recommendations:
            lines += [
                f"## {item['prioridad']}. {item['decision']}", "",
                f"- **Evidencia:** {item['evidencia']}",
                f"- **Acción propuesta:** {item['accion']}",
                f"- **Límite:** {item['limite']}", "",
            ]
        path = self.reports_dir / filename
        path.write_text("\n".join(lines), encoding="utf-8")
        return path
