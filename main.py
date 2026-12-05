"""Punto de entrada para ejecutar Party-M desde VS Code o una terminal.

Uso:
    python main.py                      # ejecución completa con config/settings.yaml
    python main.py --sin-experimentos   # omite las pruebas con distintos parámetros (más rápido)
    python main.py --config otra.yaml   # usa otra configuración
"""

import argparse
from dataclasses import replace

from src.party_m.config import PipelineConfig
from src.party_m.pipeline import PartyMPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Ejecuta el framework modular Party-M")
    parser.add_argument("--config", default="config/settings.yaml", help="Ruta al archivo YAML de configuración")
    parser.add_argument("--sin-experimentos", action="store_true", help="Omite las pruebas con distintos datos y parámetros")
    return parser.parse_args()


def print_console_summary(pipeline: PartyMPipeline) -> None:
    """Resumen breve en consola; el detalle queda en outputs/reports/run_report.md."""
    lines = pipeline.description["order_lines"]
    classification, regression, segmentation = pipeline.classification, pipeline.regression, pipeline.segmentation
    best = classification.metrics.set_index("modelo").loc[classification.best_model]
    base = classification.metrics.set_index("modelo").loc["linea_base"]
    best_regression = regression.metrics.set_index("modelo").loc[regression.best_model]
    impact = pipeline.decisions.alert_impact
    print("\n" + "=" * 78)
    print("RESUMEN DE LA EJECUCIÓN PARTY-M")
    print("=" * 78)
    print(f"Calidad      : {pipeline.quality.errors} errores, {pipeline.quality.warnings} advertencias")
    print(f"Limpieza     : {pipeline.cleaner.report.summary()['affected_by_step']}")
    print(f"Líneas       : {lines['eligible']:,} con resultado definitivo | {lines.get('open_lines', 0):,} de pedidos abiertos")
    print(f"Fill rate    : {lines['fill_rate_weighted']:.1%} ponderado | {lines['incomplete_rate']:.1%} de líneas incompletas")
    print(f"Partición    : {len(pipeline.dataset.train):,} entrenamiento | {len(pipeline.dataset.test):,} prueba (corte {pipeline.dataset.cutoff.date()})")
    print("-" * 78)
    print("CLASIFICACIÓN (clase positiva = línea incompleta), conjunto de prueba")
    print(classification.metrics[["modelo", "umbral", "exactitud", "precision", "recall", "f1", "roc_auc"]].round(3).to_string(index=False))
    print(f"Mejor modelo : {classification.best_model} | F1 {best['f1']:.3f} vs {base['f1']:.3f} de la línea base | ROC-AUC {best['roc_auc']:.3f}")
    print(f"Matriz conf. : VN {int(best['vn']):,} | FP {int(best['fp']):,} | FN {int(best['fn']):,} | VP {int(best['vp']):,}")
    print("-" * 78)
    print("REGRESIÓN (fill rate por línea), conjunto de prueba")
    print(regression.metrics.round(3).to_string(index=False))
    print(f"Mejor modelo : {regression.best_model} | R² {best_regression['r2']:.3f} | RMSE {best_regression['rmse']:.3f}")
    print("-" * 78)
    print(f"SEGMENTACIÓN : k = {segmentation.best_k} | silhouette {segmentation.k_selection.set_index('k').loc[segmentation.best_k, 'silhouette']:.3f}")
    print(segmentation.segment_summary[["segmento", "tiendas", "pedidos_promedio", "fill_rate_ponderado", "participacion_volumen", "participacion_faltante"]].round(3).to_string(index=False))
    print("-" * 78)
    print(f"ALERTA       : {impact['pct_lineas_alertadas']:.1%} de líneas alertadas cubre {impact['pct_faltante_capturado']:.1%} de las unidades faltantes")
    print(f"Pedidos abiertos calificados: {len(pipeline.decisions.open_orders):,} ({len(pipeline.decisions.open_lines):,} líneas)")
    print(f"Figuras      : {len(pipeline.figures)} en {pipeline.figures_dir}")
    print(f"Tiempos (s)  : {pipeline.timings}")
    print("Reporte      : outputs/reports/run_report.md | recomendaciones.md | figuras_interpretacion.md")
    print("=" * 78)


if __name__ == "__main__":
    args = parse_args()
    config = PipelineConfig.from_yaml(args.config)
    if args.sin_experimentos:
        config = replace(config, run_experiments=False)
    pipeline = PartyMPipeline(config)
    pipeline.run()
    print_console_summary(pipeline)
