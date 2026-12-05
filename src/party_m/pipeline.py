"""Orquestación de una ejecución completa y repetible.

`PartyMPipeline` no contiene reglas de negocio ni modelos: solo llama a cada módulo en orden y
le pasa el resultado al siguiente. Cada etapa es un método, de modo que también puede ejecutarse
paso a paso (así lo hace el notebook) y cada resultado queda disponible como atributo.
"""

import logging
import time
from typing import Optional

import pandas as pd

from .config import PipelineConfig
from .data_cleaner import DataCleaner
from .data_loader import DataBundle, DataLoader
from .data_validator import DataQualityReport, DataValidator
from .experiments import ExperimentRunner
from .exploratory import ExploratoryAnalyzer
from .feature_builder import FeatureBuilder, FeatureResult
from .figures import FigureRecord
from .insights import DecisionAdvisor, DecisionReport
from .logging_utils import configure_logging
from .model_trainer import ModelTrainer, TaskResult
from .model_visualizer import ModelVisualizer
from .preprocessing import TARGET_CLASS, ModelingDataset, ModelingDatasetBuilder
from .report_generator import ReportGenerator, markdown_table
from .segmentation import SegmentationResult, StoreSegmenter

logger = logging.getLogger(__name__)

ASSUMPTIONS = [
    "La línea se cierra con la primera entrega válida registrada; si es parcial, no se crea un resurtido automático para completar el faltante.",
    "Un pedido posterior del mismo producto se interpreta como una nueva demanda independiente, no como continuación de la línea anterior.",
    "Recepciones posteriores para la misma línea se conservan como anomalías y no se suman al fill_rate.",
    "Solo los pedidos en un estado final entran al entrenamiento; los pedidos abiertos se califican con el modelo pero no se usan como ejemplos.",
    "El modelo usa únicamente información disponible al capturar el pedido; el historial se toma de pedidos con al menos el rezago configurado.",
    "Las ventas se comparan solo dentro del periodo común entre ventas y pedidos.",
    "Venta sin abastecimiento registrado es un candidato de análisis, no una prueba de compra externa.",
]


class PartyMPipeline:
    """Coordina el flujo completo: carga, calidad, limpieza, variables, exploración, modelos y reportes."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.reporter = ReportGenerator(config.output_dir)
        self.figures_dir = config.output_dir / "figures"
        # Resultados intermedios: se llenan conforme avanza la ejecución.
        self.bundle: Optional[DataBundle] = None
        self.quality: Optional[DataQualityReport] = None
        self.cleaner: Optional[DataCleaner] = None
        self.clean_bundle: Optional[DataBundle] = None
        self.features: Optional[FeatureResult] = None
        self.description: dict = {}
        self.dataset: Optional[ModelingDataset] = None
        self.classification: Optional[TaskResult] = None
        self.regression: Optional[TaskResult] = None
        self.segmentation: Optional[SegmentationResult] = None
        self.experiments: pd.DataFrame = pd.DataFrame()
        self.decisions: Optional[DecisionReport] = None
        self.figures: list[FigureRecord] = []
        self.timings: dict[str, float] = {}

    def _timed(self, name: str, started: float) -> None:
        self.timings[name] = round(time.time() - started, 2)
        logger.info("Etapa %s terminada en %.1f s", name, self.timings[name])

    # ------------------------------------------------------------------ etapas de datos
    def load(self) -> DataBundle:
        # 1.- Cargamos los archivos CSV y los agrupamos en un DataBundle.
        started = time.time()
        self.bundle = DataLoader(self.config.data_dir).load()
        self._timed("carga", started)
        return self.bundle

    def validate(self) -> DataQualityReport:
        # 2.- Revisamos la calidad de las fuentes sin modificar los datos originales.
        started = time.time()
        self.quality = DataValidator().validate(self.bundle)
        logger.info("Validación terminada: %s errores, %s advertencias", self.quality.errors, self.quality.warnings)
        self._timed("validacion", started)
        return self.quality

    def clean(self) -> DataBundle:
        # 3.- Limpia tipos, duplicados, inconsistencias, faltantes y atípicos sobre copias en memoria.
        started = time.time()
        self.cleaner = DataCleaner(self.config.outlier_iqr_factor, self.config.winsor_quantile)
        self.clean_bundle = self.cleaner.clean(self.bundle)
        logger.info("Limpieza terminada: %s", self.cleaner.report.summary())
        self._timed("limpieza", started)
        return self.clean_bundle

    def build_features(self) -> FeatureResult:
        # 4.- Construimos la unidad de análisis por línea y las oportunidades exploratorias.
        started = time.time()
        builder = FeatureBuilder(self.config.receipt_window_days, self.config.min_sales_quantity, self.config.closure_policy, self.config.closed_order_statuses)
        self.features = builder.build(self.clean_bundle)
        self._timed("variables", started)
        return self.features

    def explore(self) -> list[FigureRecord]:
        # 5.- Calculamos estadísticas y generamos las visualizaciones exploratorias.
        started = time.time()
        analyzer = ExploratoryAnalyzer()
        self.description = analyzer.describe(self.clean_bundle, self.features.order_lines, self.features.opportunities)
        self.description["channels"] = analyzer.channel_table(self.features.order_lines).to_dict(orient="records")
        records = analyzer.generate_figures(self.features.order_lines, self.features.opportunities, self.figures_dir)
        self.figures += records
        self._timed("exploracion", started)
        return records

    # ------------------------------------------------------------------ etapas de modelado
    def preprocess(self) -> ModelingDataset:
        # 6.- Preparamos la tabla de modelado: variables al momento del pedido, historial sin fuga y partición temporal.
        started = time.time()
        builder = ModelingDatasetBuilder(self.config.history_lag_days, self.config.history_window_days, self.config.test_fraction)
        self.dataset = builder.build(self.features.order_lines, self.clean_bundle.tiendas, self.clean_bundle.productos)
        self.figures.append(ExploratoryAnalyzer().plot_correlations(self.dataset.train, self.dataset.numeric_features, TARGET_CLASS, self.figures_dir))
        logger.info("Tabla de modelado: %s entrenamiento, %s prueba, %s líneas abiertas", len(self.dataset.train), len(self.dataset.test), len(self.dataset.open_lines))
        self._timed("preprocesamiento", started)
        return self.dataset

    def train(self) -> tuple[TaskResult, TaskResult, SegmentationResult]:
        # 7.- Entrenamos y evaluamos: clasificación (enfoque principal), regresión (enfoque alterno) y segmentación.
        started = time.time()
        trainer = ModelTrainer(self.config.random_state, self.config.cv_splits)
        self.classification = trainer.train_classification(self.dataset)
        self.regression = trainer.train_regression(self.dataset)
        self.segmentation = StoreSegmenter(self.config.cluster_k_min, self.config.cluster_k_max, self.config.min_store_lines, self.config.random_state).fit(self.features.order_lines)
        logger.info("Mejor clasificador: %s | mejor regresor: %s | segmentos: %s", self.classification.best_model, self.regression.best_model, self.segmentation.best_k)
        self.figures += ModelVisualizer(self.figures_dir).all_figures(self.classification, self.regression, self.segmentation)
        self._timed("modelado", started)
        return self.classification, self.regression, self.segmentation

    def run_experiments(self) -> pd.DataFrame:
        # 8.- Repetimos el entrenamiento con otros datos y parámetros para medir la estabilidad del resultado.
        started = time.time()
        runner = ExperimentRunner(self.config.history_window_days, self.config.test_fraction, self.config.random_state)
        self.experiments = runner.run(self.features.order_lines, self.clean_bundle.tiendas, self.clean_bundle.productos)
        self._timed("experimentos", started)
        return self.experiments

    def advise(self) -> DecisionReport:
        # 9.- Convertimos los resultados en tablas accionables y recomendaciones.
        started = time.time()
        self.decisions = DecisionAdvisor().build(
            self.features.order_lines, self.dataset, self.classification, self.regression, self.segmentation,
            self.features.opportunities, self.clean_bundle.productos,
        )
        self._timed("recomendaciones", started)
        return self.decisions

    # ------------------------------------------------------------------ salidas
    def summary(self) -> dict:
        return {
            "quality": self.quality.summary(),
            "cleaning": self.cleaner.report.summary(),
            "exploration": self.description,
            "dataset": self.dataset.summary(),
            "classification": self.classification.summary() | {"threshold": self.classification.extras.get("threshold")},
            "regression": self.regression.summary(),
            "segmentation": self.segmentation.summary(),
            "experiments": self.experiments.round(4).to_dict(orient="records"),
            "decisions": self.decisions.summary(),
            # Se conserva la llave "model" del Avance 2 para quien ya leía ese resumen.
            "model": {"status": self.classification.status, "best_model": self.classification.best_model,
                      "train_rows": len(self.dataset.train), "test_rows": len(self.dataset.test)},
            "figures": [{"path": record.path.as_posix(), "title": record.title, "interpretation": record.interpretation} for record in self.figures],
            "analysis_period": {"start": self.features.analysis_start, "end": self.features.analysis_end},
            "timings_seconds": self.timings,
            "assumptions": ASSUMPTIONS,
        }

    def export(self) -> dict:
        # 10.- Guardamos las tablas, reportes, métricas y el modelo para revisar la ejecución.
        report = self.reporter
        report.save_report_frame(self.quality.to_frame(), "quality_issues.csv")
        report.save_report_frame(self.cleaner.report.to_frame(), "cleaning_log.csv")
        report.save_frame(self.features.order_lines, "order_line_features.csv")
        if not self.features.opportunities.empty:
            report.save_frame(self.features.opportunities, "opportunities.csv")

        classification, regression, segmentation = self.classification, self.regression, self.segmentation
        if classification.status == "OK":
            report.save_report_frame(classification.metrics, "metricas_clasificacion.csv")
            report.save_report_frame(classification.cross_validation, "validacion_cruzada_clasificacion.csv")
            report.save_report_frame(classification.extras["threshold_table"], "umbrales_alerta.csv")
            report.save_report_frame(classification.extras["importance"], "importancia_variables.csv")
            report.save_model(classification.pipelines[classification.best_model])
        if regression.status == "OK":
            report.save_report_frame(regression.metrics, "metricas_regresion.csv")
            report.save_report_frame(regression.cross_validation, "validacion_cruzada_regresion.csv")
        if segmentation.status == "OK":
            report.save_report_frame(segmentation.k_selection, "segmentacion_seleccion_k.csv")
            report.save_report_frame(segmentation.comparison, "segmentacion_comparacion.csv")
            report.save_report_frame(segmentation.segment_summary, "segmentos_resumen.csv")
            report.save_frame(segmentation.profiles, "tiendas_segmentadas.csv")
        if not self.experiments.empty:
            report.save_report_frame(self.experiments, "experimentos.csv")
        decisions = self.decisions
        report.save_frame(decisions.risky_products, "productos_mayor_faltante.csv")
        if not decisions.test_predictions.empty:
            report.save_frame(decisions.test_predictions, "predicciones_prueba.csv")
        if not decisions.open_orders.empty:
            report.save_frame(decisions.open_orders, "pedidos_abiertos_riesgo.csv")
            report.save_frame(decisions.open_lines, "lineas_abiertas_riesgo.csv")
        report.save_recommendations(decisions.recommendations)
        report.save_figure_notes(self.figures)

        summary = self.summary()
        report.save_json(summary)
        report.save_markdown("Reporte de ejecución Party-M", self._report_sections())
        return summary

    def _report_sections(self) -> list[tuple[str, str]]:
        lines_info = self.description["order_lines"]
        impact = self.decisions.alert_impact
        quality_text = (
            f"Fuentes cargadas: {len(self.quality.dataset_summary)}. Errores: {self.quality.errors}. Advertencias: {self.quality.warnings}.\n\n"
            + markdown_table(self.quality.to_frame())
        )
        cleaning = self.cleaner.report.to_frame()
        exploration_text = (
            f"- Líneas con resultado definitivo: {lines_info['eligible']:,}; líneas de pedidos abiertos: {lines_info.get('open_lines', 0):,}.\n"
            f"- Fill rate ponderado: {lines_info['fill_rate_weighted']:.1%}. Líneas incompletas: {lines_info.get('incomplete_rate', float('nan')):.1%}.\n"
            f"- Periodo: {lines_info.get('date_min')} a {lines_info.get('date_max')}.\n\n"
            + markdown_table(pd.DataFrame(self.description["channels"]))
        )
        dataset = self.dataset.summary()
        model_text = (
            f"Entrenamiento: {dataset['train_rows']:,} líneas (antes de {dataset['cutoff']}). Prueba: {dataset['test_rows']:,} líneas.\n\n"
            f"**Clasificación (mejor modelo: {self.classification.best_model}, umbral {self.classification.extras.get('threshold')})**\n\n"
            + markdown_table(self.classification.metrics.drop(columns=["vn", "fp", "fn", "vp"]))
            + "\n\n**Validación cruzada temporal**\n\n" + markdown_table(self.classification.cross_validation)
            + f"\n\n**Regresión (mejor modelo: {self.regression.best_model})**\n\n" + markdown_table(self.regression.metrics)
        )
        segmentation_text = (
            f"Número de segmentos elegido: {self.segmentation.best_k}.\n\n" + markdown_table(self.segmentation.k_selection)
            + "\n\n" + markdown_table(self.segmentation.comparison) + "\n\n" + markdown_table(self.segmentation.segment_summary)
        )
        impact_text = "\n".join(f"- {key}: {value:,.3f}" if isinstance(value, float) else f"- {key}: {value}" for key, value in impact.items())
        recommendations = "\n".join(f"{item['prioridad']}. **{item['decision']}.** {item['evidencia']}" for item in self.decisions.recommendations)
        figures = "\n".join(f"- `{record.path.as_posix()}` — {record.title}" for record in self.figures)
        sections = [
            ("Calidad de datos", quality_text),
            ("Limpieza aplicada", markdown_table(cleaning[cleaning["affected"] > 0])),
            ("Exploración", exploration_text),
            ("Modelos supervisados", model_text),
            ("Segmentación de tiendas", segmentation_text),
            ("Impacto de la alerta en el periodo de prueba", impact_text),
            ("Recomendaciones", recommendations),
            ("Figuras generadas", figures + "\n\nLa interpretación de cada figura está en `figuras_interpretacion.md`."),
            ("Supuestos y límites", "\n".join(f"- {text}" for text in ASSUMPTIONS)),
        ]
        if not self.experiments.empty:
            sections.insert(5, ("Pruebas con distintos datos y parámetros (validación interna)", markdown_table(self.experiments)))
        return sections

    def run(self) -> dict:
        """Ejecuta todas las etapas en orden y devuelve el resumen de la corrida."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        configure_logging(self.config.output_dir / "logs")
        logger.info("Iniciando pipeline con datos en %s", self.config.data_dir)
        self.figures = []
        self.load()
        self.validate()
        self.clean()
        self.build_features()
        self.explore()
        self.preprocess()
        self.train()
        if self.config.run_experiments:
            self.run_experiments()
        self.advise()
        summary = self.export()
        logger.info("Pipeline terminado. Figuras generadas: %s", len(self.figures))
        return summary


def run_pipeline(config: PipelineConfig) -> dict:
    """Coordina el flujo completo de Party-M y devuelve un resumen de ejecución."""
    return PartyMPipeline(config).run()
