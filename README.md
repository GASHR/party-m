# Party-M — Framework modular de machine learning para abastecimiento

Proyecto final de **Programación para la inteligencia artificial** (Maestría en Inteligencia Artificial Aplicada, Universidad Tecmilenio).
Autor: Hiram Rafael Galindo Sánchez.

Party-M toma los pedidos y recepciones de una cadena de tiendas y responde tres preguntas:

1. **¿Qué líneas de pedido no van a llegar completas?** Modelo supervisado de clasificación.
2. **¿Qué porcentaje llegará?** Modelo de regresión, conservado como enfoque de comparación.
3. **¿Qué tipos de tienda existen según su abastecimiento?** Segmentación no supervisada.

El resultado no es solo un modelo: es una lista de pedidos abiertos ordenados por riesgo, los productos que concentran el faltante y recomendaciones con su evidencia y sus límites.

> **Para ejecutar el proyecto paso a paso, con los resultados esperados en cada paso, ver [GUIA_EJECUCION.md](GUIA_EJECUCION.md).**

## Sobre esta versión pública

Este repositorio contiene el código, las pruebas, el notebook, las figuras, las métricas, la documentación y las evidencias de ejecución. **No incluye los datos** (`data/raw` y `data/processed`), el modelo entrenado ni el reporte final: esos archivos forman parte de la entrega académica. Por eso `python main.py` no puede ejecutarse aquí sin colocar antes los cinco CSV en `data/raw/`; las pruebas unitarias (`python -m pytest -q`) sí corren, porque usan casos pequeños propios. En el notebook se omitieron las salidas que mostraban filas de datos.

## Requisitos

- Python 3.11 o superior (desarrollado y probado con Python 3.14).
- Las librerías de `requirements.txt` (pandas, NumPy, Matplotlib, Seaborn, scikit-learn, PyYAML, pytest).

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

Todos los comandos se ejecutan desde la carpeta raíz del proyecto.

```bash
python main.py                       # flujo completo (aprox. 1.5 minutos)
python main.py --sin-experimentos    # omite las pruebas con otros parámetros (aprox. 1 minuto)
python main.py --config otra.yaml    # usa otra configuración
python -m pytest -q                  # 16 pruebas unitarias
python scripts/build_notebook.py     # regenera y ejecuta el notebook
python scripts/build_entrega.py      # arma la carpeta de entrega y el ZIP
```

En macOS o Linux también están `./scripts/setup_project.sh`, `./scripts/run_pipeline.sh` y `./scripts/run_tests.sh`.

El notebook `notebooks/Party-M_proyecto_final.ipynb` ejecuta las mismas etapas una por una y se entrega ya ejecutado, con tablas y figuras visibles. Para abrirlo en VS Code basta seleccionar el intérprete del entorno virtual.

## Datos de entrada

Cinco archivos CSV en `data/raw/`. Las fuentes crudas nunca se modifican: la limpieza trabaja sobre copias en memoria.

**Los datos son sintéticos.** Se prepararon para este proyecto académico, no contienen transacciones reales ni datos personales, y los resultados deben interpretarse solo dentro de ese alcance.

| Archivo | Contenido | Filas |
|---|---|---:|
| `pedidos.csv` | Una fila por línea de pedido (tienda, producto, canal, fecha, cantidad, estado) | 133,230 |
| `recepciones.csv` | Una fila por línea recibida (fecha, cantidad, estado de recepción) | 124,748 |
| `tiendas.csv` | Catálogo de tiendas (región, territorio, estatus) | 354 |
| `productos.csv` | Catálogo de productos (categoría, subcategoría, envase) | 1,609 |
| `ventas.csv` | Ventas al consumidor; opcional y con cobertura parcial de tiendas | 76,524 |

## Estructura del proyecto

```text
pythonE2/
├── main.py                     Punto de entrada
├── config/settings.yaml        Reglas de negocio y parámetros (sin tocar código)
├── requirements.txt
├── data/
│   ├── raw/                    Fuentes originales (solo lectura)
│   └── processed/              Tablas generadas por el framework
├── src/party_m/                Código del framework
│   ├── config.py               PipelineConfig: lee y valida settings.yaml
│   ├── data_loader.py          DataLoader, DataBundle: carga de CSV
│   ├── data_validator.py       DataValidator: estructura y calidad (reporta, no corrige)
│   ├── data_cleaner.py         DataCleaner, CleaningReport: tipos, duplicados, inconsistencias, faltantes, atípicos
│   ├── feature_builder.py      FeatureBuilder: conciliación pedido-recepción, fill rate, oportunidades
│   ├── exploratory.py          ExploratoryAnalyzer: estadística y gráficas exploratorias
│   ├── preprocessing.py        ModelingDatasetBuilder: variables, historial sin fuga, partición temporal
│   ├── model_trainer.py        BaseModelTask, ClassificationTask, RegressionTask, ModelTrainer
│   ├── segmentation.py         StoreSegmenter: K-Means, jerárquico y PCA
│   ├── model_evaluator.py      ModelEvaluator: métricas de clasificación, regresión y agrupamiento
│   ├── experiments.py          ExperimentRunner: pruebas con otros datos y parámetros
│   ├── model_visualizer.py     ModelVisualizer: gráficas de desempeño con su interpretación
│   ├── insights.py             DecisionAdvisor: impacto de la alerta, pedidos en riesgo, recomendaciones
│   ├── report_generator.py     ReportGenerator: CSV, JSON, Markdown y modelo entrenado
│   ├── figures.py              Estilo común y registro de figuras
│   ├── logging_utils.py        Bitácora de ejecución
│   └── pipeline.py             PartyMPipeline: orquesta las etapas
├── notebooks/                  Notebook ejecutado
├── tests/                      Pruebas unitarias (pytest)
├── scripts/                    Utilidades de ejecución y generación de entregables
├── outputs/
│   ├── figures/                17 figuras PNG
│   ├── reports/                Métricas, bitácora de limpieza, recomendaciones, resumen
│   ├── models/                 Modelo entrenado (joblib)
│   └── logs/                   Bitácora técnica
├── evidencias/                 Salidas reales de ejecución y pruebas
└── docs/                       Arquitectura, decisiones, errores y ajustes, declaración de IA
```

## Flujo

```text
CSV → DataLoader → DataValidator → DataCleaner → FeatureBuilder → ExploratoryAnalyzer
    → ModelingDatasetBuilder → ClassificationTask / RegressionTask / StoreSegmenter
    → ModelEvaluator / ExperimentRunner → ModelVisualizer → DecisionAdvisor → ReportGenerator
```

`PartyMPipeline` llama a cada etapa en orden. También se puede usar por partes:

```python
from src.party_m.config import PipelineConfig
from src.party_m.pipeline import PartyMPipeline

pipeline = PartyMPipeline(PipelineConfig.from_yaml("config/settings.yaml"))
pipeline.load(); pipeline.validate(); pipeline.clean(); pipeline.build_features()
pipeline.explore(); pipeline.preprocess(); pipeline.train(); pipeline.advise()
print(pipeline.classification.metrics)
```

Para calificar líneas nuevas con el modelo guardado, sin reentrenar:

```python
import joblib
modelo = joblib.load("outputs/models/modelo_clasificacion.joblib")
riesgo = modelo.predict_proba(pipeline.dataset.open_lines[pipeline.dataset.features])[:, 1]
```

## Salidas

| Archivo | Para qué sirve |
|---|---|
| `outputs/reports/run_report.md` | Reporte legible de la ejecución completa |
| `outputs/reports/recomendaciones.md` | Recomendaciones con evidencia, acción y límite |
| `outputs/reports/figuras_interpretacion.md` | Interpretación escrita de cada figura |
| `outputs/reports/metricas_clasificacion.csv`, `metricas_regresion.csv` | Métricas de cada modelo en el conjunto de prueba |
| `outputs/reports/validacion_cruzada_*.csv` | Validación cruzada temporal |
| `outputs/reports/umbrales_alerta.csv` | Precisión, recall y carga de trabajo por umbral |
| `outputs/reports/importancia_variables.csv` | Importancia por permutación |
| `outputs/reports/segmentos_resumen.csv`, `segmentacion_*.csv` | Segmentación de tiendas |
| `outputs/reports/experimentos.csv` | Pruebas con distintos datos y parámetros |
| `outputs/reports/quality_issues.csv`, `cleaning_log.csv` | Calidad observada y bitácora de limpieza |
| `outputs/reports/summary.json` | Resumen completo de la ejecución |
| `data/processed/pedidos_abiertos_riesgo.csv`, `lineas_abiertas_riesgo.csv` | Pedidos abiertos ordenados por riesgo |
| `data/processed/productos_mayor_faltante.csv` | Productos que concentran el faltante |
| `data/processed/tiendas_segmentadas.csv` | Segmento de cada tienda |
| `data/processed/order_line_features.csv`, `opportunities.csv`, `predicciones_prueba.csv` | Tablas de análisis. `order_line_features.csv` (43 MB) no viaja en el ZIP: se genera al ejecutar `main.py` |
| `outputs/models/modelo_clasificacion.joblib` | Modelo entrenado con su preprocesamiento |

## Resultados de la última ejecución

| Indicador | Valor |
|---|---|
| Líneas con resultado definitivo | 124,419 (251 tiendas, 1,464 productos) |
| Fill rate ponderado | 83.9 % |
| Líneas incompletas | 20.3 % |
| Mejor clasificador | Bosque aleatorio: F1 0.43, recall 0.68, precisión 0.32, ROC-AUC 0.72 |
| Línea base | F1 0.34, ROC-AUC 0.50 |
| Regresión (mejor: Ridge) | R² 0.10, RMSE 0.38 |
| Segmentación | 2 segmentos, silhouette 0.30 |
| Alerta en el periodo de prueba | 43.7 % de las líneas alertadas cubre 68.5 % de las unidades faltantes |

## Reglas de negocio y límites

- Cada línea conserva una **situación** (`situacion_linea`): entregada completa o parcial, no entregada, pedido cerrado sin entrega, pedido abierto, registro incompleto o cancelada. Solo las líneas con resultado registrado en pedidos cerrados entrenan y evalúan; los pedidos abiertos se califican y los registros incompletos no se asumen como incumplimiento.

- La primera entrega válida cierra la línea; un faltante no genera resurtido automático.
- Solo los pedidos en estado final se usan para entrenar. Los pedidos abiertos se califican, no se aprenden.
- El modelo usa únicamente información disponible al capturar el pedido. El historial se toma de pedidos con al menos 7 días de antigüedad.
- La capacidad predictiva es moderada: sirve para priorizar revisiones, no para cancelar líneas en automático.
- Las ventas cubren solo una parte de las tiendas; las señales de oportunidad son candidatos a revisión, no pruebas.

## Documentación adicional

- `docs/arquitectura_y_modulos.md`: módulos, entradas, procesos y salidas.
- `docs/decisiones_tecnicas.md`: bitácora de decisiones técnicas.
- `docs/registro_errores_ajustes.md`: errores encontrados y cómo se corrigieron.
- `docs/bitacora.md`: bitácora de trabajo.
- `docs/declaracion_autoria_ia.md`: declaración de autoría y uso de herramientas de IA.
