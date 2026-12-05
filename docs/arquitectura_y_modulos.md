# Arquitectura del framework Party-M (proyecto final)

![Arquitectura](../outputs/figures/arquitectura_framework.png)

`PartyMPipeline` coordina las etapas, pero no contiene reglas de negocio ni modelos. Cada módulo tiene una sola responsabilidad y un contrato de entrada y salida, de modo que se puede cambiar una fuente, una regla o un modelo sin reescribir el resto.

## Módulos, entradas, procesos y salidas

| Módulo (clase) | Entrada | Proceso | Salida |
|---|---|---|---|
| `config.py` (`PipelineConfig`) | `config/settings.yaml` | Lee y valida reglas y parámetros | Configuración inmutable |
| `data_loader.py` (`DataLoader`) | CSV de `data/raw` | Lee cada fuente por separado y conserva los identificadores como texto | `DataBundle` crudo |
| `data_validator.py` (`DataValidator`) | `DataBundle` crudo | Revisa esquema, faltantes, llaves, rangos, integridad referencial y cronología | `DataQualityReport` |
| `data_cleaner.py` (`DataCleaner`) | `DataBundle` crudo | Tipos, duplicados, inconsistencias, faltantes y atípicos sobre copias | `DataBundle` limpio y `CleaningReport` |
| `feature_builder.py` (`FeatureBuilder`) | Datos limpios | Concilia pedidos y recepciones, aplica la regla de cierre, separa pedidos abiertos, calcula fill rate y señales de oportunidad | `FeatureResult` (líneas y oportunidades) |
| `exploratory.py` (`ExploratoryAnalyzer`) | Líneas y oportunidades | Estadística descriptiva y siete gráficas con interpretación | Resumen y `FigureRecord` |
| `preprocessing.py` (`ModelingDatasetBuilder`) | Líneas, tiendas y productos | Variables del pedido, historial con rezago, partición temporal, imputación, escalado y codificación | `ModelingDataset` y `ColumnTransformer` |
| `model_trainer.py` (`BaseModelTask`, `ClassificationTask`, `RegressionTask`, `ModelTrainer`) | `ModelingDataset` | Validación cruzada temporal, selección de umbral, entrenamiento y medición | `TaskResult` |
| `segmentation.py` (`StoreSegmenter`) | Líneas con resultado | Perfil por tienda, K-Means en un rango de k, contraste jerárquico y PCA | `SegmentationResult` |
| `model_evaluator.py` (`ModelEvaluator`) | Valores reales y predicciones | Métricas de clasificación, regresión y agrupamiento | Diccionarios y tablas de métricas |
| `experiments.py` (`ExperimentRunner`) | Líneas y catálogos | Repite el entrenamiento con otros datos y parámetros | Tabla de experimentos |
| `model_visualizer.py` (`ModelVisualizer`) | Resultados de modelos | Nueve gráficas de desempeño con interpretación | `FigureRecord` |
| `insights.py` (`DecisionAdvisor`) | Resultados y líneas | Impacto de la alerta, pedidos abiertos en riesgo, productos críticos y recomendaciones | `DecisionReport` |
| `report_generator.py` (`ReportGenerator`) | Tablas, métricas y figuras | Exporta CSV, JSON, Markdown y el modelo | Archivos en `outputs/` y `data/processed/` |

## Orientación a objetos

- **Herencia y plantilla.** `BaseModelTask` es una clase abstracta con el procedimiento común (armar el `Pipeline`, validar de forma cruzada, ejecutar). `ClassificationTask` y `RegressionTask` solo definen lo que cambia: modelos candidatos, forma de la predicción y métricas.
- **Fachada.** `ModelTrainer` ofrece `train_classification` y `train_regression` para que el orquestador no conozca los detalles.
- **Contratos explícitos.** Los resultados viajan en `dataclass` (`DataBundle`, `DataQualityReport`, `CleaningReport`, `FeatureResult`, `ModelingDataset`, `TaskResult`, `SegmentationResult`, `DecisionReport`, `FigureRecord`).
- **Composición.** `PartyMPipeline` compone los módulos y guarda cada resultado como atributo, lo que permite ejecutar por etapas desde el notebook.
- **Configuración externa.** Estados finales, rezago del historial, tamaño de prueba, rango de k y umbrales de atípicos están en `settings.yaml`.

## Separación de responsabilidades

- Cargar no significa limpiar.
- Validar no significa corregir.
- Limpiar no significa eliminar filas sin registro.
- Construir variables no significa entrenar.
- Entrenar no significa evaluar: las métricas están en otro módulo.
- Una gráfica no se guarda sin su interpretación.
- Recomendar incluye decir el límite de cada recomendación.
