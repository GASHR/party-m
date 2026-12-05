# Bitácora de trabajo

Las fechas del Avance 2 son las registradas en ese documento. Las del proyecto final corresponden a las marcas de tiempo de `outputs/logs/pipeline.log` y de `evidencias/`.

| Fecha | Actividad | Evidencia | Resultado |
|---|---|---|---|
| 16/11/2026 | Revisión de la actividad y definición del alcance del Avance 2 | Documento del Avance 2 | Arquitectura preliminar |
| 16/11/2026 | Primera ejecución del pipeline desde VS Code | Capturas del Avance 2 | 0 errores y 4 advertencias de calidad |
| 17/11/2026 | Revisión de calidad, gráficas y señales de oportunidad | Figuras y `quality_issues.csv` | Entrega del Avance 2 |
| 04/12/2026 | Diagnóstico del modelo preliminar y perfilado de estados, fechas y distribución del fill rate | `docs/decisiones_tecnicas.md` (1 a 3) | Replanteamiento como clasificación |
| 04/12/2026 | Ampliación de la limpieza: duplicados, inconsistencias, faltantes y atípicos | `cleaning_log.csv`, `tests/test_data_cleaner.py` | 32 reglas registradas |
| 04/12/2026 | Preprocesamiento con historial sin fuga y partición temporal | `preprocessing.py`, `tests/test_modeling.py` | 98,939 líneas de entrenamiento y 25,480 de prueba |
| 04/12/2026 | Entrenamiento y comparación de modelos; segmentación de tiendas | `metricas_*.csv`, `segmentos_resumen.csv` | Bosque aleatorio, ROC-AUC 0.72; 2 segmentos |
| 04/12/2026 | Pruebas con distintos datos y parámetros | `experimentos.csv` | 13 configuraciones |
| 04/12/2026 | Atención a la retroalimentación: situación por línea, registros incompletos y pedidos cerrados sin entrega | `feature_builder.py`, `tests/test_feature_builder.py`, `experiments.py` | 19 registros incompletos excluidos; 3,653 líneas de pedidos sin entrega marcadas |
| 04/12/2026 | Ejecución completa, pruebas unitarias y notebook | `evidencias/` | 16 pruebas aprobadas |
| 04/12/2026 | Redacción del reporte final y armado de la entrega | `entregables/` | Reporte y ZIP |
