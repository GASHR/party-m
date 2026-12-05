# Guía de ejecución — Party-M

Esta guía explica cómo ejecutar el proyecto desde cero después de descomprimir el ZIP y qué resultado esperar en cada paso. Tiempo total: unos 5 minutos.

Si solo se quiere **ver** los resultados sin ejecutar nada, basta abrir:

- `reporte/` — el reporte final.
- `notebooks/Party-M_proyecto_final.ipynb` — el notebook ya ejecutado, con tablas y gráficas visibles.
- `outputs/figures/` y `outputs/reports/` — las gráficas y métricas generadas.

## Requisitos

- Python 3.11 o superior (probado con Python 3.14).
- Conexión a internet solo para instalar las librerías la primera vez.

## Paso 1. Abrir la carpeta

Descomprimir el ZIP y abrir una terminal dentro de la carpeta `PF_GalindoSanchez_HiramRafael_Party-M` (en VS Code: *Archivo > Abrir carpeta* y luego *Terminal > Nueva terminal*). Todos los comandos se ejecutan desde esa carpeta.

## Paso 2. Instalar (solo la primera vez)

macOS o Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

En macOS o Linux los tres comandos equivalen a `./scripts/setup_project.sh`.

## Paso 3. Ejecutar el flujo completo

```bash
python main.py
```

Tarda alrededor de minuto y medio. El framework recorre en orden: carga de los cinco CSV, validación de calidad, limpieza, construcción de variables, exploración con gráficas, partición por fecha, entrenamiento y comparación de modelos, pruebas con otras configuraciones y recomendaciones.

Al terminar imprime un bloque titulado **RESUMEN DE LA EJECUCIÓN PARTY-M**. Los valores esperados son:

| Indicador | Valor esperado |
|---|---|
| Calidad | 0 errores, 4 advertencias |
| Líneas con resultado definitivo | 124,419 (más 3,936 de pedidos abiertos) |
| Fill rate ponderado | 83.9 % |
| Partición | 98,939 entrenamiento, 25,480 prueba (corte 2026-07-09) |
| Mejor clasificador | bosque_aleatorio, F1 0.435 (línea base 0.344), ROC-AUC 0.718 |
| Mejor regresor | ridge, R² 0.101, RMSE 0.376 |
| Segmentación | k = 2, silhouette 0.299 |
| Alerta | 43.7 % de líneas alertadas cubre 68.5 % de las unidades faltantes |

Los resultados son reproducibles: la semilla está fija en `config/settings.yaml`.

Opción rápida (un minuto, sin las pruebas con otros parámetros): `python main.py --sin-experimentos`.

## Paso 4. Ejecutar las pruebas unitarias

```bash
python -m pytest -v
```

Tarda unos 10 segundos y debe terminar con **16 passed**. Las pruebas comprueban la limpieza, la clasificación de la situación de cada línea, que el historial no use información futura (fuga de información), la partición por fecha y las métricas.

## Paso 5. Revisar los resultados

| Qué ver | Dónde |
|---|---|
| Resumen legible de la ejecución | `outputs/reports/run_report.md` |
| Recomendaciones con evidencia y límites | `outputs/reports/recomendaciones.md` |
| Gráficas y su interpretación | `outputs/figures/` y `outputs/reports/figuras_interpretacion.md` |
| Métricas de cada modelo | `outputs/reports/metricas_clasificacion.csv`, `metricas_regresion.csv` |
| Pruebas con distintos parámetros | `outputs/reports/experimentos.csv` |
| Bitácora de limpieza | `outputs/reports/cleaning_log.csv` |
| Pedidos abiertos ordenados por riesgo | `data/processed/pedidos_abiertos_riesgo.csv` |
| Segmento de cada tienda | `data/processed/tiendas_segmentadas.csv` |
| Modelo entrenado | `outputs/models/modelo_clasificacion.joblib` |

## Paso 6 (opcional). Recorrer el notebook

Abrir `notebooks/Party-M_proyecto_final.ipynb` en VS Code, elegir como intérprete el entorno `.venv` y ejecutar las celdas en orden. Hace lo mismo que `main.py`, pero etapa por etapa y mostrando cada tabla y gráfica.

## Evidencia de la ejecución del autor

- `evidencias/01_ejecucion_main.txt` y `02_pruebas_unitarias.txt`: salida completa de consola.
- `evidencias/capturas/`: capturas de pantalla tomadas por el autor en VS Code.
- `evidencias/03_versiones.txt`: versiones de Python y librerías usadas.
- `evidencias/04_repositorio.txt`: historial del repositorio git local del proyecto.

## Problemas frecuentes

| Mensaje | Causa y solución |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | El comando se ejecutó desde otra carpeta. Ejecutar desde la raíz del proyecto. |
| `ModuleNotFoundError: No module named 'pandas'` (u otra librería) | Falta activar el entorno virtual o instalar: repetir el paso 2. |
| `python: command not found` | Usar `python3` en lugar de `python`. |
| `permission denied` al usar los `.sh` | Ejecutar `chmod +x scripts/*.sh`, o usar directamente `python main.py`. |

Los scripts `scripts/generate_reporte_final_docx.py` y `scripts/build_entrega.py` se usaron para armar el reporte y este ZIP; no hace falta ejecutarlos para ver cómo funciona el framework.
