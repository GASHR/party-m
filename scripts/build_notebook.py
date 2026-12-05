"""Genera y ejecuta el notebook del proyecto final a partir de los módulos del framework.

El notebook no duplica lógica: importa las mismas clases que usa `main.py` y ejecuta el flujo
etapa por etapa para poder inspeccionar cada resultado intermedio.

Uso:  .venv/bin/python scripts/build_notebook.py
"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "Party-M_proyecto_final.ipynb"

CELLS = [
    ("md", """# Party-M — Proyecto final
**Framework modular en Python para anticipar líneas de pedido que no se surtirán completas**

Programación para la inteligencia artificial · Maestría en Inteligencia Artificial Aplicada · Universidad Tecmilenio
Hiram Rafael Galindo Sánchez

Este notebook ejecuta el framework etapa por etapa. Toda la lógica vive en `src/party_m/`; aquí solo se llama a cada módulo y se inspecciona lo que devuelve.

| Etapa | Módulo | Clase |
|---|---|---|
| 1. Carga | `data_loader.py` | `DataLoader` |
| 2. Estructura y calidad | `data_validator.py` | `DataValidator` |
| 3. Limpieza | `data_cleaner.py` | `DataCleaner` |
| 4. Variables de negocio | `feature_builder.py` | `FeatureBuilder` |
| 5. Exploración visual | `exploratory.py` | `ExploratoryAnalyzer` |
| 6. Preprocesamiento | `preprocessing.py` | `ModelingDatasetBuilder` |
| 7. Entrenamiento y evaluación | `model_trainer.py`, `model_evaluator.py`, `segmentation.py` | `ClassificationTask`, `RegressionTask`, `StoreSegmenter` |
| 8. Pruebas con otros parámetros | `experiments.py` | `ExperimentRunner` |
| 9. Recomendaciones | `insights.py` | `DecisionAdvisor` |
| 10. Reportes | `report_generator.py` | `ReportGenerator` |"""),
    ("code", """import os, sys, warnings
from pathlib import Path

# El notebook vive en notebooks/: subimos a la raíz para que las rutas relativas funcionen igual que con main.py.
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
from IPython.display import Image, Markdown, display

from src.party_m.config import PipelineConfig
from src.party_m.pipeline import PartyMPipeline

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")

def mostrar(figuras):
    \"\"\"Muestra cada figura guardada junto con su interpretación.\"\"\"
    for figura in figuras:
        display(Markdown(f"**{figura.title}**"))
        display(Image(filename=str(figura.path), width=760))
        display(Markdown(f"*Interpretación.* {figura.interpretation}"))

config = PipelineConfig.from_yaml("config/settings.yaml")
pipeline = PartyMPipeline(config)
config"""),
    ("md", """## 1. Carga de datos
`DataLoader` lee cada CSV por separado y conserva todo como texto: así no se pierden ceros a la izquierda en los códigos y ninguna conversión ocurre a escondidas."""),
    ("code", """bundle = pipeline.load()
fuentes = {"pedidos": bundle.pedidos, "recepciones": bundle.recepciones, "tiendas": bundle.tiendas, "productos": bundle.productos, "ventas": bundle.ventas}
display(pd.DataFrame({nombre: {"filas": len(tabla), "columnas": tabla.shape[1]} for nombre, tabla in fuentes.items()}).T)
bundle.pedidos.iloc[:3, :10]"""),
    ("md", """## 2. Revisión de estructura y calidad
Primero se observa la estructura (faltantes y valores distintos por columna) y después `DataValidator` aplica reglas de esquema, llaves, rangos, integridad referencial y cronología. El validador **no corrige**: solo reporta."""),
    ("code", """estructura = pd.DataFrame({
    "tipo_al_cargar": bundle.pedidos.dtypes.astype(str),
    "faltantes": bundle.pedidos.isna().sum(),
    "pct_faltantes": bundle.pedidos.isna().mean(),
    "valores_distintos": bundle.pedidos.nunique(),
})
display(estructura.head(12))
calidad = pipeline.validate()
print(f"Errores: {calidad.errors} | Advertencias: {calidad.warnings}")
calidad.to_frame()"""),
    ("md", """## 3. Limpieza
`DataCleaner` trabaja sobre copias y registra cada regla en una bitácora. Los cinco tratamientos son: tipos, duplicados, inconsistencias, faltantes y atípicos."""),
    ("code", """limpios = pipeline.clean()
bitacora = pipeline.cleaner.report.to_frame()
display(bitacora.groupby("step")["affected"].agg(reglas="size", registros_afectados="sum"))
bitacora[bitacora["affected"] > 0]"""),
    ("code", """# Antes y después en tres casos concretos
antes, despues = bundle.pedidos, limpios.pedidos
print("Categorías antes  :", sorted(antes["aux_categoria_linea"].dropna().unique()))
print("Categorías después:", sorted(despues["aux_categoria_linea"].dropna().unique()))
print("Tipo de fecha_pedido      :", antes["fecha_pedido"].dtype, "->", despues["fecha_pedido"].dtype)
print("Precios en cero           :", int((antes["aux_precio_unitario"].astype(float) == 0).sum()), "->", int((despues["aux_precio_unitario"] == 0).sum()))
print("Códigos de tienda con espacios:", int(antes["id_tienda"].str.contains(" - ").sum()), "->", int(despues["id_tienda"].str.contains(" - ").sum()))
print("Filas de pedidos (no se elimina ninguna por atípica):", len(antes), "->", len(despues))"""),
    ("md", """## 4. Variables de negocio
`FeatureBuilder` concilia pedidos y recepciones. Reglas: la primera entrega válida cierra la línea; solo los pedidos en estado final cuentan como resultado; los pedidos abiertos se apartan para calificarlos al final."""),
    ("code", """variables = pipeline.build_features()
lineas = variables.order_lines
resumen = pd.Series({
    "líneas totales": len(lineas),
    "con resultado definitivo (elegibles)": int(lineas["linea_elegible_modelo"].sum()),
    "de pedidos abiertos": int(lineas["pedido_abierto"].sum()),
    "de pedidos cancelados": int(lineas["pedido_cancelado"].sum()),
})
display(resumen.to_frame("líneas"))
elegibles = lineas[lineas["linea_elegible_modelo"]]
elegibles["estado_cierre_linea"].value_counts(normalize=True).to_frame("proporción")"""),
    ("md", """## 5. Visualización exploratoria
Cada figura se guarda en `outputs/figures/` con su interpretación calculada sobre los mismos datos que se dibujan."""),
    ("code", """figuras_exploracion = pipeline.explore()
mostrar(figuras_exploracion)"""),
    ("md", """## 6. Preprocesamiento
`ModelingDatasetBuilder` arma la tabla de modelado con tres cuidados:
1. solo variables conocidas al capturar el pedido;
2. historial calculado con pedidos de al menos 7 días antes (sin fuga de información);
3. partición por fecha: el último 20 % del calendario es la prueba."""),
    ("code", """datos = pipeline.preprocess()
print(f"Entrenamiento: {len(datos.train):,} líneas hasta {datos.train['fecha_pedido'].max().date()}")
print(f"Prueba       : {len(datos.test):,} líneas desde {datos.test['fecha_pedido'].min().date()}")
print(f"Abiertas     : {len(datos.open_lines):,} líneas por calificar")
print(f"Líneas incompletas: {datos.train['linea_incompleta'].mean():.1%} en entrenamiento, {datos.test['linea_incompleta'].mean():.1%} en prueba")
print("\\nVariables numéricas:", datos.numeric_features)
print("Variables categóricas:", datos.categorical_features)
mostrar([pipeline.figures[-1]])"""),
    ("md", """## 7. Entrenamiento y evaluación
Se entrenan tres enfoques y en cada uno se compara contra una línea base:
- **Clasificación** (principal): ¿la línea llegará incompleta? Línea base, regresión logística, bosque aleatorio y gradient boosting.
- **Regresión** (alterno): ¿qué porcentaje llegará? Mediana, Ridge y gradient boosting.
- **Segmentación** (no supervisado): K-Means contra agrupamiento jerárquico sobre el perfil de las tiendas."""),
    ("code", """clasificacion, regresion, segmentacion = pipeline.train()
print("Mejor clasificador:", clasificacion.best_model, "| umbral de alerta:", clasificacion.extras["threshold"])
display(clasificacion.metrics)
print("Validación cruzada temporal (solo con datos de entrenamiento):")
clasificacion.cross_validation"""),
    ("code", """mostrar([figura for figura in pipeline.figures if figura.group == "modelos" and "regresion" not in figura.path.name])"""),
    ("md", """### Enfoque alterno: regresión del fill rate"""),
    ("code", """display(regresion.metrics)
mostrar([figura for figura in pipeline.figures if "regresion" in figura.path.name])"""),
    ("md", """### Modelo no supervisado: segmentación de tiendas"""),
    ("code", """display(segmentacion.k_selection)
display(segmentacion.comparison)
display(segmentacion.segment_summary.T)
mostrar([figura for figura in pipeline.figures if figura.group == "segmentacion"])"""),
    ("md", """## 8. Pruebas con distintos datos y parámetros
Cada fila repite el entrenamiento cambiando una sola cosa. Se mide en la validación interna (último 20 % del entrenamiento) para no contaminar el conjunto de prueba."""),
    ("code", """experimentos = pipeline.run_experiments()
experimentos[["grupo", "configuracion", "filas_entrenamiento", "roc_auc", "precision_promedio", "f1", "precision", "recall"]]"""),
    ("md", """## 9. Interpretación y recomendaciones
`DecisionAdvisor` mide la alerta en unidades, califica los pedidos abiertos y redacta recomendaciones con su evidencia y su límite."""),
    ("code", """decisiones = pipeline.advise()
display(pd.Series(decisiones.alert_impact).to_frame("valor"))
for item in decisiones.recommendations:
    display(Markdown(f"**{item['prioridad']}. {item['decision']}**  \\n*Evidencia:* {item['evidencia']}  \\n*Acción:* {item['accion']}  \\n*Límite:* {item['limite']}"))"""),
    ("code", """print("Pedidos abiertos con más unidades en riesgo:")
display(decisiones.open_orders.head(10))
print("Productos con más unidades no surtidas:")
decisiones.risky_products[["id_producto", "descripcion", "lineas", "tiendas", "unidades_faltantes", "fill_rate", "pct_lineas_incompletas", "participacion_faltante_acumulada"]].head(10)"""),
    ("md", """## 10. Exportación y reutilización del modelo
`export()` guarda tablas, métricas, figuras, recomendaciones y el modelo entrenado. La última celda carga el modelo desde disco y califica líneas nuevas sin reentrenar, que es como se usaría en operación."""),
    ("code", """resumen = pipeline.export()
print("Tiempos por etapa (s):", pipeline.timings)
sorted(path.name for path in (config.output_dir / "reports").iterdir())"""),
    ("code", """import joblib

modelo = joblib.load(config.output_dir / "models" / "modelo_clasificacion.joblib")
muestra = datos.open_lines.sample(5, random_state=1)
muestra = muestra.assign(riesgo=modelo.predict_proba(muestra[datos.features])[:, 1])
muestra[["id_pedido", "id_tienda", "id_producto", "cantidad_solicitada", "hist_producto_tasa", "rec_region_producto_tasa", "riesgo"]]"""),
]


def build() -> None:
    notebook = new_notebook(metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    notebook.cells = [new_markdown_cell(text) if kind == "md" else new_code_cell(text) for kind, text in CELLS]
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    # Se ejecuta desde notebooks/ igual que lo haría una persona al abrirlo en VS Code o Jupyter.
    NotebookClient(notebook, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(TARGET.parent)}}).execute()
    nbformat.write(notebook, TARGET)
    print(f"Notebook ejecutado y guardado en {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
