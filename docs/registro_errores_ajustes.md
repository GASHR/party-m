# Registro de errores y ajustes

Solo se registran problemas que ocurrieron durante el desarrollo. La columna «Dónde se ve» indica el archivo que conserva el ajuste.

| # | Problema observado | Causa | Ajuste | Dónde se ve |
|---|---|---|---|---|
| 1 | El modelo Ridge del Avance 2 obtuvo R² de −0.03 y MAE peor que la línea base. | El fill rate por línea es de todo o nada; no hay un porcentaje que estimar. | Se replanteó como clasificación y la regresión quedó como enfoque de comparación. | `model_trainer.py`, figura `distribucion_fill_rate.png` |
| 2 | El cumplimiento promedio por línea de agosto de 2026 caía a 61.8 %. | Pedidos en reparto, en espera de pago o en atención se contaban como no surtidos. | Lista configurable de estados finales; los pedidos abiertos se apartan y se califican. Con este ajuste y el siguiente, el fill rate ponderado pasó de 81.7 % a 83.9 %. | `config/settings.yaml`, `feature_builder.py` |
| 3 | 69 recepciones figuraban con «fecha anterior al pedido» y se descartaban; 65 eran entregas completas. | La recepción solo trae fecha (00:00:00) y el pedido trae hora; la comparación con hora las dejaba antes. | La cronología se compara por día. | `feature_builder.py` |
| 4 | 4 entregas completas sin fecha de recepción se contaban como no surtidas. | El filtro de fechas válidas las eliminaba. | Se estima la fecha con la mediana de días de entrega del canal y se marca `fecha_recepcion_imputada`. | `data_cleaner.py`, `cleaning_log.csv` |
| 5 | `TypeError: Invalid value '86490.936' for dtype 'Int64'` en la prueba de atípicos. | Si todas las cantidades son enteras, pandas crea una columna entera que no acepta un tope decimal. | Las columnas numéricas se convierten siempre a decimal (`Float64`). | `data_cleaner.py`, `tests/test_data_cleaner.py` |
| 6 | La regla de atípicos no marcaba ninguna línea. | Con factor 3 sobre el logaritmo, el límite era 74,086 unidades. | Factor 1.5: límite de 2,292 unidades y 111 líneas marcadas. | `config/settings.yaml` |
| 7 | El catálogo tenía productos repetidos y 153 líneas de pedido usaban otro formato de código. | El mismo código de barras aparece con y sin ceros a la izquierda. | Se homologan los códigos en todas las fuentes y se eliminan 6 filas repetidas del catálogo. | `data_cleaner.py`, `cleaning_log.csv` |
| 8 | Tiendas duplicadas en agregados (por ejemplo «6046 - L» y «6046-L»). | Espacios alrededor del guion en 2,808 líneas de pedido. | Se homologa el código de tienda. | `data_cleaner.py` |
| 9 | `ModuleNotFoundError: No module named 'src'` al ejecutar un script. | El script se ejecutó desde otra carpeta. | Los scripts agregan la raíz del proyecto a `sys.path`; el README indica ejecutar desde la raíz. | `scripts/*.py`, `README.md` |
| 10 | El texto de la figura del umbral decía 43.6 % de líneas alertadas y la tabla de métricas 45.8 %. | El texto tomaba el punto más cercano de una rejilla de 0.05 en lugar del umbral real (0.49). | La interpretación toma las cifras de la tabla de métricas. | `model_visualizer.py` |
| 11 | La bitácora se llenaba de avisos de Matplotlib. | El nivel INFO incluía mensajes de la librería. | El registrador de Matplotlib se limita a WARNING. | `logging_utils.py` |
| 12 | Miles de `DeprecationWarning` de NumPy en las pruebas. | Uso de `pd.Timedelta(days=...)` dentro de un ciclo con NumPy 2.5. | Las fechas de prueba se generan con `pd.date_range`; se filtra el aviso restante en `pytest.ini`. | `tests/test_modeling.py`, `pytest.ini` |
| 13 | El gradient boosting, que se esperaba mejor, quedó por debajo del bosque aleatorio. | No es un error: con pocas variables informativas y mucho ruido, el modelo más flexible sobreajusta. | Se documentó y se probó con otras profundidades; la más baja (3) fue la mejor de su grupo. | `experimentos.csv` |
