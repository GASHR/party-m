# Bitácora de decisiones técnicas

Cada decisión indica la alternativa que se descartó y el dato que la sostiene. Las cifras provienen de la ejecución guardada en `evidencias/01_ejecucion_main.txt` y de `outputs/reports/`.

## Decisiones del Avance 2 que se conservan

| Decisión | Justificación |
|---|---|
| Python ejecutable con CSV separados | Entrega autónoma y validación de llaves entre fuentes. |
| Identificadores como texto | Evita perder ceros iniciales en códigos de producto y tienda. |
| La primera entrega válida cierra la línea | La operación entrega lo disponible y no crea resurtido automático. |
| Fuentes crudas intactas | La limpieza se hace sobre copias y queda registrada. |
| Tres señales de oportunidad como análisis, no como modelos | Las ventas cubren 48 de las tiendas con pedidos; no alcanza para modelar. |

## Decisiones del proyecto final

| # | Decisión | Alternativa descartada | Razón y evidencia |
|---|---|---|---|
| 1 | El problema principal es de **clasificación**: ¿la línea llegará incompleta? | Regresión del fill rate (planteamiento del Avance 2) | 79.7 % de las líneas llega completa, 18.9 % no llega y solo 1.3 % llega parcial. Con un resultado de todo o nada, el mejor regresor obtiene R² de 0.10. |
| 2 | Entrenar solo con pedidos en **estado final** | Usar todos los pedidos no cancelados | 3,936 líneas pertenecen a pedidos en reparto, en espera de pago o en atención. Contarlas como no surtidas bajaba el cumplimiento promedio por línea de agosto de 2026 a 61.8 %. |
| 3 | **Calificar** los pedidos abiertos con el modelo | Descartarlos | Son el caso de uso real: pedidos cuyo resultado todavía se puede cambiar. |
| 4 | Historial con **rezago de 7 días** | Rezago de 3 días | Con 3 días el ROC-AUC de validación sube de 0.723 a 0.737, pero 46 % de las entregas tarda más de 3 días (mediana de 2.5 días): con ese rezago se usarían resultados que todavía no se conocen. Con 7 días ese caso baja a 11 %. Se prefirió el valor defendible. |
| 5 | **Partición por fecha** (último 20 %) y validación cruzada temporal | Partición aleatoria | Una partición aleatoria mezcla futuro con pasado y permite que el historial de un producto «vea» lo que pasó después. |
| 6 | Medir con **F1, recall, precisión, ROC-AUC y precisión promedio** | Exactitud | Predecir siempre «completa» da 79 % de exactitud sin detectar ninguna falla. |
| 7 | Elegir el **umbral en validación interna** y el modelo por validación cruzada | Elegirlos con el conjunto de prueba | La prueba simula el futuro; usarla para decidir inflaría el resultado. |
| 8 | `class_weight="balanced"` | Sobremuestreo | La clase de interés es 20 % del total; ponderar es más simple y no inventa filas. |
| 9 | **Bosque aleatorio** como modelo final | Gradient boosting | En validación cruzada obtiene precisión promedio de 0.473 contra 0.446 y con menor variación entre particiones. |
| 10 | No usar el **estatus de catálogo** como variable | Incluirlo | Es una fotografía actual: un producto dado de baja después revelaría el futuro. |
| 11 | Atípicos: **marcar y acotar**, no eliminar | Eliminar líneas extremas | Un pedido de 7,200 unidades es válido. Se conserva la fila y se usa el logaritmo de la cantidad acotada. |
| 12 | Rango intercuartílico en **escala logarítmica con factor 1.5** | Factor 3 | Con factor 3 el límite quedaba en 74,086 unidades y no marcaba ninguna línea; con 1.5 marca 111. |
| 13 | Comparar fechas de recepción **por día** | Comparar con hora | 69 recepciones solo traen la fecha (00:00:00) y parecían anteriores a su pedido del mismo día. |
| 14 | **k = 2** segmentos | k = 4 | Silhouette de 0.30 contra 0.23. Con k de 6 o más aparecen grupos de 2 tiendas. |
| 15 | Agrupamiento jerárquico como contraste | Reportar solo K-Means | Si otro algoritmo encuentra la misma estructura (silhouette 0.29), el resultado no depende del método. |
| 16 | Experimentos medidos en **validación interna** | Medirlos en la prueba | Probar trece variantes sobre la prueba y reportar la mejor sería sobreajuste al conjunto de prueba. |
| 17 | La gráfica y su interpretación se generan juntas (`FigureRecord`) | Escribir la interpretación a mano en el reporte | El texto se calcula con los mismos datos que se dibujan y no se desfasa si cambian los datos. |
| 18 | Guardar el modelo con su preprocesamiento (`joblib`) | Guardar solo métricas | Permite calificar pedidos nuevos sin reentrenar. |
| 19 | Reportar el mismo modelo en **entrenamiento, validación interna y prueba** | Reportar solo la prueba | La brecha muestra el sobreajuste (bosque aleatorio: ROC-AUC 0.92 en entrenamiento contra 0.72 en prueba) y confirma que la validación anticipa bien la prueba (0.72). |
| 20 | Separar **registro incompleto** y **pedido cerrado sin entrega** con una situación por línea (retroalimentación recibida) | Contar como incumplimiento todo lo que no tiene entrega | 19 líneas de pedidos cerrados no tienen registro de recepción: no se sabe qué pasó y se excluyen. 3,653 líneas son de pedidos que no se entregaron completos: se conservan como incumplimiento pero marcadas; sin ellas el ROC-AUC de validación sube de 0.722 a 0.758. |
