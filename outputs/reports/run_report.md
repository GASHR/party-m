# Reporte de ejecución Party-M

Ejecución generada por el framework Party-M.

## Calidad de datos

Fuentes cargadas: 5. Errores: 0. Advertencias: 4.

| severity | dataset | rule | message | count |
|---|---|---|---|---|
| WARNING | recepciones | required_values | Valores faltantes en fecha_recepcion | 1,834 |
| WARNING | pedidos | receipt_coverage | Líneas de pedido sin recepción | 8,482 |
| WARNING | recepciones | chronology | Recepciones con fecha anterior al pedido | 69 |
| WARNING | ventas | sales_product_catalog | Productos de ventas ausentes del catálogo | 915 |

## Limpieza aplicada

| dataset | step | rule | affected | detail |
|---|---|---|---|---|
| pedidos | inconsistencias | etiqueta_homologada:aux_categoria_linea | 781 | Mayúsculas y equivalencias (p. ej. MERCADERIAS -> MERCADERIA) |
| pedidos | inconsistencias | codigo_producto_sin_ceros_izquierda | 153 | Evita que un mismo producto cuente como dos |
| pedidos | inconsistencias | codigo_tienda_homologado | 2,808 | Se quitan espacios alrededor del guion |
| recepciones | inconsistencias | codigo_producto_sin_ceros_izquierda | 142 | Evita que un mismo producto cuente como dos |
| recepciones | inconsistencias | codigo_tienda_homologado | 2,334 | Se quitan espacios alrededor del guion |
| tiendas | inconsistencias | codigo_tienda_homologado | 10 | Se quitan espacios alrededor del guion |
| productos | duplicados | llave_repetida:id_producto | 1 | Se conserva la primera aparición |
| productos | inconsistencias | codigo_producto_sin_ceros_izquierda | 10 | Evita que un mismo producto cuente como dos |
| productos | duplicados | llave_repetida_tras_homologar | 5 | Mismo código con y sin ceros a la izquierda |
| ventas | inconsistencias | codigo_producto_sin_ceros_izquierda | 2,614 | Evita que un mismo producto cuente como dos |
| pedidos | faltantes | precio_unitario_cero_o_vacio | 382 | Mediana del producto; si no existe, de la categoría |
| pedidos | faltantes | unidad_captura_vacia | 58,521 | Etiqueta NO_CAPTURADA |
| recepciones | faltantes | entrega_sin_fecha | 4 | Fecha estimada = pedido + mediana de días de entrega del canal |
| recepciones | faltantes | no_entregada_sin_fecha | 1,830 | Se conserva sin fecha: no hubo entrega que fechar |
| productos | faltantes | subcategoria_vacia | 73 | Etiqueta SIN_SUBCATEGORIA |
| pedidos | atipicos | cantidad_solicitada_fuera_de_rango_iqr | 111 | Marcadas (no eliminadas). Límite en unidades: 2,293 |
| pedidos | atipicos | cantidad_solicitada_acotada_p99.9 | 133 | Columna auxiliar acotada a 2,088 unidades |
| ventas | atipicos | cantidad_vendida_fuera_de_rango_iqr | 4,508 | Marcadas (no eliminadas). Límite en unidades: 19 |
| ventas | atipicos | cantidad_vendida_acotada_p99.9 | 65 | Columna auxiliar acotada a 192 unidades |

## Exploración

- Líneas con resultado definitivo: 124,419; líneas de pedidos abiertos: 3,936.
- Fill rate ponderado: 83.9%. Líneas incompletas: 20.3%.
- Periodo: 2025-08-25 16:18:31 a 2026-08-14 19:51:32.

| id_canal | lineas | cantidad_solicitada | cantidad_recibida | pct_lineas_incompletas | fill_rate | faltante | participacion_volumen |
|---|---|---|---|---|---|---|---|
| CEDIS | 51,848 | 1,076,350 | 881,254 | 0.198 | 0.819 | 195,096 | 0.117 |
| CERVECERIA | 72,571 | 8,107,454 | 6,823,354 | 0.206 | 0.842 | 1,284,100 | 0.883 |

## Modelos supervisados

Entrenamiento: 98,939 líneas (antes de 2026-07-09). Prueba: 25,480 líneas.

**Clasificación (mejor modelo: bosque_aleatorio, umbral 0.5)**

| modelo | umbral | exactitud | precision | recall | f1 | roc_auc | precision_promedio | f1_umbral_0.5 | recall_umbral_0.5 | precision_umbral_0.5 | roc_auc_entrenamiento | f1_entrenamiento | roc_auc_validacion | f1_validacion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linea_base | 0.050 | 0.207 | 0.207 | 1.000 | 0.344 | 0.500 | 0.207 | 0.000 | 0.000 | 0.000 | 0.500 | 0.335 | 0.500 | 0.393 |
| regresion_logistica | 0.560 | 0.671 | 0.328 | 0.560 | 0.414 | 0.679 | 0.409 | 0.403 | 0.650 | 0.292 | 0.749 | 0.472 | 0.697 | 0.463 |
| bosque_aleatorio | 0.500 | 0.636 | 0.321 | 0.676 | 0.435 | 0.718 | 0.457 | 0.435 | 0.676 | 0.321 | 0.917 | 0.671 | 0.722 | 0.483 |
| gradient_boosting | 0.510 | 0.617 | 0.301 | 0.640 | 0.410 | 0.687 | 0.412 | 0.410 | 0.656 | 0.298 | 0.865 | 0.604 | 0.700 | 0.476 |

**Validación cruzada temporal**

| modelo | particiones | f1_media | f1_desv | roc_auc_media | roc_auc_desv | precision_promedio_media | precision_promedio_desv |
|---|---|---|---|---|---|---|---|
| linea_base | 4 | 0.000 | 0.000 | 0.500 | 0.000 | 0.196 | 0.033 |
| regresion_logistica | 4 | 0.439 | 0.025 | 0.723 | 0.025 | 0.440 | 0.038 |
| bosque_aleatorio | 4 | 0.451 | 0.033 | 0.733 | 0.022 | 0.474 | 0.039 |
| gradient_boosting | 4 | 0.437 | 0.037 | 0.713 | 0.027 | 0.454 | 0.039 |

**Regresión (mejor modelo: ridge)**

| modelo | mae | rmse | r2 | roc_auc_como_alerta | rmse_entrenamiento | r2_entrenamiento |
|---|---|---|---|---|---|---|
| linea_base_mediana | 0.199 | 0.443 | -0.252 | 0.500 | 0.437 | -0.243 |
| ridge | 0.296 | 0.376 | 0.101 | 0.690 | 0.358 | 0.166 |
| gradient_boosting | 0.313 | 0.389 | 0.036 | 0.677 | 0.314 | 0.358 |

## Segmentación de tiendas

Número de segmentos elegido: 2.

| k | inercia | silhouette | davies_bouldin | calinski_harabasz | tienda_min_por_grupo |
|---|---|---|---|---|---|
| 2 | 1,453 | 0.299 | 1.535 | 88.080 | 85 |
| 3 | 1,214 | 0.223 | 1.457 | 76.537 | 46 |
| 4 | 1,025 | 0.228 | 1.391 | 75.166 | 20 |
| 5 | 918.617 | 0.198 | 1.404 | 69.639 | 20 |
| 6 | 829.586 | 0.209 | 1.234 | 66.608 | 2 |
| 7 | 759.582 | 0.202 | 1.246 | 64.057 | 2 |
| 8 | 716.076 | 0.200 | 1.315 | 60.074 | 2 |

| enfoque | k | silhouette | davies_bouldin | calinski_harabasz |
|---|---|---|---|---|
| kmeans | 2 | 0.299 | 1.535 | 88.080 |
| jerarquico_ward | 2 | 0.285 | 1.585 | 82.218 |

| segmento | tiendas | unidades_solicitadas | unidades_faltantes | pedidos_promedio | unidades_por_pedido | skus_promedio | pct_lineas_incompletas | participacion_cerveza | participacion_cedis | fill_rate_ponderado | participacion_volumen | participacion_faltante |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 162 | 8,329,427 | 1,203,106 | 55.025 | 934.421 | 170.253 | 0.199 | 0.954 | 0.129 | 0.856 | 0.907 | 0.814 |
| 2 | 85 | 849,697 | 274,426 | 11.012 | 907.796 | 62.788 | 0.245 | 0.944 | 0.140 | 0.677 | 0.093 | 0.186 |

## Pruebas con distintos datos y parámetros (validación interna)

| grupo | configuracion | filas_entrenamiento | filas_validacion | tasa_incompletas_validacion | roc_auc | precision_promedio | f1 | precision | recall |
|---|---|---|---|---|---|---|---|---|---|
| variables | solo datos del pedido (sin historial) | 79,151 | 19,788 | 0.244 | 0.652 | 0.387 | 0.418 | 0.338 | 0.548 |
| variables | con historial (configuración final) | 79,151 | 19,788 | 0.244 | 0.722 | 0.493 | 0.483 | 0.408 | 0.593 |
| rezago_historial | rezago de 3 días | 79,151 | 19,788 | 0.244 | 0.736 | 0.517 | 0.500 | 0.410 | 0.639 |
| rezago_historial | rezago de 14 días | 79,151 | 19,788 | 0.244 | 0.700 | 0.474 | 0.462 | 0.399 | 0.547 |
| bosque_aleatorio | hojas de 5 líneas (más flexible) | 79,151 | 19,788 | 0.244 | 0.723 | 0.500 | 0.469 | 0.475 | 0.462 |
| bosque_aleatorio | hojas de 50 líneas (más rígido) | 79,151 | 19,788 | 0.244 | 0.720 | 0.494 | 0.489 | 0.398 | 0.635 |
| bosque_aleatorio | 300 árboles | 79,151 | 19,788 | 0.244 | 0.723 | 0.495 | 0.484 | 0.412 | 0.587 |
| gradient_boosting | profundidad 3, tasa 0.05 | 79,151 | 19,788 | 0.244 | 0.714 | 0.490 | 0.474 | 0.360 | 0.693 |
| gradient_boosting | profundidad 6, tasa 0.08 | 79,151 | 19,788 | 0.244 | 0.700 | 0.480 | 0.475 | 0.411 | 0.563 |
| gradient_boosting | profundidad 10, tasa 0.15 | 79,151 | 19,788 | 0.244 | 0.688 | 0.475 | 0.455 | 0.433 | 0.480 |
| datos | solo canal CEDIS | 33,152 | 8,288 | 0.199 | 0.743 | 0.468 | 0.465 | 0.420 | 0.519 |
| datos | solo canal CERVECERIA | 46,437 | 11,610 | 0.272 | 0.715 | 0.526 | 0.509 | 0.428 | 0.627 |
| etiqueta | sin pedidos cerrados sin entrega | 77,132 | 19,283 | 0.208 | 0.758 | 0.503 | 0.488 | 0.442 | 0.544 |

## Impacto de la alerta en el periodo de prueba

- modelo: bosque_aleatorio
- umbral: 0.500
- lineas_prueba: 25480
- lineas_alertadas: 11126
- pct_lineas_alertadas: 0.437
- unidades_faltantes_prueba: 414,524.000
- unidades_faltantes_alertadas: 284,003.000
- pct_faltante_capturado: 0.685
- tasa_falla_decil_mayor_riesgo: 0.542
- tasa_falla_general: 0.207

## Recomendaciones

1. **Usar el modelo como lista de priorización diaria, no como pronóstico exacto.** En el periodo de prueba, el 10 % de líneas con mayor riesgo falló 54.2 % de las veces, 2.6 veces la tasa general (20.7 %). ROC-AUC 0.72.
2. **Fijar el umbral de alerta según la capacidad de revisión del equipo.** Con umbral 0.50 se alerta 43.7 % de las líneas y se cubre 68.5 % de las unidades faltantes.
3. **Atender primero los pedidos abiertos con más unidades en riesgo.** Se calificaron 3,936 líneas de 368 pedidos abiertos; 1,598 líneas superan el umbral. El pedido [id omitido] acumula 9,634 unidades esperadas en riesgo.
4. **Concentrar la negociación de inventario en pocos productos.** Los 20 productos con más faltante concentran 66.3 % de las unidades no surtidas (de 1,464 productos pedidos).
5. **Dar un trato distinto a cada segmento de tiendas.** Segmento 2: 85 tiendas, fill rate 67.7 %, 11 pedidos promedio. Segmento 1: 162 tiendas, 90.7 % del volumen, fill rate 85.6 %.
6. **No usar la regresión del fill rate por línea para decidir.** El mejor regresor explica muy poco (R² 0.10, RMSE 0.38) porque el resultado es de todo o nada.
7. **Validar en campo las señales de venta sin abastecimiento registrado.** 2,253 combinaciones tienda-producto venden sin pedido registrado y 38 se pidieron, no se surtieron y aun así registran venta.

## Figuras generadas

- `outputs/figures/fill_rate_por_canal.png` — Cumplimiento ponderado por canal
- `outputs/figures/distribucion_fill_rate.png` — Distribución del cumplimiento por línea de pedido
- `outputs/figures/tendencia_mensual.png` — Volumen de líneas y cumplimiento por mes
- `outputs/figures/cantidad_solicitada_atipicos.png` — Cantidad solicitada por línea y valores atípicos
- `outputs/figures/incompletas_region_categoria.png` — Porcentaje de líneas incompletas por región y categoría
- `outputs/figures/oportunidades_por_tipo.png` — Casos identificados por tipo de oportunidad
- `outputs/figures/correlacion_variables.png` — Correlación entre variables del modelo y la línea incompleta
- `outputs/figures/comparacion_modelos_clasificacion.png` — Comparación de modelos de clasificación en el conjunto de prueba
- `outputs/figures/matriz_confusion.png` — Matriz de confusión del modelo Bosque aleatorio
- `outputs/figures/curvas_roc_pr.png` — Curvas ROC y precisión-recall de los modelos
- `outputs/figures/umbral_alerta.png` — Efecto del umbral de alerta sobre precisión, recall y carga de trabajo
- `outputs/figures/importancia_variables.png` — Variables con mayor aporte al modelo de clasificación
- `outputs/figures/regresion_diagnostico.png` — Diagnóstico del enfoque de regresión sobre el fill rate
- `outputs/figures/segmentacion_seleccion_k.png` — Selección del número de segmentos de tiendas
- `outputs/figures/segmentacion_pca.png` — Tiendas segmentadas en el plano de componentes principales
- `outputs/figures/segmentacion_perfil.png` — Perfil de los segmentos de tiendas

La interpretación de cada figura está en `figuras_interpretacion.md`.

## Supuestos y límites

- La línea se cierra con la primera entrega válida registrada; si es parcial, no se crea un resurtido automático para completar el faltante.
- Un pedido posterior del mismo producto se interpreta como una nueva demanda independiente, no como continuación de la línea anterior.
- Recepciones posteriores para la misma línea se conservan como anomalías y no se suman al fill_rate.
- Solo los pedidos en un estado final entran al entrenamiento; los pedidos abiertos se califican con el modelo pero no se usan como ejemplos.
- El modelo usa únicamente información disponible al capturar el pedido; el historial se toma de pedidos con al menos el rezago configurado.
- Las ventas se comparan solo dentro del periodo común entre ventas y pedidos.
- Venta sin abastecimiento registrado es un candidato de análisis, no una prueba de compra externa.
