# Interpretación de las visualizaciones

## Exploración de datos

### Cumplimiento ponderado por canal

Archivo: `outputs/figures/fill_rate_por_canal.png`

CEDIS tiene el menor cumplimiento (81.9 %), pero CERVECERIA concentra 88.3 % del volumen y por eso el mayor faltante en unidades (1,284,100). La diferencia porcentual entre canales es pequeña: el canal por sí solo no explica el incumplimiento.

### Distribución del cumplimiento por línea de pedido

Archivo: `outputs/figures/distribucion_fill_rate.png`

El cumplimiento es casi de todo o nada: 79.7 % de las líneas llega completa, 18.9 % no llega y solo 1.3 % llega parcial. Por eso un modelo que estime un porcentaje (regresión) tiene poco que aprender y la pregunta útil es de clasificación: ¿esta línea llegará incompleta?

### Volumen de líneas y cumplimiento por mes

Archivo: `outputs/figures/tendencia_mensual.png`

El volumen crece de forma sostenida y el cumplimiento se mueve entre 77.2 % (2026-08) y 90.9 % (2026-02) en los meses con más operación. Los primeros meses tienen muy pocas líneas, así que sus porcentajes no son comparables. Con un solo año de datos no se puede afirmar estacionalidad.

### Cantidad solicitada por línea y valores atípicos

Archivo: `outputs/figures/cantidad_solicitada_atipicos.png`

La línea típica pide 24 unidades, pero existen líneas de hasta 7,200. La regla de rango intercuartílico marcó 100 líneas como atípicas. Son pedidos válidos de alto volumen, por lo que se conservan: solo se marcan y se usa una versión acotada y en logaritmo para que no dominen el entrenamiento.

### Porcentaje de líneas incompletas por región y categoría

Archivo: `outputs/figures/incompletas_region_categoria.png`

El incumplimiento no es parejo: va de 11.3 % (CENTRO 2, MERCADERIA) a 36.7 % (CENTRO 2, CERVEZA). La combinación de región y categoría separa mejor el riesgo que el canal solo, lo que justifica incluir la región y el historial regional del producto como variables del modelo.

### Casos identificados por tipo de oportunidad

Archivo: `outputs/figures/oportunidades_por_tipo.png`

Predominan las combinaciones abastecidas sin venta registrada (26,643), efecto esperado porque las ventas solo cubren una parte de las tiendas. Las señales accionables son las de venta sin abastecimiento registrado (2,253) y no surtido con potencial (38); son candidatos a revisión, no pruebas de compra externa.

### Correlación entre variables del modelo y la línea incompleta

Archivo: `outputs/figures/correlacion_variables.png`

Las variables más asociadas con una línea incompleta son las de historial: rec_region_producto_tasa (+0.29), hist_region_producto_tasa (+0.26), rec_producto_tasa (+0.25). Las variables del propio pedido (cantidad, precio, calendario) tienen correlación cercana a cero. Ninguna relación individual es fuerte, lo que anticipa un modelo de capacidad predictiva moderada y explica por qué el historial es indispensable.

## Desempeño de los modelos

### Comparación de modelos de clasificación en el conjunto de prueba

Archivo: `outputs/figures/comparacion_modelos_clasificacion.png`

Bosque aleatorio obtiene el mejor equilibrio: F1 de 0.44 y ROC-AUC de 0.72, contra F1 de 0.34 y ROC-AUC de 0.50 de la línea base, que equivale a alertar todas las líneas. La línea base tiene recall perfecto solo porque alerta todo; su precisión es la frecuencia natural del problema. Los tres modelos entrenados ordenan mejor el riesgo, y la ventaja del bosque aleatorio sobre la regresión logística es moderada.

### Matriz de confusión del modelo Bosque aleatorio

Archivo: `outputs/figures/matriz_confusion.png`

De 5,285 líneas que realmente llegaron incompletas, el modelo anticipó 3,572 (recall de 67.6 %) y dejó pasar 1,713. A cambio emitió 7,554 alertas sobre líneas que sí llegaron completas: de cada 10 alertas, cerca de 3 son fallas reales (precisión de 32.1 %). La exactitud global no es la métrica adecuada aquí, porque predecir siempre «completa» acertaría en 8 de cada 10 líneas sin detectar ninguna falla.

### Curvas ROC y precisión-recall de los modelos

Archivo: `outputs/figures/curvas_roc_pr.png`

Todas las curvas entrenadas quedan por encima de la diagonal del azar. Bosque aleatorio alcanza ROC-AUC de 0.72 y precisión promedio de 0.46, el doble de la frecuencia natural de fallas (0.21, línea punteada). En la curva precisión-recall se ve que las alertas más seguras del modelo son muy confiables, pero la precisión cae conforme se intenta detectar más fallas: el modelo sirve para priorizar, no para detectar todo.

### Efecto del umbral de alerta sobre precisión, recall y carga de trabajo

Archivo: `outputs/figures/umbral_alerta.png`

El umbral es una decisión de negocio, no técnica. Con el umbral elegido (0.50) se alerta 43.7 % de las líneas y se detecta 67.6 % de las fallas. Si el equipo solo puede revisar pocas líneas, un umbral de 0.70 reduce las alertas a 10.1 % de las líneas con precisión de 54.0 %, aunque solo cubre 26.2 % de las fallas.

### Variables con mayor aporte al modelo de clasificación

Archivo: `outputs/figures/importancia_variables.png`

Las tres variables más importantes son Producto en la región, últimos 30 días, Producto, últimos 30 días (tasa) y Historial tienda-producto (tasa). Las variables de historial concentran 84 % de la importancia de este grupo: lo que mejor anticipa una falla es que ese producto ya haya fallado antes, sobre todo en la misma tienda o región y en las últimas semanas. El tamaño, el precio y la fecha del pedido aportan poco. La importancia indica asociación útil para predecir, no la causa de la falla.

### Diagnóstico del enfoque de regresión sobre el fill rate

Archivo: `outputs/figures/regresion_diagnostico.png`

El mejor regresor (Ridge) alcanza R² de 0.10 y RMSE de 0.38: explica muy poca variación. Además su MAE (0.30) es peor que el de la línea base (0.20), porque la mediana (100 %) acierta exacto en la mayoría de las líneas. Las predicciones de líneas que llegaron y que no llegaron se traslapan ampliamente. Esto confirma que estimar un porcentaje no es el planteamiento adecuado para un resultado de todo o nada.

## Segmentación de tiendas

### Selección del número de segmentos de tiendas

Archivo: `outputs/figures/segmentacion_seleccion_k.png`

El silhouette más alto se obtiene con k = 2 (0.30); con más grupos baja y aparecen grupos de muy pocas tiendas. La inercia no muestra un codo marcado. Un silhouette de 0.30 indica una estructura real pero con traslape: los segmentos son una guía de trato, no fronteras rígidas. El agrupamiento jerárquico con el mismo k obtiene 0.29, por lo que la estructura no depende del algoritmo.

### Tiendas segmentadas en el plano de componentes principales

Archivo: `outputs/figures/segmentacion_pca.png`

Cada punto es una tienda y su tamaño representa las unidades que pidió. Los dos componentes resumen 63% de la variación de las ocho variables del perfil. Los segmentos se separan sobre todo a lo largo del primer componente, asociado con el volumen y la frecuencia de compra; en la frontera hay tiendas intermedias, coherente con el silhouette moderado.

### Perfil de los segmentos de tiendas

Archivo: `outputs/figures/segmentacion_perfil.png`

El segmento 1 reúne 162 tiendas que compran con frecuencia (55 pedidos en promedio) y concentra 91 % del volumen con fill rate de 86 %. El segmento 2 agrupa 85 tiendas de compra esporádica (11 pedidos) con el peor cumplimiento (68 %): aporta 9 % del volumen pero 19 % del faltante. Son tiendas con poca historia, donde además el modelo predictivo tiene menos información.
