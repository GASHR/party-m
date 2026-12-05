# Recomendaciones para la toma de decisiones

Cada recomendación indica la evidencia que la sostiene y su límite.

## 1. Usar el modelo como lista de priorización diaria, no como pronóstico exacto

- **Evidencia:** En el periodo de prueba, el 10 % de líneas con mayor riesgo falló 54.2 % de las veces, 2.6 veces la tasa general (20.7 %). ROC-AUC 0.72.
- **Acción propuesta:** Antes de liberar la ruta, el área de abasto revisa existencias de las líneas con mayor riesgo y avisa a la tienda o propone un sustituto.
- **Límite:** De cada 10 alertas con el umbral actual, unas 3 son fallas reales; no debe usarse para cancelar líneas en automático.

## 2. Fijar el umbral de alerta según la capacidad de revisión del equipo

- **Evidencia:** Con umbral 0.50 se alerta 43.7 % de las líneas y se cubre 68.5 % de las unidades faltantes.
- **Acción propuesta:** Empezar con un umbral alto (0.65 a 0.70) que genera pocas alertas muy confiables y bajarlo conforme el equipo absorba la carga.
- **Límite:** El umbral se eligió maximizando F1; si una falla cuesta mucho más que una revisión, conviene bajarlo, y eso requiere estimar ambos costos.

## 3. Atender primero los pedidos abiertos con más unidades en riesgo

- **Evidencia:** Se calificaron 3,936 líneas de 368 pedidos abiertos; 1,598 líneas superan el umbral. El pedido [id omitido] acumula 9,634 unidades esperadas en riesgo.
- **Acción propuesta:** Usar pedidos_abiertos_riesgo.csv como lista de seguimiento del día.
- **Límite:** Son estimaciones sobre pedidos sin resultado: no se pueden verificar hasta que cierren.

## 4. Concentrar la negociación de inventario en pocos productos

- **Evidencia:** Los 20 productos con más faltante concentran 66.3 % de las unidades no surtidas (de 1,464 productos pedidos).
- **Acción propuesta:** Revisar con el proveedor o el CEDIS la disponibilidad de esos productos y definir inventario de seguridad o sustitutos.
- **Límite:** El faltante en unidades favorece a productos de alto volumen; debe leerse junto con su porcentaje de líneas incompletas.

## 5. Dar un trato distinto a cada segmento de tiendas

- **Evidencia:** Segmento 2: 85 tiendas, fill rate 67.7 %, 11 pedidos promedio. Segmento 1: 162 tiendas, 90.7 % del volumen, fill rate 85.6 %.
- **Acción propuesta:** Acompañar a las tiendas del segmento 2 (confirmar pedidos y causas de no entrega) y proteger el surtido del segmento 1, donde está el volumen.
- **Límite:** Silhouette de 0.30: hay tiendas intermedias; el segmento orienta, no etiqueta de forma definitiva.

## 6. No usar la regresión del fill rate por línea para decidir

- **Evidencia:** El mejor regresor explica muy poco (R² 0.10, RMSE 0.38) porque el resultado es de todo o nada.
- **Acción propuesta:** Reportar el fill rate como indicador agregado (canal, región, mes) y usar la clasificación para la alerta por línea.
- **Límite:** La regresión podría retomarse a nivel agregado, por ejemplo fill rate semanal por producto, con más historia.

## 7. Validar en campo las señales de venta sin abastecimiento registrado

- **Evidencia:** 2,253 combinaciones tienda-producto venden sin pedido registrado y 38 se pidieron, no se surtieron y aun así registran venta.
- **Acción propuesta:** Tomar una muestra de esas combinaciones y confirmar con la tienda el origen del producto antes de concluir compra externa.
- **Límite:** Las ventas cubren solo una parte de las tiendas y no se cuenta con inventario inicial ni otras entradas.
