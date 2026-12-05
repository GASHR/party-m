# Declaración de autoría y uso responsable de herramientas digitales y de inteligencia artificial

> Borrador para revisión del estudiante. La versión firmada es la sección 17 del reporte final.
> Antes de entregar, conserva solo lo que sea cierto y completa lo que falte.

## Herramientas utilizadas y para qué

| Herramienta | Etapa | Para qué se utilizó |
|---|---|---|
| ChatGPT / Codex (OpenAI) | Avance 2 | Proponer la estructura modular inicial, redactar esqueletos de los módulos de carga, validación, limpieza y exploración, sugerir pruebas y revisar redacción y formato. |
| Claude Code (Anthropic) | Proyecto final | Perfilar los datos y diagnosticar el modelo preliminar; generar el código de los módulos nuevos o ampliados (limpieza, preprocesamiento, entrenamiento, segmentación, evaluación, experimentos, visualización, recomendaciones y orquestación); escribir las pruebas unitarias y el notebook; ejecutar el flujo, y redactar el borrador del reporte y de esta documentación a partir de los resultados. |
| Visual Studio Code y terminal | Todo el proyecto | Editar, ejecutar y depurar. |

La asistencia de IA fue extensa en la escritura de código del proyecto final. Se declara así para que la evaluación la considere.

## Partes desarrolladas directamente por el estudiante (confirmar)

- Definición del problema, selección del caso y descripción del proceso de pedidos y abastecimiento.
- Reglas de negocio: la primera entrega válida cierra la línea; un pedido posterior es una demanda nueva; los faltantes no se resurten de forma automática.
- Preparación de los cinco archivos de datos.
- Comentarios propios en los módulos entregados en el Avance 2.
- Ejecución en su equipo, capturas de pantalla y revisión de salidas.
- Interpretación personal de resultados y reflexión final.

## Verificación, prueba y adaptación (realizar antes de entregar)

- [ ] Ejecutar `python main.py` y comparar la consola con las tablas del reporte.
- [ ] Ejecutar `python -m pytest -v` y revisar qué comprueba cada prueba.
- [ ] Recorrer el notebook celda por celda.
- [ ] Comprobar en los CSV originales un caso de cada regla de `cleaning_log.csv`.
- [ ] Contrastar los estados de pedido considerados finales con el conocimiento del proceso.
- [ ] Revisar cada figura contra su interpretación.
- [ ] Poder explicar sin apoyo los cinco fragmentos de código de la sección 16.3.

## Decisiones técnicas con base en análisis propio (confirmar)

- Regla de cierre de la línea y tratamiento de pedidos posteriores.
- Qué estados de pedido son finales y cuáles siguen abiertos.
- Mantener el rezago de 7 días aunque 3 días diera una métrica mejor.
- No presentar las ventas sin abastecimiento registrado como prueba de compra externa.
- Proponer el modelo para priorizar revisiones y no como decisión automática.
