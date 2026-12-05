"""Estadística descriptiva y gráficas exploratorias reproducibles.

Cada gráfica se guarda con título, ejes rotulados y una interpretación escrita que se calcula
con los mismos datos que se dibujan, para que el texto nunca se desfase de la figura.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .figures import ACCENT, NEUTRAL, PRIMARY, RISK, SECONDARY, FigureRecord, apply_style, pct, plt, save_figure, sns


class ExploratoryAnalyzer:
    def describe(self, bundle, order_lines: pd.DataFrame, opportunities: pd.DataFrame) -> dict:
        # Reunimos indicadores básicos para entender el tamaño y comportamiento de los datos.
        # El diccionario final se utiliza después para generar el resumen del reporte.
        eligible = order_lines[order_lines["linea_elegible_modelo"]]
        description = {
            "datasets": {
                "pedidos": {"rows": len(bundle.pedidos), "columns": len(bundle.pedidos.columns)},
                "recepciones": {"rows": len(bundle.recepciones), "columns": len(bundle.recepciones.columns)},
                "tiendas": {"rows": len(bundle.tiendas), "columns": len(bundle.tiendas.columns)},
                "productos": {"rows": len(bundle.productos), "columns": len(bundle.productos.columns)},
                "ventas": {"rows": len(bundle.ventas), "columns": len(bundle.ventas.columns)} if bundle.ventas is not None else None,
            },
            "order_lines": {
                "eligible": int(order_lines["linea_elegible_modelo"].sum()),
                "fill_rate_mean": float(eligible["fill_rate"].mean()),
                "fill_rate_weighted": float(eligible["cantidad_recibida_acumulada"].sum() / eligible["cantidad_solicitada"].sum()),
                "lines_with_post_closure_receipts": int((order_lines["recepciones_posteriores_al_cierre"] > 0).sum()),
                "post_closure_received_quantity": float(order_lines["cantidad_recibida_posterior_al_cierre"].sum()),
            },
            "opportunities": {"rows": len(opportunities), "categories": opportunities["categoria_oportunidad"].value_counts().to_dict()} if not opportunities.empty else None,
        }
        # Indicadores agregados en el proyecto final.
        if "linea_incompleta" in eligible:
            description["order_lines"].update({
                "open_lines": int(order_lines["pedido_abierto"].sum()) if "pedido_abierto" in order_lines else 0,
                "cancelled_lines": int(order_lines["pedido_cancelado"].sum()),
                # RETRO DE LA PROFESORA (punto 3): conteo de líneas por situación antes de entrenar, para que el
                # reporte muestre cuántas son abiertas, sin entrega o registros incompletos.
                "situations": order_lines["situacion_linea"].value_counts().to_dict() if "situacion_linea" in order_lines else {},
                "incomplete_records": int(order_lines["registro_incompleto"].sum()) if "registro_incompleto" in order_lines else 0,
                "undelivered_order_lines": int((order_lines["linea_elegible_modelo"] & order_lines["pedido_sin_entrega"]).sum()) if "pedido_sin_entrega" in order_lines else 0,
                "undelivered_orders": int(order_lines.loc[order_lines["linea_elegible_modelo"] & order_lines["pedido_sin_entrega"], "id_pedido"].nunique()) if "pedido_sin_entrega" in order_lines else 0,
                "incomplete_rate": float(eligible["linea_incompleta"].mean()),
                "share_complete": float((eligible["fill_rate"] >= 1).mean()),
                "share_zero": float((eligible["fill_rate"] == 0).mean()),
                "share_partial": float(((eligible["fill_rate"] > 0) & (eligible["fill_rate"] < 1)).mean()),
                "stores": int(eligible["id_tienda"].nunique()),
                "products": int(eligible["id_producto"].nunique()),
                "orders": int(eligible["id_pedido"].nunique()),
                "date_min": str(eligible["fecha_pedido"].min()),
                "date_max": str(eligible["fecha_pedido"].max()),
                "median_delivery_days": float(eligible.loc[eligible["cantidad_recibida_acumulada"] > 0, "dias_entrega"].median()),
                "share_delivery_over_3": float((eligible.loc[eligible["cantidad_recibida_acumulada"] > 0, "dias_entrega"] > 3).mean()),
                "share_delivery_over_7": float((eligible.loc[eligible["cantidad_recibida_acumulada"] > 0, "dias_entrega"] > 7).mean()),
            })
        return description

    @staticmethod
    def channel_table(order_lines: pd.DataFrame) -> pd.DataFrame:
        """Cumplimiento por canal con volumen y faltante: el porcentaje solo no cuenta la historia."""
        eligible = order_lines[order_lines["linea_elegible_modelo"]]
        table = eligible.groupby("id_canal", as_index=False).agg(
            lineas=("id_linea", "size"),
            cantidad_solicitada=("cantidad_solicitada", "sum"),
            cantidad_recibida=("cantidad_recibida_acumulada", "sum"),
            pct_lineas_incompletas=("linea_incompleta", "mean"),
        )
        table["fill_rate"] = table["cantidad_recibida"] / table["cantidad_solicitada"]
        table["faltante"] = table["cantidad_solicitada"] - table["cantidad_recibida"]
        table["participacion_volumen"] = table["cantidad_solicitada"] / table["cantidad_solicitada"].sum()
        return table

    def generate_figures(self, order_lines: pd.DataFrame, opportunities: pd.DataFrame, figures_dir: str | Path) -> list[FigureRecord]:
        # Creamos la carpeta de figuras y dejamos una lista de archivos generados.
        apply_style()
        # Esta lista guarda las figuras que se van generando, cada una con su interpretación.
        created: list[FigureRecord] = []

        # Solo usamos líneas elegibles para que el fill rate sea comparable.
        eligible = order_lines[order_lines["linea_elegible_modelo"]].copy()

        # --- 1. Fill rate por canal -------------------------------------------------------------
        # El fill rate por canal se calcula con unidades totales, no promediando porcentajes.
        channel = self.channel_table(order_lines)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=channel, x="id_canal", y="fill_rate", hue="id_canal", legend=False, ax=ax, palette=[SECONDARY, PRIMARY][: len(channel)])
        for index, row in channel.iterrows():
            ax.text(index, row["fill_rate"] + 0.01, pct(row["fill_rate"]), ha="center", fontweight="bold")
        ax.set_title("Cumplimiento ponderado por canal")
        ax.set_xlabel("Canal de abastecimiento")
        ax.set_ylabel("Fill rate (unidades recibidas / solicitadas)")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        worst = channel.sort_values("fill_rate").iloc[0]
        biggest = channel.sort_values("faltante", ascending=False).iloc[0]
        created.append(save_figure(
            fig, figures_dir, "fill_rate_por_canal.png", "Cumplimiento ponderado por canal",
            f"{worst['id_canal']} tiene el menor cumplimiento ({pct(worst['fill_rate'])}), pero {biggest['id_canal']} concentra "
            f"{pct(biggest['participacion_volumen'])} del volumen y por eso el mayor faltante en unidades ({biggest['faltante']:,.0f}). "
            "La diferencia porcentual entre canales es pequeña: el canal por sí solo no explica el incumplimiento.",
        ))

        # --- 2. Distribución del fill rate por línea ------------------------------------------
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(eligible["fill_rate_acotado"], bins=20, color=PRIMARY, ax=ax)
        ax.set_title("Distribución del cumplimiento por línea de pedido")
        ax.set_xlabel("Fill rate de la línea (acotado a 100 %)")
        ax.set_ylabel("Número de líneas")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        complete = float((eligible["fill_rate"] >= 1).mean())
        zero = float((eligible["fill_rate"] == 0).mean())
        created.append(save_figure(
            fig, figures_dir, "distribucion_fill_rate.png", "Distribución del cumplimiento por línea de pedido",
            f"El cumplimiento es casi de todo o nada: {pct(complete)} de las líneas llega completa, {pct(zero)} no llega y solo "
            f"{pct(1 - complete - zero)} llega parcial. Por eso un modelo que estime un porcentaje (regresión) tiene poco que aprender "
            "y la pregunta útil es de clasificación: ¿esta línea llegará incompleta?",
        ))

        # --- 3. Tendencia mensual ---------------------------------------------------------------
        eligible["mes"] = eligible["fecha_pedido"].dt.to_period("M").dt.to_timestamp()
        monthly = eligible.groupby("mes", as_index=False).agg(
            solicitada=("cantidad_solicitada", "sum"), recibida=("cantidad_recibida_acumulada", "sum"), lineas=("id_linea", "size"),
        )
        monthly["fill_rate"] = monthly["recibida"] / monthly["solicitada"]
        monthly["etiqueta"] = monthly["mes"].dt.strftime("%Y-%m")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(monthly["etiqueta"], monthly["lineas"], color=NEUTRAL, alpha=0.35, label="Líneas de pedido")
        ax.set_ylabel("Líneas de pedido")
        ax.set_xlabel("Mes del pedido")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(False)
        line_axis = ax.twinx()
        line_axis.plot(monthly["etiqueta"], monthly["fill_rate"], color=PRIMARY, marker="o", linewidth=2, label="Fill rate ponderado")
        line_axis.set_ylabel("Fill rate ponderado")
        line_axis.set_ylim(0, 1.05)
        line_axis.grid(False)
        line_axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title("Volumen de líneas y cumplimiento por mes")
        handles = ax.get_legend_handles_labels()[0] + line_axis.get_legend_handles_labels()[0]
        ax.legend(handles, ["Líneas de pedido", "Fill rate ponderado"], loc="lower right")
        busy = monthly[monthly["lineas"] >= monthly["lineas"].median()]
        low, high = busy.sort_values("fill_rate").iloc[0], busy.sort_values("fill_rate").iloc[-1]
        created.append(save_figure(
            fig, figures_dir, "tendencia_mensual.png", "Volumen de líneas y cumplimiento por mes",
            f"El volumen crece de forma sostenida y el cumplimiento se mueve entre {pct(low['fill_rate'])} ({low['etiqueta']}) y "
            f"{pct(high['fill_rate'])} ({high['etiqueta']}) en los meses con más operación. Los primeros meses tienen muy pocas líneas, "
            "así que sus porcentajes no son comparables. Con un solo año de datos no se puede afirmar estacionalidad.",
        ))

        # --- 4. Cantidades solicitadas y atípicos ---------------------------------------------
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=eligible, x="id_canal", y="cantidad_solicitada", hue="id_canal", legend=False, ax=ax,
                    palette=[SECONDARY, PRIMARY][: eligible["id_canal"].nunique()], flierprops={"markersize": 2, "alpha": 0.4})
        ax.set_yscale("log")
        ax.set_title("Cantidad solicitada por línea y valores atípicos")
        ax.set_xlabel("Canal de abastecimiento")
        ax.set_ylabel("Unidades solicitadas (escala logarítmica)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        median = eligible["cantidad_solicitada"].median()
        maximum = eligible["cantidad_solicitada"].max()
        outliers = int(eligible["cantidad_solicitada_atipica"].sum()) if "cantidad_solicitada_atipica" in eligible else 0
        created.append(save_figure(
            fig, figures_dir, "cantidad_solicitada_atipicos.png", "Cantidad solicitada por línea y valores atípicos",
            f"La línea típica pide {median:,.0f} unidades, pero existen líneas de hasta {maximum:,.0f}. La regla de rango intercuartílico "
            f"marcó {outliers:,} líneas como atípicas. Son pedidos válidos de alto volumen, por lo que se conservan: solo se marcan y se usa "
            "una versión acotada y en logaritmo para que no dominen el entrenamiento.",
        ))

        # --- 5. Incompletas por región y categoría ---------------------------------------------
        if "region" in eligible:
            heat = eligible.pivot_table(index="region", columns="aux_categoria_linea", values="linea_incompleta", aggfunc="mean")
            counts = eligible.pivot_table(index="region", columns="aux_categoria_linea", values="linea_incompleta", aggfunc="size")
            heat = heat.where(counts >= 100)  # con menos de 100 líneas el porcentaje no es confiable
            fig, ax = plt.subplots(figsize=(8, 5.5))
            sns.heatmap(heat, annot=True, fmt=".0%", cmap="YlOrRd", cbar_kws={"label": "Líneas incompletas", "format": PercentFormatter(1.0)}, ax=ax, linewidths=0.5)
            ax.set_title("Porcentaje de líneas incompletas por región y categoría")
            ax.set_xlabel("Categoría de la línea")
            ax.set_ylabel("Región de la tienda")
            stacked = heat.stack()
            top, bottom = stacked.idxmax(), stacked.idxmin()
            created.append(save_figure(
                fig, figures_dir, "incompletas_region_categoria.png", "Porcentaje de líneas incompletas por región y categoría",
                f"El incumplimiento no es parejo: va de {pct(stacked.min())} ({bottom[0]}, {bottom[1]}) a {pct(stacked.max())} "
                f"({top[0]}, {top[1]}). La combinación de región y categoría separa mejor el riesgo que el canal solo, lo que justifica "
                "incluir la región y el historial regional del producto como variables del modelo.",
            ))

        if not opportunities.empty:
            # --- 6. Oportunidades por tipo ---------------------------------------------------------
            # Esta gráfica muestra cuántos casos existen por tipo de oportunidad.
            counts = opportunities["categoria_oportunidad"].value_counts().rename_axis("categoria").reset_index(name="casos")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(data=counts, x="casos", y="categoria", hue="categoria", legend=False, ax=ax, palette="viridis")
            for index, row in counts.iterrows():
                ax.text(row["casos"], index, f" {row['casos']:,}", va="center")
            ax.set_title("Casos identificados por tipo de oportunidad")
            ax.set_xlabel("Número de combinaciones tienda-producto")
            ax.set_ylabel("Tipo de señal")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
            by_type = counts.set_index("categoria")["casos"]
            created.append(save_figure(
                fig, figures_dir, "oportunidades_por_tipo.png", "Casos identificados por tipo de oportunidad",
                f"Predominan las combinaciones abastecidas sin venta registrada ({by_type.get('ABASTECIDO_SIN_CONSUMO', 0):,}), efecto esperado "
                "porque las ventas solo cubren una parte de las tiendas. Las señales accionables son las de venta sin abastecimiento "
                f"registrado ({by_type.get('VENTA_SIN_ABASTECIMIENTO_REGISTRADO', 0):,}) y no surtido con potencial "
                f"({by_type.get('NO_SURTIDO_CON_POTENCIAL', 0):,}); son candidatos a revisión, no pruebas de compra externa.",
            ))

        return created

    def plot_correlations(self, train: pd.DataFrame, numeric: list[str], target: str, figures_dir: str | Path) -> FigureRecord:
        """Mapa de calor de correlaciones entre las variables numéricas del modelo y la etiqueta."""
        apply_style()
        columns = [column for column in numeric if train[column].nunique() > 1] + [target]
        correlation = train[columns].astype(float).corr(method="spearman")
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(correlation, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.3, cbar_kws={"label": "Correlación de Spearman"})
        ax.set_title("Correlación entre variables del modelo y la línea incompleta")
        ax.set_xlabel("Variable")
        ax.set_ylabel("Variable")
        with_target = correlation[target].drop(target).sort_values(key=np.abs, ascending=False)
        top = ", ".join(f"{name} ({value:+.2f})" for name, value in with_target.head(3).items())
        return save_figure(
            fig, figures_dir, "correlacion_variables.png", "Correlación entre variables del modelo y la línea incompleta",
            f"Las variables más asociadas con una línea incompleta son las de historial: {top}. Las variables del propio pedido "
            "(cantidad, precio, calendario) tienen correlación cercana a cero. Ninguna relación individual es fuerte, lo que anticipa "
            "un modelo de capacidad predictiva moderada y explica por qué el historial es indispensable.",
        )

    def generate_plots(self, order_lines: pd.DataFrame, opportunities: pd.DataFrame, figures_dir: str | Path) -> list[Path]:
        """Compatibilidad con los scripts del Avance 2: devuelve solo las rutas."""
        return [record.path for record in self.generate_figures(order_lines, opportunities, figures_dir)]
