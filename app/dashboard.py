"""Dashboard interactivo de GameScout construido con Streamlit y Plotly.

Lee los productos ya scrapeados y persistidos en la base de datos SQLite
de la Aplicada 1 (``Product`` + ``ProductType``), permite filtrarlos de
forma interactiva y muestra visualizaciones y estadísticas por categoría
calculadas con las funciones aceleradas con Numba de :mod:`app.stats`.

Se ejecuta con ``streamlit run app/dashboard.py`` (o ``make dashboard``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time  # noqa: E402
from typing import List, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402
from sqlmodel import Session, select  # noqa: E402

from app.stats import category_stats, price_zscores, price_zscores_python  # noqa: E402
from gamescout.database import get_engine  # noqa: E402
from gamescout.models import Product, ProductType  # noqa: E402

ZSCORE_THRESHOLD_DEFAULT = 2.0


@st.cache_data
def load_products() -> pd.DataFrame:
    """Carga todos los productos junto con su tipo desde la base de datos.

    Usa la relación ``Product.type`` para traer también el nombre del
    ``ProductType`` en una sola consulta. El resultado se cachea con
    ``st.cache_data`` para no volver a golpear la base de datos en cada
    interacción del usuario con los filtros.

    Returns:
        DataFrame con columnas ``product_id``, ``title``, ``type_id``,
        ``type_name`` y ``price_eur``, uno por producto.
    """
    engine = get_engine()
    with Session(engine) as session:
        statement = select(Product, ProductType).join(
            ProductType, Product.type_id == ProductType.id, isouter=True
        )
        rows = session.exec(statement).all()

    records = []
    for product, product_type in rows:
        records.append(
            {
                "product_id": product.product_id,
                "title": product.title,
                "type_id": product.type_id if product.type_id is not None else -1,
                "type_name": product_type.name if product_type is not None else "Sin tipo",
                "price_eur": product.price_eur,
            }
        )
    return pd.DataFrame.from_records(records)


def apply_filters(
    df: pd.DataFrame,
    selected_types: List[str],
    price_range: Tuple[float, float],
    search_text: str,
) -> pd.DataFrame:
    """Aplica en cascada los tres filtros del sidebar sobre el catálogo.

    Args:
        df: DataFrame completo de productos (salida de :func:`load_products`).
        selected_types: Nombres de ``ProductType`` seleccionados en el
            multiselect. Lista vacía significa "todos los tipos".
        price_range: Tupla ``(precio_min, precio_max)`` en euros; se
            incluyen los productos dentro de ese rango, ambos extremos
            inclusive.
        search_text: Texto a buscar dentro del título, sin distinguir
            mayúsculas/minúsculas. String vacío significa "sin filtro".

    Returns:
        DataFrame filtrado, con las mismas columnas que ``df``.
    """
    filtered = df.copy()

    if selected_types:
        filtered = filtered[filtered["type_name"].isin(selected_types)]

    low, high = price_range
    filtered = filtered[(filtered["price_eur"] >= low) & (filtered["price_eur"] <= high)]

    if search_text:
        filtered = filtered[filtered["title"].str.contains(search_text, case=False, na=False)]

    return filtered


def render_sidebar_filters(df: pd.DataFrame) -> Tuple[List[str], Tuple[float, float], str]:
    """Dibuja los controles de filtro en el sidebar y retorna sus valores.

    Args:
        df: DataFrame completo de productos, usado para calcular las
            opciones del multiselect y los límites reales del slider de
            precio (nunca valores fijos hardcodeados).

    Returns:
        Tupla ``(selected_types, price_range, search_text)`` con los
        valores actuales de cada control.
    """
    st.sidebar.header("Filtros")

    all_types = sorted(df["type_name"].unique().tolist())
    selected_types = st.sidebar.multiselect(
        "Tipo de producto", options=all_types, default=[], help="Sin selección = todos los tipos"
    )

    min_price = float(df["price_eur"].min())
    max_price = float(df["price_eur"].max())
    price_range = st.sidebar.slider(
        "Rango de precio (€)",
        min_value=min_price,
        max_value=max_price,
        value=(min_price, max_price),
    )

    search_text = st.sidebar.text_input("Buscar por título", value="")

    return selected_types, price_range, search_text


def render_visualizations(filtered_df: pd.DataFrame) -> None:
    """Dibuja los tres gráficos Plotly obligatorios sobre los datos filtrados.

    Args:
        filtered_df: DataFrame ya filtrado por :func:`apply_filters`.

    Returns:
        None.
    """
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top 10 productos más caros")
        if filtered_df.empty:
            st.info("Sin datos para mostrar con el filtro actual.")
        else:
            top10 = filtered_df.sort_values("price_eur", ascending=False).head(10)
            fig_top10 = px.bar(
                top10.sort_values("price_eur"),
                x="price_eur",
                y="title",
                orientation="h",
                labels={"price_eur": "Precio (€)", "title": "Producto"},
            )
            st.plotly_chart(fig_top10, use_container_width=True)

    with col2:
        st.subheader("Distribución de precios")
        if filtered_df.empty:
            st.info("Sin datos para mostrar con el filtro actual.")
        else:
            fig_hist = px.histogram(
                filtered_df, x="price_eur", nbins=30, labels={"price_eur": "Precio (€)"}
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Precio promedio por tipo de producto")
    if filtered_df.empty:
        st.info("Sin datos para mostrar con el filtro actual.")
    else:
        avg_by_type = filtered_df.groupby("type_name", as_index=False)["price_eur"].mean()
        fig_avg = px.bar(
            avg_by_type,
            x="type_name",
            y="price_eur",
            labels={"type_name": "Tipo", "price_eur": "Precio promedio (€)"},
        )
        st.plotly_chart(fig_avg, use_container_width=True)


def render_table(filtered_df: pd.DataFrame) -> None:
    """Dibuja la tabla de productos filtrados con el precio formateado en €.

    Args:
        filtered_df: DataFrame ya filtrado por :func:`apply_filters`.

    Returns:
        None.
    """
    st.subheader("Productos filtrados")

    if filtered_df.empty:
        st.info("Sin productos que coincidan con el filtro actual.")
        return

    table_df = filtered_df[["product_id", "title", "type_name", "price_eur"]].copy()
    table_df["price_eur"] = table_df["price_eur"].map(lambda v: f"{v:,.2f} €")
    table_df = table_df.rename(
        columns={"title": "título", "type_name": "tipo", "price_eur": "precio"}
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)


def render_category_stats_section(filtered_df: pd.DataFrame) -> None:
    """Muestra la tabla resumen por categoría y la sección de outliers.

    Usa :func:`app.stats.category_stats` y :func:`app.stats.price_zscores`
    (ambas aceleradas con Numba) sobre los precios y tipos ya filtrados.

    Args:
        filtered_df: DataFrame ya filtrado por :func:`apply_filters`.

    Returns:
        None.
    """
    st.header("📊 Estadísticas por categoría")

    if filtered_df.empty:
        st.info("Sin datos suficientes para calcular estadísticas.")
        return

    prices_arr = filtered_df["price_eur"].to_numpy(dtype=np.float64)
    type_ids_arr = filtered_df["type_id"].to_numpy(dtype=np.int64)

    ids, counts, mins, maxs, means, stds = category_stats(prices_arr, type_ids_arr)
    id_to_name = dict(zip(filtered_df["type_id"], filtered_df["type_name"]))

    stats_df = pd.DataFrame(
        {
            "tipo": [id_to_name.get(type_id, "Desconocido") for type_id in ids],
            "cantidad": counts,
            "min (€)": np.round(mins, 2),
            "max (€)": np.round(maxs, 2),
            "promedio (€)": np.round(means, 2),
            "desv. estándar": np.round(stds, 2),
        }
    ).sort_values("cantidad", ascending=False)
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.subheader("🎯 Outliers / Ofertas")
    threshold = st.slider(
        "Umbral |z-score|", min_value=0.5, max_value=4.0, value=ZSCORE_THRESHOLD_DEFAULT, step=0.1
    )

    zscores = price_zscores(prices_arr, type_ids_arr)
    outliers_df = filtered_df.copy()
    outliers_df["z_score"] = zscores
    outliers_df = outliers_df[outliers_df["z_score"].abs() > threshold]

    if outliers_df.empty:
        st.info(f"Ningún producto supera |z-score| > {threshold:.1f} en el filtro actual.")
        return

    display_df = outliers_df[["product_id", "title", "type_name", "price_eur", "z_score"]].copy()
    display_df["price_eur"] = display_df["price_eur"].map(lambda v: f"{v:,.2f} €")
    display_df["z_score"] = display_df["z_score"].round(2)
    display_df = display_df.rename(
        columns={"title": "título", "type_name": "tipo", "price_eur": "precio"}
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def render_benchmark_section(df: pd.DataFrame) -> None:
    """Muestra el benchmark Python puro vs. Numba para ``price_zscores``.

    El benchmark corre sobre el catálogo completo (no el filtrado) para
    tener siempre un arreglo de tamaño estable y comparaciones consistentes
    entre ejecuciones. Antes de medir, se hace una llamada de "warm-up" a
    la función ``@njit`` para descartar el tiempo de compilación JIT de la
    primera ejecución, y así comparar tiempos de ejecución reales.

    Args:
        df: DataFrame completo de productos (sin filtrar).

    Returns:
        None.
    """
    st.header("⚡ Benchmark: Python puro vs. Numba")

    prices = df["price_eur"].to_numpy(dtype=np.float64)
    type_ids = df["type_id"].to_numpy(dtype=np.int64)

    _ = price_zscores(prices, type_ids)

    start = time.perf_counter()
    _ = price_zscores(prices, type_ids)
    numba_time = time.perf_counter() - start

    start = time.perf_counter()
    _ = price_zscores_python(prices, type_ids)
    python_time = time.perf_counter() - start

    col1, col2, col3 = st.columns(3)
    col1.metric("Python puro", f"{python_time * 1000:.3f} ms")
    col2.metric("Numba (@njit, compilado)", f"{numba_time * 1000:.3f} ms")
    speedup = python_time / numba_time if numba_time > 0 else float("inf")
    col3.metric("Speedup", f"{speedup:.1f}x")

    st.caption(
        "Se descarta la primera llamada a `price_zscores` (warm-up), ya que esa "
        "primera ejecución incluye el tiempo de compilación JIT de Numba y "
        "distorsionaría la comparación de tiempos de ejecución puros."
    )


def main() -> None:
    """Punto de entrada del dashboard: arma la página y orquesta las secciones.

    Returns:
        None.
    """
    st.set_page_config(page_title="GameScout Dashboard", page_icon="🎮", layout="wide")
    st.title("🎮 GameScout Dashboard")

    df = load_products()
    if df.empty:
        st.warning(
            "No hay productos en la base de datos. Corre `make run` primero "
            "(pipeline de la Aplicada 1) para poblar `data/gamescout.db`."
        )
        st.stop()

    selected_types, price_range, search_text = render_sidebar_filters(df)
    filtered_df = apply_filters(df, selected_types, price_range, search_text)

    st.caption(f"{len(filtered_df)} de {len(df)} productos según el filtro actual.")

    render_visualizations(filtered_df)
    render_table(filtered_df)
    render_category_stats_section(filtered_df)
    render_benchmark_section(df)


if __name__ == "__main__":
    main()
