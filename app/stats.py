"""Cálculos numéricos sobre precios del catálogo, acelerados con Numba.

Este módulo NO conoce la base de datos ni SQLModel: todas las funciones
públicas reciben y retornan exclusivamente ``numpy.ndarray`` (nunca
DataFrames ni listas de Python), de modo que puedan importarse y testearse
de forma completamente independiente del dashboard.

Las funciones decoradas con ``@numba.njit`` recorren los arreglos "a mano"
(con ciclos ``for`` explícitos) en vez de usar ``pandas.groupby`` o
vectorización NumPy de alto nivel, tal como exige el enunciado. Esto permite
que Numba compile el cuerpo de la función a código máquina y lo acelere de
forma real.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def category_stats(
    prices: np.ndarray, type_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula estadísticas de precio por categoría, recorriendo los arreglos a mano.

    Recorre ``prices`` y ``type_ids`` en un solo ciclo, acumulando cantidad,
    suma, suma de cuadrados, mínimo y máximo por cada ``type_id`` distinto
    encontrado. No usa ``pandas.groupby`` ni ``np.unique``/vectorización de
    alto nivel: la identificación de categorías también se hace a mano.

    Args:
        prices: Arreglo 1D de precios (``float64``), un valor por producto.
        type_ids: Arreglo 1D de identificadores de categoría (``int64``),
            de igual largo que ``prices``. ``type_ids[i]`` es la categoría
            del producto con precio ``prices[i]``.

    Returns:
        Tupla ``(type_ids_unicos, counts, mins, maxs, means, stds)`` donde
        cada arreglo tiene un valor por cada categoría distinta presente en
        ``type_ids``, en el orden en que fueron encontradas por primera vez:

        - ``type_ids_unicos``: identificador de cada categoría.
        - ``counts``: cantidad de productos en esa categoría.
        - ``mins``: precio mínimo de la categoría.
        - ``maxs``: precio máximo de la categoría.
        - ``means``: precio promedio de la categoría.
        - ``stds``: desviación estándar (poblacional) de la categoría.
    """
    n = prices.shape[0]

    unique_ids = np.empty(n, dtype=type_ids.dtype)
    counts = np.zeros(n, dtype=np.int64)
    sums = np.zeros(n, dtype=np.float64)
    sums_sq = np.zeros(n, dtype=np.float64)
    mins = np.full(n, np.inf, dtype=np.float64)
    maxs = np.full(n, -np.inf, dtype=np.float64)
    num_categories = 0

    for i in range(n):
        tid = type_ids[i]
        price = prices[i]

        idx = -1
        for j in range(num_categories):
            if unique_ids[j] == tid:
                idx = j
                break

        if idx == -1:
            idx = num_categories
            unique_ids[idx] = tid
            num_categories += 1

        counts[idx] += 1
        sums[idx] += price
        sums_sq[idx] += price * price
        if price < mins[idx]:
            mins[idx] = price
        if price > maxs[idx]:
            maxs[idx] = price

    out_ids = unique_ids[:num_categories]
    out_counts = counts[:num_categories]
    out_mins = mins[:num_categories]
    out_maxs = maxs[:num_categories]
    out_means = np.empty(num_categories, dtype=np.float64)
    out_stds = np.empty(num_categories, dtype=np.float64)

    for j in range(num_categories):
        count = counts[j]
        mean = sums[j] / count
        out_means[j] = mean

        variance = sums_sq[j] / count - mean * mean
        if variance < 0.0:
            variance = 0.0
        out_stds[j] = np.sqrt(variance)

    return out_ids, out_counts, out_mins, out_maxs, out_means, out_stds


@njit(cache=True)
def price_zscores(prices: np.ndarray, type_ids: np.ndarray) -> np.ndarray:
    """Calcula el z-score de cada producto respecto a su propia categoría.

    Para cada producto ``i``, el z-score se calcula como
    ``(prices[i] - media_categoria) / std_categoria``, usando la media y
    desviación estándar de la categoría a la que pertenece ese producto
    (``type_ids[i]``), no del catálogo completo. Internamente reutiliza
    :func:`category_stats` para obtener esas medias/desviaciones y luego
    recorre los productos a mano para asignar el z-score correspondiente.

    Args:
        prices: Arreglo 1D de precios (``float64``), un valor por producto.
        type_ids: Arreglo 1D de identificadores de categoría (``int64``),
            de igual largo que ``prices``.

    Returns:
        Arreglo 1D (``float64``) de igual largo que ``prices``, con el
        z-score de cada producto respecto a su categoría. Si la categoría
        tiene desviación estándar 0 (todos los precios iguales), el
        z-score de sus productos se define como 0.0.
    """
    unique_ids, _counts, _mins, _maxs, means, stds = category_stats(prices, type_ids)

    n = prices.shape[0]
    zscores = np.empty(n, dtype=np.float64)

    for i in range(n):
        tid = type_ids[i]

        idx = -1
        for j in range(unique_ids.shape[0]):
            if unique_ids[j] == tid:
                idx = j
                break

        std = stds[idx]
        if std == 0.0:
            zscores[i] = 0.0
        else:
            zscores[i] = (prices[i] - means[idx]) / std

    return zscores


def price_zscores_python(prices: np.ndarray, type_ids: np.ndarray) -> np.ndarray:
    """Versión en Python puro (sin ``@njit``) de :func:`price_zscores`.

    Implementa exactamente la misma lógica, recorriendo los arreglos a
    mano con ciclos ``for`` de Python. Existe únicamente para poder medir,
    en el dashboard, cuánto acelera Numba el cálculo respecto al mismo
    código corriendo en el intérprete de Python puro.

    Args:
        prices: Arreglo 1D de precios (``float64``), un valor por producto.
        type_ids: Arreglo 1D de identificadores de categoría (``int64``),
            de igual largo que ``prices``.

    Returns:
        Arreglo 1D (``float64``) de igual largo que ``prices``, con el
        z-score de cada producto respecto a su categoría, calculado de
        forma idéntica a :func:`price_zscores` pero sin compilación JIT.
    """
    n = prices.shape[0]

    unique_ids: list[int] = []
    sums: list[float] = []
    sums_sq: list[float] = []
    counts: list[int] = []

    for i in range(n):
        tid = type_ids[i]
        price = prices[i]

        idx = -1
        for j in range(len(unique_ids)):
            if unique_ids[j] == tid:
                idx = j
                break

        if idx == -1:
            unique_ids.append(tid)
            sums.append(0.0)
            sums_sq.append(0.0)
            counts.append(0)
            idx = len(unique_ids) - 1

        counts[idx] += 1
        sums[idx] += price
        sums_sq[idx] += price * price

    means = [sums[j] / counts[j] for j in range(len(unique_ids))]
    stds = []
    for j in range(len(unique_ids)):
        variance = sums_sq[j] / counts[j] - means[j] * means[j]
        if variance < 0.0:
            variance = 0.0
        stds.append(variance**0.5)

    zscores = np.empty(n, dtype=np.float64)
    for i in range(n):
        tid = type_ids[i]
        idx = unique_ids.index(tid)
        std = stds[idx]
        if std == 0.0:
            zscores[i] = 0.0
        else:
            zscores[i] = (prices[i] - means[idx]) / std

    return zscores
