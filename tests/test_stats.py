"""Tests unitarios para las funciones numéricas de app/stats.py."""

import numpy as np

from app.stats import category_stats, price_zscores, price_zscores_python


def test_category_stats_valores_correctos() -> None:
    """category_stats calcula count/min/max/mean/std correctos por categoría."""
    prices = np.array([10.0, 20.0, 30.0, 100.0, 200.0], dtype=np.float64)
    type_ids = np.array([1, 1, 1, 2, 2], dtype=np.int64)

    ids, counts, mins, maxs, means, stds = category_stats(prices, type_ids)

    result = {ids[i]: (counts[i], mins[i], maxs[i], means[i], stds[i]) for i in range(len(ids))}

    assert result[1][0] == 3
    assert result[1][1] == 10.0
    assert result[1][2] == 30.0
    assert result[1][3] == 20.0
    assert np.isclose(result[1][4], np.std([10.0, 20.0, 30.0]))

    assert result[2][0] == 2
    assert result[2][1] == 100.0
    assert result[2][2] == 200.0
    assert result[2][3] == 150.0
    assert np.isclose(result[2][4], np.std([100.0, 200.0]))


def test_category_stats_categoria_unica() -> None:
    """Con una sola categoría, retorna un único grupo con todos los productos."""
    prices = np.array([5.0, 15.0], dtype=np.float64)
    type_ids = np.array([7, 7], dtype=np.int64)

    ids, counts, mins, maxs, means, stds = category_stats(prices, type_ids)

    assert len(ids) == 1
    assert counts[0] == 2
    assert mins[0] == 5.0
    assert maxs[0] == 15.0
    assert means[0] == 10.0


def test_price_zscores_referencia_categoria_propia() -> None:
    """El z-score de cada producto se calcula respecto a su propia categoría."""
    # Categoría 1: precios muy distintos entre sí -> std alta.
    # Categoría 2: precios idénticos -> std 0 -> z-score debe ser 0.0.
    prices = np.array([10.0, 20.0, 30.0, 50.0, 50.0], dtype=np.float64)
    type_ids = np.array([1, 1, 1, 2, 2], dtype=np.int64)

    zscores = price_zscores(prices, type_ids)

    assert np.isclose(zscores[1], 0.0)  # el producto con precio == media de su categoría
    assert zscores[3] == 0.0
    assert zscores[4] == 0.0


def test_price_zscores_coincide_con_calculo_manual() -> None:
    """price_zscores coincide con un cálculo de referencia hecho con numpy."""
    prices = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    type_ids = np.array([1, 1, 1, 1], dtype=np.int64)

    zscores = price_zscores(prices, type_ids)

    mean = prices.mean()
    std = prices.std()
    expected = (prices - mean) / std

    assert np.allclose(zscores, expected)


def test_price_zscores_python_coincide_con_version_numba() -> None:
    """La versión Python pura debe dar el mismo resultado que la versión @njit."""
    rng = np.random.default_rng(42)
    prices = rng.uniform(5, 500, size=50).astype(np.float64)
    type_ids = rng.integers(0, 4, size=50).astype(np.int64)

    zscores_numba = price_zscores(prices, type_ids)
    zscores_python = price_zscores_python(prices, type_ids)

    assert np.allclose(zscores_numba, zscores_python)
