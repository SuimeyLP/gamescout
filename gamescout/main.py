"""Punto de entrada de GameScout.

Orquesta el pipeline completo: crea las tablas si no existen, scrapea
el catálogo de GameScout con Selenium y persiste los productos en la
base de datos SQLite mediante el ProductRepository.
"""

from __future__ import annotations

import logging

from gamescout.database import create_db_and_tables
from gamescout.repository import ProductRepository
from gamescout.scraper import GameScoutScraper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

N_PAGES: int = 5


def main() -> None:
    """Ejecuta el pipeline completo de GameScout.

    Crea las tablas de la base de datos si no existen, scrapea las
    primeras ``N_PAGES`` páginas del catálogo y persiste los productos
    obtenidos mediante ``ProductRepository.upsert_products``.

    Returns:
        None.
    """
    logger.info("Creando tablas si no existen...")
    create_db_and_tables()

    logger.info("Iniciando scraping de %d páginas...", N_PAGES)
    with GameScoutScraper() as scraper:
        products = scraper.scrape_all(n_pages=N_PAGES)

    logger.info("Se obtuvieron %d productos. Persistiendo...", len(products))
    repository = ProductRepository()
    repository.upsert_products(products)

    logger.info("Listo. Top 5 productos más caros:")
    for product in repository.get_top_n(5):
        logger.info("  %s (%s) - %.2f EUR", product.title, product.type.name, product.price_eur)


if __name__ == "__main__":
    main()
