"""Scraper de GameScout.

Extrae el catálogo de videojuegos publicado en
https://sandbox.oxylabs.io/products usando Selenium en modo headless,
recorriendo la paginación real del sitio (``?page=N``).

Cada tarjeta de producto (``.product-card``) se parsea de forma
independiente: si una tarjeta falla (estructura inesperada, campo
faltante, precio no parseable, etc.) se registra una advertencia con
``logging`` y el scraper continúa con la siguiente, sin detener el
proceso completo.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

logger = logging.getLogger(__name__)

BASE_URL = "https://sandbox.oxylabs.io/products"

# Selectores centralizados: si el sitio cambia su estructura, solo hay
# que tocar estas constantes en vez de buscar el string en todo el archivo.
CARD_SELECTOR = ".product-card"
TITLE_SELECTOR = "h4"
CATEGORY_SELECTOR = ".category span"
PRICE_SELECTOR = ".price-wrapper"
PRODUCT_LINK_SELECTOR = "a[href*='/products/']"

# Patrón para extraer el product_id numérico desde el href, ej. "/products/42".
PRODUCT_ID_PATTERN = re.compile(r"/products/(\d+)")


@dataclass
class ScrapedProduct:
    """Datos crudos de un producto extraídos de una tarjeta del catálogo.

    Esta estructura es intencionalmente independiente de los modelos
    SQLModel (``Product``/``ProductType``) definidos en ``models.py``:
    el scraper no conoce la base de datos, solo entrega datos limpios.
    Es el ``ProductRepository`` (Punto 4) quien decide cómo persistirlos
    (crear/reusar el ``ProductType`` y armar el ``Product``).

    Attributes:
        product_id: Identificador numérico del producto, tomado de la URL.
        title: Título del producto tal como aparece en la tarjeta.
        type_name: Nombre del tipo/categoría, tal como aparece en la tarjeta.
        price_eur: Precio en euros, ya convertido a número.
        scraped_at: Momento (UTC) en que se extrajo el dato.
    """

    product_id: int
    title: str
    type_name: str
    price_eur: float
    scraped_at: datetime


class GameScoutScraper:
    """Scraper Selenium para el catálogo de GameScout.

    Se usa como context manager para garantizar que el ``WebDriver`` se
    cierre incluso si ocurre un error durante el scraping:

    Example:
        with GameScoutScraper() as scraper:
            productos = scraper.scrape_all(n_pages=5)
    """

    def __init__(
        self,
        base_url: str = BASE_URL,
        headless: bool = True,
        wait_timeout: int = 10,
    ) -> None:
        """Inicializa el scraper y arranca el WebDriver de Chrome.

        Args:
            base_url: URL base del catálogo, sin query string de página.
            headless: Si es True, Chrome corre en modo headless.
            wait_timeout: Segundos máximos de espera explícita (WebDriverWait).

        Returns:
            None.
        """
        self.base_url = base_url
        self.wait_timeout = wait_timeout
        self.driver = self._build_driver(headless=headless)
        self.wait = WebDriverWait(self.driver, self.wait_timeout)

    @staticmethod
    def _build_driver(headless: bool) -> webdriver.Chrome:
        """Configura y crea la instancia de Chrome WebDriver.

        Args:
            headless: Si es True, agrega la opción headless moderna.

        Returns:
            Instancia de ``webdriver.Chrome`` lista para usar.
        """
        options = Options()
        if headless:
            options.add_argument("--headless=new")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("--no-sandbox")
        return webdriver.Chrome(options=options)

    def close(self) -> None:
        """Cierra el WebDriver.

        Returns:
            None.
        """
        self.driver.quit()

    def __enter__(self) -> "GameScoutScraper":
        """Permite usar la clase como context manager.

        Returns:
            La propia instancia del scraper.
        """
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Cierra el WebDriver al salir del bloque ``with``.

        Returns:
            None.
        """
        self.close()

    def _wait_for_grid(self) -> None:
        """Espera a que la grilla de productos esté cargada en el DOM.

        Usa una espera explícita (WebDriverWait) en vez de time.sleep(),
        esperando la presencia de al menos una tarjeta de producto.

        Raises:
            TimeoutException: Si la grilla no carga dentro del timeout.

        Returns:
            None.
        """
        self.wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, CARD_SELECTOR)))

    def _parse_card(self, card: WebElement) -> Optional[ScrapedProduct]:
        """Extrae los datos de una tarjeta de producto individual.

        Si falta algún campo esperado o el precio no se puede convertir
        a número, la tarjeta se descarta (se retorna None) en vez de
        propagar la excepción, para no detener el scraping completo.

        Args:
            card: Elemento WebElement correspondiente a ``.product-card``.

        Returns:
            Un ScrapedProduct con los datos limpios, o None si la
            tarjeta no pudo parsearse correctamente.
        """
        try:
            link = card.find_element(By.CSS_SELECTOR, PRODUCT_LINK_SELECTOR)
            match = PRODUCT_ID_PATTERN.search(link.get_attribute("href") or "")
            if match is None:
                raise ValueError("no se encontró product_id en el href")
            product_id = int(match.group(1))

            title = card.find_element(By.CSS_SELECTOR, TITLE_SELECTOR).text.strip()
            if not title:
                raise ValueError("título vacío")

            category_spans = card.find_elements(By.CSS_SELECTOR, CATEGORY_SELECTOR)
            type_name = ", ".join(span.text.strip() for span in category_spans if span.text.strip())
            if not type_name:
                raise ValueError("categoría vacía")

            price_text = card.find_element(By.CSS_SELECTOR, PRICE_SELECTOR).text
            price_eur = self._clean_price(price_text)

            return ScrapedProduct(
                product_id=product_id,
                title=title,
                type_name=type_name,
                price_eur=price_eur,
                scraped_at=datetime.now(timezone.utc),
            )
        except (NoSuchElementException, ValueError) as exc:
            logger.warning("Se omitió una tarjeta por error de parseo: %s", exc)
            return None

    @staticmethod
    def _clean_price(price_text: str) -> float:
        """Convierte un precio con formato "91,99 €" a float (91.99).

        Args:
            price_text: Texto crudo del precio tal como aparece en la tarjeta.

        Returns:
            El precio como número float, en euros.

        Raises:
            ValueError: Si el texto no contiene un número reconocible.
        """
        cleaned = price_text.replace("€", "").strip()
        cleaned = cleaned.replace(".", "").replace(",", ".")
        return float(cleaned)

    def scrape_page(self, page_number: int) -> List[ScrapedProduct]:
        """Extrae todos los productos de una página del catálogo.

        Args:
            page_number: Número de página a scrapear (1-indexado).

        Returns:
            Lista de ScrapedProduct extraídos de esa página. Las tarjetas
            que fallan se omiten y no aparecen en la lista.
        """
        url = f"{self.base_url}?page={page_number}"
        self.driver.get(url)

        try:
            self._wait_for_grid()
        except TimeoutException:
            logger.warning("La grilla de productos no cargó a tiempo en la página %d", page_number)
            return []

        cards = self.driver.find_elements(By.CSS_SELECTOR, CARD_SELECTOR)
        products: List[ScrapedProduct] = []
        for card in cards:
            product = self._parse_card(card)
            if product is not None:
                products.append(product)
        return products

    def scrape_all(self, n_pages: int) -> List[ScrapedProduct]:
        """Recorre varias páginas del catálogo y extrae todos los productos.

        Args:
            n_pages: Cantidad de páginas a recorrer, comenzando desde la 1.

        Returns:
            Lista combinada de ScrapedProduct de todas las páginas.
        """
        all_products: List[ScrapedProduct] = []
        for page_number in range(1, n_pages + 1):
            logger.info("Scrapeando página %d/%d", page_number, n_pages)
            all_products.extend(self.scrape_page(page_number))
        return all_products
