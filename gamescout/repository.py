"""Repositorio de acceso a datos para GameScout.

Encapsula las operaciones de persistencia sobre los modelos ``Product``
y ``ProductType``, evitando duplicados y usando el motor centralizado
de ``database.get_engine()``.
"""

from __future__ import annotations

from typing import List, Sequence

from sqlmodel import Session, select

from gamescout.database import get_engine
from gamescout.models import Product, ProductType
from gamescout.scraper import ScrapedProduct


class ProductRepository:
    """Repositorio para leer y escribir productos y tipos en SQLite."""

    def __init__(self) -> None:
        """Inicializa el repositorio y obtiene el engine centralizado.

        Returns:
            None.
        """
        self.engine = get_engine()

    def get_or_create_type(self, name: str) -> ProductType:
        """Busca un ProductType por nombre o lo crea si no existe.

        Args:
            name: Nombre del tipo/categoría (ej. "Action", "RPG").

        Returns:
            La instancia de ProductType, ya persistida, correspondiente
            al nombre dado.
        """
        with Session(self.engine) as session:
            return self._get_or_create_type_in_session(session, name)

    @staticmethod
    def _get_or_create_type_in_session(session: Session, name: str) -> ProductType:
        """Busca o crea un ProductType reusando una sesión ya abierta.

        Pensado para ser llamado dentro de una transacción más grande
        (ej. ``upsert_products``), evitando abrir una sesión nueva por
        cada producto del lote.

        Args:
            session: Sesión de SQLModel ya abierta y activa.
            name: Nombre del tipo/categoría a buscar o crear.

        Returns:
            La instancia de ProductType persistida.
        """
        statement = select(ProductType).where(ProductType.name == name)
        existing = session.exec(statement).first()
        if existing is not None:
            return existing

        product_type = ProductType(name=name)
        session.add(product_type)
        session.flush()  # asigna el id sin cerrar la transacción
        return product_type

    def upsert_products(self, products: Sequence[ScrapedProduct]) -> None:
        """Inserta o actualiza una lista de productos scrapeados.

        Para cada producto, resuelve (o crea) su ``ProductType`` y
        busca si ya existe un ``Product`` con el mismo ``product_id``:
        si existe, lo actualiza; si no, lo crea. Todo el lote se
        procesa en una única transacción.

        Args:
            products: Secuencia de ScrapedProduct a persistir.

        Returns:
            None.
        """
        with Session(self.engine) as session:
            for scraped in products:
                product_type = self._get_or_create_type_in_session(session, scraped.type_name)

                statement = select(Product).where(Product.product_id == scraped.product_id)
                existing = session.exec(statement).first()

                if existing is not None:
                    existing.title = scraped.title
                    existing.price_eur = scraped.price_eur
                    existing.scraped_at = scraped.scraped_at
                    existing.type_id = product_type.id
                    session.add(existing)
                else:
                    new_product = Product(
                        product_id=scraped.product_id,
                        title=scraped.title,
                        price_eur=scraped.price_eur,
                        scraped_at=scraped.scraped_at,
                        type_id=product_type.id,
                    )
                    session.add(new_product)

            session.commit()

    def get_top_n(self, n: int) -> List[Product]:
        """Retorna los N productos más caros, incluyendo su tipo.

        El nombre del tipo se accede vía la relación ``product.type``
        (no mediante un JOIN con SQL crudo).

        Args:
            n: Cantidad de productos a retornar.

        Returns:
            Lista de los N Product con mayor price_eur, ordenados de
            mayor a menor precio. Cada Product trae su ``type`` ya
            cargado para poder acceder a ``product.type.name`` sin
            necesidad de una sesión abierta adicional.
        """
        with Session(self.engine) as session:
            statement = select(Product).order_by(Product.price_eur.desc()).limit(n)
            results = session.exec(statement).all()
            for product in results:
                _ = product.type.name  # fuerza la carga de la relación
            return list(results)

    def get_products_by_type(self, type_name: str) -> List[Product]:
        """Retorna todos los productos que pertenecen a un tipo dado.

        Args:
            type_name: Nombre del ProductType a filtrar (ej. "RPG").

        Returns:
            Lista de Product cuyo tipo coincide con type_name. Lista
            vacía si el tipo no existe o no tiene productos asociados.
        """
        with Session(self.engine) as session:
            statement = select(ProductType).where(ProductType.name == type_name)
            product_type = session.exec(statement).first()
            if product_type is None:
                return []
            products = list(product_type.products)
            for product in products:
                _ = product.title  # fuerza carga dentro de la sesión
            return products
