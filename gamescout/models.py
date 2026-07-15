"""Modelos de datos de GameScout.

Define las tablas ProductType y Product usando SQLModel, con una relación
uno-a-muchos navegable en ambos sentidos (ProductType <-> Product).
"""

from datetime import datetime
from typing import List, Optional

from pydantic import field_validator
from sqlmodel import Field, Relationship, SQLModel


class ProductType(SQLModel, table=True):
    """Categoría o tipo de producto (ej. "Action", "RPG", "Nintendo Switch").

    Attributes:
        id: Identificador interno autoincremental.
        name: Nombre del tipo, único en la tabla.
        products: Lista de productos asociados a este tipo (relación inversa).
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(unique=True, index=True, min_length=1)

    products: List["Product"] = Relationship(back_populates="type")

    @field_validator("name")
    @classmethod
    def name_no_vacio(cls, value: str) -> str:
        """Valida que el nombre del tipo no sea una cadena vacía o solo espacios.

        Args:
            value: Nombre recibido para el campo `name`.

        Returns:
            El nombre validado, sin espacios al inicio ni al final.

        Raises:
            ValueError: Si el nombre queda vacío tras remover espacios.
        """
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El nombre de ProductType no puede estar vacío.")
        return cleaned


class Product(SQLModel, table=True):
    """Producto extraído del catálogo de GameScout.

    Attributes:
        id: Identificador interno autoincremental.
        product_id: ID del producto según la URL del sitio origen
            (ej. /products/1 -> 1).
        title: Título del producto, no vacío.
        price_eur: Precio en euros, almacenado como número (nunca string).
        scraped_at: Fecha y hora en que se extrajo el producto.
        type_id: Llave foránea hacia ProductType.id.
        type: Instancia de ProductType asociada (relación inversa).
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    product_id: int = Field(unique=True, ge=1)
    title: str = Field(min_length=1)
    price_eur: float = Field(ge=0)
    scraped_at: datetime = Field(default_factory=datetime.utcnow)
    type_id: int = Field(foreign_key="producttype.id")

    type: Optional[ProductType] = Relationship(back_populates="products")

    @field_validator("title")
    @classmethod
    def title_no_vacio(cls, value: str) -> str:
        """Valida que el título no sea una cadena vacía o solo espacios.

        Args:
            value: Título recibido para el campo `title`.

        Returns:
            El título validado, sin espacios al inicio ni al final.

        Raises:
            ValueError: Si el título queda vacío tras remover espacios.
        """
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El título del producto no puede estar vacío.")
        return cleaned
