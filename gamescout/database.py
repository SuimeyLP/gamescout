"""Configuración de la base de datos y utilidades de conexión de GameScout."""

from pathlib import Path

from sqlalchemy.engine import Engine
from sqlmodel import SQLModel, create_engine

DB_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "gamescout.db"
DATABASE_URL: str = f"sqlite:///{DB_PATH}"


def get_engine() -> Engine:
    """Crea el motor de conexión centralizado hacia la base SQLite de GameScout.

    Returns:
        Engine: Motor de SQLAlchemy/SQLModel apuntando a data/gamescout.db.
    """
    return create_engine(DATABASE_URL, echo=False)


def create_db_and_tables() -> None:
    """Crea las tablas ProductType y Product (y su relación) en SQLite.

    Importa los modelos justo antes de crear el esquema, para asegurar que
    ambas clases queden registradas en SQLModel.metadata antes del
    create_all().

    Returns:
        None
    """
    from gamescout.models import Product, ProductType  # noqa: F401

    engine = get_engine()
    SQLModel.metadata.create_all(engine)
