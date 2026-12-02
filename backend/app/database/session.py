from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _build_engine():
    db_url = str(settings.sqlalchemy_database_url)
    connect_args = {"connect_timeout": 5} if db_url.startswith("postgresql") else {}
    return create_engine(
        settings.sqlalchemy_database_url,
        echo=settings.DB_ECHO,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a managed SQLAlchemy database session."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_connection(db: Session) -> bool:
    """Verify database connectivity with a lightweight SELECT 1 query."""
    try:
        db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
