import logging

from sqlalchemy.engine import Engine

# Ensure all ORM models are imported and registered with Base.metadata before create_all.
import app.models  # noqa: F401
from app.database.session import Base, engine

logger = logging.getLogger(__name__)


def init_db(target_engine: Engine | None = None) -> None:
    """Create all database tables defined on SQLAlchemy Base metadata."""
    db_engine = target_engine or engine
    Base.metadata.create_all(bind=db_engine)
    logger.info("Database tables initialized successfully.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_db()
