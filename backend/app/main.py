import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api.router import api_router
from app.core.config import settings
from app.database.init_db import init_db

logger = logging.getLogger(__name__)


def create_application(*, init_database_on_startup: bool = True) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def app_lifespan(_: FastAPI):
        if init_database_on_startup:
            try:
                init_db()
            except SQLAlchemyError as exc:
                logger.warning("Database initialization skipped at startup: %s", exc)
        yield

    app = FastAPI(
        title=settings.APP_NAME,
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=app_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(SQLAlchemyError)
    async def sqlalchemy_exception_handler(_: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.error("Unhandled database error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "A database error occurred while processing the request."},
        )

    app.include_router(api_router, prefix=settings.API_V1_PREFIX)
    return app


app = create_application()
