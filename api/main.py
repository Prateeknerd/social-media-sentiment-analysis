"""FastAPI application entry point; models load lazily on first use."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import Settings
from api.model_manager import ModelManager
from api.public_security import PublicRequestGuard
from api.routes.database import router as database_router
from api.routes.models import router as models_router
from api.routes.predictions import router as predictions_router
from src.database.connection import DatabaseProvider


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    app.state.database.dispose()


def create_app(settings: Settings | None = None, manager: ModelManager | None = None,
               database_provider: DatabaseProvider | None = None) -> FastAPI:
    config = settings or Settings.from_environment()
    app = FastAPI(title="Social Media Sentiment Analysis API", version="0.1.0",
        description="Classify text with frozen sentiment models. Scores are not calibrated confidence.",
        lifespan=lifespan)
    app.state.settings = config
    app.state.manager = manager if manager is not None else ModelManager(config)
    app.state.database = database_provider if database_provider is not None else DatabaseProvider()
    app.include_router(models_router)
    app.include_router(predictions_router)
    if os.getenv("SENTIMENT_PUBLIC_MODE") == "1":
        app.add_middleware(PublicRequestGuard)
    else:
        app.include_router(database_router)
    return app


app = create_app()
