from collections.abc import Generator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_llm_service
from app.core.config import Settings, get_settings
from app.database.connection import Base, get_db
from app.main import create_app
from app.services.llm_service import LLMService
from tests.fakes import make_llm


@pytest.fixture()
def db_engine() -> Generator[Engine, None, None]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture()
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    testing_session = sessionmaker(
        bind=db_engine, autoflush=False, expire_on_commit=False
    )
    session = testing_session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite://",
        cors_origins="http://testserver",
        api_key=None,
        llm_provider="openai_compatible",
        llm_base_url=None,
        llm_model=None,
        llm_api_key=None,
        llm_samples=1,
        few_shot_k=3,
        dataset_dir=str(tmp_path),
    )


@pytest.fixture()
def app(settings: Settings, db_session: Session) -> Generator[FastAPI, None, None]:
    application = create_app()

    def override_get_db():
        yield db_session

    application.dependency_overrides[get_db] = override_get_db
    application.dependency_overrides[get_settings] = lambda: settings
    yield application
    application.dependency_overrides.clear()


@pytest.fixture()
def client(app: FastAPI) -> TestClient:
    # Not used as a context manager on purpose: the lifespan (which would touch
    # the real database engine) is not executed in tests.
    return TestClient(app)


@pytest.fixture()
def llm() -> LLMService:
    return make_llm()


@pytest.fixture()
def llm_client(app: FastAPI, client: TestClient, llm: LLMService) -> TestClient:
    app.dependency_overrides[get_llm_service] = lambda: llm
    return client
