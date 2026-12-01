"""Connection and transaction lifecycle, created only when the database is used."""
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.database.settings import DatabaseSettings


class DatabaseUnavailable(Exception):
    """No usable database has been configured."""


class Database:
    def __init__(self, url: str):
        self.engine: Engine = create_engine(url, pool_pre_ping=True, hide_parameters=True, connect_args={"connect_timeout": 5})
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Commit on success; rollback and close on failure."""
        with self._session_factory.begin() as session:
            yield session

    def dispose(self) -> None:
        self.engine.dispose()


class DatabaseProvider:
    def __init__(self):
        self._lock = threading.Lock()
        self._database: Database | None = None

    def get(self) -> Database:
        with self._lock:
            if self._database is not None:
                return self._database
            try:
                settings = DatabaseSettings()
                if settings.database_url is None:
                    raise DatabaseUnavailable("Database is not configured")
                self._database = Database(settings.database_url.get_secret_value())
                return self._database
            except DatabaseUnavailable:
                raise
            except Exception as exc:
                raise DatabaseUnavailable("Database configuration is invalid") from exc

    def dispose(self) -> None:
        with self._lock:
            if self._database:
                self._database.dispose()
                self._database = None
