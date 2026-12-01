"""Database-only environment settings; no default connection or credentials."""
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SENTIMENT_", env_file=None, extra="ignore")
    database_url: SecretStr | None = None

    @field_validator("database_url")
    @classmethod
    def validate_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        try:
            url = make_url(value.get_secret_value())
            if url.drivername != "postgresql+psycopg" or not url.database:
                raise ValueError("invalid database URL")
        except Exception as exc:
            raise ValueError("DATABASE_URL must use postgresql+psycopg and specify a database") from exc
        return value
