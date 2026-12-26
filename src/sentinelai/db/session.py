"""SQLAlchemy engine and session lifecycle management (PostgreSQL / SQLite)."""

from __future__ import annotations

import os
from collections.abc import Generator

import bcrypt
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from sentinelai.config import Settings, get_settings
from sentinelai.db.models import Base, UserDB


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


class DatabaseManager:
    """Manages SQLAlchemy engine, sessions, schema initialization, and health checks."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(
            database_url,
            connect_args=connect_args,
            pool_pre_ping=True,
            future=True,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def init_schema(self, seed_demo_users: bool = False) -> None:
        Base.metadata.create_all(bind=self.engine)
        if seed_demo_users:
            self._seed_default_users()

    def _seed_default_users(self) -> None:
        """Seed local demo RBAC accounts if table is empty (passwords env-configurable)."""
        defaults = [
            (
                "admin",
                "admin@sentinelai.local",
                os.getenv("SENTINEL_DEMO_ADMIN_PASSWORD", "SentinelAdmin!2026"),
                "admin",
            ),
            (
                "sre",
                "sre@sentinelai.local",
                os.getenv("SENTINEL_DEMO_SRE_PASSWORD", "SentinelSRE!2026"),
                "sre",
            ),
            (
                "viewer",
                "viewer@sentinelai.local",
                os.getenv("SENTINEL_DEMO_VIEWER_PASSWORD", "SentinelViewer!2026"),
                "viewer",
            ),
        ]
        with self.SessionLocal() as db:
            for username, email, raw_pw, role in defaults:
                existing = db.execute(select(UserDB).where(UserDB.username == username)).scalar_one_or_none()
                if existing is None:
                    db.add(
                        UserDB(
                            username=username,
                            email=email,
                            password_hash=hash_password(raw_pw),
                            role=role,
                            is_active=True,
                        )
                    )
            db.commit()

    def check_health(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def get_session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def dispose(self) -> None:
        self.engine.dispose()


_DB_MANAGER_CACHE: dict[str, DatabaseManager] = {}


def get_db_manager(settings: Settings | None = None) -> DatabaseManager:
    cfg = settings or get_settings()
    cfg.ensure_directories()
    url = cfg.database_url
    if url not in _DB_MANAGER_CACHE:
        mgr = DatabaseManager(url)
        mgr.init_schema(seed_demo_users=cfg.seed_demo_users)
        _DB_MANAGER_CACHE[url] = mgr
    return _DB_MANAGER_CACHE[url]
