import os
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, scoped_session, sessionmaker

# Base class for SQLAlchemy ORM models
Base = declarative_base()

# Fetch connection string from environment (default to local SQLite file)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/interviews.db")

# Automatically create the data/ directory if using the default SQLite path
if DATABASE_URL.startswith("sqlite:///"):
    sqlite_filepath = DATABASE_URL.replace("sqlite:///", "")
    # Handle both absolute and relative paths
    sqlite_dir = os.path.dirname(sqlite_filepath)
    if sqlite_dir and not os.path.exists(sqlite_dir):
        os.makedirs(sqlite_dir, exist_ok=True)

# Create engine (enable check_same_thread=False specifically for SQLite + Streamlit multi-threading)
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite://") else {}
engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True  # Automatically checks connection health before executing queries
)

# Thread-safe session factory
SessionLocal = scoped_session(
    sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine
    )
)


from sqlalchemy import event
from sqlalchemy.engine import Engine


@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    """Ensure SQLite foreign key constraints are enforced on every connection."""
    if DATABASE_URL.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


@contextmanager
def get_db():
    """Context manager for obtaining a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        SessionLocal.remove()  # Cleans up the thread-local scoped session
