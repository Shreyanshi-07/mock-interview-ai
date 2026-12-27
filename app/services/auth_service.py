import logging
import re

import bcrypt
import streamlit as st
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.database.connection import get_db
from app.repository.user_repository import UserRepository

logger = logging.getLogger(__name__)

MIN_PASSWORD_LENGTH = 8
MAX_BCRYPT_PASSWORD_BYTES = 72
MAX_EMAIL_LENGTH = 100
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthService:

    @staticmethod
    def clear_session_state() -> None:
        """Clear all user-specific and cached session data from Streamlit session state."""
        for key in list(st.session_state.keys()):
            del st.session_state[key]

    @staticmethod
    def _normalize_email(email: str) -> str:
        return email.strip().lower()

    @staticmethod
    def _is_valid_email(email: str) -> bool:
        return bool(email) and len(email) <= MAX_EMAIL_LENGTH and bool(_EMAIL_RE.match(email))

    @staticmethod
    def has_valid_session() -> bool:
        """Return True only when all required authenticated session fields are valid."""
        if st.session_state.get("logged_in") is not True:
            return False
        user_id = st.session_state.get("user_id")
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            return False
        user_email = st.session_state.get("user_email")
        return isinstance(user_email, str) and bool(user_email.strip())

    @staticmethod
    def clear_invalid_auth_state() -> None:
        """Clear session state if auth keys are present but do not form a valid session."""
        if (
            not AuthService.has_valid_session()
            and any(k in st.session_state for k in ("logged_in", "user_id", "user_email"))
        ):
            AuthService.clear_session_state()

    @staticmethod
    def hash_password(password: str) -> str:
        if not isinstance(password, str):
            raise ValueError("Password must be a string.")
        password_bytes = password.encode("utf-8")
        if len(password_bytes) > MAX_BCRYPT_PASSWORD_BYTES:
            raise ValueError(
                f"Password must not exceed {MAX_BCRYPT_PASSWORD_BYTES} UTF-8 bytes."
            )
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password_bytes, salt)
        return hashed.decode("utf-8")

    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        if (
            not isinstance(plain_password, str)
            or not isinstance(hashed_password, str)
            or not hashed_password
        ):
            return False
        password_bytes = plain_password.encode("utf-8")
        if len(password_bytes) > MAX_BCRYPT_PASSWORD_BYTES:
            return False
        try:
            return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
        except (ValueError, TypeError):
            logger.warning("Stored password hash verification failed due to malformed hash.")
            return False

    @staticmethod
    def login(email: str, password: str) -> bool:
        if not isinstance(email, str) or not isinstance(password, str):
            return False
        normalized_email = AuthService._normalize_email(email)
        if not normalized_email or not password:
            return False
        try:
            with get_db() as db:
                try:
                    repo = UserRepository(db)
                    user = repo.get_user_by_email(normalized_email)
                    if user and AuthService.verify_password(password, user.password_hash):
                        AuthService.clear_session_state()
                        st.session_state.user_id = user.id
                        st.session_state.user_email = user.email
                        st.session_state.logged_in = True
                        return True
                    return False
                except SQLAlchemyError:
                    db.rollback()
                    raise
        except SQLAlchemyError:
            logger.exception("Database error during login.")
            return False

    @staticmethod
    def register(email: str, password: str) -> tuple[bool, str]:
        if not isinstance(email, str) or not isinstance(password, str):
            return False, "Please fill in all fields."
        normalized_email = AuthService._normalize_email(email)
        if not normalized_email or not password:
            return False, "Please fill in all fields."
        if not AuthService._is_valid_email(normalized_email):
            return False, "Please enter a valid email address."
        if len(password) < MIN_PASSWORD_LENGTH:
            return (
                False,
                f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.",
            )
        if len(password.encode("utf-8")) > MAX_BCRYPT_PASSWORD_BYTES:
            return (
                False,
                f"Password must not exceed {MAX_BCRYPT_PASSWORD_BYTES} bytes (UTF-8 encoded).",
            )
        try:
            with get_db() as db:
                try:
                    repo = UserRepository(db)
                    if repo.get_user_by_email(normalized_email):
                        return False, "Email already exists."

                    hashed = AuthService.hash_password(password)
                    user = repo.create_user(normalized_email, hashed)

                    AuthService.clear_session_state()
                    st.session_state.user_id = user.id
                    st.session_state.user_email = user.email
                    st.session_state.logged_in = True
                    return True, "Registration successful."
                except IntegrityError:
                    db.rollback()
                    logger.warning("Registration rejected due to duplicate email integrity constraint.")
                    return False, "Email already exists."
                except SQLAlchemyError:
                    db.rollback()
                    raise
        except SQLAlchemyError:
            logger.exception("Database error during registration.")
            return False, "Unable to complete registration right now. Please try again later."

    @staticmethod
    def logout() -> None:
        AuthService.clear_session_state()

    @staticmethod
    def require_auth() -> None:
        if not AuthService.has_valid_session():
            AuthService.clear_invalid_auth_state()
            st.warning("Please log in to access this page.")
            st.stop()
