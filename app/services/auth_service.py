import logging

import bcrypt
import streamlit as st

from app.database.connection import get_db
from app.repository.user_repository import UserRepository

logger = logging.getLogger(__name__)

MAX_BCRYPT_PASSWORD_BYTES = 72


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
        with get_db() as db:
            repo = UserRepository(db)
            user = repo.get_user_by_email(normalized_email)
            if user and AuthService.verify_password(password, user.password_hash):
                AuthService.clear_session_state()
                st.session_state.user_id = user.id
                st.session_state.user_email = user.email
                st.session_state.logged_in = True
                return True
            return False

    @staticmethod
    def register(email: str, password: str) -> tuple[bool, str]:
        if not isinstance(email, str) or not isinstance(password, str):
            return False, "Please fill in all fields."
        normalized_email = AuthService._normalize_email(email)
        if not normalized_email or not password:
            return False, "Please fill in all fields."
        if len(password.encode("utf-8")) > MAX_BCRYPT_PASSWORD_BYTES:
            return (
                False,
                f"Password must not exceed {MAX_BCRYPT_PASSWORD_BYTES} bytes (UTF-8 encoded).",
            )
        with get_db() as db:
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

    @staticmethod
    def logout() -> None:
        AuthService.clear_session_state()

    @staticmethod
    def require_auth() -> None:
        if not st.session_state.get("logged_in", False):
            st.warning("Please log in to access this page.")
            st.stop()
