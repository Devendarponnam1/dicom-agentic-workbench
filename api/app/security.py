from __future__ import annotations

import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import HTTPException, Request, status
from sqlalchemy.orm import Session

from app.database import User, get_data_dir


TOKEN_COOKIE = "workbench_token"
TOKEN_ISSUER = "dicom-agentic-workbench"
TOKEN_LIFETIME_HOURS = 12
password_hasher = PasswordHasher()


def _secret_key() -> str:
    if key := os.getenv("APP_SECRET_KEY", "").strip():
        if len(key) < 32:
            raise RuntimeError("APP_SECRET_KEY must contain at least 32 characters.")
        return key

    secret_path = get_data_dir() / "app-secret.key"
    try:
        return secret_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        key = secrets.token_urlsafe(48)
        try:
            with secret_path.open("x", encoding="utf-8") as secret_file:
                secret_file.write(key)
        except FileExistsError:
            return secret_path.read_text(encoding="utf-8").strip()
        return key


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def create_token(user_id: str) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": user_id,
            "iss": TOKEN_ISSUER,
            "iat": now,
            "exp": now + timedelta(hours=TOKEN_LIFETIME_HOURS),
        },
        _secret_key(),
        algorithm="HS256",
    )


def decode_token(token: str) -> str:
    try:
        claims = jwt.decode(
            token,
            _secret_key(),
            algorithms=["HS256"],
            issuer=TOKEN_ISSUER,
            options={"require": ["sub", "exp", "iss"]},
        )
        return str(uuid.UUID(claims["sub"]))
    except (jwt.PyJWTError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session expired. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def current_user(request: Request, db: Session) -> User:
    token = request.cookies.get(TOKEN_COOKIE)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to access the imaging workbench.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_id = decode_token(token)
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account no longer exists.")
    return user
