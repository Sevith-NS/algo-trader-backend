"""Clerk session verification.

Every route depends on `current_user`, except /api/health, /api/health/ready
and /api/public/landing. The token is a
Clerk session JWT (RS256), sent as `Authorization: Bearer <token>` by the
Next.js server, never by browser code. We verify signature, expiry, issuer
and the authorised party ourselves; nothing about the caller is trusted
until that passes. The paid part wants the owner's pass too (`require_pass`).
"""
import base64
import hmac
import re
import time
from dataclasses import dataclass

import jwt
from fastapi import Depends, Request

from .errors import NotFound, NotOpen, Unauthorized, Unavailable
from .settings import settings

PASS_HEADER = "X-Polaris-Pass"

_ALGORITHMS = ["RS256"]
_LEEWAY_SECONDS = 5
_jwk_client: jwt.PyJWKClient | None = None


@dataclass(frozen=True)
class Principal:
    user_id: str
    session_id: str | None = None


def _signing_key(token: str):
    if settings.clerk_jwt_key:
        return settings.clerk_jwt_key
    if not settings.clerk_jwks_url:
        # Fail closed: an unconfigured server must not accept anyone.
        raise Unauthorized("Authentication is not configured.")
    global _jwk_client
    if _jwk_client is None:
        _jwk_client = jwt.PyJWKClient(settings.clerk_jwks_url, cache_keys=True,
                                      lifespan=3600, timeout=5)
    return _jwk_client.get_signing_key_from_jwt(token).key


def verify_token(token: str) -> Principal:
    try:
        claims = jwt.decode(
            token,
            _signing_key(token),
            algorithms=_ALGORITHMS,
            issuer=settings.clerk_issuer or None,
            leeway=_LEEWAY_SECONDS,
            options={"require": ["exp", "iat", "sub", "iss"]},
        )
    except jwt.PyJWKClientConnectionError as exc:
        # Clerk is down, not the session: signing in again wouldn't help.
        raise Unavailable("We can't check your sign-in right now. Try again in a moment.") from exc
    except jwt.PyJWTError:
        raise Unauthorized("Your session is invalid or has expired. Sign in again.")

    azp = claims.get("azp")
    if azp and azp not in settings.authorized_parties:
        raise Unauthorized("Your session is invalid or has expired. Sign in again.")
    # Clerk marks a session with outstanding tasks (e.g. required MFA setup)
    # as "pending"; only fully active sessions may use the API.
    if claims.get("sts") not in (None, "active"):
        raise Unauthorized("Finish signing in to continue.")

    return Principal(user_id=claims["sub"], session_id=claims.get("sid"))


def require_admin(principal: Principal) -> Principal:
    if principal.user_id not in settings.admin_user_ids:
        # Same answer as a missing route: don't confirm operator surfaces exist.
        raise NotFound("Not found.")
    return principal


def current_user(request: Request) -> Principal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise Unauthorized("Sign in to continue.")
    principal = verify_token(token.strip())
    request.state.user_id = principal.user_id
    return principal


def is_good_pass(text: str) -> bool:
    """Whether the web app made this pass for the owner, and it hasn't ended.

    A pass is `<until>.<mac>`: when it ends, in Unix seconds, and that number
    signed with the hash in OWNER_KEY. The owner's access key and password
    never come here.
    """
    key = re.fullmatch(r"s1\.[\w-]{22}\.([\w-]{43})", settings.owner_key, re.ASCII)
    given = re.fullmatch(r"([1-9]\d{0,11})\.[\w-]{43}", text, re.ASCII)
    if not key or not given:
        return False
    until = given[1]
    mac = hmac.digest(base64.urlsafe_b64decode(key[1] + "="), f"polaris-owner-pass:{until}".encode(), "sha256")
    good = f"{until}.{base64.urlsafe_b64encode(mac).decode().rstrip('=')}"
    return hmac.compare_digest(text, good) and time.time() < int(until)


def require_pass(request: Request, principal: Principal = Depends(current_user)) -> Principal:
    """For the paid part, which only the owner can use until launch. Without a
    sign-in it's the same 401 as everywhere."""
    if not is_good_pass(request.headers.get(PASS_HEADER, "")):
        raise NotOpen("This part of Polaris isn’t open yet.")
    return principal
