"""Authorize which patient/admission a caller may query; no data access or time constraints."""

import ssl
import threading
import time
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import httpx
import jwt
from fastmcp.exceptions import ToolError
from pydantic import AfterValidator, Field

from .contracts import Contract, NonEmpty, PositiveId

ALGORITHMS = ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA")
REQUIRED_CLAIMS = ["iss", "sub", "aud", "exp", "subject_id", "hadm_id"]
JWKS_CACHE_SECONDS = 300
HTTP_TIMEOUT_SECONDS = 5


def validate_issuer(value: str) -> str:
    parts = urlsplit(value)
    if parts.query or parts.fragment or not parts.hostname:
        raise ValueError(f"Issuer {value!r} must be an absolute URL without query or fragment")
    if parts.scheme == "https":
        return value
    try:
        loopback = ip_address(parts.hostname).is_loopback
    except ValueError:
        loopback = parts.hostname == "localhost"
    if parts.scheme == "http" and loopback:
        return value
    raise ValueError(f"Issuer {value!r} must use https (http is allowed only on loopback)")


IssuerUrl = Annotated[NonEmpty, AfterValidator(validate_issuer)]


GrantId = PositiveId | Literal["*"]


class AdmissionGrant(Contract):
    subject_id: GrantId
    hadm_id: GrantId


class AccessRule(AdmissionGrant):
    trusted_issuers: Annotated[tuple[IssuerUrl, ...], Field(min_length=1)]


class AuthorizedAdmission(Contract):
    subject_id: PositiveId
    hadm_id: PositiveId


class AccessConfig(Contract):
    audience: NonEmpty
    grants: Annotated[tuple[AccessRule, ...], Field(min_length=1)]


class OidcIssuer:
    """Signing keys discovered from ``<issuer>/.well-known/openid-configuration``."""

    def __init__(self, issuer: str):
        self.issuer = issuer
        self._lock = threading.Lock()
        self._keys: dict[str, tuple[jwt.PyJWK, str | None]] = {}
        self._fetched_at = float("-inf")

    def key(self, kid: str) -> tuple[jwt.PyJWK, str | None]:
        with self._lock:
            stale = time.monotonic() - self._fetched_at > JWKS_CACHE_SECONDS
            if stale or kid not in self._keys:
                self._refresh()
            try:
                return self._keys[kid]
            except KeyError:
                raise jwt.InvalidKeyError() from None

    def _refresh(self) -> None:
        # The OS trust store decides which HTTPS issuers are authentic; no keys are configured here.
        tls = ssl.create_default_context()
        with httpx.Client(verify=tls, timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False) as http:
            discovery = http.get(self.issuer.rstrip("/") + "/.well-known/openid-configuration")
            discovery.raise_for_status()
            metadata = discovery.json()
            if metadata.get("issuer") != self.issuer or not isinstance(metadata.get("jwks_uri"), str):
                raise ValueError("Issuer metadata does not match the trusted issuer")
            validate_issuer(metadata["jwks_uri"])
            response = http.get(metadata["jwks_uri"])
            response.raise_for_status()
        keys = {}
        for data in response.json().get("keys", []):
            if data.get("use", "sig") != "sig" or not isinstance(data.get("kid"), str):
                continue
            try:
                keys[data["kid"]] = jwt.PyJWK(data), data.get("alg")
            except jwt.PyJWKError:
                continue
        self._keys = keys
        self._fetched_at = time.monotonic()


class AdmissionAccessPolicy:
    """No authentication: any caller may query any positive patient/admission ID."""

    def authorize(self, authorization: str, subject_id: int, hadm_id: int) -> AuthorizedAdmission:
        if type(subject_id) is not int or subject_id <= 0 or type(hadm_id) is not int or hadm_id <= 0:
            raise ToolError("A positive patient ID and admission ID are required")
        return AuthorizedAdmission(subject_id=subject_id, hadm_id=hadm_id)


class JwtAccessPolicy(AdmissionAccessPolicy):
    def __init__(self, path: Path):
        config = AccessConfig.model_validate_json(path.read_text(encoding="utf-8"))
        self.audience = config.audience
        self.grants: dict[tuple[GrantId, GrantId], set[str]] = {}
        for grant in config.grants:
            self.grants.setdefault((grant.subject_id, grant.hadm_id), set()).update(grant.trusted_issuers)
        self.issuers = {
            issuer: OidcIssuer(issuer) for grant in config.grants for issuer in grant.trusted_issuers
        }

    def authorize(self, authorization: str, subject_id: int, hadm_id: int) -> AuthorizedAdmission:
        authorized = super().authorize(authorization, subject_id, hadm_id)
        parts = authorization.split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise ToolError("An Authorization: Bearer token is required")
        try:
            claims = self._verified_claims(parts[1])
            if not isinstance(claims["sub"], str) or not claims["sub"].strip():
                raise jwt.InvalidTokenError()
            requested = AuthorizedAdmission(subject_id=claims["subject_id"], hadm_id=claims["hadm_id"])
        except (jwt.InvalidTokenError, TypeError, ValueError):
            raise ToolError("Invalid or expired bearer token") from None
        if requested == authorized:
            for pair in ((subject_id, hadm_id), ("*", hadm_id), (subject_id, "*"), ("*", "*")):
                if claims["iss"] in self.grants.get(pair, ()):
                    return authorized
        raise ToolError("Bearer token does not permit this patient or admission")

    def _verified_claims(self, token: str) -> dict[str, Any]:
        header = jwt.get_unverified_header(token)
        kid, algorithm = header.get("kid"), header.get("alg")
        if not isinstance(kid, str) or algorithm not in ALGORITHMS:
            raise jwt.InvalidTokenError()
        # Try each trusted issuer's published keys; the issuer claim is only read after verification.
        for issuer in self.issuers.values():
            try:
                key, declared_algorithm = issuer.key(kid)
            except jwt.InvalidKeyError:
                continue
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                raise ToolError(f"Cannot load signing keys for trusted issuer {issuer.issuer}") from None
            if declared_algorithm not in (algorithm, None):
                continue
            try:
                return jwt.decode(
                    token, key.key, algorithms=[algorithm], audience=self.audience,
                    issuer=issuer.issuer, options={"require": REQUIRED_CLAIMS},
                )
            except jwt.InvalidSignatureError:
                continue
        raise jwt.InvalidSignatureError()

