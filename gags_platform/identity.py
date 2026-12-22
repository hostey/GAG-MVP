"""Stable GAGS identity keys across configured OpenID Connect providers."""
from __future__ import annotations

import hashlib
from urllib.parse import urlparse


GOOGLE_ISSUERS = {"https://accounts.google.com", "accounts.google.com"}


def _claim(user, name, default=""):
    try:
        return user.get(name, default)
    except (AttributeError, TypeError):
        return getattr(user, name, default)


def identity_key(user):
    """Return a provider-safe key while preserving existing Google records.

    Existing GAGS roles and cases are keyed by Google's `sub`, so Google keeps
    that legacy key. Other OIDC providers use a deterministic issuer+subject
    digest, preventing cross-provider `sub` collisions.
    """
    subject = str(_claim(user, "sub", "") or "").strip()
    issuer = str(_claim(user, "iss", "") or "").strip()
    if not subject or not issuer:
        raise ValueError("OIDC identity requires both issuer (iss) and subject (sub)")
    if issuer in GOOGLE_ISSUERS:
        return subject
    digest = hashlib.sha256((issuer + "\0" + subject).encode("utf-8")).hexdigest()
    return "oidc:" + digest


def identity_issuer(user):
    return str(_claim(user, "iss", "") or "").strip()


def identity_email(user):
    return str(_claim(user, "email", "") or "").strip().lower()


def identity_email_verified(user):
    value = _claim(user, "email_verified", False)
    return value is True or str(value).strip().lower() == "true"


def provider_label(issuer):
    issuer = str(issuer or "").strip()
    host = urlparse(issuer).hostname or issuer
    if host in {"accounts.google.com", "google.com"}:
        return "Google"
    if host == "login.microsoftonline.com":
        return "Microsoft"
    return host or "OIDC provider"
