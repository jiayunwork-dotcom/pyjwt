"""Decode tokens issued by a fixed set of trusted identity providers.

A gateway that accepts tokens from several identity providers cannot safely
pick a JWKS endpoint from unverified token data: ``kid`` values are only
unique *within* one provider's key set, so a token signed by provider A can
carry a ``kid`` that also exists in provider B's key set.  Looking the key up
in the wrong set (or in a shared cache) can therefore verify a token against
an issuer it did not come from.

This module makes the trusted issuer a first-class input.  Each
:class:`TrustedIssuer` binds, in one place:

* the exact ``iss`` value it accepts,
* the JWKS location its keys are fetched from,
* the set of signature algorithms it may use,
* the audience value(s) it may address.

Decoding first parses the token exactly once, resolves the issuer from the
verified-in-the-same-parse ``iss`` claim, and only then fetches a key from
*that issuer's* key set, selected by ``kid``.  Key-selection hints inside the
token (``jku``, ``x5u``, an embedded ``jwk``) are rejected outright, so a
token can never move the lookup to a location that was not registered.

Each issuer also owns its own :class:`~jwt.PyJWKClient` (and therefore its own
JWK Set cache).  A rotation or fetch failure at one issuer cannot evict or
otherwise affect any other issuer's cached keys.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .api_jwk import PyJWK
from .api_jwt import PyJWT
from .exceptions import (
    DecodeError,
    InvalidAlgorithmError,
    InvalidTokenError,
    UntrustedIssuerError,
)
from .jwks_client import PyJWKClient
from .replay import ReplayGuard, validate_replay_claims, validate_replay_policy

if TYPE_CHECKING:
    from ssl import SSLContext

    from .types import Options, SigOptions

__all__ = [
    "TrustedIssuer",
    "TrustedIssuerRegistry",
    "decode_trusted",
    "decode_complete_trusted",
]

# Header parameters that would let a token choose where its key comes from.
# The registry is the only source of key locations, so these are not merely
# ignored: they are rejected, which makes an attempt to use them visible to
# the caller instead of silently succeeding because a key happened to match.
_FORBIDDEN_KEY_HEADERS = ("jku", "x5u", "jwk")

# Algorithm-name prefix -> JWK ``kty`` the algorithm operates on.  Prefixes
# are used because RSA has both RS* and PS* families, and EC has ES*.
_ALGORITHM_KEY_TYPES = {
    "RS": "RSA",
    "PS": "RSA",
    "ES": "EC",
    "HS": "oct",
    "Ed": "OKP",
}


class TrustedIssuer:
    """A single identity provider trusted by the gateway.

    Instances are configured once and then used read-only.  The issuer string,
    JWKS location, algorithm set and audience set are fixed at construction
    time; the owned :class:`~jwt.PyJWKClient` keeps its cache private to this
    issuer.

    :param issuer: the exact ``iss`` claim value this provider issues.
    :param jwks_uri: the provider's JWKS endpoint (``http`` or ``https``).
    :param algorithms: the signature algorithms this provider is allowed to
        use, e.g. ``["RS256", "ES256"]``.  Must be non-empty and may not
        include ``"none"``.
    :param audiences: the audience value or values this provider's tokens may
        be addressed to.
    :param cooldown_duration: minimum number of seconds between forced JWKS
        refreshes after an unknown ``kid``.  Defaults to ``30``, matching
        :class:`~jwt.PyJWKClient`.
    :param lifespan: how long a fetched JWK Set stays cached, in seconds.
        Defaults to ``300``.
    :param headers: optional HTTP headers used when fetching the JWKS.
    :param timeout: HTTP timeout for JWKS fetches, in seconds.
    :param ssl_context: optional SSL context for JWKS fetches.
    """

    __slots__ = (
        "_algorithms",
        "_audiences",
        "_issuer",
        "_jwks_client",
        "_jwks_uri",
    )

    def __init__(
        self,
        issuer: str,
        jwks_uri: str,
        algorithms: Iterable[str],
        audiences: str | Iterable[str],
        *,
        cooldown_duration: float = 30,
        lifespan: float = 300,
        headers: dict[str, Any] | None = None,
        timeout: float = 30,
        ssl_context: SSLContext | None = None,
    ) -> None:
        if not isinstance(issuer, str) or not issuer:
            raise ValueError("issuer must be a non-empty string")
        if not isinstance(jwks_uri, str) or not jwks_uri:
            raise ValueError("jwks_uri must be a non-empty string")

        if isinstance(algorithms, str):
            raise TypeError(
                "algorithms must be an iterable of algorithm names, not a string"
            )
        algorithms_tuple = tuple(algorithms)
        if not algorithms_tuple:
            raise ValueError("algorithms must contain at least one algorithm")
        for algorithm in algorithms_tuple:
            if not isinstance(algorithm, str) or not algorithm:
                raise ValueError("algorithms must contain non-empty strings")
            if algorithm.lower() == "none":
                raise ValueError('the "none" algorithm is never accepted')

        if isinstance(audiences, str):
            audiences_tuple: tuple[str, ...] = (audiences,)
        elif isinstance(audiences, Iterable) and not isinstance(
            audiences, (bytes, bytearray)
        ):
            audiences_tuple = tuple(audiences)
        else:
            raise TypeError("audiences must be a string or an iterable of strings")
        if not audiences_tuple:
            raise ValueError("audiences must contain at least one audience")
        for audience in audiences_tuple:
            if not isinstance(audience, str) or not audience:
                raise ValueError("audiences must contain non-empty strings")

        self._issuer = issuer
        self._jwks_uri = jwks_uri
        self._algorithms = frozenset(algorithms_tuple)
        self._audiences = audiences_tuple
        # One client (and therefore one cache) per issuer.  Sharing this
        # object between issuers would let one provider's rotation or failed
        # refresh evict another provider's keys.
        self._jwks_client = PyJWKClient(
            jwks_uri,
            cache_jwk_set=True,
            lifespan=lifespan,
            headers=headers,
            timeout=timeout,
            ssl_context=ssl_context,
            cooldown_duration=cooldown_duration,
        )

    @property
    def issuer(self) -> str:
        """The exact ``iss`` value this issuer accepts."""
        return self._issuer

    @property
    def jwks_uri(self) -> str:
        """The JWKS endpoint bound to this issuer."""
        return self._jwks_uri

    @property
    def algorithms(self) -> frozenset[str]:
        """The signature algorithms this issuer may use."""
        return self._algorithms

    @property
    def audiences(self) -> tuple[str, ...]:
        """The audience value(s) this issuer's tokens may be addressed to."""
        return self._audiences

    @property
    def jwks_client(self) -> PyJWKClient:
        """The per-issuer JWKS client (exposed for inspection/testing)."""
        return self._jwks_client

    def get_signing_key(self, kid: str) -> PyJWK:
        """Select *kid* from this issuer's own key set.

        Unknown key IDs trigger at most one forced refresh per cooldown
        window, serialized by the underlying client.  A failed refresh raises
        and leaves the previously cached keys intact.
        """
        return self._jwks_client.get_signing_key(kid)

    def __repr__(self) -> str:
        return (
            f"TrustedIssuer(issuer={self._issuer!r}, jwks_uri={self._jwks_uri!r}, "
            f"algorithms={sorted(self._algorithms)!r}, "
            f"audiences={list(self._audiences)!r})"
        )


class TrustedIssuerRegistry:
    """An immutable set of :class:`TrustedIssuer` objects keyed by ``iss``.

    Constructing the registry validates that every issuer string is unique,
    so an ``iss`` lookup always resolves to exactly one key set.
    """

    __slots__ = ("_issuers",)

    def __init__(self, issuers: Iterable[TrustedIssuer]) -> None:
        mapping: dict[str, TrustedIssuer] = {}
        for trusted_issuer in issuers:
            if not isinstance(trusted_issuer, TrustedIssuer):
                raise TypeError("issuers must contain TrustedIssuer instances")
            if trusted_issuer.issuer in mapping:
                raise ValueError(f"duplicate trusted issuer: {trusted_issuer.issuer!r}")
            mapping[trusted_issuer.issuer] = trusted_issuer
        self._issuers: Mapping[str, TrustedIssuer] = MappingProxyType(mapping)

    def resolve(self, issuer: object) -> TrustedIssuer:
        """Return the issuer registration for *issuer*.

        :raises UntrustedIssuerError: if *issuer* is not a registered string.
            Nothing is fetched from the network before this check.
        """
        if not isinstance(issuer, str):
            raise UntrustedIssuerError("Issuer (iss) must be a string")
        try:
            return self._issuers[issuer]
        except KeyError:
            raise UntrustedIssuerError(f"Untrusted issuer: {issuer!r}") from None

    def get(self, issuer: object) -> TrustedIssuer | None:
        return self._issuers.get(issuer) if isinstance(issuer, str) else None

    def __getitem__(self, issuer: str) -> TrustedIssuer:
        return self.resolve(issuer)

    def __contains__(self, issuer: object) -> bool:
        return isinstance(issuer, str) and issuer in self._issuers

    def __iter__(self) -> Iterator[TrustedIssuer]:
        return iter(self._issuers.values())

    def __len__(self) -> int:
        return len(self._issuers)

    def __repr__(self) -> str:
        return f"TrustedIssuerRegistry({list(self._issuers)!r})"


def _parse_once(
    jwt_obj: PyJWT, jwt: str | bytes, detached_payload: bytes | None
) -> tuple[dict[str, Any], bytes, dict[str, Any], bytes]:
    """Parse header, claims and signature in a single pass.

    Everything returned here comes from the same bytes, so the ``iss`` and
    ``aud`` used to select the issuer and validate the claim set are exactly
    the values protected by the signature that is checked afterwards.
    """
    payload_bytes, signing_input, header, signature = jwt_obj._jws._decode_components(
        jwt, detached_payload=detached_payload
    )
    claims = jwt_obj._decode_payload({"payload": payload_bytes})
    return claims, signing_input, header, signature


def decode_complete_trusted(
    jwt: str | bytes,
    registry: TrustedIssuerRegistry,
    options: Options | None = None,
    detached_payload: bytes | None = None,
    leeway: float | timedelta = 0,
    subject: str | None = None,
    replay_guard: ReplayGuard | None = None,
) -> dict[str, Any]:
    """Verify a token against a registry of trusted issuers.

    The ``iss`` claim is resolved against *registry* before any remote key is
    fetched.  The token's ``alg`` must be one of that issuer's allowed
    algorithms and may never be ``"none"``; the key is then selected by
    ``kid`` from that issuer's own key set only.  ``jku``, ``x5u`` and
    embedded ``jwk`` headers are rejected.

    ``verify_signature``, ``verify_iss`` and ``verify_aud`` are always
    enforced; passing an option that explicitly disables one of them raises
    :class:`ValueError`.  The audience is taken from the issuer registration,
    not from the caller.

    :param jwt: the encoded token.
    :param registry: the trusted issuers this gateway accepts.
    :param options: additional claim-validation options (e.g. ``require``).
    :param detached_payload: payload for RFC 7797 detached tokens.
    :param leeway: clock-skew leeway for ``exp``/``nbf``/``iat``.
    :param subject: optional expected ``sub`` claim.
    :param replay_guard: optional :class:`~jwt.ReplayGuard` enforcing that each
        ``(iss, jti)`` is consumed at most once across the fixed-key and
        trusted-issuer entry points, processes and restarts.  With a guard,
        ``leeway`` must be zero and the expiration check stays enabled.
    :returns: a dict with ``header``, ``payload``, ``signature`` and the
        resolved ``issuer`` (:class:`TrustedIssuer`).
    :raises UntrustedIssuerError: if ``iss`` is missing or not registered.
    :raises InvalidAlgorithmError: if ``alg`` is missing, disallowed or
        ``"none"``.
    :raises DecodeError: if the header tries to select a key location.
    :raises PyJWKClientError: if the issuer's key set has no matching key.
    """
    if not isinstance(registry, TrustedIssuerRegistry):
        raise TypeError("registry must be a TrustedIssuerRegistry")

    jwt_obj = PyJWT()
    # The three enforced options default to True; the loop above rejects any
    # attempt to turn them off, so the merged options already enforce them.
    merged_options = jwt_obj._merge_options(options)

    # Guard configuration is checked before any network key fetch so a
    # misconfigured guard fails fast without touching a JWKS endpoint.
    replay = validate_replay_policy(
        replay_guard,
        merged_options=merged_options,
        leeway=leeway,
        issuer=None,
        require_issuer_string=False,
    )

    enforced = ("verify_signature", "verify_iss", "verify_aud")
    if options is not None:
        raw_options = cast(dict[str, Any], options)
        for name in enforced:
            if name in raw_options and not raw_options[name]:
                raise ValueError(
                    f"trusted issuer decoding always enforces {name!r}; "
                    "it cannot be disabled"
                )

    claims, signing_input, header, signature = _parse_once(
        jwt_obj, jwt, detached_payload
    )

    # Resolve the issuer from the same parse that will be validated below,
    # before touching the network.  An unknown issuer must not be able to
    # cause a JWKS request anywhere.
    trusted_issuer = registry.resolve(claims.get("iss"))

    algorithm = header.get("alg")
    if not isinstance(algorithm, str) or not algorithm:
        raise InvalidAlgorithmError("Algorithm not specified")
    if algorithm.lower() == "none" or algorithm not in trusted_issuer.algorithms:
        raise InvalidAlgorithmError(
            f"Algorithm {algorithm!r} is not allowed for issuer "
            f"{trusted_issuer.issuer!r}"
        )

    for header_name in _FORBIDDEN_KEY_HEADERS:
        if header_name in header:
            raise DecodeError(
                f"Token header {header_name!r} is not allowed with trusted issuers"
            )

    kid = header.get("kid")
    if not isinstance(kid, str) or not kid:
        raise InvalidTokenError("Key ID header parameter is required")

    # Key selection happens inside the resolved issuer's own key set.  The
    # client can only see this issuer's JWKS, so a colliding kid at another
    # issuer is unreachable here.
    signing_key = trusted_issuer.get_signing_key(kid)

    # If the JWK declares its own ``alg``, it must be the algorithm actually
    # being used.  This catches a key that was registered for one algorithm
    # being presented under another in the same family.
    if (
        signing_key.declared_algorithm is not None
        and signing_key.declared_algorithm != algorithm
    ):
        raise InvalidAlgorithmError(
            f"Token algorithm {algorithm!r} does not match the key's declared "
            f"algorithm {signing_key.declared_algorithm!r}"
        )

    # Bind the token algorithm to a compatible key family.  The allow-list
    # above already constrains the header ``alg``; this additionally rejects a
    # key being used under an algorithm of a different family (the classic
    # RSA-to-HMAC confusion), which the allow-list alone does not cover.
    expected_key_type = _ALGORITHM_KEY_TYPES.get(algorithm[:2])
    if expected_key_type is not None and signing_key.key_type != expected_key_type:
        raise InvalidAlgorithmError(
            f"Algorithm {algorithm!r} requires a {expected_key_type!r} key, "
            f"but the selected key is {signing_key.key_type!r}"
        )

    sig_options: SigOptions = {
        "verify_signature": True,
        "enforce_minimum_key_length": merged_options.get(
            "enforce_minimum_key_length", False
        ),
    }
    jwt_obj._jws._verify_signature(
        signing_input,
        header,
        signature,
        signing_key.key,
        algorithms=[algorithm],
        options=sig_options,
    )

    if merged_options.get("strict_aud", False):
        if len(trusted_issuer.audiences) != 1:
            raise ValueError(
                "strict_aud requires the trusted issuer to register exactly "
                "one audience"
            )
        audience: str | list[str] = trusted_issuer.audiences[0]
    else:
        audience = list(trusted_issuer.audiences)

    now_override: float | None = None
    replay_clock_now: int | None = None
    if replay is not None:
        # One clock reading per invocation feeds the time checks and the
        # atomic consumption transaction.
        replay_clock_now = replay.read_clock()
        # Strict guard-specific claim shapes (alg "none" is already rejected
        # above for registered issuers).
        validate_replay_claims(claims, header)
        now_override = float(replay.time_basis(replay_clock_now))

    jwt_obj._validate_claims(
        claims,
        merged_options,
        audience=audience,
        issuer=trusted_issuer.issuer,
        leeway=leeway,
        subject=subject,
        now_override=now_override,
    )

    if replay is not None:
        # Commit the one-time consumption (with expired-record reclamation
        # and the monotonic time bound) before delivering the claims.
        replay.consume(
            iss=claims["iss"],
            jti=claims["jti"],
            exp=claims["exp"],
            clock_now=replay_clock_now,
        )

    return {
        "payload": claims,
        "header": header,
        "signature": signature,
        "issuer": trusted_issuer,
    }


def decode_trusted(
    jwt: str | bytes,
    registry: TrustedIssuerRegistry,
    options: Options | None = None,
    detached_payload: bytes | None = None,
    leeway: float | timedelta = 0,
    subject: str | None = None,
    replay_guard: ReplayGuard | None = None,
) -> dict[str, Any]:
    """Verify a token against trusted issuers and return its claims.

    Identical to :func:`decode_complete_trusted` except that only the
    verified claim set is returned.
    """
    decoded = decode_complete_trusted(
        jwt,
        registry,
        options=options,
        detached_payload=detached_payload,
        leeway=leeway,
        subject=subject,
        replay_guard=replay_guard,
    )
    return cast(dict[str, Any], decoded["payload"])
