"""Tests for decoding tokens against a registry of trusted issuers.

The scenarios mirror a gateway that accepts tokens from several identity
providers whose key sets reuse the same ``kid`` values.
"""

import collections
import contextlib
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest

import jwt
from jwt import (
    InvalidAlgorithmError,
    InvalidAudienceError,
    InvalidSignatureError,
    PyJWK,
    PyJWKClientError,
    TrustedIssuer,
    TrustedIssuerRegistry,
    UntrustedIssuerError,
    decode_complete_trusted,
    decode_trusted,
)
from jwt.algorithms import get_default_algorithms
from jwt.types import Options
from jwt.utils import base64url_decode, base64url_encode

from .utils import crypto_required, key_path

pytestmark = crypto_required

SHARED_KID = "shared-kid"

ISSUER_A = "https://issuer-a.example"
ISSUER_B = "https://issuer-b.example"
ISSUER_C = "https://issuer-c.example"

AUD_A = "api-a"
AUD_B = "api-b"
AUD_C = "api-c"


# ---------------------------------------------------------------------------
# Local JWKS endpoint shared by all issuers but routed by path, so the tests
# can observe exactly which issuer's key set was fetched.
# ---------------------------------------------------------------------------


class _PathConfig:
    def __init__(self, payload: Any = None, status: int = 200) -> None:
        self.payload = payload
        self.status = status
        self.hook: Any = None


class JWKSServerState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths: dict[str, _PathConfig] = {}
        self._counts: collections.Counter[str] = collections.Counter()

    def serve(self, path: str, payload: Any) -> None:
        with self._lock:
            self._paths[path] = _PathConfig(payload=payload)

    def set_payload(self, path: str, payload: Any) -> None:
        with self._lock:
            self._paths[path].payload = payload

    def fail(self, path: str, status: int = 500) -> None:
        with self._lock:
            self._paths[path].status = status

    def recover(self, path: str) -> None:
        with self._lock:
            self._paths[path].status = 200

    def set_hook(self, path: str, hook: Any) -> None:
        with self._lock:
            self._paths[path].hook = hook

    def count(self, path: str) -> int:
        with self._lock:
            return self._counts[path]

    def total(self) -> int:
        with self._lock:
            return sum(self._counts.values())

    def reset_counts(self) -> None:
        with self._lock:
            self._counts.clear()

    def _begin(self, path: str) -> _PathConfig | None:
        with self._lock:
            config = self._paths.get(path)
            if config is None:
                return None
            self._counts[path] += 1
            return config


class _JWKSHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        state: JWKSServerState = self.server.state  # type: ignore[attr-defined]
        config = state._begin(self.path)
        if config is None:
            self.send_response(404)
            self.end_headers()
            return
        if config.hook is not None:
            config.hook()
        if config.status == 200:
            body = json.dumps(config.payload).encode()
        else:
            body = b'{"error": "unavailable"}'
        self.send_response(config.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *args: object) -> None:
        return


@contextlib.contextmanager
def jwks_server() -> Iterator[tuple[JWKSServerState, str]]:
    state = JWKSServerState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JWKSHandler)
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Key material: three independent keys that all publish the same kid.
# ---------------------------------------------------------------------------


def _prepare_rsa(pem_name: str) -> Any:
    with open(key_path(pem_name)) as key_file:
        return get_default_algorithms()["RS256"].prepare_key(key_file.read())


def _prepare_ec(pem_name: str) -> Any:
    with open(key_path(pem_name)) as key_file:
        return get_default_algorithms()["ES256"].prepare_key(key_file.read())


def _public_jwk(
    private_key: Any, algorithm: str, kid: str, *, declare_alg: bool = True
) -> dict[str, Any]:
    alg_obj = get_default_algorithms()[algorithm]
    jwk: dict[str, Any] = json.loads(alg_obj.to_jwk(private_key))
    for private_member in ("d", "p", "q", "dp", "dq", "qi", "oth", "key_ops"):
        jwk.pop(private_member, None)
    jwk.update({"kid": kid, "use": "sig"})
    if declare_alg:
        jwk["alg"] = algorithm
    return jwk


class KeyRing:
    def __init__(self) -> None:
        self.rsa_a = _prepare_rsa("testkey_rsa.priv")
        self.rsa_b = PyJWK(_load_json("jwk_rsa_key.json")).key
        self.ec_c = _prepare_ec("testkey_ec.priv")

    @property
    def public_rsa_a(self) -> Any:
        return self.rsa_a.public_key()

    @property
    def public_rsa_b(self) -> Any:
        return self.rsa_b.public_key()

    @property
    def public_ec_c(self) -> Any:
        return self.ec_c.public_key()

    @property
    def jwks_a(self) -> dict[str, Any]:
        return {"keys": [_public_jwk(self.rsa_a, "RS256", SHARED_KID)]}

    @property
    def jwks_b(self) -> dict[str, Any]:
        return {"keys": [_public_jwk(self.rsa_b, "RS256", SHARED_KID)]}

    @property
    def jwks_c(self) -> dict[str, Any]:
        return {"keys": [_public_jwk(self.ec_c, "ES256", SHARED_KID)]}


def _load_json(name: str) -> dict[str, Any]:
    with open(key_path(name)) as key_file:
        data: dict[str, Any] = json.load(key_file)
    return data


@pytest.fixture(scope="module")
def keyring() -> KeyRing:
    return KeyRing()


def _make_token(
    key: Any,
    algorithm: str,
    *,
    issuer: str,
    audience: str = AUD_A,
    kid: str = SHARED_KID,
    extra_headers: dict[str, Any] | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": "user-1",
        "iat": now,
        "nbf": now - 10,
        "exp": now + 3600,
    }
    if extra_claims:
        claims.update(extra_claims)
    headers: dict[str, Any] = {"kid": kid}
    if extra_headers:
        headers.update(extra_headers)
    return jwt.encode(claims, key, algorithm=algorithm, headers=headers)


def _build_registry(
    state: JWKSServerState,
    base_url: str,
    keyring: KeyRing,
    *,
    cooldown_duration: float = 0,
) -> TrustedIssuerRegistry:
    state.serve("/a/jwks", keyring.jwks_a)
    state.serve("/b/jwks", keyring.jwks_b)
    state.serve("/c/jwks", keyring.jwks_c)
    return TrustedIssuerRegistry(
        [
            TrustedIssuer(
                ISSUER_A,
                f"{base_url}/a/jwks",
                ["RS256"],
                AUD_A,
                cooldown_duration=cooldown_duration,
            ),
            TrustedIssuer(
                ISSUER_B,
                f"{base_url}/b/jwks",
                ["RS256"],
                AUD_B,
                cooldown_duration=cooldown_duration,
            ),
            TrustedIssuer(
                ISSUER_C,
                f"{base_url}/c/jwks",
                ["ES256"],
                AUD_C,
                cooldown_duration=cooldown_duration,
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_decodes_token_from_each_issuer(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)

        token_a = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)
        token_b = _make_token(keyring.rsa_b, "RS256", issuer=ISSUER_B, audience=AUD_B)
        token_c = _make_token(keyring.ec_c, "ES256", issuer=ISSUER_C, audience=AUD_C)

        assert decode_trusted(token_a, registry)["iss"] == ISSUER_A
        assert decode_trusted(token_b, registry)["iss"] == ISSUER_B
        assert decode_trusted(token_c, registry)["iss"] == ISSUER_C

        assert state.count("/a/jwks") == 1
        assert state.count("/b/jwks") == 1
        assert state.count("/c/jwks") == 1


def test_decode_complete_reports_resolved_issuer(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)

        decoded = decode_complete_trusted(token.encode(), registry)

        assert decoded["payload"]["iss"] == ISSUER_A
        assert decoded["header"]["kid"] == SHARED_KID
        assert decoded["signature"]
        assert decoded["issuer"].issuer == ISSUER_A
        # The same key set that was resolved served the key.
        assert decoded["issuer"].jwks_uri == f"{base_url}/a/jwks"


def test_issuer_accepts_any_registered_audience(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        state.serve("/a/jwks", keyring.jwks_a)
        issuer = TrustedIssuer(
            ISSUER_A, f"{base_url}/a/jwks", ["RS256"], [AUD_A, "api-shared"]
        )
        registry = TrustedIssuerRegistry([issuer])

        token = _make_token(
            keyring.rsa_a, "RS256", issuer=ISSUER_A, audience="api-shared"
        )

        assert decode_trusted(token, registry)["aud"] == "api-shared"


# ---------------------------------------------------------------------------
# Issuer resolution happens before any key is fetched
# ---------------------------------------------------------------------------


def test_unregistered_issuer_fails_before_any_fetch(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "RS256", issuer="https://attacker.example")

        with pytest.raises(UntrustedIssuerError):
            decode_trusted(token, registry)

        assert state.total() == 0


def test_non_string_issuer_is_untrusted(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        claims = {
            "iss": 123,
            "aud": AUD_A,
            "exp": int(time.time()) + 3600,
        }
        encoded_payload = jwt.PyJWT()._encode_payload(claims)
        token = jwt.PyJWS().encode(
            encoded_payload, keyring.rsa_a, "RS256", headers={"kid": SHARED_KID}
        )

        with pytest.raises(UntrustedIssuerError):
            decode_trusted(token, registry)

        assert state.total() == 0


def test_missing_issuer_claim_is_untrusted(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = jwt.encode(
            {"aud": AUD_A, "exp": int(time.time()) + 3600},
            keyring.rsa_a,
            algorithm="RS256",
            headers={"kid": SHARED_KID},
        )

        with pytest.raises(UntrustedIssuerError):
            decode_trusted(token, registry)

        assert state.total() == 0


# ---------------------------------------------------------------------------
# kid collisions between issuers
# ---------------------------------------------------------------------------


def test_same_kid_is_only_searched_in_its_own_issuer(keyring: KeyRing) -> None:
    # B's token declares A as issuer but is signed by B.  Both key sets have
    # the same kid, so a shared lookup would find a key; the resolved issuer's
    # key set must be used instead, which makes the signature fail.
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_b, "RS256", issuer=ISSUER_A)

        with pytest.raises(InvalidSignatureError):
            decode_trusted(token, registry)

        assert state.count("/a/jwks") == 1
        assert state.count("/b/jwks") == 0


def test_kid_present_only_at_another_issuer_cannot_be_borrowed(
    keyring: KeyRing,
) -> None:
    with jwks_server() as (state, base_url):
        state.serve(
            "/a/jwks",
            {"keys": [_public_jwk(keyring.rsa_a, "RS256", "only-at-a")]},
        )
        state.serve(
            "/b/jwks",
            {"keys": [_public_jwk(keyring.rsa_b, "RS256", "only-at-b")]},
        )
        registry = TrustedIssuerRegistry(
            [
                TrustedIssuer(ISSUER_A, f"{base_url}/a/jwks", ["RS256"], AUD_A),
                TrustedIssuer(ISSUER_B, f"{base_url}/b/jwks", ["RS256"], AUD_B),
            ]
        )

        token = _make_token(
            keyring.rsa_b, "RS256", issuer=ISSUER_B, audience=AUD_B, kid="only-at-a"
        )

        with pytest.raises(PyJWKClientError, match="only-at-a"):
            decode_trusted(token, registry)

        assert state.count("/a/jwks") == 0


def test_tampered_iss_breaks_the_signature(keyring: KeyRing) -> None:
    # Prove iss/aud come from the same parse that was signed: rewriting the
    # payload while keeping the signature must fail, even when the rewritten
    # issuer has a key with the same kid.
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)
        header_b64, payload_b64, signature_b64 = token.split(".")
        claims = json.loads(base64url_decode(payload_b64))
        claims["iss"] = ISSUER_B
        claims["aud"] = AUD_B
        forged_payload = base64url_encode(
            json.dumps(claims, separators=(",", ":")).encode()
        )
        forged = f"{header_b64}.{forged_payload.decode()}.{signature_b64}"

        with pytest.raises(InvalidSignatureError):
            decode_trusted(forged, registry)

        assert state.count("/b/jwks") == 1


# ---------------------------------------------------------------------------
# Header cannot redirect key lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("header_name", ["jku", "x5u", "jwk"])
def test_key_location_headers_are_rejected(keyring: KeyRing, header_name: str) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        value: Any = _public_jwk(keyring.rsa_a, "RS256", SHARED_KID)
        if header_name != "jwk":
            value = f"{base_url}/b/jwks"
        token = _make_token(
            keyring.rsa_a,
            "RS256",
            issuer=ISSUER_A,
            extra_headers={header_name: value},
        )

        with pytest.raises(jwt.DecodeError, match=header_name):
            decode_trusted(token, registry)

        # Neither the registered nor the advertised location was fetched.
        assert state.total() == 0


# ---------------------------------------------------------------------------
# Algorithm handling
# ---------------------------------------------------------------------------


def test_algorithm_outside_issuer_allow_list_is_rejected(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "PS256", issuer=ISSUER_A)

        with pytest.raises(InvalidAlgorithmError):
            decode_trusted(token, registry)

        assert state.total() == 0


def test_none_algorithm_is_always_rejected(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = jwt.encode(
            {"iss": ISSUER_A, "aud": AUD_A, "exp": int(time.time()) + 3600},
            "",
            algorithm="none",
            headers={"kid": SHARED_KID},
        )

        with pytest.raises(InvalidAlgorithmError):
            decode_trusted(token, registry)

        assert state.total() == 0


def test_none_cannot_be_registered_as_allowed() -> None:
    with pytest.raises(ValueError, match="none"):
        TrustedIssuer(ISSUER_A, "https://keys.example/a", ["none"], AUD_A)


def test_key_family_must_match_algorithm(keyring: KeyRing) -> None:
    # Registering HS256 lets the header pass the allow-list, but an RSA JWKS
    # key must not be usable as an HMAC secret.
    with jwks_server() as (state, base_url):
        state.serve(
            "/a/jwks",
            {
                "keys": [
                    _public_jwk(keyring.rsa_a, "RS256", SHARED_KID, declare_alg=False)
                ]
            },
        )
        registry = TrustedIssuerRegistry(
            [TrustedIssuer(ISSUER_A, f"{base_url}/a/jwks", ["HS256", "RS256"], AUD_A)]
        )
        token = jwt.encode(
            {
                "iss": ISSUER_A,
                "aud": AUD_A,
                "exp": int(time.time()) + 3600,
            },
            b"a-shared-hmac-secret-that-is-long-enough",
            algorithm="HS256",
            headers={"kid": SHARED_KID},
        )

        with pytest.raises(InvalidAlgorithmError, match="RSA"):
            decode_trusted(token, registry)


# ---------------------------------------------------------------------------
# Audience is bound to the issuer
# ---------------------------------------------------------------------------


def test_wrong_audience_is_rejected(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A, audience=AUD_B)

        with pytest.raises(InvalidAudienceError):
            decode_trusted(token, registry)


def test_missing_audience_is_rejected(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        now = int(time.time())
        token = jwt.encode(
            {"iss": ISSUER_A, "exp": now + 3600},
            keyring.rsa_a,
            algorithm="RS256",
            headers={"kid": SHARED_KID},
        )

        with pytest.raises(jwt.MissingRequiredClaimError, match="aud"):
            decode_trusted(token, registry)


def test_expired_token_is_rejected(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(
            keyring.rsa_a,
            "RS256",
            issuer=ISSUER_A,
            extra_claims={"exp": int(time.time()) - 10},
        )

        with pytest.raises(jwt.ExpiredSignatureError):
            decode_trusted(token, registry)


def test_immature_token_is_rejected(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(
            keyring.rsa_a,
            "RS256",
            issuer=ISSUER_A,
            extra_claims={"nbf": int(time.time()) + 600},
        )

        with pytest.raises(jwt.ImmatureSignatureError):
            decode_trusted(token, registry)


# ---------------------------------------------------------------------------
# Rotation, cooldown and concurrent refresh
# ---------------------------------------------------------------------------


def test_rotation_with_new_kid_triggers_issuer_refresh(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        state.serve(
            "/a/jwks",
            {"keys": [_public_jwk(keyring.rsa_a, "RS256", "old-kid")]},
        )
        registry = TrustedIssuerRegistry(
            [
                TrustedIssuer(
                    ISSUER_A,
                    f"{base_url}/a/jwks",
                    ["RS256"],
                    AUD_A,
                    cooldown_duration=0,
                )
            ]
        )

        old_token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="old-kid")
        assert decode_trusted(old_token, registry)["iss"] == ISSUER_A
        assert state.count("/a/jwks") == 1

        # The issuer rotates to a new key under a new kid.
        state.set_payload(
            "/a/jwks",
            {"keys": [_public_jwk(keyring.rsa_a, "RS256", "new-kid")]},
        )
        new_token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="new-kid")

        assert decode_trusted(new_token, registry)["iss"] == ISSUER_A
        assert state.count("/a/jwks") == 2


def test_unknown_kid_refresh_is_cooled_down_per_issuer(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring, cooldown_duration=30)
        # Prime A's cache.
        assert decode_trusted(
            _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A), registry
        )
        state.reset_counts()

        unknown = _make_token(
            keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="unknown-kid"
        )
        for _ in range(2):
            with pytest.raises(PyJWKClientError, match="unknown-kid"):
                decode_trusted(unknown, registry)

        # The first look-up already fetched the set; the cooldown suppresses
        # a forced refresh in both attempts.
        assert state.count("/a/jwks") == 0
        assert state.total() == 0


def test_refresh_happens_again_after_cooldown(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring, cooldown_duration=0.01)
        assert decode_trusted(
            _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A), registry
        )
        state.reset_counts()
        registry[ISSUER_A].jwks_client._last_successful_fetch = time.monotonic() - 100

        unknown = _make_token(
            keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="unknown-kid"
        )
        with pytest.raises(PyJWKClientError):
            decode_trusted(unknown, registry)
        time.sleep(0.02)
        with pytest.raises(PyJWKClientError):
            decode_trusted(unknown, registry)

        assert state.count("/a/jwks") == 2


def test_concurrent_unknown_kid_triggers_a_single_fetch(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring, cooldown_duration=30)
        issuer_a = registry[ISSUER_A]
        assert decode_trusted(
            _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A), registry
        )
        state.reset_counts()
        # Pretend the successful fetch was long ago so the cooldown is over.
        issuer_a.jwks_client._last_successful_fetch = time.monotonic() - 100

        refresh_started = threading.Event()
        release_refresh = threading.Event()

        def blocking_hook() -> None:
            refresh_started.set()
            release_refresh.wait(timeout=5)

        state.set_hook("/a/jwks", blocking_hook)

        unknown = _make_token(
            keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="unknown-kid"
        )
        errors: list[Exception] = []

        def lookup() -> None:
            try:
                decode_trusted(unknown, registry)
            except PyJWKClientError as error:
                errors.append(error)

        first = threading.Thread(target=lookup)
        second = threading.Thread(target=lookup)
        first.start()
        assert refresh_started.wait(timeout=5)
        second.start()
        # The second lookup must be blocked behind the single in-flight fetch
        # rather than starting its own.
        time.sleep(0.1)
        release_refresh.set()
        first.join(timeout=5)
        second.join(timeout=5)

        state.set_hook("/a/jwks", None)

        assert len(errors) == 2
        assert not first.is_alive()
        assert not second.is_alive()
        assert state.count("/a/jwks") == 1


# ---------------------------------------------------------------------------
# Failed refresh retains keys and does not touch other issuers
# ---------------------------------------------------------------------------


def test_failed_refresh_retains_keys_and_does_not_fall_back(
    keyring: KeyRing,
) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token_a = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)
        token_b = _make_token(keyring.rsa_b, "RS256", issuer=ISSUER_B, audience=AUD_B)

        assert decode_trusted(token_a, registry)["iss"] == ISSUER_A
        assert decode_trusted(token_b, registry)["iss"] == ISSUER_B
        assert state.count("/a/jwks") == 1
        assert state.count("/b/jwks") == 1

        # Issuer A's endpoint goes down.
        state.fail("/a/jwks")

        unknown = _make_token(
            keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="post-rotation-kid"
        )
        with pytest.raises(PyJWKClientError):
            decode_trusted(unknown, registry)

        # The failed refresh must not have cleared the previously usable key.
        assert decode_trusted(token_a, registry)["iss"] == ISSUER_A
        # And the unknown kid must not have been borrowed from B.
        with pytest.raises(InvalidSignatureError):
            decode_trusted(
                _make_token(keyring.rsa_b, "RS256", issuer=ISSUER_A),
                registry,
            )

        assert state.count("/a/jwks") == 2  # initial + failed refresh
        assert state.count("/b/jwks") == 1  # unaffected

        # Once the endpoint recovers, the original key still verifies.
        state.recover("/a/jwks")
        assert decode_trusted(token_a, registry)["iss"] == ISSUER_A
        assert decode_trusted(token_b, registry)["iss"] == ISSUER_B


def test_one_issuer_rotation_does_not_evict_another_issuer_cache(
    keyring: KeyRing,
) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)

        token_a = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)
        token_b = _make_token(keyring.rsa_b, "RS256", issuer=ISSUER_B, audience=AUD_B)
        assert decode_trusted(token_a, registry)
        assert decode_trusted(token_b, registry)
        assert state.count("/a/jwks") == 1
        assert state.count("/b/jwks") == 1

        # A rotates.
        state.set_payload(
            "/a/jwks",
            {"keys": [_public_jwk(keyring.rsa_a, "RS256", "rotated-kid")]},
        )
        rotated = _make_token(
            keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="rotated-kid"
        )
        assert decode_trusted(rotated, registry)
        assert state.count("/a/jwks") == 2

        # B's cache was not invalidated by A's rotation.
        assert decode_trusted(token_b, registry)
        assert state.count("/b/jwks") == 1

        # A's failed refresh also leaves B alone.
        state.fail("/a/jwks")
        with pytest.raises(PyJWKClientError):
            decode_trusted(
                _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A, kid="another-kid"),
                registry,
            )
        assert decode_trusted(token_b, registry)
        assert state.count("/b/jwks") == 1


# ---------------------------------------------------------------------------
# Registry construction and configuration
# ---------------------------------------------------------------------------


def test_registry_rejects_duplicate_issuer_strings() -> None:
    first = TrustedIssuer(ISSUER_A, "https://keys.example/a", ["RS256"], AUD_A)
    second = TrustedIssuer(ISSUER_A, "https://keys.example/other", ["RS256"], AUD_A)

    with pytest.raises(ValueError, match="duplicate"):
        TrustedIssuerRegistry([first, second])


def test_registry_validates_its_members() -> None:
    with pytest.raises(TypeError):
        TrustedIssuerRegistry([object()])  # type: ignore[list-item]


def test_registry_lookup_helpers() -> None:
    issuer = TrustedIssuer(ISSUER_A, "https://keys.example/a", ["RS256"], AUD_A)
    registry = TrustedIssuerRegistry([issuer])

    assert len(registry) == 1
    assert ISSUER_A in registry
    assert "https://other.example" not in registry
    assert registry.get(ISSUER_A) is issuer
    assert registry.get("https://other.example") is None
    assert registry[ISSUER_A] is issuer
    assert list(registry) == [issuer]

    with pytest.raises(UntrustedIssuerError):
        registry["https://other.example"]


def test_issuer_validates_algorithms() -> None:
    with pytest.raises(TypeError, match="iterable"):
        TrustedIssuer(ISSUER_A, "https://keys.example/a", "RS256", AUD_A)
    with pytest.raises(ValueError, match="at least one"):
        TrustedIssuer(ISSUER_A, "https://keys.example/a", [], AUD_A)


def test_issuer_validates_audiences() -> None:
    with pytest.raises(ValueError, match="at least one"):
        TrustedIssuer(ISSUER_A, "https://keys.example/a", ["RS256"], [])
    with pytest.raises(TypeError):
        TrustedIssuer(ISSUER_A, "https://keys.example/a", ["RS256"], 42)  # type: ignore[arg-type]


def test_issuer_keeps_its_own_jwks_client() -> None:
    issuer_a = TrustedIssuer(ISSUER_A, "https://keys.example/a", ["RS256"], AUD_A)
    issuer_b = TrustedIssuer(ISSUER_B, "https://keys.example/b", ["RS256"], AUD_B)

    assert issuer_a.jwks_client is not issuer_b.jwks_client


# ---------------------------------------------------------------------------
# Options are enforced rather than weakenable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("option", ["verify_signature", "verify_iss", "verify_aud"])
def test_disabling_security_options_is_refused(keyring: KeyRing, option: str) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)

        with pytest.raises(ValueError, match=option):
            decode_trusted(
                token,
                registry,
                options=cast("Options", {option: False}),
            )


def test_options_can_add_required_claims(keyring: KeyRing) -> None:
    with jwks_server() as (state, base_url):
        registry = _build_registry(state, base_url, keyring)
        token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)

        assert decode_trusted(token, registry, options={"require": ["exp"]})

        limited = jwt.encode(
            {"iss": ISSUER_A, "aud": AUD_A},
            keyring.rsa_a,
            algorithm="RS256",
            headers={"kid": SHARED_KID},
        )
        with pytest.raises(jwt.MissingRequiredClaimError, match="exp"):
            decode_trusted(limited, registry, options={"require": ["exp"]})


def test_registry_argument_must_be_a_registry(keyring: KeyRing) -> None:
    token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)

    with pytest.raises(TypeError):
        decode_trusted(token, {ISSUER_A: "not-a-registry"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The pre-existing single-key / single-client paths are unchanged
# ---------------------------------------------------------------------------


def test_plain_decode_still_accepts_a_single_key(keyring: KeyRing) -> None:
    token = _make_token(keyring.rsa_a, "RS256", issuer=ISSUER_A)

    claims = jwt.decode(
        token,
        keyring.public_rsa_a,
        algorithms=["RS256"],
        audience=AUD_A,
        issuer=ISSUER_A,
    )
    assert claims["iss"] == ISSUER_A

    claims_with_jwk = jwt.decode(
        token,
        PyJWK(_public_jwk(keyring.rsa_a, "RS256", SHARED_KID)),
        audience=AUD_A,
        issuer=ISSUER_A,
        options={"verify_exp": False},
    )
    assert claims_with_jwk["iss"] == ISSUER_A
