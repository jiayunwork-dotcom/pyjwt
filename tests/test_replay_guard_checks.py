"""Tests for :class:`jwt.ReplayGuard` and the ``replay_guard`` decode option.

The scenarios mirror the gateway described in the task: several entry points
(fixed RSA public key, and the trusted-issuer JWKS registry) share one local
state file, so a one-time JWT consumed through any entry is rejected by every
other entry, thread, process and restart -- even after a clock rollback.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import jwt
from jwt import (
    ReplayGuard,
    ReplayStoreError,
    ReplayedTokenError,
    TrustedIssuer,
    TrustedIssuerRegistry,
    decode_complete_trusted,
    decode_trusted,
)
from jwt.algorithms import get_default_algorithms

from .utils import crypto_required, key_path

pytestmark = crypto_required

FIXED_ISSUER = "https://fixed-key-gateway.example"
TRUSTED_ISSUER = "https://trusted-idp.example"
AUDIENCE = "gateway-api"
KID = "replay-rsa-kid"

_OMIT = object()


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rsa_private_pem() -> bytes:
    with open(key_path("testkey_rsa.priv"), "rb") as key_file:
        return key_file.read()


@pytest.fixture(scope="module")
def rsa_public_ssh() -> str:
    # tests/keys/testkey_rsa.pub is an OpenSSH-format public key; PyJWT's RSA
    # key preparation accepts it directly.
    with open(key_path("testkey_rsa.pub"), "r", encoding="utf-8") as key_file:
        return key_file.read()


@pytest.fixture(scope="module")
def rsa_public_jwk(rsa_private_pem: bytes) -> dict[str, Any]:
    algorithm = get_default_algorithms()["RS256"]
    prepared_key = algorithm.prepare_key(rsa_private_pem)
    jwk: dict[str, Any] = json.loads(algorithm.to_jwk(prepared_key))
    for private_member in ("d", "p", "q", "dp", "dq", "qi", "oth", "key_ops"):
        jwk.pop(private_member, None)
    jwk.update({"kid": KID, "use": "sig", "alg": "RS256"})
    return {"keys": [jwk]}


class FakeClock:
    """A deterministic zero-argument clock returning integer Unix seconds."""

    def __init__(self, value: int = 1000) -> None:
        self.value = value
        self.calls = 0

    def __call__(self) -> int:
        self.calls += 1
        return self.value

    def set(self, value: int) -> None:
        self.value = value


def make_token(
    private_pem: bytes,
    *,
    iss: str = FIXED_ISSUER,
    jti: str = "jti-1",
    exp: int = 5000,
    now: int = 1000,
    algorithm: str = "RS256",
    kid: str = KID,
    audience: Any = _OMIT,
    extra_claims: dict[str, Any] | None = None,
    extra_headers: dict[str, Any] | None = None,
) -> str:
    claims: dict[str, Any] = {
        "iss": iss,
        "jti": jti,
        "iat": now,
        "nbf": now - 10,
        "exp": exp,
    }
    if audience is not _OMIT:
        claims["aud"] = audience
    if extra_claims:
        claims.update(extra_claims)
    headers: dict[str, Any] = {"kid": kid}
    if extra_headers:
        headers.update(extra_headers)
    return jwt.encode(claims, private_pem, algorithm=algorithm, headers=headers)


def make_raw_token(
    private_pem: bytes | None,
    claims: dict[str, Any],
    *,
    algorithm: str = "RS256",
    kid: str | None = KID,
    extra_headers: dict[str, Any] | None = None,
) -> str:
    """Encode claims without jwt.encode's strict iss/type checks."""
    encoded_payload = jwt.PyJWT()._encode_payload(claims)
    headers: dict[str, Any] = {}
    if kid is not None:
        headers["kid"] = kid
    if extra_headers:
        headers.update(extra_headers)
    return jwt.PyJWS().encode(encoded_payload, private_pem, algorithm, headers=headers)


class _JWKSHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        jwks = self.server.jwks  # type: ignore[attr-defined]
        body = json.dumps(jwks).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *args: object) -> None:
        return


@contextlib.contextmanager
def jwks_server(jwks: dict[str, Any]):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JWKSHandler)
    server.jwks = jwks  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/jwks"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def build_registry(jwks_url: str) -> TrustedIssuerRegistry:
    return TrustedIssuerRegistry(
        [TrustedIssuer(TRUSTED_ISSUER, jwks_url, ["RS256"], AUDIENCE)]
    )


def read_state(path: os.PathLike[str] | str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as state_file:
        return json.load(state_file)


def fixed_decode(
    token: str, public_key: str, guard: ReplayGuard, **kwargs: Any
) -> dict[str, Any]:
    kwargs.setdefault("algorithms", ["RS256"])
    kwargs.setdefault("issuer", FIXED_ISSUER)
    return jwt.decode(token, public_key, replay_guard=guard, **kwargs)


# ---------------------------------------------------------------------------
# Constructor and state-file contract
# ---------------------------------------------------------------------------


def test_guard_exports_and_exception_hierarchy() -> None:
    assert jwt.ReplayGuard is ReplayGuard
    assert issubclass(ReplayedTokenError, jwt.InvalidTokenError)
    assert issubclass(ReplayStoreError, jwt.PyJWTError)
    assert not issubclass(ReplayStoreError, jwt.InvalidTokenError)


@pytest.mark.parametrize("bad_cap", [0, -1, -100, 1.0, 1.5, True, False, "3", None])
def test_max_entries_must_be_positive_strict_int(tmp_path, bad_cap: Any) -> None:
    with pytest.raises(ValueError):
        ReplayGuard(tmp_path / "state.json", max_entries=bad_cap)


def test_clock_must_be_callable(tmp_path) -> None:
    with pytest.raises(ValueError):
        ReplayGuard(tmp_path / "state.json", max_entries=1, clock=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReplayGuard(tmp_path / "state.json", max_entries=1, clock="now")  # type: ignore[arg-type]


def test_constructor_creates_versioned_state_file(tmp_path) -> None:
    state_path = tmp_path / "replay.json"
    guard = ReplayGuard(state_path, max_entries=7, clock=FakeClock(42))

    assert guard.path == str(state_path)
    assert guard.max_entries == 7
    assert state_path.is_file()
    assert (tmp_path / "replay.json.lock").is_file()

    state = read_state(state_path)
    assert state["format"] == "pyjwt-replay-guard"
    assert state["version"] == 1
    assert state["max_entries"] == 7
    assert state["time_floor"] == 0
    assert state["records"] == []


def test_reopen_same_file_with_same_cap_is_allowed(tmp_path) -> None:
    state_path = tmp_path / "replay.json"
    first = ReplayGuard(state_path, max_entries=2, clock=FakeClock())
    second = ReplayGuard(state_path, max_entries=2, clock=FakeClock())
    assert first is not second
    assert second.max_entries == 2


def test_reopen_same_file_with_different_cap_raises_value_error(tmp_path) -> None:
    state_path = tmp_path / "replay.json"
    ReplayGuard(state_path, max_entries=2, clock=FakeClock())
    with pytest.raises(ValueError, match="max_entries"):
        ReplayGuard(state_path, max_entries=3, clock=FakeClock())
    # The persisted cap is untouched by the failed reopen.
    assert read_state(state_path)["max_entries"] == 2


def test_missing_directory_raises_replay_store_error(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    # Construction validates parameters; the unopenable store is reported by
    # the first decode transaction as ReplayStoreError.
    state_path = tmp_path / "does-not-exist" / "state.json"
    guard = ReplayGuard(state_path, max_entries=1)
    token = make_token(rsa_private_pem, jti="missing-dir-store")
    with pytest.raises(ReplayStoreError):
        fixed_decode(token, rsa_public_ssh, guard)


def test_corrupt_state_file_raises_replay_store_error(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "replay.json"
    ReplayGuard(state_path, max_entries=1, clock=FakeClock())
    state_path.write_text("{not valid json", encoding="utf-8")
    guard = ReplayGuard(state_path, max_entries=1, clock=FakeClock())
    token = make_token(rsa_private_pem, jti="corrupt-store")
    with pytest.raises(ReplayStoreError):
        fixed_decode(token, rsa_public_ssh, guard)


def test_default_clock_uses_current_integer_unix_seconds(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    before = int(time.time())
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10)
    token = make_token(rsa_private_pem, jti="default-clock", exp=before + 3600)
    fixed_decode(token, rsa_public_ssh, guard)
    floor = read_state(tmp_path / "state.json")["time_floor"]
    after = int(time.time())
    assert isinstance(floor, int) and not isinstance(floor, bool)
    assert before <= floor <= after


# ---------------------------------------------------------------------------
# Guard configuration policy on the four entry points
# ---------------------------------------------------------------------------


def test_all_four_entry_signatures_accept_replay_guard() -> None:
    for func in (
        jwt.decode,
        jwt.decode_complete,
        decode_trusted,
        decode_complete_trusted,
    ):
        assert "replay_guard" in inspect.signature(func).parameters


@pytest.mark.parametrize(
    "issuer_value", [None, "", [], ["https://other"], {"https://other"}, 123]
)
def test_fixed_entries_require_nonempty_string_issuer(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str, issuer_value: Any
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock())
    token = make_token(rsa_private_pem, jti="policy-issuer")
    with pytest.raises(ValueError, match="issuer"):
        jwt.decode(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=issuer_value,
            replay_guard=guard,
        )
    with pytest.raises(ValueError, match="issuer"):
        jwt.decode_complete(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=issuer_value,
            replay_guard=guard,
        )


@pytest.mark.parametrize(
    "options",
    [
        {"verify_signature": False},
        {"verify_iss": False},
        {"verify_exp": False},
    ],
)
def test_fixed_entries_reject_disabled_checks(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str, options: dict[str, Any]
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock())
    token = make_token(rsa_private_pem, jti="policy-options")
    with pytest.raises(ValueError):
        jwt.decode(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            options=options,
            replay_guard=guard,
        )
    with pytest.raises(ValueError):
        jwt.decode_complete(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            options=options,
            replay_guard=guard,
        )
    # No consumption happened: the state file still has no records.
    assert read_state(tmp_path / "state.json")["records"] == []


@pytest.mark.parametrize(
    "leeway", [1, 0.5, -1, timedelta(seconds=1), timedelta(seconds=-2)]
)
def test_fixed_entries_reject_nonzero_leeway(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str, leeway: Any
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock())
    token = make_token(rsa_private_pem, jti="policy-leeway")
    with pytest.raises(ValueError, match="leeway"):
        jwt.decode(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            leeway=leeway,
            replay_guard=guard,
        )


@pytest.mark.parametrize("leeway", [0, 0.0, timedelta(0)])
def test_zero_leeway_forms_are_accepted(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str, leeway: Any
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock(1000))
    token = make_token(
        rsa_private_pem, jti=f"zero-leeway-{type(leeway).__name__}", exp=5000
    )
    claims = jwt.decode(
        token,
        rsa_public_ssh,
        algorithms=["RS256"],
        issuer=FIXED_ISSUER,
        leeway=leeway,
        replay_guard=guard,
    )
    assert claims["jti"].startswith("zero-leeway")


def test_guard_argument_must_be_guard_or_none(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    token = make_token(rsa_private_pem, jti="bad-guard-type")
    with pytest.raises(TypeError):
        jwt.decode(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            replay_guard=object(),  # type: ignore[arg-type]
        )


def test_trusted_entries_reject_disabled_exp_and_nonzero_leeway(
    tmp_path, rsa_private_pem: bytes, rsa_public_jwk: dict[str, Any]
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock())
    with jwks_server(rsa_public_jwk) as jwks_url:
        registry = build_registry(jwks_url)
        good_token = make_token(
            rsa_private_pem, iss=TRUSTED_ISSUER, jti="trusted-policy", audience=AUDIENCE
        )

        with pytest.raises(ValueError, match="verify_exp"):
            decode_trusted(
                good_token,
                registry,
                options={"verify_exp": False},
                replay_guard=guard,
            )
        with pytest.raises(ValueError, match="leeway"):
            decode_complete_trusted(
                good_token,
                registry,
                leeway=timedelta(seconds=5),
                replay_guard=guard,
            )
    assert read_state(tmp_path / "state.json")["records"] == []


# ---------------------------------------------------------------------------
# Strict claim shapes and the "none" algorithm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "claims"),
    [
        ("missing jti", {"iss": FIXED_ISSUER, "exp": 5000}),
        ("empty jti", {"iss": FIXED_ISSUER, "jti": "", "exp": 5000}),
        ("non-string jti", {"iss": FIXED_ISSUER, "jti": 123, "exp": 5000}),
        ("missing iss", {"jti": "x", "exp": 5000}),
        ("empty iss", {"iss": "", "jti": "x", "exp": 5000}),
        ("non-string iss", {"iss": 123, "jti": "x", "exp": 5000}),
        ("missing exp", {"iss": FIXED_ISSUER, "jti": "x"}),
        ("negative exp", {"iss": FIXED_ISSUER, "jti": "x", "exp": -1}),
        ("float exp", {"iss": FIXED_ISSUER, "jti": "x", "exp": 5000.5}),
        ("boolean exp", {"iss": FIXED_ISSUER, "jti": "x", "exp": True}),
        ("string exp", {"iss": FIXED_ISSUER, "jti": "x", "exp": "5000"}),
    ],
)
def test_guard_rejects_invalid_claim_shapes(
    tmp_path,
    rsa_private_pem: bytes,
    rsa_public_ssh: str,
    label: str,
    claims: dict[str, Any],
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock(1000))
    token = make_raw_token(rsa_private_pem, claims)
    with pytest.raises(jwt.InvalidTokenError):
        jwt.decode(
            token,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            replay_guard=guard,
        )
    # A rejected structural validation must not create a record.
    assert read_state(tmp_path / "state.json")["records"] == []


def test_alg_none_token_is_invalid_with_guard(tmp_path) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock(1000))
    token = make_raw_token(
        None,
        {"iss": FIXED_ISSUER, "jti": "none-jti", "exp": 5000},
        algorithm="none",
        kid=None,
        extra_headers={"alg": "none"},
    )
    with pytest.raises(jwt.InvalidTokenError):
        jwt.decode(
            token,
            "",
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            replay_guard=guard,
        )


def test_alg_none_token_rejected_through_trusted_entry(
    tmp_path, rsa_public_jwk: dict[str, Any]
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock(1000))
    token = make_raw_token(
        None,
        {"iss": TRUSTED_ISSUER, "jti": "none-trusted", "exp": 5000, "aud": AUDIENCE},
        algorithm="none",
        kid=KID,
        extra_headers={"alg": "none"},
    )
    with jwks_server(rsa_public_jwk) as jwks_url:
        registry = build_registry(jwks_url)
        with pytest.raises(jwt.InvalidTokenError):
            decode_trusted(token, registry, replay_guard=guard)


# ---------------------------------------------------------------------------
# Happy paths: all four entries share one state file
# ---------------------------------------------------------------------------


def test_four_entries_share_one_guard_and_state_file(
    rsa_private_pem: bytes,
    rsa_public_ssh: str,
    rsa_public_jwk: dict[str, Any],
    tmp_path,
) -> None:
    state_path = tmp_path / "gateway-replay.json"
    guard = ReplayGuard(state_path, max_entries=100, clock=FakeClock(1000))

    with jwks_server(rsa_public_jwk) as jwks_url:
        registry = build_registry(jwks_url)

        # Entry 1 -- module-level jwt.decode against the fixed RSA public key.
        token_decode = make_token(
            rsa_private_pem, iss=FIXED_ISSUER, jti="fixed-decode", audience=_OMIT
        )
        claims = jwt.decode(
            token_decode,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            replay_guard=guard,
        )
        assert claims["jti"] == "fixed-decode"

        # Entry 2 -- jwt.decode_complete against the same fixed key.
        token_complete = make_token(
            rsa_private_pem, iss=FIXED_ISSUER, jti="fixed-complete", audience=_OMIT
        )
        complete = jwt.decode_complete(
            token_complete,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=FIXED_ISSUER,
            replay_guard=guard,
        )
        assert complete["header"]["alg"] == "RS256"
        assert complete["payload"]["jti"] == "fixed-complete"
        assert complete["signature"]

        # Entry 3 -- decode_trusted against the registered issuer/JWKS.
        token_trusted = make_token(
            rsa_private_pem,
            iss=TRUSTED_ISSUER,
            jti="trusted-decode",
            audience=AUDIENCE,
        )
        trusted_claims = decode_trusted(token_trusted, registry, replay_guard=guard)
        assert trusted_claims["iss"] == TRUSTED_ISSUER
        assert trusted_claims["aud"] == AUDIENCE

        # Entry 4 -- decode_complete_trusted.
        token_trusted_complete = make_token(
            rsa_private_pem,
            iss=TRUSTED_ISSUER,
            jti="trusted-complete",
            audience=AUDIENCE,
        )
        trusted_complete = decode_complete_trusted(
            token_trusted_complete, registry, replay_guard=guard
        )
        assert trusted_complete["issuer"].issuer == TRUSTED_ISSUER
        assert trusted_complete["payload"]["jti"] == "trusted-complete"

        # Cross-entry sharing, direction fixed-key -> trusted.  The same RSA
        # token is verifiable by both entry styles; the ledger must block the
        # second acceptance even though each entry's own crypto passes.
        token_cross_a = make_token(
            rsa_private_pem, iss=TRUSTED_ISSUER, jti="cross-a", audience=AUDIENCE
        )
        jwt.decode(
            token_cross_a,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=TRUSTED_ISSUER,
            audience=AUDIENCE,
            replay_guard=guard,
        )
        with pytest.raises(ReplayedTokenError):
            decode_trusted(token_cross_a, registry, replay_guard=guard)

        # Cross-entry sharing, direction trusted -> fixed-key.
        token_cross_b = make_token(
            rsa_private_pem, iss=TRUSTED_ISSUER, jti="cross-b", audience=AUDIENCE
        )
        decode_trusted(token_cross_b, registry, replay_guard=guard)
        with pytest.raises(ReplayedTokenError):
            jwt.decode(
                token_cross_b,
                rsa_public_ssh,
                algorithms=["RS256"],
                issuer=TRUSTED_ISSUER,
                audience=AUDIENCE,
                replay_guard=guard,
            )

    state = read_state(state_path)
    stored_keys = {(record["iss"], record["jti"]) for record in state["records"]}
    assert stored_keys == {
        (FIXED_ISSUER, "fixed-decode"),
        (FIXED_ISSUER, "fixed-complete"),
        (TRUSTED_ISSUER, "trusted-decode"),
        (TRUSTED_ISSUER, "trusted-complete"),
        (TRUSTED_ISSUER, "cross-a"),
        (TRUSTED_ISSUER, "cross-b"),
    }
    assert state["max_entries"] == 100
    assert state["time_floor"] == 1000
    assert all(record["exp"] == 5000 for record in state["records"])


def test_guard_none_keeps_original_behavior(
    rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    # No jti claim at all: the guard's strict requirement is absent, and the
    # token can be decoded repeatedly exactly as before.
    token = jwt.encode(
        {"iss": FIXED_ISSUER, "exp": int(time.time()) + 3600, "iat": int(time.time())},
        rsa_private_pem,
        algorithm="RS256",
        headers={"kid": KID},
    )
    first = jwt.decode(token, rsa_public_ssh, algorithms=["RS256"], issuer=FIXED_ISSUER)
    second = jwt.decode(
        token, rsa_public_ssh, algorithms=["RS256"], issuer=FIXED_ISSUER
    )
    assert first == second
    assert "jti" not in first


# ---------------------------------------------------------------------------
# Replay, restart and clock rollback
# ---------------------------------------------------------------------------


def test_replay_same_token_raises_and_failed_attempt_leaves_state(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    guard = ReplayGuard(state_path, max_entries=10, clock=FakeClock(1000))
    token = make_token(rsa_private_pem, jti="replay-me", exp=5000)

    fixed_decode(token, rsa_public_ssh, guard)
    content_after_consume = state_path.read_text(encoding="utf-8")

    with pytest.raises(ReplayedTokenError, match="replay-me"):
        fixed_decode(token, rsa_public_ssh, guard)

    # A rejected replay performs no commit: the file is byte-for-byte unchanged.
    assert state_path.read_text(encoding="utf-8") == content_after_consume
    state = read_state(state_path)
    assert len(state["records"]) == 1
    assert state["records"][0]["jti"] == "replay-me"


def test_replay_blocked_by_a_new_guard_instance_after_restart(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    first = ReplayGuard(state_path, max_entries=10, clock=FakeClock(1000))
    token = make_token(rsa_private_pem, jti="restart-me", exp=5000)
    fixed_decode(token, rsa_public_ssh, first)

    # Simulate a process restart: a brand-new guard object, same file/cap,
    # and even a clock that now reports a smaller value.
    state_before_replay = state_path.read_text(encoding="utf-8")
    restarted = ReplayGuard(state_path, max_entries=10, clock=FakeClock(900))
    with pytest.raises(ReplayedTokenError):
        fixed_decode(token, rsa_public_ssh, restarted)

    assert state_path.read_text(encoding="utf-8") == state_before_replay
    assert read_state(state_path)["records"][0]["jti"] == "restart-me"


def test_clock_rollback_is_countered_by_persisted_time_floor(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    clock = FakeClock(1000)
    guard = ReplayGuard(state_path, max_entries=10, clock=clock)

    consumed = make_token(rsa_private_pem, jti="floor-consumed", exp=5000, now=1000)
    fixed_decode(consumed, rsa_public_ssh, guard)
    assert read_state(state_path)["time_floor"] == 1000

    # Clock jumps backwards to 500 in a "restarted" process.
    rolled_back = ReplayGuard(state_path, max_entries=10, clock=FakeClock(500))

    # The already-consumed token is still recognized as a replay.
    with pytest.raises(ReplayedTokenError):
        fixed_decode(consumed, rsa_public_ssh, rolled_back)

    # A different token whose exp would be valid under the rolled-back clock
    # (exp=700 > 500) is expired against the persisted floor 1000.
    stale = make_token(rsa_private_pem, jti="floor-stale", exp=700, now=400)
    with pytest.raises(jwt.ExpiredSignatureError):
        fixed_decode(stale, rsa_public_ssh, rolled_back)

    # A token expiring after the floor passes; the floor must not move
    # backwards to the rolled-back reading.
    fresh = make_token(rsa_private_pem, jti="floor-fresh", exp=1500, now=400)
    fixed_decode(fresh, rsa_public_ssh, rolled_back)
    state = read_state(state_path)
    assert state["time_floor"] == 1000

    # Advancing the clock advances the floor again.
    clock.set(2000)
    advanced = ReplayGuard(state_path, max_entries=10, clock=clock)
    later = make_token(rsa_private_pem, jti="floor-later", exp=3000, now=2000)
    fixed_decode(later, rsa_public_ssh, advanced)
    assert read_state(state_path)["time_floor"] == 2000


def test_same_jti_from_different_issuers_count_separately(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    guard = ReplayGuard(tmp_path / "state.json", max_entries=10, clock=FakeClock(1000))
    issuer_a = "https://issuer-a.example"
    issuer_b = "https://issuer-b.example"

    token_a = make_token(
        rsa_private_pem, iss=issuer_a, jti="shared-jti", audience=_OMIT
    )
    token_b = make_token(
        rsa_private_pem, iss=issuer_b, jti="shared-jti", audience=_OMIT
    )

    jwt.decode(
        token_a,
        rsa_public_ssh,
        algorithms=["RS256"],
        issuer=issuer_a,
        replay_guard=guard,
    )
    jwt.decode(
        token_b,
        rsa_public_ssh,
        algorithms=["RS256"],
        issuer=issuer_b,
        replay_guard=guard,
    )

    with pytest.raises(ReplayedTokenError):
        jwt.decode(
            token_a,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=issuer_a,
            replay_guard=guard,
        )
    with pytest.raises(ReplayedTokenError):
        jwt.decode(
            token_b,
            rsa_public_ssh,
            algorithms=["RS256"],
            issuer=issuer_b,
            replay_guard=guard,
        )

    records = read_state(tmp_path / "state.json")["records"]
    assert {(r["iss"], r["jti"]) for r in records} == {
        (issuer_a, "shared-jti"),
        (issuer_b, "shared-jti"),
    }


# ---------------------------------------------------------------------------
# Capacity and expired-record reclamation
# ---------------------------------------------------------------------------


def test_capacity_is_shared_and_valid_records_are_not_evicted(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    guard = ReplayGuard(state_path, max_entries=2, clock=FakeClock(1000))

    first = make_token(rsa_private_pem, jti="cap-1", exp=2000)
    second = make_token(rsa_private_pem, jti="cap-2", exp=2000)
    fixed_decode(first, rsa_public_ssh, guard)
    fixed_decode(second, rsa_public_ssh, guard)

    overflow = make_token(rsa_private_pem, jti="cap-3", exp=2000)
    with pytest.raises(ReplayStoreError, match="full"):
        fixed_decode(overflow, rsa_public_ssh, guard)

    # The overflow did not evict anything.
    state = read_state(state_path)
    assert {r["jti"] for r in state["records"]} == {"cap-1", "cap-2"}

    # Both original tokens are still recognized as replays.
    with pytest.raises(ReplayedTokenError):
        fixed_decode(first, rsa_public_ssh, guard)
    with pytest.raises(ReplayedTokenError):
        fixed_decode(second, rsa_public_ssh, guard)


def test_expired_records_are_reclaimed_in_the_commit(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    clock = FakeClock(1000)
    guard = ReplayGuard(state_path, max_entries=2, clock=clock)

    expiring = make_token(rsa_private_pem, jti="expiring", exp=2000)
    long_lived = make_token(rsa_private_pem, jti="long-lived", exp=2500)
    fixed_decode(expiring, rsa_public_ssh, guard)
    fixed_decode(long_lived, rsa_public_ssh, guard)

    # The store is full with two valid records at time 1000.
    with pytest.raises(ReplayStoreError):
        fixed_decode(
            make_token(rsa_private_pem, jti="new", exp=3000), rsa_public_ssh, guard
        )

    # Time reaches 2001: the expiring record (exp=2000) is past its exp, the
    # long-lived one (exp=2500) is still valid.
    clock.set(2001)
    newcomer = make_token(rsa_private_pem, jti="newcomer", exp=3000, now=2001)
    fixed_decode(newcomer, rsa_public_ssh, guard)

    state = read_state(state_path)
    assert {r["jti"] for r in state["records"]} == {"long-lived", "newcomer"}
    assert state["time_floor"] == 2001

    # The old expiring token is now expired (equality/past expiry), not a
    # replay rejection: its record was reclaimed.
    with pytest.raises(jwt.ExpiredSignatureError):
        fixed_decode(expiring, rsa_public_ssh, guard)

    # The still-valid long-lived record keeps blocking replays.
    with pytest.raises(ReplayedTokenError):
        fixed_decode(long_lived, rsa_public_ssh, guard)


def test_failed_commit_due_to_unwritable_directory_preserves_state(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        # Root bypasses directory permission bits, so the chmod fault injection
        # cannot trigger a commit failure in a root-run container.
        pytest.skip("permission-based commit failure is not enforced for root")

    state_path = tmp_path / "state.json"
    guard = ReplayGuard(state_path, max_entries=2, clock=FakeClock(1000))
    first = make_token(rsa_private_pem, jti="writable-ok", exp=5000)
    fixed_decode(first, rsa_public_ssh, guard)
    before = state_path.read_text(encoding="utf-8")

    # Make the directory unable to create the temp file used by the atomic
    # commit.  We own the directory, so chmod works; restore it afterwards so
    # pytest's temporary-directory cleanup can run.
    os.chmod(tmp_path, 0o555)
    try:
        with pytest.raises(ReplayStoreError):
            fixed_decode(
                make_token(rsa_private_pem, jti="commit-fails", exp=5000),
                rsa_public_ssh,
                guard,
            )
    finally:
        os.chmod(tmp_path, 0o755)

    assert state_path.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------------------
# Concurrency: threads and processes
# ---------------------------------------------------------------------------


def test_concurrent_same_token_exactly_one_consumption(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    token = make_token(rsa_private_pem, jti="race-same", exp=10_000)
    guards = [
        ReplayGuard(state_path, max_entries=64, clock=FakeClock(1000))
        for _ in range(16)
    ]
    barrier = threading.Barrier(len(guards))
    outcomes: list[str] = []
    outcome_lock = threading.Lock()

    def worker(index: int) -> None:
        barrier.wait(timeout=10)
        try:
            fixed_decode(token, rsa_public_ssh, guards[index])
            result = "ok"
        except ReplayedTokenError:
            result = "replayed"
        with outcome_lock:
            outcomes.append(result)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(guards))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert sorted(outcomes) == ["ok"] + ["replayed"] * (len(guards) - 1)
    state = read_state(state_path)
    assert len(state["records"]) == 1
    assert state["records"][0]["jti"] == "race-same"


def test_concurrent_distinct_tokens_do_not_overfill_capacity(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "state.json"
    capacity = 4
    worker_count = 32
    tokens = [
        make_token(rsa_private_pem, jti=f"race-distinct-{i}", exp=10_000)
        for i in range(worker_count)
    ]
    guards = [
        ReplayGuard(state_path, max_entries=capacity, clock=FakeClock(1000))
        for _ in range(worker_count)
    ]
    outcomes: list[str] = []

    def worker(index: int) -> str:
        try:
            fixed_decode(tokens[index], rsa_public_ssh, guards[index])
            return "ok"
        except ReplayStoreError:
            return "store-full"

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        outcomes = list(executor.map(worker, range(worker_count)))

    assert outcomes.count("ok") == capacity
    assert outcomes.count("store-full") == worker_count - capacity
    state = read_state(state_path)
    assert len(state["records"]) == capacity
    assert len({r["jti"] for r in state["records"]}) == capacity


def _multiprocess_worker(
    state_path: str, token: str, public_key: str, issuer: str, queue: Any
) -> None:
    try:
        guard = ReplayGuard(state_path, max_entries=64, clock=lambda: 1000)
        jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            issuer=issuer,
            replay_guard=guard,
        )
        queue.put("ok")
    except ReplayedTokenError:
        queue.put("replayed")
    except Exception as exc:  # pragma: no cover - reported back on failure
        queue.put(f"error:{type(exc).__name__}:{exc}")


def test_cross_process_race_same_token_single_consumption(
    tmp_path, rsa_private_pem: bytes, rsa_public_ssh: str
) -> None:
    state_path = tmp_path / "mp-state.json"
    token = make_token(rsa_private_pem, jti="mp-race", exp=10_000)

    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_multiprocess_worker,
            args=(str(state_path), token, rsa_public_ssh, FIXED_ISSUER, queue),
        )
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0

    outcomes = [queue.get(timeout=10) for _ in processes]
    assert sorted(outcomes) == ["ok", "replayed", "replayed", "replayed"]
    assert read_state(state_path)["records"][0]["jti"] == "mp-race"
