#!/usr/bin/env python3
"""End-to-end usage demo for ``jwt.ReplayGuard`` across the four decode entries.

The scenario is the gateway from the task description:

* two entries verify tokens against a fixed RSA public key
  (``jwt.decode`` and ``jwt.decode_complete``);
* two entries verify tokens through PyJWT's trusted-issuer registry, with the
  signing key served by a local JWKS endpoint built from the repository's
  RSA test key (``decode_trusted`` and ``decode_complete_trusted``).

All four entries are handed the *same* :class:`jwt.ReplayGuard` backed by one
local state file.  A one-time JWT consumed at any entry is therefore rejected
at every other entry -- including by a brand-new guard object standing in for
a restarted process -- and clock rollback cannot reopen the window because the
state file stores a monotonic time lower bound.

Run with the project environment (``cryptography`` installed)::

    python examples/replay_guard_demo.py [state-file-path]

The default state file is ``<tempdir>/pyjwt-replay-guard-demo/replay-state.json``.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Allow running straight from a checkout without installing PyJWT.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import jwt  # noqa: E402
from jwt import (  # noqa: E402
    ReplayGuard,
    ReplayedTokenError,
    TrustedIssuer,
    TrustedIssuerRegistry,
    decode_complete_trusted,
    decode_trusted,
)
from jwt.algorithms import get_default_algorithms  # noqa: E402

RSA_PRIVATE_KEY_PATH = REPO_ROOT / "tests" / "keys" / "testkey_rsa.priv"
RSA_PUBLIC_KEY_PATH = REPO_ROOT / "tests" / "keys" / "testkey_rsa.pub"

ISSUER = "https://gateway.example/idp"
AUDIENCE = "gateway-api"
KID = "demo-rsa-kid"
MAX_ENTRIES = 100


# ---------------------------------------------------------------------------
# Minimal local JWKS endpoint that publishes the repository RSA public key.
# This mirrors tests/test_trusted_issuers.py's JWKS fixture.
# ---------------------------------------------------------------------------


class _JWKSHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        body = json.dumps(self.server.jwks).encode("utf-8")  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *args: object) -> None:
        return


def start_jwks_server(
    jwks: dict[str, Any],
) -> tuple[ThreadingHTTPServer, str, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JWKSHandler)
    server.jwks = jwks  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/jwks", thread


def build_public_jwk(private_pem: bytes) -> dict[str, Any]:
    rsa_algorithm = get_default_algorithms()["RS256"]
    prepared_private_key = rsa_algorithm.prepare_key(private_pem)
    jwk: dict[str, Any] = json.loads(rsa_algorithm.to_jwk(prepared_private_key))
    # Publish only the public parameters.
    for private_member in ("d", "p", "q", "dp", "dq", "qi", "oth", "key_ops"):
        jwk.pop(private_member, None)
    jwk.update({"kid": KID, "use": "sig", "alg": "RS256"})
    return {"keys": [jwk]}


# ---------------------------------------------------------------------------
# Demo helpers
# ---------------------------------------------------------------------------


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def sign_demo_token(
    private_pem: bytes,
    run_id: str,
    *,
    jti: str,
    issuer: str = ISSUER,
    audience: str | None = AUDIENCE,
    expires_in: int = 3600,
) -> str:
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": issuer,
        "jti": f"{run_id}-{jti}",
        "iat": now,
        "nbf": now - 5,
        "exp": now + expires_in,
        "sub": "demo-user",
    }
    if audience is not None:
        claims["aud"] = audience
    return jwt.encode(claims, private_pem, algorithm="RS256", headers={"kid": KID})


def show_replay(label: str, action: Any) -> None:
    try:
        action()
    except ReplayedTokenError as exc:
        print(f"  [blocked] {label}: {exc}")
    else:
        raise AssertionError(f"expected ReplayedTokenError for {label}")


def main(state_path: Path) -> int:
    state_path.parent.mkdir(parents=True, exist_ok=True)

    private_pem = RSA_PRIVATE_KEY_PATH.read_bytes()
    # testkey_rsa.pub is OpenSSH-format; PyJWT's RSA key preparation accepts it.
    public_key = RSA_PUBLIC_KEY_PATH.read_text(encoding="utf-8")
    public_jwk = build_public_jwk(private_pem)

    server, jwks_url, server_thread = start_jwks_server(public_jwk)
    run_id = uuid.uuid4().hex[:8]
    print(f"Repository RSA key : {RSA_PRIVATE_KEY_PATH.relative_to(REPO_ROOT)}")
    print(f"Local JWKS endpoint: {jwks_url} (kid={KID})")
    print(f"State file         : {state_path}")
    print(f"Run id             : {run_id}")

    try:
        registry = TrustedIssuerRegistry(
            [TrustedIssuer(ISSUER, jwks_url, ["RS256"], AUDIENCE)]
        )

        # One guard instance shared by every entry point in this process.
        guard = ReplayGuard(state_path, max_entries=MAX_ENTRIES)

        # --- Entry 1: jwt.decode with the fixed RSA public key ---------------
        section("Entry 1/4: jwt.decode (fixed RSA public key)")
        token_fixed = sign_demo_token(private_pem, run_id, jti="fixed-decode")
        claims = jwt.decode(
            token_fixed,
            public_key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=AUDIENCE,
            replay_guard=guard,
        )
        print(f"  accepted jti={claims['jti']} iss={claims['iss']}")

        # --- Entry 2: jwt.decode_complete with the fixed key -----------------
        section("Entry 2/4: jwt.decode_complete (fixed RSA public key)")
        token_fixed_full = sign_demo_token(private_pem, run_id, jti="fixed-complete")
        complete = jwt.decode_complete(
            token_fixed_full,
            public_key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=AUDIENCE,
            replay_guard=guard,
        )
        print(
            f"  accepted jti={complete['payload']['jti']} "
            f"alg={complete['header']['alg']} signature={len(complete['signature'])}B"
        )

        # --- Entry 3: decode_trusted against the registry/JWKS --------------
        section("Entry 3/4: decode_trusted (trusted issuer + JWKS)")
        token_trusted = sign_demo_token(private_pem, run_id, jti="trusted-decode")
        trusted_claims = decode_trusted(token_trusted, registry, replay_guard=guard)
        print(f"  accepted jti={trusted_claims['jti']} iss={trusted_claims['iss']}")

        # --- Entry 4: decode_complete_trusted -------------------------------
        section("Entry 4/4: decode_complete_trusted (trusted issuer + JWKS)")
        token_trusted_full = sign_demo_token(
            private_pem, run_id, jti="trusted-complete"
        )
        trusted_complete = decode_complete_trusted(
            token_trusted_full, registry, replay_guard=guard
        )
        print(
            f"  accepted jti={trusted_complete['payload']['jti']} "
            f"resolved_issuer={trusted_complete['issuer'].issuer}"
        )

        # --- Cross-entry replay: a token accepted at the fixed-key entry is
        #     then presented to the trusted-issuer entry and vice versa. -----
        section("Cross-entry replay sharing the same state file")
        token_cross = sign_demo_token(private_pem, run_id, jti="cross-entry")
        jwt.decode(
            token_cross,
            public_key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=AUDIENCE,
            replay_guard=guard,
        )
        print("  token consumed via jwt.decode (fixed key)")
        show_replay(
            "same token at decode_trusted",
            lambda: decode_trusted(token_cross, registry, replay_guard=guard),
        )

        # --- Plain replay of entry 1's token ---------------------------------
        section("Reusing an already-consumed token in the same process")
        show_replay(
            f"jwt.decode again for {claims['jti']}",
            lambda: jwt.decode(
                token_fixed,
                public_key,
                algorithms=["RS256"],
                issuer=ISSUER,
                audience=AUDIENCE,
                replay_guard=guard,
            ),
        )

        # --- Restart simulation: a fresh guard over the same file -----------
        section("Restart simulation: brand-new ReplayGuard on the same file")
        restarted_guard = ReplayGuard(state_path, max_entries=MAX_ENTRIES)
        show_replay(
            "restarted process replays entry 1's token",
            lambda: jwt.decode(
                token_fixed,
                public_key,
                algorithms=["RS256"],
                issuer=ISSUER,
                audience=AUDIENCE,
                replay_guard=restarted_guard,
            ),
        )

        # --- The state file itself -------------------------------------------
        section(f"State file contents: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(json.dumps(state, indent=2, ensure_ascii=False))
        print(
            f"\n  {len(state['records'])} live record(s), cap={state['max_entries']}, "
            f"time_floor={state['time_floor']}"
        )
        print("  Records are reclaimed once exp <= effective time; the cap is")
        print("  fixed for this file and cannot be changed by reopening it.")

        print(
            "\nDemo completed: every entry enforces one-time use via the shared ledger."
        )
        return 0
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)


if __name__ == "__main__":
    default_state = (
        Path(tempfile.gettempdir()) / "pyjwt-replay-guard-demo" / "replay-state.json"
    )
    state_argument = Path(sys.argv[1]) if len(sys.argv) > 1 else default_state
    raise SystemExit(main(state_argument))
