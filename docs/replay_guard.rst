Replay protection with ``ReplayGuard``
======================================

A one-time JWT must be accepted at most once, no matter which gateway entry
point verified it first.  A gateway that exposes both a fixed-public-key
endpoint and a trusted-issuer (JWKS) endpoint therefore needs a replay ledger
that is shared across **all** entry points, threads, worker processes and
restarts.

:class:`jwt.ReplayGuard` provides that ledger as a single local JSON state
file.  Every decode entry point -- :func:`jwt.decode`,
:func:`jwt.decode_complete`, :func:`jwt.decode_trusted` and
:func:`jwt.decode_complete_trusted` -- accepts ``replay_guard=None``.  Pass
the same guard (or several guards opened on the same file) to all of them and
each consumed ``(iss, jti)`` pair is recorded once.

.. note::

   A complete runnable walkthrough that uses the repository's RSA test key
   (``tests/keys/testkey_rsa.priv`` / ``testkey_rsa.pub``) and a local JWKS
   fixture lives at ``examples/replay_guard_demo.py``.

The state file
--------------

Create the guard once per process (or share one instance between threads)::

    import jwt

    guard = jwt.ReplayGuard(
        "/var/lib/pyjwt/replay-state.json",
        max_entries=10_000,
        # clock=None is the default: int(time.time()), whole Unix seconds.
        # Inject a deterministic clock in tests: clock=lambda: 1730000000
    )

The constructor validates its arguments:

* ``max_entries`` must be a **positive integer**; ``bool`` values (``True``
  is an ``int`` in Python) and floats are rejected with :class:`ValueError`.
* ``clock``, when given, must be a zero-argument callable returning a
  non-negative integer number of Unix seconds.  A boolean or negative result
  is rejected.
* The capacity is persisted in the state file.  Opening the same file again
  with a different ``max_entries`` raises :class:`ValueError`; the cap can
  never be changed by reopening.

The file is a small JSON document::

    {
      "format": "pyjwt-replay-guard",
      "version": 1,
      "max_entries": 10000,
      "time_floor": 1730000000,
      "records": [
        {"iss": "https://issuer.example", "jti": "8f1c...", "exp": 1730003600}
      ]
    }

Each record is keyed by the composite pair ``(iss, jti)``: the same ``jti``
issued by two different issuers is tracked separately.  A record is retained
until the token's ``exp``; records whose ``exp`` has reached the effective
time are reclaimed, so expired records never consume capacity.

Fixed-public-key entry points
-----------------------------

With a guard, the ordinary entries keep performing the usual signature and
claim checks, but the guard adds strict requirements and safety constraints:

* ``issuer`` must be a **non-empty string** (a container such as a list is not
  accepted, because the exact issuer is part of the replay key).
* Signature verification, the ``iss`` check and the ``exp`` check must remain
  enabled; disabling any of them via ``options`` raises :class:`ValueError`.
* ``leeway`` must be zero (any non-zero value, including
  ``datetime.timedelta``, raises :class:`ValueError`).
* The token must carry non-empty string ``iss`` and ``jti`` claims and a
  non-negative integer ``exp`` (booleans are not integers).  A token with
  ``alg: "none"`` is rejected.  All of these problems raise
  :class:`jwt.InvalidTokenError` (or a subclass).

::

    claims = jwt.decode(
        token,
        rsa_public_key_pem,
        algorithms=["RS256"],
        issuer="https://issuer.example",
        audience="gateway-api",
        replay_guard=guard,
    )

    full = jwt.decode_complete(
        token,
        rsa_public_key_pem,
        algorithms=["RS256"],
        issuer="https://issuer.example",
        replay_guard=guard,
    )
    # full["header"], full["payload"], full["signature"]

Trusted-issuer entry points
---------------------------

The trusted-issuer entries already resolve ``iss`` against a
:class:`~jwt.TrustedIssuerRegistry`, fetch the key from that issuer's own JWKS
set and always enforce signature/issuer/audience checks.  The guard is passed
the same way; the non-zero-``leeway`` and disabled-``verify_exp`` restrictions
apply here as well::

    registry = jwt.TrustedIssuerRegistry(
        [
            jwt.TrustedIssuer(
                issuer="https://issuer.example",
                jwks_uri="https://issuer.example/.well-known/jwks.json",
                algorithms=["RS256"],
                audiences=["gateway-api"],
            )
        ]
    )

    claims = jwt.decode_trusted(token, registry, replay_guard=guard)

    full = jwt.decode_complete_trusted(token, registry, replay_guard=guard)
    resolved_issuer = full["issuer"]  # the TrustedIssuer that resolved iss

Because both entry styles write to the same file, a token first verified with
the fixed key is rejected by the trusted entry (and vice versa) when it is
presented again.

Replay, capacity and store errors
---------------------------------

* Reusing a token whose ``(iss, jti)`` record is still valid raises
  :class:`jwt.ReplayedTokenError` (a subclass of
  :class:`jwt.InvalidTokenError`).
* When the file already holds ``max_entries`` **valid** records and no expired
  record can be reclaimed, the new token raises
  :class:`jwt.ReplayStoreError`.  Valid records are never evicted to make
  room.
* If the state/lock file cannot be opened, read or committed atomically,
  :class:`jwt.ReplayStoreError` is raised.  A failed check or commit leaves
  the previous state intact; the consumption, expired-record reclamation and
  the time-bound advance are committed together in one atomic
  temp-file-plus-rename transaction.

Clock rollback and restarts
---------------------------

The time checks use ``max(clock() reading, time_floor)`` where ``time_floor``
is the timestamp of the last successfully committed consumption and is only
ever advanced forward.  Consequently:

* a restarted process opening the same file still sees every consumed
  ``(iss, jti)``;
* moving the system (or injected) clock backwards cannot reopen a replay
  window -- a token whose ``exp`` is at or before the effective time is
  expired, and an already-consumed identifier still raises
  :class:`jwt.ReplayedTokenError`.

Concurrency
-----------

Check-and-write sequences are serialized by a per-instance thread lock plus an
``flock`` on a sidecar lock file (``<state-file>.lock``), so concurrent
threads and separate processes sharing the same path are ordered into one
sequence.  Exactly one caller can commit a given ``(iss, jti)``; under a
capacity limit the number of successful distinct consumptions never exceeds
``max_entries``.  Claims are returned to the caller only after the state
commit succeeds.

Without ``replay_guard`` (the default), all four functions behave exactly as
before and no state files are touched.
